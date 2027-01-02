from dataclasses import dataclass, field
from functools import lru_cache
import pandas as pd
import yfinance as yf


_THEME_CHAIN_TO_SECTOR: dict[str, str] = {
    "AI_HARDWARE_SEMI": "Technology",
    "OPTICAL_AI_INFRA": "Technology",
    "AI_MODEL_SOFTWARE": "Technology",
    "PLATFORM_INTERNET": "Communication Services",
    "EV_AUTO": "Consumer Cyclical",
    "BANK_HIGH_DIVIDEND": "Financial Services / Defensive",
    "LEVERAGED_INVERSE_ETF": "Leveraged / Inverse ETF",
}


@lru_cache(maxsize=256)
def fetch_sector_industry(ticker: str) -> tuple[str, str]:
    """拉取标的所属行业与细分板块（进程内缓存 + 全局 Crumb 熔断；Yahoo 缺失时回退本地主题链映射）。"""
    from quant_studio.data.yf_guard import safe_yf_info

    info = safe_yf_info(yf.Ticker(ticker))
    sector = str(info.get("sector") or "Unknown").strip()
    industry = str(info.get("industry") or "Unknown").strip()
    if sector == "Unknown" or not sector:
        try:
            from quant_studio.analytics.v3_portfolio_stress import classify_theme_chain

            chain_id, chain_label = classify_theme_chain(ticker)
            if chain_id != "OTHER":
                sector = _THEME_CHAIN_TO_SECTOR.get(chain_id, chain_label)
                if industry == "Unknown" or not industry:
                    industry = f"{chain_label} (Fallback)"
        except Exception:
            pass
    return sector or "Unknown", industry or "Unknown"


@dataclass
class SectorConcentrationReport:
    sector_weights: dict[str, float]         # {"Technology": 48.2, ...}
    warnings: list[str] = field(default_factory=list)
    detail_df: pd.DataFrame = field(default_factory=pd.DataFrame)


def audit_sector_concentration(
    weights_map: dict[str, float],
    max_single_sector_pct: float = 35.0,
) -> SectorConcentrationReport:
    """穿透检验组合行业集中度，识别表面分散、底层同行业的隐性风险。"""
    total_w = sum(max(0.0, float(v)) for v in weights_map.values())
    if total_w <= 1e-9:
        return SectorConcentrationReport(sector_weights={}, warnings=[], detail_df=pd.DataFrame())

    sector_acc: dict[str, float] = {}
    rows = []
    for sym, w in weights_map.items():
        if w <= 0:
            continue
        pct = round((float(w) / total_w) * 100.0, 1)
        sec, ind = fetch_sector_industry(sym)
        sector_acc[sec] = round(sector_acc.get(sec, 0.0) + pct, 1)
        rows.append({"代码": sym, "仓位占比%": pct, "所属行业 (Sector)": sec, "细分板块 (Industry)": ind})

    sorted_sec = dict(sorted(sector_acc.items(), key=lambda kv: kv[1], reverse=True))
    warnings = [
        f"行业集中度超限：**`{sec}`** 合计占比 **`{pct}%`**（超过 {max_single_sector_pct:.0f}% 机构红线），建议跨行业分散或配置行业对冲。"
        for sec, pct in sorted_sec.items()
        if sec != "Unknown" and pct > max_single_sector_pct
    ]
    return SectorConcentrationReport(
        sector_weights=sorted_sec,
        warnings=warnings,
        detail_df=pd.DataFrame(rows).sort_values("仓位占比%", ascending=False),
    )


@dataclass
class RebalanceBlotterResult:
    orders_df: pd.DataFrame
    total_turnover_usd: float
    turnover_pct_of_nav: float
    estimated_total_cost_usd: float
    cost_bps_of_nav: float
    cash_after_usd: float
    summary: str


def generate_rebalance_blotter(
    current_holdings: dict[str, float],      # {symbol: current_shares}
    target_weights: dict[str, float],        # {symbol: target_weight (0~1)}
    latest_prices: dict[str, float],         # {symbol: price_in_native_ccy}
    total_nav_usd: float,                    # 组合总净值（含现金，USD）
    hkd_per_usd: float = 7.78,
    min_drift_pct: float = 0.015,            # 无交易缓冲带：偏离 < 1.5% 不调仓，避免白交港股印花税
    hk_lot_sizes: dict[str, int] | None = None,
    slippage_bps: float = 5.0,
) -> RebalanceBlotterResult:
    """生成机构级调仓执行单（含无交易缓冲带、港股整手取整与精确摩擦税费预估）。"""
    hk_lots = hk_lot_sizes or {}
    all_syms = sorted(set(current_holdings.keys()) | set(target_weights.keys()))

    rows = []
    tot_turnover_usd = 0.0
    tot_cost_usd = 0.0
    post_equity_usd = 0.0

    for sym in all_syms:
        px = float(latest_prices.get(sym, 0.0))
        if px <= 0:
            continue
        is_hk = sym.endswith(".HK")
        fx_to_usd = (1.0 / hkd_per_usd) if is_hk else 1.0
        px_usd = px * fx_to_usd

        cur_sh = float(current_holdings.get(sym, 0.0))
        cur_val_usd = cur_sh * px_usd
        cur_w = cur_val_usd / max(total_nav_usd, 1e-6)
        tgt_w = max(0.0, float(target_weights.get(sym, 0.0)))
        drift = tgt_w - cur_w

        lot = max(1, int(hk_lots.get(sym, 100))) if is_hk else 1
        one_way_rate = (0.0010 + 0.0003 if is_hk else 0.0003) + (slippage_bps / 10000.0)

        # 清仓（目标权重为 0）直接不受缓冲带限制；其余偏离小于阈值则 HOLD 省税费
        if tgt_w == 0.0 and cur_sh > 0:
            delta_sh = -int(cur_sh)
            action = "🔴 SELL (清仓)"
            reason = "目标权重归零"
        elif abs(drift) < min_drift_pct:
            delta_sh = 0
            action = "⚪ HOLD"
            reason = f"偏离 {drift * 100:+.1f}% 在 ±{min_drift_pct * 100:.1f}% 缓冲带内，免调仓省税费"
        else:
            raw_delta_sh = (drift * total_nav_usd) / px_usd
            if raw_delta_sh > 0:
                delta_sh = int(raw_delta_sh // lot) * lot
                action = "🟢 BUY" if delta_sh > 0 else "⚪ HOLD"
                reason = "整手向下取整" if delta_sh > 0 else f"增量不足 1 手（{lot} 股）"
            else:
                sell_sh = int(abs(raw_delta_sh) // lot) * lot
                sell_sh = min(sell_sh, int(cur_sh))
                delta_sh = -sell_sh
                action = "🟠 SELL (减仓)" if delta_sh < 0 else "⚪ HOLD"
                reason = "整手减仓" if delta_sh < 0 else f"减量不足 1 手（{lot} 股）"

        trade_usd = abs(delta_sh) * px_usd
        est_cost_usd = trade_usd * one_way_rate
        final_sh = cur_sh + delta_sh
        final_val_usd = final_sh * px_usd

        tot_turnover_usd += trade_usd
        tot_cost_usd += est_cost_usd
        post_equity_usd += final_val_usd

        rows.append(
            {
                "代码": sym,
                "指令": action,
                "当前股数": int(cur_sh),
                "变动股数": int(delta_sh),
                "目标股数": int(final_sh),
                "当前占比%": round(cur_w * 100.0, 1),
                "目标占比%": round(tgt_w * 100.0, 1),
                "交易额(USD)": round(trade_usd, 0),
                "预估税费+滑点(USD)": round(est_cost_usd, 2),
                "说明": reason,
            }
        )

    turnover_pct = round((tot_turnover_usd / max(total_nav_usd, 1e-6)) * 100.0, 2)
    cost_bps = round((tot_cost_usd / max(total_nav_usd, 1e-6)) * 10000.0, 1)
    cash_after = round(total_nav_usd - post_equity_usd - tot_cost_usd, 2)
    summary = (
        f"本次调仓总成交额 `${tot_turnover_usd:,.0f}`（换手率 `{turnover_pct}%`），"
        f"预估真实税费+滑点 `${tot_cost_usd:,.2f}`（`{cost_bps} bps`），调仓后剩余现金约 `${cash_after:,.0f}`。"
    )
    return RebalanceBlotterResult(
        orders_df=pd.DataFrame(rows),
        total_turnover_usd=round(tot_turnover_usd, 2),
        turnover_pct_of_nav=turnover_pct,
        estimated_total_cost_usd=round(tot_cost_usd, 2),
        cost_bps_of_nav=cost_bps,
        cash_after_usd=cash_after,
        summary=summary,
    )
