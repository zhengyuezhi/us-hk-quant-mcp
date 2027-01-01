"""v3.1 组合主题链相关性归类与四情景压力测试引擎。

落实规格第 4.4 节：
- 主题链暴露归类：AI硬件/半导体、光模块/算力基建、AI大模型/软件、平台互联网、汽车/新能源、银行高股息、杠杆/反向ETF
- 新买建议同链前后暴露对比（默认同链上限 30%）
- 四大压力测试情景：单票 -10%/-20%、同链同步 -15%、指数熔断下跌、隔夜跳空越过止损
- 组合单日/单周最大亏损熔断检测
"""
from __future__ import annotations

from typing import Any

from quant_studio.analytics.evidence_forecaster import LEVERAGED_ETF_CATALOG
from quant_studio.config.markets import normalize_ticker
from quant_studio.screener.universe import get_ticker_name

THEME_CHAIN_LABELS: dict[str, str] = {
    "AI_HARDWARE_SEMI": "AI 硬件与半导体",
    "OPTICAL_AI_INFRA": "光模块与算力基建",
    "AI_MODEL_SOFTWARE": "AI 大模型与软件",
    "PLATFORM_INTERNET": "平台互联网",
    "EV_AUTO": "汽车与新能源",
    "BANK_HIGH_DIVIDEND": "银行与高股息防御",
    "LEVERAGED_INVERSE_ETF": "杠杆/反向 ETF（含每日损耗）",
    "OTHER": "其他行业/分散敞口",
}

_THEME_TICKERS: dict[str, set[str]] = {
    "AI_HARDWARE_SEMI": {
        "NVDA", "AMD", "TSM", "AVGO", "ASML", "MU", "INTC", "QCOM", "TXN", "ARM", "SMH", "SOXX", "CBRS",
        "0981.HK", "1347.HK", "9660.HK", "0992.HK",
    },
    "OPTICAL_AI_INFRA": {
        "ANET", "MRVL", "SMCI", "VRT", "COHR", "LITE", "DELL", "AXTI", "6166.HK",
    },
    "AI_MODEL_SOFTWARE": {
        "MSFT", "PLTR", "CRM", "ORCL", "NOW", "SNOW", "ADBE", "2513.HK", "0100.HK", "0020.HK", "9888.HK",
    },
    "PLATFORM_INTERNET": {
        "AAPL", "AMZN", "GOOGL", "GOOG", "META", "NFLX", "BABA", "PDD", "JD",
        "0700.HK", "9988.HK", "3690.HK", "9618.HK", "1810.HK", "9999.HK", "1024.HK",
    },
    "EV_AUTO": {
        "TSLA", "RIVN", "LI", "XPEV", "NIO", "1211.HK", "2015.HK", "9868.HK", "9866.HK", "0175.HK",
    },
    "BANK_HIGH_DIVIDEND": {
        "JPM", "BAC", "XOM", "CVX", "KO", "PG", "JNJ",
        "0939.HK", "1398.HK", "1288.HK", "3988.HK", "2388.HK", "0005.HK",
        "0002.HK", "0941.HK", "0883.HK", "1088.HK", "0857.HK",
    },
}


def classify_theme_chain(ticker: str) -> tuple[str, str]:
    sym = normalize_ticker(ticker)
    if sym in LEVERAGED_ETF_CATALOG:
        return "LEVERAGED_INVERSE_ETF", THEME_CHAIN_LABELS["LEVERAGED_INVERSE_ETF"]
    for chain_id, members in _THEME_TICKERS.items():
        if sym in members:
            return chain_id, THEME_CHAIN_LABELS[chain_id]
    return "OTHER", THEME_CHAIN_LABELS["OTHER"]


def run_theme_stress_test(
    holdings: list[dict[str, Any]],
    *,
    total_equity_usd: float = 50000.0,
    hkd_per_usd: float = 7.78,
    candidate_ticker: str | None = None,
    candidate_amount_usd: float = 0.0,
    max_single_chain_pct: float = 30.0,
    daily_loss_limit_pct: float = 3.0,
    weekly_loss_limit_pct: float = 6.0,
    current_daily_pnl_pct: float | None = None,
    current_weekly_pnl_pct: float | None = None,
) -> dict[str, Any]:
    """
    执行 v3.1 主题链相关性与四情景压力测试：
    holdings 每项支持: {"ticker": "NVDA", "market_value_usd": 12000} 或 {"ticker": "0700.HK", "shares": 200, "price": 350}
    """
    fx = 1.0 / max(float(hkd_per_usd), 1e-6)
    normalized_pos: list[dict[str, Any]] = []
    unpriced_positions: list[dict[str, Any]] = []
    tot_mv = 0.0
    mds = None

    for h in holdings or []:
        sym = normalize_ticker(str(h.get("ticker") or ""))
        if not sym:
            continue
        mv_usd = h.get("market_value_usd")
        sh = float(h.get("shares") or 0.0)
        if mv_usd is None:
            px = float(h.get("price") or h.get("avg_cost") or 0.0)
            if px <= 0 and sh > 0:
                # 若调用方只传了 ticker + shares 而未传 price，自动拉取实时现价补算市值
                try:
                    if mds is None:
                        from quant_studio.data.cache import MarketDataService

                        mds = MarketDataService()
                    snap = mds.get_snapshot(sym)
                    px = float(getattr(snap, "current_price", None) or 0.0)
                except Exception:
                    px = 0.0
            mv_usd = (sh * px * fx) if sym.endswith(".HK") else (sh * px)
        mv_usd = max(0.0, float(mv_usd))
        if mv_usd <= 0:
            if sh > 0:
                cid_u, clbl_u = classify_theme_chain(sym)
                unpriced_positions.append({
                    "ticker": sym,
                    "shares": sh,
                    "chain_label": clbl_u,
                    "reason": "未传入价格且公开行情暂无法定价（请传入 price 或 market_value_usd 以便计入组合暴露）",
                })
            continue
        cid, clbl = classify_theme_chain(sym)
        lev_info = LEVERAGED_ETF_CATALOG.get(sym)
        beta_mult = abs(float(lev_info.get("leverage", 1.0))) if lev_info else (1.35 if cid in ("AI_HARDWARE_SEMI", "OPTICAL_AI_INFRA", "AI_MODEL_SOFTWARE", "EV_AUTO") else 0.85 if cid == "BANK_HIGH_DIVIDEND" else 1.05)
        normalized_pos.append({
            "ticker": sym,
            "name": get_ticker_name(sym),
            "chain_id": cid,
            "chain_label": clbl,
            "market_value_usd": round(mv_usd, 2),
            "beta_mult": beta_mult,
            "is_leveraged_etf": bool(lev_info),
        })
        tot_mv += mv_usd

    equity = max(float(total_equity_usd), tot_mv, 1.0)

    # 计算当前主题链暴露
    chain_before: dict[str, float] = {}
    for p in normalized_pos:
        chain_before[p["chain_id"]] = chain_before.get(p["chain_id"], 0.0) + p["market_value_usd"]

    chain_before_pct = {
        k: round(v / equity * 100.0, 2) for k, v in sorted(chain_before.items(), key=lambda kv: kv[1], reverse=True)
    }

    # 若传入候选新买标的，计算同链买前/买后变化
    candidate_impact = None
    post_positions = list(normalized_pos)
    chain_after = dict(chain_before)
    if candidate_ticker and candidate_amount_usd > 0:
        csym = normalize_ticker(candidate_ticker)
        ccid, cclbl = classify_theme_chain(csym)
        before_pct = round(chain_before.get(ccid, 0.0) / equity * 100.0, 2)
        after_mv = chain_before.get(ccid, 0.0) + float(candidate_amount_usd)
        after_pct = round(after_mv / equity * 100.0, 2)
        chain_after[ccid] = after_mv
        breached = after_pct > max_single_chain_pct
        lev_info = LEVERAGED_ETF_CATALOG.get(csym)
        candidate_impact = {
            "ticker": csym,
            "name": get_ticker_name(csym),
            "chain_id": ccid,
            "chain_label": cclbl,
            "chain_exposure_before_pct": before_pct,
            "chain_exposure_after_pct": after_pct,
            "max_chain_limit_pct": max_single_chain_pct,
            "limit_breached": breached,
            "action_hint": (
                f"⚠️ 同链【{cclbl}】暴露将升至 {after_pct:.1f}%（超 {max_single_chain_pct:.0f}% 上限），建议替换旧仓或减半新增"
                if breached
                else f"✅ 同链【{cclbl}】买后暴露 {after_pct:.1f}%（可控，未超 {max_single_chain_pct:.0f}% 上限）"
            ),
            "leveraged_etf_decay_warning": (
                f"⚠️ 杠杆/反向 ETF（{abs(float(lev_info['leverage']))}×）：存在每日重置波动损耗，最长持有建议 ≤ 5 个交易日并设硬时间止损"
                if lev_info
                else None
            ),
        }
        post_positions.append({
            "ticker": csym,
            "name": get_ticker_name(csym),
            "chain_id": ccid,
            "chain_label": cclbl,
            "market_value_usd": round(float(candidate_amount_usd), 2),
            "beta_mult": abs(float(lev_info.get("leverage", 1.0))) if lev_info else 1.2,
            "is_leveraged_etf": bool(lev_info),
        })

    # 四大情景压力测试（基于买后组合）
    largest_pos = max(post_positions, key=lambda x: x["market_value_usd"]) if post_positions else None
    largest_chain_id = max(chain_after, key=lambda k: chain_after[k]) if chain_after else None

    scenarios: list[dict[str, Any]] = []
    if largest_pos:
        for drop in (10, 20):
            loss = round(largest_pos["market_value_usd"] * (drop / 100.0), 2)
            scenarios.append({
                "scenario": f"最大单票暴跌 -{drop}%（{largest_pos['ticker']} · {largest_pos['name']}）",
                "est_loss_usd": -loss,
                "impact_equity_pct": round(-loss / equity * 100.0, 2),
            })

    if largest_chain_id:
        c_mv = chain_after[largest_chain_id]
        loss_15 = round(c_mv * 0.15, 2)
        scenarios.append({
            "scenario": f"最大主题链同步下跌 -15%（{THEME_CHAIN_LABELS.get(largest_chain_id, largest_chain_id)}）",
            "est_loss_usd": -loss_15,
            "impact_equity_pct": round(-loss_15 / equity * 100.0, 2),
        })

    # 指数熔断式下跌 (-7% × Beta)
    crash_loss = round(sum(p["market_value_usd"] * 0.07 * p["beta_mult"] for p in post_positions), 2)
    scenarios.append({
        "scenario": "美港股指数熔断式下跌 -7%（按 Beta/杠杆放大）",
        "est_loss_usd": -crash_loss,
        "impact_equity_pct": round(-crash_loss / equity * 100.0, 2),
    })

    # 隔夜跳空越过止损（单票平均跳空 -8%，高波动/杠杆 -14%）
    gap_loss = round(
        sum(
            p["market_value_usd"] * (0.14 if p["is_leveraged_etf"] else 0.08)
            for p in post_positions
        ),
        2,
    )
    scenarios.append({
        "scenario": "全组合隔夜黑天鹅跳空越过止损（普通 -8% / 杠杆 -14%）",
        "est_loss_usd": -gap_loss,
        "impact_equity_pct": round(-gap_loss / equity * 100.0, 2),
    })

    # 单日 / 单周最大亏损熔断判断
    breaker_alerts: list[str] = []
    if current_daily_pnl_pct is not None and current_daily_pnl_pct <= -abs(daily_loss_limit_pct):
        breaker_alerts.append(
            f"🚨 触发单日组合亏损熔断（当日 {current_daily_pnl_pct:+.2f}% ≤ -{daily_loss_limit_pct:.1f}%）：今日仅允许减仓与复盘，禁止新增风险！"
        )
    if current_weekly_pnl_pct is not None and current_weekly_pnl_pct <= -abs(weekly_loss_limit_pct):
        breaker_alerts.append(
            f"🚨 触发单周组合亏损熔断（本周 {current_weekly_pnl_pct:+.2f}% ≤ -{weekly_loss_limit_pct:.1f}%）：本周暂停新开仓，强制进入复盘模式！"
        )

    return {
        "total_equity_usd": round(equity, 2),
        "invested_mv_usd": round(tot_mv, 2),
        "priced_positions_count": len(normalized_pos),
        "unpriced_positions": unpriced_positions,
        "chain_exposure_before_pct": {
            THEME_CHAIN_LABELS.get(k, k): v for k, v in chain_before_pct.items()
        },
        "candidate_impact": candidate_impact,
        "stress_scenarios": scenarios,
        "circuit_breaker_triggered": bool(breaker_alerts),
        "circuit_breaker_alerts": breaker_alerts,
    }
