from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from quant_studio.analytics.directional_signal import DirectionalReport
from quant_studio.analytics.fusion_engine import FusedDecisionReport
from quant_studio.config.markets import normalize_ticker

try:
    from quant_studio.portfolio.trade_ledger import TradeLedger
except Exception:
    TradeLedger = None  # type: ignore

PORTFOLIO_JSON_PATH = Path("data/paper_portfolio.json")
_ACTION_TICKET_REV = 6
SIGNAL_LEDGER_PATH = Path("data/signal_ledger.jsonl")
CALIBRATED_WEIGHTS_PATH = Path("data/calibrated_weights.json")
FULL_AUDIT_PATH = Path("data/full_audit_report.json")


@dataclass
class HoldingState:
    shares: float = 0.0
    avg_cost: float = 0.0
    weight_pct: float = 0.0
    source: str = ""


@dataclass
class ActionTicket:
    ticker: str
    mode: str                     # "空仓决策" / "持仓处置"
    headline: str                 # 最直白结论
    one_liner: str                # 一句话人话理由
    last_price: float
    ideal_buy_low: float
    ideal_buy_high: float
    breakout_buy_price: float
    chase_warning: str | None
    stop_loss_price: float
    stop_loss_rule: str
    breakeven_trigger_price: float
    tp1_price: float              # 第一止盈位（锁利减半）
    tp2_price: float              # 第二目标位（趋势跟踪）
    suggested_shares: int
    suggested_amount: float
    batch_plan: str
    exit_rules: list[str] = field(default_factory=list)
    data_trust_warning: str | None = None
    track_record_note: str | None = None
    holding_source: str | None = None
    horizon: str = "short_term"
    net_breakeven_price: float = 0.0
    market_gate_note: str | None = None
    drift_warning: str | None = None
    position_tier: str = "⚪ 空仓观望 (0%)"
    position_tier_pct: float = 0.0
    kelly_raw_pct: float = 0.0
    vol_scale_factor: float = 1.0
    entry_timing_mode: str = "NO_ENTRY"        # IMMEDIATE_ENTRY / WAIT_PULLBACK / BREAKOUT_OR_PULLBACK / NO_ENTRY
    entry_timing_note: str = ""


def _load_horizon_params(ticker: str, horizon: str) -> dict[str, Any]:
    """优先读取美/港分市场校准参数，其次读取全局双轨参数，最后回退安全默认值。"""
    mkt = "HK" if normalize_ticker(ticker).endswith(".HK") else "US"
    defaults = (
        {"entry_score_min": 20.0, "entry_score_max": 45.0, "tp1_r_mult": 2.0, "max_hold_days": 8}
        if horizon == "short_term"
        else {"entry_score_min": 30.0, "entry_score_max": 100.0, "tp1_r_mult": 1.5, "max_hold_days": 50}
    )
    if not CALIBRATED_WEIGHTS_PATH.exists():
        return defaults
    try:
        raw = json.loads(CALIBRATED_WEIGHTS_PATH.read_text(encoding="utf-8"))
        mkt_prof = ((raw.get("market_horizon_profiles") or {}).get(mkt) or {}).get(horizon)
        if isinstance(mkt_prof, dict) and isinstance(mkt_prof.get("params"), dict):
            return {**defaults, **mkt_prof["params"]}
        glob_prof = (raw.get("horizon_profiles") or {}).get(horizon)
        if isinstance(glob_prof, dict) and isinstance(glob_prof.get("params"), dict):
            return {**defaults, **glob_prof["params"]}
    except Exception:
        pass
    return defaults


def evaluate_model_drift(
    horizon: str = "mid_long_term",
    *,
    ledger_path: Path = SIGNAL_LEDGER_PATH,
    audit_path: Path = FULL_AUDIT_PATH,
    window: int = 20,
    drop_threshold_pp: float = 12.0,
) -> tuple[bool, str | None]:
    """
    第三梯队闭环：对比 signal_ledger.jsonl 最近 20 笔已结算实盘多头胜率 vs OOS 基准胜率。
    若实盘胜率低于回测基准超过 12 个百分点，触发模型漂移预警并建议降半仓运行。
    """
    if not ledger_path.exists():
        return False, None

    long_rets: list[float] = []
    try:
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            act = str(rec.get("action") or rec.get("signal_action") or "")
            if not any(k in act for k in ("做多", "多头", "试仓", "Long")):
                continue
            ret_val = rec.get("realized_ret_5d_pct", rec.get("ret_5d_pct", rec.get("forward_ret_5d_pct")))
            if ret_val is None:
                continue
            try:
                long_rets.append(float(ret_val))
            except Exception:
                continue
    except Exception:
        return False, None

    if len(long_rets) < window:
        return False, None

    recent = long_rets[-window:]
    live_wr = sum(1 for r in recent if r > 0) / len(recent) * 100.0

    # 从全量审计报告读取对应轨道 OOS 基准胜率（无报告时默认 45.0%）
    oos_wr = 45.0
    if audit_path.exists():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            h_m = (
                ((audit.get("suite_1_dual_horizon_fusion") or {}).get("horizons") or {})
                .get(horizon, {})
                .get("oos_metrics")
                or {}
            )
            if isinstance(h_m.get("trade_win_rate_pct"), (int, float)) and h_m["trade_win_rate_pct"] > 0:
                oos_wr = float(h_m["trade_win_rate_pct"])
        except Exception:
            pass

    if live_wr < (oos_wr - drop_threshold_pp):
        msg = (
            f"⚠️ 模型漂移预警：近 {window} 笔实盘多头 5 日胜率降至 {live_wr:.1f}%（低于样本外基准 {oos_wr:.1f}% 超过 {drop_threshold_pp:.0f} 个百分点），"
            "系统已自动将建议股数减半，请谨慎控制仓位。"
        )
        return True, msg

    return False, None


def evaluate_market_gate(ticker: str, horizon: str = "short_term", mds=None) -> tuple[bool, str]:
    """
    基于样本外实证有效的大盘弱势空仓门禁：
    - 短期 (short_term)：美股看 SPY >= MA20，港股看 ^HSI >= MA20
    - 中长期 (mid_long_term)：美股看 SPY >= MA50，港股看 ^HSI >= MA50
    """
    sym = normalize_ticker(ticker)
    bm = "^HSI" if sym.endswith(".HK") else "SPY"
    ma_win = 20 if horizon == "short_term" else 50
    try:
        if mds is None:
            from quant_studio.data.cache import MarketDataService

            mds = MarketDataService()
        df = mds.get_ohlcv(bm, period="6mo", interval="1d")
        if df is None or len(df) < ma_win + 2 or "Close" not in df.columns:
            return True, f"大盘基准 {bm} 样本不足，暂未启用门禁"
        close = df["Close"].astype(float).dropna()
        if len(close) < ma_win:
            return True, f"大盘基准 {bm} 有效收盘不足，暂未启用门禁"
        last_c = float(close.iloc[-1])
        ma_v = float(close.rolling(ma_win).mean().iloc[-1])
        if last_c >= ma_v:
            return True, f"🟢 大盘门禁开启：{bm} 现价 {last_c:.2f} ≥ MA{ma_win} ({ma_v:.2f})"
        return False, f"🔴 大盘弱势门禁触发：{bm} 现价 {last_c:.2f} < MA{ma_win} ({ma_v:.2f})，建议暂停新开多仓"
    except Exception as exc:
        return True, f"大盘门禁探测跳过 ({exc})"


def load_real_holding_state(
    ticker: str,
    current_price: float,
    *,
    hkd_per_usd: float = 7.78,
    account_equity_usd: float = 50000.0,
    session_holdings: list[dict[str, Any]] | None = None,
    portfolio_path: Path = PORTFOLIO_JSON_PATH,
) -> tuple[HoldingState | None, float]:
    """
    自动联动真实持仓（优先级：TradeLedger 实盘流水 > 会话持仓 > data/paper_portfolio.json）。
    """
    sym = normalize_ticker(ticker)
    fx_hkd_to_usd = 1.0 / max(float(hkd_per_usd), 1e-6)

    if TradeLedger is not None:
        try:
            ledger = TradeLedger(fx_hkd_to_usd=fx_hkd_to_usd)
            positions = ledger.get_open_positions()
            if positions:
                cash_usd = max(0.0, float(ledger.get_cash_usd()))
                tot_mv_usd = 0.0
                target_mv_usd = 0.0
                target_pos = None
                for tk, pos in positions.items():
                    norm_tk = normalize_ticker(tk)
                    px_est = current_price if norm_tk == sym else float(pos.avg_cost)
                    mv_usd = (pos.shares * px_est * fx_hkd_to_usd) if norm_tk.endswith(".HK") else (pos.shares * px_est)
                    tot_mv_usd += max(0.0, mv_usd)
                    if norm_tk == sym and pos.shares > 0:
                        target_pos = pos
                        target_mv_usd = mv_usd

                equity_usd = max(account_equity_usd, tot_mv_usd + cash_usd)
                if target_pos is not None:
                    w_pct = round((target_mv_usd / max(equity_usd, 1e-6)) * 100.0, 1)
                    return (
                        HoldingState(
                            shares=float(target_pos.shares),
                            avg_cost=float(target_pos.avg_cost),
                            weight_pct=w_pct,
                            source="TradeLedger 交易账本",
                        ),
                        equity_usd,
                    )
                return None, equity_usd
        except Exception:
            pass

    raw_list: list[dict[str, Any]] = []
    src_label = ""
    if session_holdings:
        raw_list = list(session_holdings)
        src_label = "Cockpit 会话持仓"
    elif portfolio_path.exists():
        try:
            payload = json.loads(portfolio_path.read_text(encoding="utf-8"))
            if isinstance(payload.get("holdings"), list):
                raw_list = payload["holdings"]
                src_label = "paper_portfolio.json"
        except Exception:
            raw_list = []

    if not raw_list:
        return None, account_equity_usd

    tot_mv_usd = 0.0
    target_mv_usd = 0.0
    target_item: dict[str, Any] | None = None
    for h in raw_list:
        tk = normalize_ticker(str(h.get("ticker", "")))
        sh = float(h.get("shares", 0.0) or 0.0)
        cost = float(h.get("avg_cost", 0.0) or 0.0)
        if sh <= 0:
            continue
        px_est = current_price if tk == sym else cost
        mv_usd = (sh * px_est * fx_hkd_to_usd) if tk.endswith(".HK") else (sh * px_est)
        tot_mv_usd += max(0.0, mv_usd)
        if tk == sym:
            target_item = {"shares": sh, "avg_cost": cost}
            target_mv_usd = mv_usd

    equity_usd = max(account_equity_usd, tot_mv_usd)
    if target_item is not None:
        w_pct = round((target_mv_usd / max(equity_usd, 1e-6)) * 100.0, 1)
        return (
            HoldingState(
                shares=target_item["shares"],
                avg_cost=target_item["avg_cost"],
                weight_pct=w_pct,
                source=src_label,
            ),
            equity_usd,
        )
    return None, equity_usd


def load_signal_track_record(
    action_label: str,
    *,
    ledger_path: Path = SIGNAL_LEDGER_PATH,
    min_samples: int = 5,
) -> str | None:
    """从 data/signal_ledger.jsonl 统计同类信号的历史 T+5 胜率与盈亏比背书。"""
    if not ledger_path.exists():
        return "📊 历史战绩背书：台账尚无已结算样本（盘后任务将自动累计 T+5 胜率）。"

    exact_rets: list[float] = []
    bucket_rets: list[float] = []
    want_long = any(k in action_label for k in ("做多", "多头", "试仓", "Long"))
    want_short = any(k in action_label for k in ("做空", "对冲", "减仓", "Short"))

    try:
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue

            ret_val = rec.get("realized_ret_5d_pct", rec.get("ret_5d_pct", rec.get("forward_ret_5d_pct")))
            if ret_val is None:
                continue
            try:
                ret_f = float(ret_val)
            except Exception:
                continue

            rec_act = str(rec.get("action") or rec.get("signal_action") or "")
            if rec_act and rec_act == action_label:
                exact_rets.append(ret_f)

            rec_long = any(k in rec_act for k in ("做多", "多头", "试仓", "Long"))
            rec_short = any(k in rec_act for k in ("做空", "对冲", "减仓", "Short"))
            if (want_long and rec_long) or (want_short and rec_short):
                bucket_rets.append(ret_f)
    except Exception:
        return None

    samples = exact_rets if len(exact_rets) >= min_samples else bucket_rets
    scope_name = f"【{action_label}】" if len(exact_rets) >= min_samples else ("【多头类信号】" if want_long else "【空头防御类信号】")
    if len(samples) < min_samples:
        return f"📊 历史战绩背书：{scope_name}已结算样本仅 {len(samples)} 笔（满 {min_samples} 笔后自动展示胜率与盈亏比）。"

    eff = [(-r if want_short else r) for r in samples]
    wins = [r for r in eff if r > 0]
    losses = [r for r in eff if r < 0]
    win_rate = len(wins) / len(eff) * 100.0
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = abs(sum(losses) / len(losses)) if losses else 0.0
    payoff = f"{(avg_win / avg_loss):.2f}:1" if avg_loss > 1e-6 else "∞"
    avg_ret = sum(eff) / len(eff)

    return (
        f"📊 历史战绩背书：同类{scope_name}共结算 **{len(eff)}** 次，"
        f"5 日胜率 **{win_rate:.1f}%**，平均盈亏比 **{payoff}**，均笔收益 **{avg_ret:+.2f}%**。"
    )


def build_action_ticket(
    fusion: FusedDecisionReport,
    directional: DirectionalReport,
    *,
    holding: HoldingState | None = None,
    session_holdings: list[dict[str, Any]] | None = None,
    account_equity_usd: float = 50000.0,
    hkd_per_usd: float = 7.78,
    hk_lot_size: int = 100,
    is_data_degraded: bool = False,
    horizon: str = "short_term",
    market_gate_open: bool | None = None,
    market_gate_note: str | None = None,
) -> ActionTicket:
    px = float(fusion.last_price)
    df: pd.DataFrame = directional.df
    is_hk = fusion.ticker.endswith(".HK")
    is_short = horizon == "short_term"

    # 读取校准后的双轨参数（美/港独立配置优先）
    h_params = _load_horizon_params(fusion.ticker, horizon)
    entry_min = float(h_params.get("entry_score_min", 20.0 if is_short else 30.0))
    entry_max = float(h_params.get("entry_score_max", 45.0 if is_short else 100.0))
    tp1_mult = float(h_params.get("tp1_r_mult", 2.0 if is_short else 1.5))
    max_hold = int(h_params.get("max_hold_days", 8 if is_short else 50))

    if holding is None:
        holding, account_equity_usd = load_real_holding_state(
            fusion.ticker,
            px,
            hkd_per_usd=hkd_per_usd,
            account_equity_usd=account_equity_usd,
            session_holdings=session_holdings,
        )

    ema20 = float(df["ema20"].iloc[-1]) if (df is not None and "ema20" in df.columns and not df.empty) else px * 0.98
    vwap = directional.vwap if directional.vwap is not None else ema20
    anchor = min(ema20, vwap) if px >= ema20 else px * 0.99

    st_bullish = (
        bool(int(df["st_dir"].iloc[-1]) == 1)
        if (df is not None and "st_dir" in df.columns and not df.empty)
        else (float(directional.direction_score) > 0)
    )

    # 1. 止损、含费保本位与阶梯止盈（先定真实 ATR 止损，确保 止损 < 理想回踩下沿 <= 理想回踩上沿 <= 现价）
    cost_rt = 0.004 if is_hk else 0.001
    atr_val = None
    if df is not None and not df.empty:
        if "atr" in df.columns and pd.notna(df["atr"].iloc[-1]):
            atr_val = float(df["atr"].iloc[-1])
        elif {"High", "Low", "Close"}.issubset(df.columns) and len(df) >= 14:
            _tr = (df["High"].astype(float) - df["Low"].astype(float)).tail(14).mean()
            if pd.notna(_tr) and _tr > 0:
                atr_val = float(_tr)
    if not atr_val or atr_val <= 0:
        atr_val = px * (0.035 if is_hk else 0.025)

    # 若 fusion.stop_loss >= px（空头趋势下 fusion 给的是空头上方止损），多头参考止损改按 2×ATR 下方计算
    raw_sl = float(fusion.stop_loss)
    if 0 < raw_sl < px * 0.985:
        sl = round(max(px * 0.82, raw_sl), 2)
    else:
        sl = round(max(px * 0.82, min(px * 0.96, px - 2.0 * atr_val)), 2)

    # 2. 理想回踩买点区间（必须严格位于现价下方真实支撑位，绝不把现价本身当成“理想回踩位”）
    # 硬约束：sl < ideal_low < ideal_high < px
    recent_low = (
        float(df["Low"].tail(10).min())
        if (df is not None and "Low" in df.columns and not df.empty)
        else (px - 1.0 * atr_val)
    )
    entry_floor = round(sl + max(0.01, (px - sl) * 0.30), 2)
    # 上沿严格低于现价（至少回踩 0.5×ATR 或 1.2%，取更保守值，但不得低于 entry_floor）
    pullback_gap = max(px * 0.012, 0.45 * atr_val)
    max_entry_high = round(max(entry_floor + 0.01, px - pullback_gap), 2)

    if px >= ema20:
        # 多头趋势：锚定下方 EMA20 / VWAP 支撑带，严格低于现价
        sup_high = min(max_entry_high, max(ema20, vwap))
        if sup_high <= entry_floor:
            sup_high = max_entry_high
        ideal_high = round(min(px * 0.992, max(entry_floor + 0.01, sup_high)), 2)
        sup_low = min(ideal_high - max(0.01, 0.35 * atr_val), min(ema20, vwap) * 0.995)
        ideal_low = round(max(entry_floor, min(ideal_high - 0.01, sup_low)), 2)
    else:
        # 空头/回调趋势：锚定前低 / 下方 0.5~1.0×ATR 左侧支撑区，严禁把现价直接当回踩买点
        sup_high = min(max_entry_high, px - 0.45 * atr_val)
        ideal_high = round(min(px * 0.988, max(entry_floor + 0.01, sup_high)), 2)
        sup_low = max(entry_floor, min(recent_low, ideal_high - max(0.01, 0.45 * atr_val)))
        ideal_low = round(max(entry_floor, min(ideal_high - 0.01, sup_low)), 2)

    # 兜底严格校验：sl < ideal_low < ideal_high < px
    if ideal_high >= px:
        ideal_high = round(max(sl + 0.02, px * 0.985), 2)
    if ideal_low >= ideal_high:
        ideal_low = round(max(sl + 0.01, ideal_high - max(0.01, (ideal_high - sl) * 0.35)), 2)
    dist_from_ema_pct = (px / max(ema20, 1e-6) - 1.0) * 100.0

    recent_high = float(df["High"].tail(10).max()) if (df is not None and "High" in df.columns and not df.empty) else px * 1.02
    breakout_px = round(max(px * 1.005, recent_high), 2)

    chase_limit_pct = 3.0 if is_short else 6.0
    short_overheated = is_short and (float(fusion.fusion_score) > entry_max)
    chase_reasons: list[str] = []
    if dist_from_ema_pct >= chase_limit_pct and fusion.fusion_score >= entry_min:
        chase_reasons.append(f"现价已偏离 EMA20 ({ema20:.2f}) 达 +{dist_from_ema_pct:.1f}%（超 {chase_limit_pct:.1f}% 红线）")
    if short_overheated:
        chase_reasons.append(f"短期模式下融合分 {fusion.fusion_score:+.1f} 超过 {entry_max:.0f} 上限，易遇短线脉冲回吐")
    chase_warning = (
        "；".join(chase_reasons) + f"，建议挂单等回踩 {ideal_low}~{ideal_high}。"
        if chase_reasons
        else None
    )

    risk_r = max(px - sl, px * 0.025)
    be_trigger = round(px + 1.0 * risk_r, 2)
    net_be_px = round(px * (1.0 + cost_rt + 0.001), 2)
    tp2_mult = 2.5 if is_short else 3.5
    tp1 = round(px + tp1_mult * risk_r, 2)
    tp2 = round(max(float(fusion.take_profit_2r), px + tp2_mult * risk_r), 2)

    # 3. 实盘模型漂移检测（若漂移则自动降半仓）
    is_drifting, drift_warn = evaluate_model_drift(horizon=horizon)
    drift_mult = 0.5 if is_drifting else 1.0

    # 建议股数（港股按手向下取整）
    max_usd = account_equity_usd * (float(fusion.max_position_pct) / 100.0) * drift_mult
    max_native = max_usd * hkd_per_usd if is_hk else max_usd
    raw_shares = int(max_native / max(px, 1e-6)) if max_native > 0 else 0
    suggested_shares = ((raw_shares // hk_lot_size) * hk_lot_size) if (is_hk and raw_shares > 0) else raw_shares
    suggested_amt = round(suggested_shares * px, 2)

    # 4. 区分「空仓决策」与「持仓处置」
    has_pos = holding is not None and holding.shares > 0
    in_entry_band = entry_min <= float(fusion.fusion_score) <= entry_max
    hk_short_discouraged = is_hk and is_short

    if not has_pos:
        mode = "空仓决策"
        if fusion.hard_veto:
            headline = "🚫 严禁买入（触发避雷熔断）"
            one_liner = "存在重大负面事件熔断，无论技术面如何均强制空仓观望。"
            batch_plan = "不建仓（建议仓位 0%）。"
        elif market_gate_open is False:
            headline = "🛑 暂停新开多仓（大盘弱势门禁）"
            one_liner = market_gate_note or "大盘处于均线下方弱势期；500 日样本外对照证实此门禁可显著改善回撤。"
            batch_plan = f"保持现金等待基准站回均线，再关注 {ideal_low}~{ideal_high} 回踩机会。"
        elif "损耗" in directional.action or "损耗" in directional.flip_status:
            headline = "🚫 观望（杠杆震荡损耗期）"
            one_liner = "底层处于无趋势横盘，正反杠杆 ETF 都会被双边磨耗，等出方向再动手。"
            batch_plan = "空仓等待趋势确立。"
        elif hk_short_discouraged:
            headline = "⚠️ 港股短线摩擦偏高（建议切中长期波段）"
            one_liner = (
                f"500 日大样本实测港股 2–8 天短线扣完 0.40% 双边税费后期望为负（PF 0.87）；"
                f"当前融合分 {fusion.fusion_score:+.1f}，建议切换上方「中长期 (15–50天)」评估波段机会。"
            )
            batch_plan = f"若坚持短线博弈，仅限在 {ideal_low}~{ideal_high} 轻仓试探，严禁追高。"
        elif in_entry_band and st_bullish and chase_warning is None:
            if is_short:
                headline = f"✅ 短期黄金买点（{entry_min:.0f}~{entry_max:.0f}分 · Supertrend多头）"
                one_liner = f"融合分 {fusion.fusion_score:+.1f} 处于短期黄金带且 Supertrend 处于多头轨上方，盈亏比占优。"
                batch_plan = f"建议分 2 批：现价/区间 {ideal_low}~{ideal_high} 买 50%，放量站稳 {breakout_px} 补齐 50%。"
            else:
                headline = "✅ 中长期主升买点（已通过 500 日 OOS 门禁）"
                one_liner = f"融合分 {fusion.fusion_score:+.1f} 满足中长期过关区间 [{entry_min:.0f}, {entry_max:.0f}] 且 Supertrend 多头共振，适合波段持有。"
                batch_plan = f"可直接建立 50% 首仓，回踩 {ideal_low}~{ideal_high} 不破或站稳 {breakout_px} 补齐余仓。"
        elif short_overheated:
            headline = f"⏳ 短期偏热（>{entry_max:.0f}分 · 等回踩勿追高）"
            one_liner = f"短期模式下融合分 {fusion.fusion_score:+.1f} 已进入过热高分区，建议等回踩低吸，或切换至「中长期 (15–50天)」顺势持有。"
            batch_plan = f"严禁市价追涨；挂单等回踩 {ideal_low}~{ideal_high} 收敛乖离后再低吸 30%~50%。"
        elif in_entry_band:
            headline = "⏳ 等回踩再买（勿追高）" if chase_warning else "🟩 可轻仓试错（待 Supertrend 翻多）"
            one_liner = chase_warning or f"融合分 {fusion.fusion_score:+.1f} 达标，但 Supertrend 尚未翻多确认，仅适合轻仓试探。"
            batch_plan = f"回踩 {ideal_low}~{ideal_high} 先上 30% 首仓，待 Supertrend 翻多或有效突破 {breakout_px} 再补齐。"
        else:
            headline = "⚪ 暂不买入（空仓观望）"
            one_liner = f"当前融合分 {fusion.fusion_score:+.1f} 未达入场门槛（≥{entry_min:.0f}），右侧信号未确立，保持现金耐心等待。"
            batch_plan = f"空仓观望；若后续放量站稳翻转价 {fusion.flip_trigger_price} 再重新评估。"
    else:
        mode = "持仓处置"
        pnl_pct = (px / max(holding.avg_cost, 1e-6) - 1.0) * 100.0
        hold_be_px = round(holding.avg_cost * (1.0 + cost_rt + 0.001), 2)
        if fusion.hard_veto or px <= sl:
            headline = "🔴 立即止损 / 清仓"
            one_liner = f"已触发避雷熔断或跌破止损线 {sl}（当前持仓 {holding.shares:g} 股，浮盈亏 {pnl_pct:+.1f}%），保本金优先，禁止补仓摊平。"
            batch_plan = "盘中反抽无力即分批或市价清仓。"
        elif fusion.fusion_score <= -20:
            headline = "🟧 逢反弹减仓（趋势转弱）"
            one_liner = f"融合分转负（{fusion.fusion_score:+.1f}），当前持仓占比 {holding.weight_pct:.1f}%，建议趁反弹先减 50% 锁定风控。"
            batch_plan = f"跌破 {sl} 清仓剩余部分；未重新站回 {fusion.flip_trigger_price} 前不加仓。"
        elif short_overheated and pnl_pct >= 5.0:
            headline = "🛡️ 短期过热锁利（逢高减仓，不追高加仓）"
            one_liner = f"融合分 {fusion.fusion_score:+.1f} 偏热且已有浮盈 {pnl_pct:+.1f}%，建议先落袋 30%~40% 利润，严禁高位追买。"
            batch_plan = f"止损上移至含费保本位 {hold_be_px} 上方，剩余仓位沿 EMA20 ({ema20:.2f}) 跟踪。"
        elif (
            in_entry_band
            and st_bullish
            and holding.weight_pct < fusion.max_position_pct * 0.8
            and pnl_pct >= 2.0
            and chase_warning is None
            and (market_gate_open is not False)
            and not is_drifting
            and not hk_short_discouraged
        ):
            headline = "📈 可轻仓加仓（顺势浮盈）"
            one_liner = f"已有安全垫（浮盈 {pnl_pct:+.1f}%）且趋势共振，当前仓位 {holding.weight_pct:.1f}% 低于上限 {fusion.max_position_pct:.1f}%。"
            batch_plan = f"仅在回踩 {ideal_low}~{ideal_high} 不破或突破 {breakout_px} 时加仓，加仓后止损上移至含费保本位 {hold_be_px} 附近。"
        elif pnl_pct >= 8.0:
            headline = "🛡️ 锁利持有（上移含费保本止损）"
            one_liner = f"当前浮盈 {pnl_pct:+.1f}%（成本 {holding.avg_cost:.2f}），已脱离成本区，将止损上移至含费保本位 {hold_be_px} 上方让利润奔跑。"
            batch_plan = f"到达 {tp1} 可先止盈 30%~40%，剩余仓位沿 EMA20 ({ema20:.2f}) 跟踪。"
        else:
            headline = "⏸️ 持有观察（不加仓）"
            gate_suffix = "；当前大盘门禁关闭，暂不加仓" if market_gate_open is False else ""
            one_liner = f"当前浮盈亏 {pnl_pct:+.1f}%（持仓 {holding.shares:g} 股 / 占比 {holding.weight_pct:.1f}%），未破止损位 {sl} 前继续持有{gate_suffix}。"
            batch_plan = f"守住 {sl} 拿住；若超过 {max_hold} 个交易日横盘无突破则主动换仓。"

    exit_rules = [
        f"1️⃣ **含费保本止损**：涨到 `{be_trigger}`（+1R）时，把止损上移到 `{net_be_px}`（已覆盖往返费用），防止港股“假保本变实亏”。",
        f"2️⃣ **第一止盈（锁利）**：涨到 `{tp1}`（+{tp1_mult:.1f}R）或 RSI > 78 时，先卖出 35%~50% 落袋为安。",
        (
            f"3️⃣ **趋势卖点（短期）**：剩余仓位跌破 EMA20 (`{ema20:.2f}`) 或出现多转空确认再离场（参考目标 `{tp2}`）。"
            if is_short
            else f"3️⃣ **波段卖点（防洗盘）**：入场满 8 个交易日后再以日线收盘跌破 EMA20 (`{ema20:.2f}`) 离场（参考目标 `{tp2}`）。"
        ),
        f"4️⃣ **时间止损**：持仓满 `{max_hold}` 个交易日仍无趋势突破或动能衰减，主动换仓释放资金。",
    ]

    warn_parts: list[str] = []
    if is_data_degraded:
        warn_parts.append("⚠️ 当前行情触发了免费备源降级或周期回退，点位仅供参考，下单前请务必核对券商实时盘口。")
    if drift_warn:
        warn_parts.append(drift_warn)
    trust_warn = "\n\n".join(warn_parts) if warn_parts else None
    track_note = load_signal_track_record(fusion.action)

    # ==================== 分数凯利 (Fractional Kelly) × 波动率目标缩放 6 档仓位 + 3 态入仓时机 ====================
    import math as _math

    conv_w = max(0.4, min(1.0, float(getattr(fusion, "conviction_pct", 60.0) or 60.0) / 100.0))
    est_p = max(0.35, min(0.72, 0.50 + (float(fusion.fusion_score) / 220.0) * conv_w))
    payoff_b = max(0.6, (tp1 - px) / max(px - sl, px * 0.01))
    kelly_full = (est_p * payoff_b - (1.0 - est_p)) / payoff_b
    # 校准门控凯利：台账未满 30 笔校准前锁死 0.15× 保守分数凯利，满 30 笔校准报告落地后再放宽至 0.30×
    _kelly_mult = 0.15
    try:
        _cal_rep_p = Path("data/calibration_report_v3.json")
        if _cal_rep_p.exists():
            _cal_d = json.loads(_cal_rep_p.read_text(encoding="utf-8"))
            if int(_cal_d.get("matured_5d") or 0) >= 30:
                _kelly_mult = 0.30
    except Exception:
        pass
    kelly_frac_pct = max(0.0, kelly_full * _kelly_mult * 100.0)

    ann_vol = (atr_val / max(px, 1e-6)) * _math.sqrt(252.0)
    vol_scale = max(0.45, min(1.25, 0.25 / max(ann_vol, 0.12)))

    gate_mult = 0.0 if (market_gate_open is False) else 1.0
    hk_mult = 0.0 if hk_short_discouraged else 1.0
    veto_mult = 0.0 if (fusion.hard_veto or is_data_degraded or not in_entry_band) else 1.0
    backend_cap_pct = max(0.0, float(getattr(fusion, "max_position_pct", 0.0) or 0.0))
    kelly_raw = kelly_frac_pct * vol_scale * drift_mult * gate_mult * hk_mult * veto_mult
    kelly_target_pct = round(min(15.0, backend_cap_pct, kelly_raw), 1)
    if veto_mult > 0 and gate_mult > 0 and hk_mult > 0 and st_bullish and backend_cap_pct > 0 and kelly_target_pct < min(3.0, backend_cap_pct) and fusion.fusion_score >= entry_min:
        kelly_target_pct = round(min(3.0, backend_cap_pct), 1)

    if holding is not None and holding.shares > 0:
        pnl_pct_h = (px / max(holding.avg_cost, 1e-6) - 1.0) * 100.0
        if fusion.hard_veto or px <= sl:
            pos_tier, pos_tier_pct = "🔴 清仓 / 止损离场 (0%)", 0.0
        elif fusion.fusion_score <= -20 or (short_overheated and pnl_pct_h >= 5.0):
            pos_tier, pos_tier_pct = "🟠 减仓 / 锁定利润 (降半仓)", round(holding.weight_pct * 0.5, 1)
        elif kelly_target_pct >= 11.0 and st_bullish and chase_warning is None:
            pos_tier, pos_tier_pct = f"🔥 建议重仓 / 核心持有 ({kelly_target_pct:.1f}%)", kelly_target_pct
        elif kelly_target_pct >= 6.0:
            pos_tier, pos_tier_pct = f"🟢 标准配置 / 顺势持有 ({kelly_target_pct:.1f}%)", kelly_target_pct
        else:
            pos_tier, pos_tier_pct = f"🟡 轻仓持有观察 ({holding.weight_pct:.1f}%)", holding.weight_pct
    else:
        if fusion.hard_veto:
            pos_tier, pos_tier_pct = "🔴 避雷禁买 / 清仓回避 (0%)", 0.0
        elif kelly_target_pct < 2.0:
            pos_tier, pos_tier_pct = "⚪ 空仓观望 / NO-TRADE (0%)", 0.0
        elif kelly_target_pct < 6.0:
            pos_tier, pos_tier_pct = f"🟡 轻仓试探 ({kelly_target_pct:.1f}%)", kelly_target_pct
        elif kelly_target_pct < 11.0:
            pos_tier, pos_tier_pct = f"🟢 标准建仓 ({kelly_target_pct:.1f}%)", kelly_target_pct
        else:
            pos_tier, pos_tier_pct = f"🔥 建议重仓 / 核心仓 ({kelly_target_pct:.1f}%)", kelly_target_pct

    if pos_tier_pct <= 0.0 or (holding is not None and holding.shares > 0 and pos_tier.startswith(("🔴", "🟠"))):
        timing_mode = "NO_ENTRY"
        timing_note = "当前处于风控回避/观望或减仓阶段，不建议开新仓，严守止损或等待右侧翻转信号。"
    elif st_bullish and chase_warning is None and not short_overheated and dist_from_ema_pct <= (2.5 if is_short else 4.5):
        timing_mode = "IMMEDIATE_ENTRY"
        timing_note = (
            f"⚡ 无需苦等回踩，可立即分批入仓：现价 ({round(px, 2)}) 贴近均线支撑且多头共振，"
            f"建议现价附近先建 50% 首仓，若给到回踩区 {ideal_low}~{ideal_high} 再补齐剩余 50%。"
        )
    elif chase_warning is not None or short_overheated:
        timing_mode = "WAIT_PULLBACK"
        timing_note = (
            f"⏳ 短期偏离过大，建议挂限价单等回踩：严禁市价追高，挂单在 {ideal_low}~{ideal_high} 低吸，"
            f"止损严格放在 {sl}。"
        )
    else:
        timing_mode = "BREAKOUT_OR_PULLBACK"
        timing_note = (
            f"🎯 轻仓回踩低吸或等放量突破：可在 {ideal_low}~{ideal_high} 轻仓试探，"
            f"或等放量站稳突破价 {breakout_px} 再右侧跟进。"
        )

    return ActionTicket(
        ticker=fusion.ticker,
        mode=mode,
        headline=headline,
        one_liner=one_liner,
        last_price=round(px, 2),
        ideal_buy_low=ideal_low,
        ideal_buy_high=ideal_high,
        breakout_buy_price=breakout_px,
        chase_warning=chase_warning,
        stop_loss_price=sl,
        stop_loss_rule=f"日线收盘跌破 {sl} 坚决止损（盘中瞬时插针可观察尾盘半小时）",
        breakeven_trigger_price=be_trigger,
        tp1_price=tp1,
        tp2_price=tp2,
        suggested_shares=suggested_shares,
        suggested_amount=suggested_amt,
        batch_plan=batch_plan,
        exit_rules=exit_rules,
        data_trust_warning=trust_warn,
        track_record_note=track_note,
        holding_source=holding.source if holding else None,
        horizon=horizon,
        net_breakeven_price=net_be_px,
        market_gate_note=market_gate_note,
        drift_warning=drift_warn,
        position_tier=pos_tier,
        position_tier_pct=pos_tier_pct,
        kelly_raw_pct=round(kelly_frac_pct, 1),
        vol_scale_factor=round(vol_scale, 2),
        entry_timing_mode=timing_mode,
        entry_timing_note=timing_note,
    )


def overlay_action_ticket_on_chart(fig: go.Figure, ticket: ActionTicket) -> go.Figure:
    """在 K 线主图上叠加理想买点阴影带、突破价、止损红线与第一/第二止盈线。"""
    if fig is None or ticket is None:
        return fig

    fig.add_hrect(
        y0=ticket.ideal_buy_low,
        y1=ticket.ideal_buy_high,
        fillcolor="rgba(0, 230, 118, 0.12)",
        line_width=0,
        annotation_text=f"理想买点区 {ticket.ideal_buy_low}~{ticket.ideal_buy_high}",
        annotation_position="top left",
        annotation_font_color="#00E676",
    )
    fig.add_hline(
        y=ticket.stop_loss_price,
        line_dash="dash",
        line_color="#FF5252",
        line_width=1.6,
        annotation_text=f"🛑 止损 {ticket.stop_loss_price}",
        annotation_position="bottom right",
        annotation_font_color="#FF5252",
    )
    fig.add_hline(
        y=ticket.breakout_buy_price,
        line_dash="dot",
        line_color="#29B6F6",
        line_width=1.2,
        annotation_text=f"⚡ 突破买点 {ticket.breakout_buy_price}",
        annotation_position="top right",
        annotation_font_color="#29B6F6",
    )
    fig.add_hline(
        y=ticket.tp1_price,
        line_dash="dash",
        line_color="#69F0AE",
        line_width=1.3,
        annotation_text=f"🎯 TP1 锁利 {ticket.tp1_price}",
        annotation_position="top right",
        annotation_font_color="#69F0AE",
    )
    fig.add_hline(
        y=ticket.tp2_price,
        line_dash="dot",
        line_color="#00E676",
        line_width=1.2,
        annotation_text=f"🚀 TP2 目标 {ticket.tp2_price}",
        annotation_position="top right",
        annotation_font_color="#00E676",
    )
    return fig
