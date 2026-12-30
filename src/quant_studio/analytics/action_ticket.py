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
SIGNAL_LEDGER_PATH = Path("data/signal_ledger.jsonl")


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


def evaluate_market_gate(ticker: str, horizon: str = "short_term", mds=None) -> tuple[bool, str]:
    """
    基于样本外实证有效的大盘弱势空仓门禁：
    - 短期 (short_term)：美股看 SPY >= MA20，港股看 ^HSI >= MA20
    - 中长期 (mid_long_term)：美股看 SPY >= MA50，港股看 ^HSI >= MA50
    基准数据拉取异常时返回 (True, 提示文案)，避免误拦正常分析。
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
    返回: (HoldingState 或 None, 估算账户总净值 USD)
    """
    sym = normalize_ticker(ticker)
    fx_hkd_to_usd = 1.0 / max(float(hkd_per_usd), 1e-6)

    # 1. 优先读事件驱动交易账本 TradeLedger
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

    # 2. 其次读会话持仓或磁盘 data/paper_portfolio.json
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

    # 若外部未显式传入 holding，则自动联动真实账本与快照持仓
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

    # Supertrend 多头确认（大样本实测最优基石策略）
    st_bullish = (
        bool(int(df["st_dir"].iloc[-1]) == 1)
        if (df is not None and "st_dir" in df.columns and not df.empty)
        else (float(directional.direction_score) > 0)
    )

    # 1. 理想回踩买点区间、突破追击价与「均线乖离 + >45过热区」双重防追高
    ideal_low = round(max(0.01, min(anchor, px) * 0.992), 2)
    ideal_high = round(max(ideal_low, min(px, max(ema20, vwap) * 1.005)), 2)
    dist_from_ema_pct = (px / max(ema20, 1e-6) - 1.0) * 100.0

    recent_high = float(df["High"].tail(10).max()) if (df is not None and "High" in df.columns and not df.empty) else px * 1.02
    breakout_px = round(max(px * 1.005, recent_high), 2)

    chase_limit_pct = 3.0 if is_short else 4.5
    overheated = float(fusion.fusion_score) > 45.0
    chase_reasons: list[str] = []
    if dist_from_ema_pct >= chase_limit_pct and fusion.fusion_score >= 20:
        chase_reasons.append(f"现价已偏离 EMA20 ({ema20:.2f}) 达 +{dist_from_ema_pct:.1f}%（超 {chase_limit_pct:.1f}% 红线）")
    if overheated:
        chase_reasons.append(f"融合分达 {fusion.fusion_score:+.1f}（进入 >45 过热区，样本外高分区追高易回吐）")
    chase_warning = (
        "；".join(chase_reasons) + f"，严禁市价追高，建议挂单等回踩 {ideal_low}~{ideal_high}。"
        if chase_reasons
        else None
    )

    # 2. 止损、含费保本位与 4 档阶梯止盈（港股往返扣费 0.40%，美股 0.10%）
    cost_rt = 0.004 if is_hk else 0.001
    sl = round(min(float(fusion.stop_loss), px * 0.985), 2)
    risk_r = max(px - sl, px * 0.02)
    be_trigger = round(px + 1.0 * risk_r, 2)
    net_be_px = round(px * (1.0 + cost_rt + 0.001), 2)
    tp1_mult = 1.5 if is_short else 2.5
    tp2_mult = 2.5 if is_short else 3.5
    tp1 = round(px + tp1_mult * risk_r, 2)
    tp2 = round(max(float(fusion.take_profit_2r), px + tp2_mult * risk_r), 2)

    # 3. 建议股数（港股自动按手向下取整）
    max_usd = account_equity_usd * (float(fusion.max_position_pct) / 100.0)
    max_native = max_usd * hkd_per_usd if is_hk else max_usd
    raw_shares = int(max_native / max(px, 1e-6)) if max_native > 0 else 0
    suggested_shares = ((raw_shares // hk_lot_size) * hk_lot_size) if (is_hk and raw_shares > 0) else raw_shares
    suggested_amt = round(suggested_shares * px, 2)

    # 4. 区分「空仓决策」与「持仓处置」（黄金买点区间：20 ~ 45 分 + Supertrend 多头）
    has_pos = holding is not None and holding.shares > 0
    in_golden_zone = 20.0 <= float(fusion.fusion_score) <= 45.0

    if not has_pos:
        mode = "空仓决策"
        if fusion.hard_veto:
            headline = "🚫 严禁买入（触发避雷熔断）"
            one_liner = "存在重大负面事件熔断，无论技术面如何均强制空仓观望。"
            batch_plan = "不建仓（建议仓位 0%）。"
        elif market_gate_open is False:
            headline = "🛑 暂停新开多仓（大盘弱势门禁）"
            one_liner = market_gate_note or "大盘处于均线下方弱势期；样本外对照显示此门禁可显著压低回撤。"
            batch_plan = f"保持现金等待基准站回均线，再关注 {ideal_low}~{ideal_high} 回踩机会。"
        elif "损耗" in directional.action or "损耗" in directional.flip_status:
            headline = "🚫 观望（杠杆震荡损耗期）"
            one_liner = "底层处于无趋势横盘，正反杠杆 ETF 都会被双边磨耗，等出方向再动手。"
            batch_plan = "空仓等待趋势确立。"
        elif in_golden_zone and st_bullish and chase_warning is None:
            headline = "✅ 黄金买点（20~45分 · Supertrend多头）"
            one_liner = f"融合分 {fusion.fusion_score:+.1f} 落在 400 日样本外最优黄金区间 [20, 45]，且 Supertrend 处于多头轨上方、盈亏比占优。"
            batch_plan = f"建议分 2 批：现价/区间 {ideal_low}~{ideal_high} 建首仓 50%，放量站稳 {breakout_px} 补齐 50%。"
        elif overheated:
            headline = "⏳ 情绪偏热（>45分 · 等回踩勿追高）"
            one_liner = f"融合分 {fusion.fusion_score:+.1f} 已进入过热高分区，历史样本外直接追高易回吐，宁可错过也不在脉冲顶接盘。"
            batch_plan = f"严禁市价追涨；挂单等回踩 {ideal_low}~{ideal_high} 且均线乖离收敛后再低吸 30%~50%。"
        elif in_golden_zone:
            headline = "⏳ 等回踩再买（勿追高）" if chase_warning else "🟩 可轻仓试错（待 Supertrend 翻多）"
            one_liner = chase_warning or f"融合分 {fusion.fusion_score:+.1f} 处于黄金区间，但 Supertrend 尚未翻多确认，仅适合轻仓试探。"
            batch_plan = f"回踩 {ideal_low}~{ideal_high} 先上 30% 首仓，待 Supertrend 翻多或有效突破 {breakout_px} 再补齐。"
        else:
            headline = "⚪ 暂不买入（空仓观望）"
            one_liner = f"当前融合分 {fusion.fusion_score:+.1f} 未达多头门槛，右侧信号未确立，保持现金耐心等待。"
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
        elif overheated and pnl_pct >= 5.0:
            headline = "🛡️ 过热锁利（逢高减仓，不追高加仓）"
            one_liner = f"融合分 {fusion.fusion_score:+.1f} 进入 >45 过热区且已有浮盈 {pnl_pct:+.1f}%，建议落袋 30%~40% 利润，严禁高位追买。"
            batch_plan = f"止损上移至含费保本位 {hold_be_px} 上方，剩余仓位沿 EMA20 ({ema20:.2f}) 跟踪。"
        elif (
            in_golden_zone
            and st_bullish
            and holding.weight_pct < fusion.max_position_pct * 0.8
            and pnl_pct >= 2.0
            and chase_warning is None
            and (market_gate_open is not False)
        ):
            headline = "📈 可轻仓加仓（黄金区浮盈顺势）"
            one_liner = f"已有安全垫（浮盈 {pnl_pct:+.1f}%）且处于 [20, 45] 黄金顺势区，当前仓位 {holding.weight_pct:.1f}% 低于上限 {fusion.max_position_pct:.1f}%。"
            batch_plan = f"仅在回踩 {ideal_low}~{ideal_high} 不破或突破 {breakout_px} 时加仓，加仓后止损上移至含费保本位 {hold_be_px} 附近。"
        elif pnl_pct >= 8.0:
            headline = "🛡️ 锁利持有（上移含费保本止损）"
            one_liner = f"当前浮盈 {pnl_pct:+.1f}%（成本 {holding.avg_cost:.2f}），已脱离成本区，将止损上移至含费保本位 {hold_be_px} 上方让利润奔跑。"
            batch_plan = f"到达 {tp1} 可先止盈 30%~40%，剩余仓位沿 EMA20 ({ema20:.2f}) 跟踪。"
        else:
            headline = "⏸️ 持有观察（不加仓）"
            gate_suffix = "；当前大盘门禁关闭，暂不加仓" if market_gate_open is False else ""
            one_liner = f"当前浮盈亏 {pnl_pct:+.1f}%（持仓 {holding.shares:g} 股 / 占比 {holding.weight_pct:.1f}%），未破止损位 {sl} 前继续持有{gate_suffix}。"
            time_hint = "5~8" if is_short else "15~30"
            batch_plan = f"守住 {sl} 拿住；若连续 {time_hint} 个交易日横盘无突破则主动换仓。"

    exit_rules = [
        f"1️⃣ **含费保本止损**：涨到 `{be_trigger}`（+1R）时，把止损上移到 `{net_be_px}`（已覆盖往返费用），防止港股“假保本变实亏”。",
        f"2️⃣ **第一止盈（锁利）**：涨到 `{tp1}`（+{tp1_mult:.1f}R）或 RSI > 78 时，先卖出 35%~50% 落袋为安。",
        (
            f"3️⃣ **趋势卖点（短期）**：剩余仓位跌破 EMA20 (`{ema20:.2f}`) 或出现多转空确认再离场（参考目标 `{tp2}`）。"
            if is_short
            else f"3️⃣ **波段卖点（防洗盘）**：入场满 8 个交易日后再以日线收盘跌破 EMA20 (`{ema20:.2f}`) 离场（参考目标 `{tp2}`）。"
        ),
        (
            "4️⃣ **时间止损（短期）**：买入后若连续 5~8 个交易日横盘不动、融合分回落至 20 以下，主动换仓提高资金效率。"
            if is_short
            else "4️⃣ **时间止损（中长期）**：持仓满 30~50 个交易日仍无趋势突破或动能衰减，主动换仓释放资金。"
        ),
    ]

    trust_warn = (
        "⚠️ 当前行情触发了免费备源降级或周期回退，点位仅供参考，下单前请务必核对券商实时盘口。"
        if is_data_degraded
        else None
    )
    track_note = load_signal_track_record(fusion.action)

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
