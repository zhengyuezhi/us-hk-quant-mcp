from __future__ import annotations

from dataclasses import dataclass, field
import math

import pandas as pd

from quant_studio.analytics.directional_signal import DirectionalReport
from quant_studio.analytics.fusion_engine import FusedDecisionReport


@dataclass
class HoldingState:
    shares: float = 0.0
    avg_cost: float = 0.0
    weight_pct: float = 0.0


@dataclass
class ActionTicket:
    ticker: str
    mode: str                     # "空仓决策" / "持仓处置"
    headline: str                 # 最直白结论：✅ 可分批买入 / ⏳ 等回踩勿追高 / 📈 持仓可加仓 / 🔴 立即止损 等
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


def build_action_ticket(
    fusion: FusedDecisionReport,
    directional: DirectionalReport,
    *,
    holding: HoldingState | None = None,
    account_equity_usd: float = 50000.0,
    hkd_per_usd: float = 7.78,
    hk_lot_size: int = 100,
    is_data_degraded: bool = False,
) -> ActionTicket:
    px = float(fusion.last_price)
    df: pd.DataFrame = directional.df
    is_hk = fusion.ticker.endswith(".HK")

    ema20 = float(df["ema20"].iloc[-1]) if (df is not None and "ema20" in df.columns and not df.empty) else px * 0.98
    vwap = directional.vwap if directional.vwap is not None else ema20
    anchor = min(ema20, vwap) if px >= ema20 else px * 0.99

    # 1. 理想回踩买点区间 & 突破追击价
    ideal_low = round(max(0.01, min(anchor, px) * 0.992), 2)
    ideal_high = round(max(ideal_low, min(px, max(ema20, vwap) * 1.005)), 2)
    dist_from_ema_pct = (px / max(ema20, 1e-6) - 1.0) * 100.0

    recent_high = float(df["High"].tail(10).max()) if (df is not None and "High" in df.columns and not df.empty) else px * 1.02
    breakout_px = round(max(px * 1.005, recent_high), 2)

    chase_warning = None
    if dist_from_ema_pct >= 4.5 and fusion.fusion_score >= 20:
        chase_warning = f"现价已偏离 EMA20 ({ema20:.2f}) 达 +{dist_from_ema_pct:.1f}%，严禁直接追高，建议挂单等回踩 {ideal_low}~{ideal_high}。"

    # 2. 止损与 4 档阶梯止盈
    sl = round(min(float(fusion.stop_loss), px * 0.985), 2)
    risk_r = max(px - sl, px * 0.02)
    be_trigger = round(px + 1.0 * risk_r, 2)
    tp1 = round(px + 1.5 * risk_r, 2)
    tp2 = round(max(float(fusion.take_profit_2r), px + 2.5 * risk_r), 2)

    # 3. 建议股数（按单票上限折算，港股自动按手向下取整）
    max_usd = account_equity_usd * (float(fusion.max_position_pct) / 100.0)
    max_native = max_usd * hkd_per_usd if is_hk else max_usd
    raw_shares = int(max_native / max(px, 1e-6)) if max_native > 0 else 0
    if is_hk and raw_shares > 0:
        suggested_shares = (raw_shares // hk_lot_size) * hk_lot_size
    else:
        suggested_shares = raw_shares
    suggested_amt = round(suggested_shares * px, 2)

    # 4. 区分「空仓决策」与「持仓处置」给出直白指令
    has_pos = holding is not None and holding.shares > 0
    if not has_pos:
        mode = "空仓决策"
        if fusion.hard_veto:
            headline = "🚫 严禁买入（触发避雷熔断）"
            one_liner = "存在重大负面事件熔断，无论技术面如何均强制空仓观望。"
            batch_plan = "不建仓（建议仓位 0%）。"
        elif "损耗" in directional.action or "损耗" in directional.flip_status:
            headline = "🚫 观望（杠杆震荡损耗期）"
            one_liner = "底层处于无趋势横盘，正反杠杆 ETF 都会被双边磨耗，等出方向再动手。"
            batch_plan = "空仓等待趋势确立。"
        elif fusion.fusion_score >= 42 and chase_warning is None:
            headline = "✅ 可以买入（强共振多头）"
            one_liner = f"多周期与多因子共振向上（融合分 {fusion.fusion_score:+.1f}），现价处于合理盈亏比区间。"
            batch_plan = f"建议分 2 批：现价/区间 {ideal_low}~{ideal_high} 买 50%，放量站稳 {breakout_px} 加 50%。"
        elif fusion.fusion_score >= 20:
            headline = "⏳ 等回踩再买（勿追高）" if chase_warning else "🟩 可轻仓试错（偏多）"
            one_liner = chase_warning or f"趋势偏多（融合分 {fusion.fusion_score:+.1f}），但尚未形成强共振，适合轻仓试探。"
            batch_plan = f"回踩 {ideal_low}~{ideal_high} 先上 30%~40% 首仓，有效突破 {breakout_px} 再补齐。"
        else:
            headline = "⚪ 暂不买入（空仓观望）"
            one_liner = f"当前融合分 {fusion.fusion_score:+.1f} 未达多头门槛，右侧信号未确立，保持现金耐心等待。"
            batch_plan = f"空仓观望；若后续放量站稳翻转价 {fusion.flip_trigger_price} 再重新评估。"
    else:
        mode = "持仓处置"
        pnl_pct = (px / max(holding.avg_cost, 1e-6) - 1.0) * 100.0
        if fusion.hard_veto or px <= sl:
            headline = "🔴 立即止损 / 清仓"
            one_liner = f"已触发避雷熔断或跌破止损线 {sl}（当前浮盈亏 {pnl_pct:+.1f}%），保本金优先，禁止补仓摊平。"
            batch_plan = "盘中反抽无力即分批或市价清仓。"
        elif fusion.fusion_score <= -20:
            headline = "🟧 逢反弹减仓（趋势转弱）"
            one_liner = f"融合分转负（{fusion.fusion_score:+.1f}），主升浪动能减弱，建议趁反弹先减 50% 锁定风控。"
            batch_plan = f"跌破 {sl} 清仓剩余部分；未重新站回 {fusion.flip_trigger_price} 前不加仓。"
        elif fusion.fusion_score >= 42 and holding.weight_pct < fusion.max_position_pct * 0.8 and pnl_pct >= 2.0:
            headline = "📈 可轻仓加仓（浮盈顺势）"
            one_liner = f"已有安全垫（浮盈 {pnl_pct:+.1f}%）且趋势强共振，当前仓位 {holding.weight_pct:.1f}% 低于上限 {fusion.max_position_pct:.1f}%。"
            batch_plan = f"仅在回踩 {ideal_low}~{ideal_high} 不破或突破 {breakout_px} 时加仓，加仓后止损上移至成本附近。"
        elif pnl_pct >= 8.0:
            headline = "🛡️ 锁利持有（上移保本止损）"
            one_liner = f"当前浮盈 {pnl_pct:+.1f}%，已脱离成本区，将止损上移至成本价 {holding.avg_cost:.2f} 上方，让利润奔跑。"
            batch_plan = f"到达 {tp1} 可先止盈 30%~40%，剩余仓位沿 EMA20 ({ema20:.2f}) 跟踪。"
        else:
            headline = "⏸️ 持有观察（不加仓）"
            one_liner = f"当前浮盈亏 {pnl_pct:+.1f}%，仓位 {holding.weight_pct:.1f}%，未破止损位 {sl} 前继续持有，不盲目加仓。"
            batch_plan = f"守住 {sl} 拿住；若连续 8-10 个交易日横盘无突破则换股。"

    exit_rules = [
        f"1️⃣ **保本止损**：涨到 `{be_trigger}`（+1R）时，把止损上移到买入成本价，立于不败之地。",
        f"2️⃣ **第一止盈（锁利）**：涨到 `{tp1}`（+1.5R）或 RSI > 78 时，先卖出 35%~50% 落袋为安。",
        f"3️⃣ **趋势卖点（吃主升）**：剩余仓位不设死上限，直到日线收盘跌破 EMA20 (`{ema20:.2f}`) 或出现多转空确认再清仓（参考目标 `{tp2}`）。",
        "4️⃣ **时间止损**：买入后若连续 8~10 个交易日横盘不动、融合分回落至 20 以下，主动换仓提高资金效率。",
    ]

    trust_warn = None
    if is_data_degraded:
        trust_warn = "⚠️ 当前行情触发了免费备源降级或周期回退，点位仅供参考，下单前请务必核对券商实时盘口。"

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
    )
