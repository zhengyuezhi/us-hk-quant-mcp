"""v4.0 持仓全生命周期状态机、组合资金曲线回撤治理与同链 RS 换强去弱引擎。

核心设计原则（状态进 -> 动作出，纯确定性规则，不输出模糊观点）：
1. 6 状态机：WATCH -> PROBE -> CONFIRMED -> HOLD -> TRIM -> EXIT
2. 硬迁移规则：
   - R1 (PROBE -> CONFIRMED): 浮盈 >= 1.0R，止损自动上移至 entry - 0.3R（只上移不下移）
   - R2 (CONFIRMED -> HOLD): 浮盈 >= 2.0R，启动移动止盈 max(现止损, 现价 - 2*ATR, 近10日摆动低点)
   - R3 (ANY -> TRIM): 7日内财报/解禁、组合回撤治理降档、或同链 RS 末位落后 -> 建议减仓 >= 1/3
   - R4 (ANY -> EXIT): 跌破硬止损、论点证伪、或论点过期 -> 清仓释放资金
   - R5 (论点保质期): event 型默认 3 交易日、swing 型默认 20 交易日、trend 型以翻转位为准
   - R6 (加仓铁律): 仅 CONFIRMED/HOLD 可加仓，新增风险 <= 已锁定浮盈的 50%；亏损 PROBE 严禁加仓摊平
3. 组合资金曲线三档回撤治理（带滞回防报复性加仓）：
   - NORMAL (回撤 > -5%，或从回撤档修复至 >= -3%): 100% 预算，允许新开 PROBE
   - CAUTION (-10% < 回撤 <= -5%): 50% 预算，禁止新开 PROBE（仅管理已有持仓）
   - LOCKDOWN (回撤 <= -10%): 0% 新开仓预算，强制对非最强 RS 持仓触发 TRIM 评估
"""
from __future__ import annotations

from datetime import date, datetime
import math
from typing import Any

import numpy as np

from quant_studio.analytics.v3_portfolio_stress import classify_theme_chain
from quant_studio.config.markets import normalize_ticker
from quant_studio.screener.universe import get_ticker_name

VALID_STATES = ("WATCH", "PROBE", "CONFIRMED", "HOLD", "TRIM", "EXIT")
_V4_LIFECYCLE_REV = 4
THESIS_DEFAULT_DAYS = {"event": 3, "swing": 20, "trend": None}
KNOWN_HOLDING_KEYS = {
    "ticker", "shares", "avg_cost", "entry_price", "cost_price",
    "initial_stop_loss", "stop_loss", "stop_loss_price", "current_stop_loss",
    "state", "entry_date", "thesis_type", "thesis_expiry_date", "thesis_expiry_days",
    "thesis_invalidated", "hk_lot_size", "current_price", "atr14",
    "swing_low_10d", "rs_20d_pct", "event_days", "event_label",
}


def get_risk_budget(
    equity_usd: float,
    high_water_mark_usd: float,
    *,
    base_risk_per_trade_pct: float = 1.5,
    prev_tier: str = "NORMAL",
) -> dict[str, Any]:
    """计算组合资金曲线回撤档位与可用风险预算（组合层 Fail-Closed 入口）。"""
    eq = max(float(equity_usd), 0.0)
    hwm = max(float(high_water_mark_usd), eq, 1e-6)
    dd_pct = round(((eq - hwm) / hwm) * 100.0, 2)
    prev = (prev_tier or "NORMAL").strip().upper()

    # 滞回规则：跌破 -10% 进 LOCKDOWN，跌破 -5% 进 CAUTION；
    # 若上一档已在 CAUTION/LOCKDOWN，需回撤收窄至 >= -3.0% 才允许恢复 NORMAL，防止刚反弹就报复性加仓
    if dd_pct <= -10.0:
        tier = "LOCKDOWN"
        risk_mult = 0.0
        new_probe_permission = "FORBIDDEN"
        forced_trim_review = True
        rule_id = "DD_LOCKDOWN_10PCT"
        guidance = "组合回撤 <= -10%：禁止一切新开仓，所有持仓强制进入 TRIM 评估，仅保留同链 RS 最强标的。"
    elif dd_pct <= -5.0 or (prev in {"CAUTION", "LOCKDOWN"} and dd_pct < -3.0):
        tier = "CAUTION"
        risk_mult = 0.5
        new_probe_permission = "WATCH_ONLY"
        forced_trim_review = False
        rule_id = "DD_CAUTION_5PCT" if dd_pct <= -5.0 else "DD_HYSTERESIS_HOLD"
        guidance = (
            "组合回撤处于 -5% ~ -10%（或尚未修复至 -3% 以内）：单笔风险预算减半，禁止新开 PROBE 试仓，仅管理已有持仓。"
        )
    else:
        tier = "NORMAL"
        risk_mult = 1.0
        new_probe_permission = "ALLOWED"
        forced_trim_review = False
        rule_id = "DD_NORMAL"
        guidance = "资金曲线健康（回撤 > -5% 且已过滞回修复线）：按正常 100% 风险预算执行。"

    effective_risk_pct = round(max(0.0, float(base_risk_per_trade_pct)) * risk_mult, 3)
    max_single_trade_loss_usd = round(eq * (effective_risk_pct / 100.0), 2)

    return {
        "equity_usd": round(eq, 2),
        "high_water_mark_usd": round(hwm, 2),
        "drawdown_pct": dd_pct,
        "tier": tier,
        "rule_id": rule_id,
        "risk_multiplier": risk_mult,
        "new_probe_permission": new_probe_permission,
        "forced_trim_review": forced_trim_review,
        "effective_risk_per_trade_pct": effective_risk_pct,
        "max_single_trade_loss_usd": max_single_trade_loss_usd,
        "recovery_threshold_pct": -3.0,
        "guidance": guidance,
    }


def _parse_date(val: Any) -> date | None:
    if not val:
        return None
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, datetime):
        return val.date()
    try:
        return datetime.strptime(str(val).strip()[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def _trading_days_between(start_d: date, end_d: date) -> int:
    if end_d <= start_d:
        return 0
    return int(np.busday_count(start_d.isoformat(), end_d.isoformat()))


def evaluate_single_position_lifecycle(
    holding: dict[str, Any],
    *,
    current_price: float,
    atr14: float | None = None,
    swing_low_10d: float | None = None,
    trailing_stop_2atr: float | None = None,
    rs_20d_pct: float | None = None,
    event_days: int | None = None,
    event_label: str | None = None,
    drawdown_tier: str = "NORMAL",
    is_chain_laggard: bool = False,
    hkd_per_usd: float = 7.78,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """对单只持仓执行 6 状态机评估，输出确定性状态迁移与动作清单。"""
    sym = normalize_ticker(str(holding.get("ticker") or ""))
    cn_name = get_ticker_name(sym)
    is_hk = sym.endswith(".HK")
    ccy = "HKD" if is_hk else "USD"
    fx = float(hkd_per_usd) if is_hk else 1.0
    today = as_of_date or date.today()

    shares = float(holding.get("shares") or 0.0)
    unknown_keys = sorted(k for k in holding.keys() if k not in KNOWN_HOLDING_KEYS)
    input_warnings: list[str] = []
    if unknown_keys:
        input_warnings.append(
            f"{sym}: 检测到未识别字段 {unknown_keys}（标准字段为 entry_price/avg_cost、stop_loss/initial_stop_loss、entry_date、thesis_type 等）"
        )

    raw_cost = holding.get("avg_cost")
    if raw_cost is None:
        raw_cost = holding.get("entry_price")
    if raw_cost is None:
        raw_cost = holding.get("cost_price")
    cost_missing = shares > 0 and (raw_cost is None or float(raw_cost) <= 0)
    if cost_missing:
        input_warnings.append(
            f"{sym}: 缺少持仓成本价（avg_cost/entry_price/cost_price），按 fail-closed 原则拒绝用现价冒充成本"
        )

    entry_px = float(raw_cost) if (raw_cost is not None and float(raw_cost) > 0) else float(current_price)
    px = float(current_price)
    atr = float(atr14) if (atr14 is not None and atr14 > 0) else round(px * 0.03, 4)

    # 初始止损与 1R 定义（支持 initial_stop_loss / stop_loss / stop_loss_price 别名）
    raw_init_sl = holding.get("initial_stop_loss")
    if raw_init_sl is None:
        raw_init_sl = holding.get("stop_loss")
    if raw_init_sl is None:
        raw_init_sl = holding.get("stop_loss_price")
    stop_inferred = raw_init_sl is None or float(raw_init_sl) <= 0
    if shares > 0 and stop_inferred and not cost_missing:
        input_warnings.append(f"{sym}: 未传入止损价（stop_loss/initial_stop_loss），暂按默认 max(成本-2×ATR, -8%) 试算")
    init_sl = float(raw_init_sl) if (not stop_inferred) else round(max(entry_px - 2.0 * atr, entry_px * 0.92), 4)
    cur_sl = float(holding.get("current_stop_loss") or init_sl)
    one_r = max(entry_px - init_sl, entry_px * 0.02)

    unrealized_pnl_local = (px - entry_px) * shares
    unrealized_pnl_usd = None if cost_missing else round(unrealized_pnl_local / fx, 2)
    unrealized_pct = None if cost_missing else round(((px - entry_px) / max(entry_px, 1e-6)) * 100.0, 2)
    r_multiple = None if cost_missing else round((px - entry_px) / max(one_r, 1e-6), 2)
    market_value_usd = round((px * shares) / fx, 2)

    cur_state = str(holding.get("state") or ("WATCH" if shares <= 0 else "PROBE")).strip().upper()
    if cur_state not in VALID_STATES:
        cur_state = "WATCH" if shares <= 0 else "PROBE"

    # 论点保质期计算（支持显式 thesis_expiry_days）
    thesis_type = str(holding.get("thesis_type") or "swing").strip().lower()
    entry_d = _parse_date(holding.get("entry_date"))
    explicit_exp = _parse_date(holding.get("thesis_expiry_date"))
    thesis_invalidated = bool(holding.get("thesis_invalidated", False))
    days_held = _trading_days_between(entry_d, today) if entry_d else None
    custom_ttl = holding.get("thesis_expiry_days")
    default_ttl = int(custom_ttl) if (custom_ttl is not None and int(custom_ttl) > 0) else THESIS_DEFAULT_DAYS.get(thesis_type)

    thesis_expired = False
    thesis_days_remaining: int | None = None
    if explicit_exp is not None:
        thesis_days_remaining = (explicit_exp - today).days
        thesis_expired = today > explicit_exp
    elif days_held is not None and default_ttl is not None:
        thesis_days_remaining = default_ttl - days_held
        thesis_expired = days_held > default_ttl

    # 计算动态止损 / 移动止盈（只上移不下移）
    recommended_sl = cur_sl
    next_state = cur_state
    actions: list[dict[str, Any]] = []
    cid, clbl = classify_theme_chain(sym)

    if shares <= 0:
        next_state = "WATCH"
        actions.append({
            "action": "WATCH",
            "rule_id": "R0_WATCH_NO_POS",
            "suggested_shares": 0,
            "reason": "当前无持仓，保持观察并等待触发位与 fail-closed 门槛通过。",
        })
    elif cost_missing:
        next_state = "WATCH"
        actions.append({
            "action": "NEED_INPUT",
            "rule_id": "R0_COST_MISSING_FAIL_CLOSED",
            "suggested_shares": 0,
            "reason": f"缺少 {sym} 的真实成本价（请传 entry_price / avg_cost / cost_price），按 fail-closed 拒绝用现价冒充成本或给出加减仓指令。",
        })
    else:
        # 1) R4: 最高优先级硬退出检查（破手动硬止损 / 破 2×ATR 追踪止损 / 论点证伪）
        _pnl_pct_val = ((px / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0
        if px <= cur_sl:
            next_state = "EXIT"
            actions.append({
                "action": "EXIT",
                "rule_id": "R4_HARD_STOP_BREACHED",
                "suggested_shares": round(float(shares), 4) if float(shares) < 1 else int(shares),
                "reason": f"现价 {px:.2f} 已跌破硬止损位 {cur_sl:.2f}（浮盈 {r_multiple:+.2f}R / {_pnl_pct_val:+.1f}%），无条件清仓离场。",
            })
        elif trailing_stop_2atr is not None and trailing_stop_2atr > 0 and px <= trailing_stop_2atr:
            next_state = "EXIT"
            recommended_sl = round(max(cur_sl, float(trailing_stop_2atr)), 2)
            actions.append({
                "action": "EXIT",
                "rule_id": "R4_TRAIL_2ATR_BREACHED",
                "suggested_shares": round(float(shares), 4) if float(shares) < 1 else int(shares),
                "reason": f"现价 {px:.2f} 已跌破 2×ATR 追踪止损位 {trailing_stop_2atr:.2f}（与 Portfolio Cockpit 同口径，浮盈 {r_multiple:+.2f}R / {_pnl_pct_val:+.1f}%），触发强制止损！",
            })
        elif _pnl_pct_val <= -15.0:
            next_state = "EXIT"
            actions.append({
                "action": "EXIT",
                "rule_id": "R4_MAX_LOSS_FLOOR_BREACHED",
                "suggested_shares": round(float(shares), 4) if float(shares) < 1 else int(shares),
                "reason": f"现价 {px:.2f} 较成本 {entry_px:.2f} 已深度浮亏 {_pnl_pct_val:+.1f}%（突破 -15% 单票硬止损底线，浮盈 {r_multiple:+.2f}R），触发强制止损处理！",
            })
        elif thesis_invalidated:
            next_state = "EXIT"
            actions.append({
                "action": "EXIT",
                "rule_id": "R4_THESIS_INVALIDATED",
                "suggested_shares": int(shares),
                "reason": "买入核心论点已触发证伪条件，清仓释放资金。",
            })
        else:
            # 2) 盈利状态升级与止损上移（R1 / R2）
            if r_multiple >= 2.0:
                next_state = "HOLD"
                trail_candidates = [cur_sl, entry_px, px - 2.0 * atr]
                if swing_low_10d is not None and swing_low_10d > 0:
                    trail_candidates.append(float(swing_low_10d))
                recommended_sl = round(max(trail_candidates), 2)
                if recommended_sl > cur_sl:
                    actions.append({
                        "action": "RAISE_STOP",
                        "rule_id": "R2_HOLD_TRAILING_STOP",
                        "suggested_shares": 0,
                        "reason": f"浮盈 {r_multiple:+.2f}R >= 2.0R，进入 HOLD 移动止盈，止损上移至 {recommended_sl:.2f}。",
                    })
            elif r_multiple >= 1.0:
                if cur_state == "PROBE":
                    next_state = "CONFIRMED"
                be_stop = round(entry_px - 0.3 * one_r, 2)
                recommended_sl = round(max(cur_sl, be_stop), 2)
                if recommended_sl > cur_sl or cur_state == "PROBE":
                    actions.append({
                        "action": "RAISE_STOP",
                        "rule_id": "R1_PROBE_TO_CONFIRMED",
                        "suggested_shares": 0,
                        "reason": f"浮盈 {r_multiple:+.2f}R >= 1.0R，状态升级至 CONFIRMED，止损上移至成本缓冲位 {recommended_sl:.2f}。",
                    })

            # 3) R3 / R5: 减仓与论点过期检查
            trim_reasons: list[tuple[str, str]] = []
            if thesis_expired:
                trim_reasons.append(("R5_THESIS_EXPIRED", f"论点已过期（{thesis_type} 型持有超期且未兑现），须减仓或退出，禁止口头续期。"))
            if event_days is not None and 0 <= int(event_days) <= 7:
                lbl = event_label or "财报/解禁事件"
                trim_reasons.append(("R3_EVENT_7D_GUARD", f"距离 {lbl} 仅 {event_days} 天（<=7 天红线），减仓至少 1/3 防跳空。"))
            if drawdown_tier == "LOCKDOWN":
                trim_reasons.append(("R3_DRAWDOWN_LOCKDOWN", "组合回撤触发 LOCKDOWN（<= -10%），强制减仓至少 1/3 降低总暴露。"))
            if is_chain_laggard:
                trim_reasons.append(("R3_CHAIN_RS_LAGGARD", f"在同链【{clbl}】20 日相对强度排末位，建议减仓或换入同链龙头。"))

            if trim_reasons:
                next_state = "TRIM"
                lot = int(holding.get("hk_lot_size") or (100 if is_hk else 1))
                raw_trim = max(1, int(math.ceil(shares / 3.0)))
                if is_hk and shares >= lot:
                    trim_shares = max(lot, (raw_trim // lot) * lot)
                    trim_shares = min(int(shares), trim_shares)
                else:
                    trim_shares = min(int(shares), raw_trim)
                for rid, rmsg in trim_reasons:
                    actions.append({
                        "action": "TRIM",
                        "rule_id": rid,
                        "suggested_shares": trim_shares,
                        "reason": rmsg,
                    })

            # 4) R6: 加仓许可评估（只允许 CONFIRMED/HOLD 且未触发 TRIM，新增风险 <= 50% 已锁浮盈）
            can_pyramid = (
                next_state in {"CONFIRMED", "HOLD"}
                and drawdown_tier == "NORMAL"
                and unrealized_pnl_local > 0
                and not trim_reasons
            )
            pyramid_risk_budget_usd = round(max(0.0, unrealized_pnl_usd * 0.5), 2) if can_pyramid else 0.0
            if not actions:
                actions.append({
                    "action": "HOLD_STEADY",
                    "rule_id": "R0_HOLD_OK",
                    "suggested_shares": 0,
                    "reason": (
                        f"状态 {next_state}，浮盈 {r_multiple:+.2f}R，守住止损 {recommended_sl:.2f}。"
                        + (f"（允许盈利加仓，最大新增风险预算 ${pyramid_risk_budget_usd:.2f}）" if can_pyramid else "（当前禁止加仓摊平）")
                    ),
                })

    # 下一迁移触发条件说明
    can_pyr_final = bool(
        shares > 0
        and not cost_missing
        and next_state in {"CONFIRMED", "HOLD"}
        and drawdown_tier == "NORMAL"
        and (unrealized_pnl_usd or 0.0) > 0
    )
    next_triggers = {
        "upgrade_to_confirmed_price": None if cost_missing else (round(entry_px + one_r, 2) if next_state == "PROBE" else None),
        "upgrade_to_hold_trailing_price": None if cost_missing else (round(entry_px + 2.0 * one_r, 2) if next_state in {"PROBE", "CONFIRMED"} else None),
        "hard_exit_stop_price": None if cost_missing else round(recommended_sl, 2),
        "pyramiding_allowed": can_pyr_final,
        "pyramiding_max_new_risk_usd": round(max(0.0, float(unrealized_pnl_usd or 0.0) * 0.5), 2) if can_pyr_final else 0.0,
    }

    return {
        "ticker": sym,
        "name": cn_name,
        "currency": ccy,
        "theme_chain": clbl,
        "chain_id": cid,
        "shares": shares,
        "entry_price": None if cost_missing else round(entry_px, 4),
        "cost_missing": cost_missing,
        "stop_inferred": stop_inferred,
        "current_price": round(px, 4),
        "market_value_usd": market_value_usd,
        "unrealized_pnl_usd": unrealized_pnl_usd,
        "unrealized_pct": unrealized_pct,
        "r_multiple": r_multiple,
        "one_r_local": None if cost_missing else round(one_r, 4),
        "prev_state": cur_state,
        "state": next_state,
        "current_stop_loss": None if cost_missing else round(cur_sl, 2),
        "recommended_stop_loss": None if cost_missing else round(recommended_sl, 2),
        "rs_20d_pct": round(float(rs_20d_pct), 2) if rs_20d_pct is not None else None,
        "thesis_type": thesis_type,
        "thesis_days_remaining": thesis_days_remaining,
        "thesis_expired": thesis_expired,
        "next_triggers": next_triggers,
        "actions": actions,
        "input_warnings": input_warnings,
    }


def evaluate_same_chain_rotation(
    positions: list[dict[str, Any]],
    *,
    min_rs_spread_pct: float = 8.0,
    round_trip_cost_pct: float = 0.4,
    return_audit: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """同链 20 日相对强度（RS）换强去弱评估（必须跨过 RS 价差阈值与往返成本门槛）。"""
    by_chain: dict[str, list[dict[str, Any]]] = {}
    for p in positions:
        if p.get("shares", 0) > 0 and p.get("rs_20d_pct") is not None:
            by_chain.setdefault(p["theme_chain"], []).append(p)

    swaps: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    min_hurdle = max(float(min_rs_spread_pct), float(round_trip_cost_pct) * 5.0)
    for chain_lbl, members in by_chain.items():
        if len(members) < 2:
            continue
        ranked = sorted(members, key=lambda x: float(x["rs_20d_pct"]), reverse=True)
        leader = ranked[0]
        laggard = ranked[-1]
        spread = round(float(leader["rs_20d_pct"]) - float(laggard["rs_20d_pct"]), 2)
        lag_r = laggard.get("r_multiple")
        triggered = (spread >= min_hurdle) and (lag_r is not None) and (float(lag_r) < 1.0)
        reason = (
            f"触发换仓：价差 +{spread:.1f}% >= 门槛 {min_hurdle:.1f}% 且弱势仓浮盈 {lag_r:+.2f}R < 1.0R"
            if triggered
            else (
                f"未触发：同链 RS 价差 +{spread:.1f}% < 换仓门槛 {min_hurdle:.1f}%（往返成本 {round_trip_cost_pct:.2f}%）"
                if spread < min_hurdle
                else f"未触发：弱势仓 {laggard['ticker']} 浮盈已达 {lag_r}R >= 1.0R（或成本缺失）"
            )
        )
        audit.append({
            "theme_chain": chain_lbl,
            "members_rs_20d_pct": {m["ticker"]: m["rs_20d_pct"] for m in ranked},
            "leader": leader["ticker"],
            "laggard": laggard["ticker"],
            "rs_spread_pct": spread,
            "min_hurdle_pct": min_hurdle,
            "round_trip_cost_pct": round_trip_cost_pct,
            "swap_triggered": triggered,
            "reason": reason,
        })
        if triggered:
            swaps.append({
                "theme_chain": chain_lbl,
                "sell_laggard": laggard["ticker"],
                "laggard_rs_20d_pct": laggard["rs_20d_pct"],
                "rotate_to_leader": leader["ticker"],
                "leader_rs_20d_pct": leader["rs_20d_pct"],
                "rs_spread_pct": spread,
                "round_trip_cost_pct": round_trip_cost_pct,
                "rule_id": "R7_SAME_CHAIN_RS_SWAP",
                "recommendation": (
                    f"同链【{chain_lbl}】内 {leader['ticker']} 20日强于 {laggard['ticker']} +{spread:.1f}%（超 {min_hurdle:.1f}% 换仓门槛），"
                    f"建议减仓/卖出弱势仓 {laggard['ticker']}，资金优先留现金或等回踩切入龙头 {leader['ticker']}。"
                ),
            })
    if return_audit:
        return swaps, audit
    return swaps


def _enrich_market_metrics(sym: str, mds) -> tuple[float, float | None, float | None, float | None, float | None]:
    """优先使用实时快照价（与 get_stock_snapshot 100% 同口径），再用 3mo OHLCV 补算 ATR14 / 10日低点 / 20日RS / 2×ATR追踪止损（与 Portfolio Cockpit 同口径）。"""
    px = 0.0
    atr14 = None
    swing_low = None
    rs_20d = None
    trailing_stop_2atr = None
    # 1) 优先用实时快照价，杜绝旧 OHLCV 缓存串价（如 CBRS / VRT 现价失真）
    try:
        snap = mds.get_snapshot(sym)
        snap_px = float(getattr(snap, "current_price", None) or 0.0)
        if snap_px > 0:
            px = snap_px
    except Exception:
        pass

    # 2) 拉取 3mo 日线计算 ATR14、10日摆动低点、20日 RS 与 2×ATR 追踪止损
    try:
        df = mds.get_ohlcv(sym, period="3mo")
        if df is not None and not df.empty:
            ohlcv_last = float(df["Close"].iloc[-1])
            if px <= 0:
                px = ohlcv_last
            if len(df) >= 15:
                tr = np.maximum(
                    df["High"].iloc[1:].values - df["Low"].iloc[1:].values,
                    np.maximum(
                        np.abs(df["High"].iloc[1:].values - df["Close"].iloc[:-1].values),
                        np.abs(df["Low"].iloc[1:].values - df["Close"].iloc[:-1].values),
                    ),
                )
                atr14 = round(float(np.mean(tr[-14:])), 4)
                high_20 = float(df["High"].tail(20).max())
                if high_20 > 0 and atr14 > 0:
                    trailing_stop_2atr = round(max(0.01, high_20 - 2.0 * atr14), 2)
            if len(df) >= 10:
                swing_low = round(float(df["Low"].iloc[-10:].min()), 4)
            if len(df) >= 21:
                base_20 = float(df["Close"].iloc[-21])
                ref_now = px if px > 0 else ohlcv_last
                if base_20 > 0:
                    rs_20d = round(((ref_now / base_20) - 1.0) * 100.0, 2)
    except Exception:
        pass
    return px, atr14, swing_low, rs_20d, trailing_stop_2atr


def run_position_lifecycle_report(
    holdings: list[dict[str, Any]],
    *,
    total_equity_usd: float | None = None,
    high_water_mark_usd: float | None = None,
    available_cash_usd: float | None = None,
    available_cash_hkd: float = 0.0,
    max_chain_weight_pct: float = 30.0,
    prev_drawdown_tier: str = "NORMAL",
    hkd_per_usd: float = 7.78,
    mds=None,
    fetch_events: bool = True,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """完整运行持仓生命周期 + 回撤治理 + 同链 RS 轮换报告。"""
    if mds is None:
        from quant_studio.data.cache import MarketDataService

        mds = MarketDataService()

    # 若提供了资金曲线/净值则计算回撤档位，否则默认 NORMAL
    risk_budget = None
    dd_tier = "NORMAL"
    if total_equity_usd is not None and high_water_mark_usd is not None:
        risk_budget = get_risk_budget(
            total_equity_usd,
            high_water_mark_usd,
            prev_tier=prev_drawdown_tier,
        )
        dd_tier = risk_budget["tier"]

    raw_items: list[tuple[dict[str, Any], float, float | None, float | None, float | None, int | None, str | None]] = []
    for h in holdings or []:
        sym = normalize_ticker(str(h.get("ticker") or ""))
        if not sym:
            continue
        if h.get("current_price") is not None:
            px = float(h["current_price"])
            atr14 = float(h["atr14"]) if h.get("atr14") is not None else None
            swing_low = float(h["swing_low_10d"]) if h.get("swing_low_10d") is not None else None
            rs_20d = float(h["rs_20d_pct"]) if h.get("rs_20d_pct") is not None else None
            trail_2atr = float(h["trailing_stop_2atr"]) if h.get("trailing_stop_2atr") is not None else None
        else:
            px, atr14, swing_low, rs_20d, trail_2atr = _enrich_market_metrics(sym, mds)
        if px <= 0:
            px = float(h.get("avg_cost") or h.get("entry_price") or 0.0)

        ev_days: int | None = h.get("event_days")
        ev_label: str | None = h.get("event_label")
        if ev_days is None and fetch_events:
            try:
                from quant_studio.data.stock_events import fetch_stock_event_calendar

                ev = fetch_stock_event_calendar(sym)
                candidates: list[tuple[int, str]] = []
                if ev.get("earnings_days") is not None and int(ev["earnings_days"]) >= 0:
                    candidates.append((int(ev["earnings_days"]), f"财报({ev.get('earnings_date')})"))
                if ev.get("next_lockup_days") is not None and int(ev["next_lockup_days"]) >= 0:
                    candidates.append((int(ev["next_lockup_days"]), f"解禁({ev.get('next_lockup_date')})"))
                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    ev_days, ev_label = candidates[0]
            except Exception:
                pass
        raw_items.append((h, px, atr14, swing_low, rs_20d, ev_days, ev_label, trail_2atr))

    # 预先识别同链末位（用于判断是否触发 R3_CHAIN_RS_LAGGARD）
    chain_rs: dict[str, list[tuple[str, float]]] = {}
    for h, _, _, _, rs_20d, _, _, _ in raw_items:
        if float(h.get("shares") or 0) > 0 and rs_20d is not None:
            sym = normalize_ticker(str(h.get("ticker") or ""))
            _, clbl = classify_theme_chain(sym)
            chain_rs.setdefault(clbl, []).append((sym, rs_20d))
    laggard_set: set[str] = set()
    for clbl, pairs in chain_rs.items():
        if len(pairs) >= 2:
            pairs.sort(key=lambda x: x[1], reverse=True)
            if pairs[0][1] - pairs[-1][1] >= 8.0:
                laggard_set.add(pairs[-1][0])

    # 在 LOCKDOWN 模式下，保留全组合 RS 最强的一只不强制 TRIM
    top_rs_ticker: str | None = None
    all_rs = [(normalize_ticker(str(h.get("ticker") or "")), rs) for h, _, _, _, rs, _, _, _ in raw_items if float(h.get("shares") or 0) > 0 and rs is not None]
    if all_rs:
        all_rs.sort(key=lambda x: x[1], reverse=True)
        top_rs_ticker = all_rs[0][0]

    positions: list[dict[str, Any]] = []
    action_queue: list[dict[str, Any]] = []
    all_input_warnings: list[str] = []
    for h, px, atr14, swing_low, rs_20d, ev_days, ev_label, trail_2atr in raw_items:
        sym = normalize_ticker(str(h.get("ticker") or ""))
        eff_dd_tier = "CAUTION" if (dd_tier == "LOCKDOWN" and sym == top_rs_ticker) else dd_tier
        res = evaluate_single_position_lifecycle(
            h,
            current_price=px,
            atr14=atr14,
            swing_low_10d=swing_low,
            trailing_stop_2atr=trail_2atr,
            rs_20d_pct=rs_20d,
            event_days=ev_days,
            event_label=ev_label,
            drawdown_tier=eff_dd_tier,
            is_chain_laggard=(sym in laggard_set),
            hkd_per_usd=hkd_per_usd,
            as_of_date=as_of_date,
        )
        positions.append(res)
        all_input_warnings.extend(res.get("input_warnings") or [])
        for act in res["actions"]:
            if act["action"] in {"EXIT", "TRIM", "RAISE_STOP", "NEED_INPUT"}:
                action_queue.append({
                    "ticker": res["ticker"],
                    "name": res["name"],
                    "state": res["state"],
                    **act,
                })

    # 按优先级排序动作清单：NEED_INPUT / EXIT > TRIM > RAISE_STOP
    prio = {"NEED_INPUT": 0, "EXIT": 1, "TRIM": 2, "RAISE_STOP": 3}
    action_queue.sort(key=lambda x: prio.get(x["action"], 9))

    chain_swaps, chain_rs_audit = evaluate_same_chain_rotation(positions, return_audit=True)

    # Guard 1: 同链集中度硬上限（默认单产业链总仓位 <= 30%，超限时对链内最弱 RS 标的触发 R8 TRIM 动作）
    chain_concentration_audit: list[dict[str, Any]] = []
    if total_equity_usd is not None and float(total_equity_usd) > 0:
        _chain_groups: dict[str, list[dict[str, Any]]] = {}
        for p in positions:
            if float(p.get("shares") or 0.0) <= 0:
                continue
            c_lbl = str(p.get("theme_chain") or "其他独立主题")
            _chain_groups.setdefault(c_lbl, []).append(p)
        for c_lbl, plist in _chain_groups.items():
            c_mv = round(sum(float(p.get("market_value_usd") or 0.0) for p in plist), 2)
            c_wt = round((c_mv / float(total_equity_usd)) * 100.0, 2)
            breached = c_wt > float(max_chain_weight_pct)
            chain_concentration_audit.append({
                "theme_chain": c_lbl,
                "tickers": [p["ticker"] for p in plist],
                "market_value_usd": c_mv,
                "weight_pct": c_wt,
                "limit_pct": float(max_chain_weight_pct),
                "breached": breached,
            })
            if breached:
                # 找出链内 RS 最弱（或市值最大）的标的触发 R8 降集中度 TRIM
                weakest = min(
                    plist,
                    key=lambda x: (
                        float(x["rs_20d_pct"]) if isinstance(x.get("rs_20d_pct"), (int, float)) else 0.0,
                        -float(x.get("market_value_usd") or 0.0),
                    ),
                )
                msg_c = (
                    f"同链集中度超限：【{c_lbl}】合计占比 {c_wt:.1f}% > 硬上限 {float(max_chain_weight_pct):.0f}%"
                    f"（含 {', '.join(p['ticker'] for p in plist)}），建议优先对链内弱势标的 {weakest['ticker']} 减仓至上限以内！"
                )
                all_input_warnings.append(msg_c)
                already_exiting = any(
                    a.get("ticker") == weakest["ticker"] and a.get("action") == "EXIT"
                    for a in action_queue
                )
                if not already_exiting:
                    trim_sh = round(float(weakest.get("shares") or 0.0) * 0.5, 4)
                    action_queue.append({
                        "ticker": weakest["ticker"],
                        "name": weakest["name"],
                        "state": "TRIM",
                        "action": "TRIM",
                        "rule_id": "R8_CHAIN_CONCENTRATION_CAP",
                        "suggested_shares": trim_sh if trim_sh < 1 else int(trim_sh),
                        "reason": msg_c,
                    })
        chain_concentration_audit.sort(key=lambda x: x["weight_pct"], reverse=True)

    # Guard 4: 港币/美元双币种合并账目硬校验（Fail-Closed）：USD现金 + HKD现金/汇率 + 持仓市值 ≡ 总净值
    holdings_mv_usd = round(sum(float(p.get("market_value_usd") or 0.0) for p in positions), 2)
    fx_rate = max(float(hkd_per_usd or 7.78), 1e-6)
    cash_hkd_val = float(available_cash_hkd or 0.0)
    account_reconciliation: dict[str, Any] = {
        "checked": False,
        "consistent": True,
        "total_equity_usd": round(float(total_equity_usd), 2) if total_equity_usd is not None else None,
        "available_cash_usd": round(float(available_cash_usd), 2) if available_cash_usd is not None else None,
        "available_cash_hkd": round(cash_hkd_val, 2),
        "hkd_per_usd": round(fx_rate, 4),
        "total_cash_usd": None,
        "holdings_market_value_usd": holdings_mv_usd,
        "implied_equity_usd": None,
        "discrepancy_usd": 0.0,
        "discrepancy_pct": 0.0,
        "warning": None,
    }
    if total_equity_usd is not None and available_cash_usd is not None:
        total_cash_usd = round(float(available_cash_usd) + cash_hkd_val / fx_rate, 2)
        implied_eq = round(total_cash_usd + holdings_mv_usd, 2)
        disc_usd = round(float(total_equity_usd) - implied_eq, 2)
        disc_pct = round(abs(disc_usd) / max(float(total_equity_usd), 1.0) * 100.0, 2)
        tol_usd = max(5.0, float(total_equity_usd) * 0.005)
        is_ok = abs(disc_usd) <= tol_usd
        account_reconciliation.update({
            "checked": True,
            "consistent": is_ok,
            "total_cash_usd": total_cash_usd,
            "implied_equity_usd": implied_eq,
            "discrepancy_usd": disc_usd,
            "discrepancy_pct": disc_pct,
        })
        if not is_ok:
            hkd_part = f" + HK${cash_hkd_val:,.0f}/{fx_rate:.2f}" if cash_hkd_val > 0 else ""
            warn_msg = (
                f"账户账目不一致（双币种合并口径）：净值 ${float(total_equity_usd):,.2f} ≠ 合并现金 ${total_cash_usd:,.2f}"
                f"（${float(available_cash_usd):,.2f}{hkd_part}）+ 持仓市值 ${holdings_mv_usd:,.2f}"
                f"（合计 ${implied_eq:,.2f}，差额 ${disc_usd:+,.2f} / {disc_pct:.1f}%）。"
                "按 Fail-Closed 原则已暂停新开仓位建议，请先核对券商真实余额并校准！"
            )
            account_reconciliation["warning"] = warn_msg
            all_input_warnings.append(warn_msg)
            if isinstance(risk_budget, dict):
                risk_budget = dict(risk_budget)
                risk_budget["new_probe_permission"] = "RECONCILIATION_BLOCKED"
                risk_budget["risk_multiplier"] = 0.0
                risk_budget["effective_risk_per_trade_pct"] = 0.0
                risk_budget["max_single_trade_loss_usd"] = 0.0
                risk_budget["guidance"] = warn_msg

    return {
        "risk_budget": risk_budget,
        "account_reconciliation": account_reconciliation,
        "chain_concentration_audit": chain_concentration_audit,
        "positions_count": len(positions),
        "positions": positions,
        "action_queue": action_queue,
        "same_chain_swaps": chain_swaps,
        "same_chain_rs_audit": chain_rs_audit,
        "input_warnings": all_input_warnings,
        "summary": (
            f"共评估 {len(positions)} 只持仓，触发 {len(action_queue)} 条硬规则动作"
            + (f"，发现 {len(chain_swaps)} 组同链换强去弱机会" if chain_swaps else "")
            + (f"；组合回撤档位：{dd_tier}" if risk_budget else "")
            + ("；🚨 账户账目不一致（已暂停新开仓建议）" if not account_reconciliation["consistent"] else "")
            + (f"；⚠️ {len(all_input_warnings)} 条输入校验警告" if all_input_warnings else "")
            + "。"
        ),
    }
