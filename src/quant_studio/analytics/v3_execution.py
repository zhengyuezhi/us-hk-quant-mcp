"""v3.1 账户感知定仓订单票据生成器与自选股机会排序器。

严格落实规格第 4.3 / 5.1 / 5.2 节：
- 定仓顺序：宏观总仓位上限 -> 单笔最大亏损金额 -> 每股风险(限价-止损) -> 港股整手/费用/汇率 -> 可用现金与保留现金下限 -> A/B/C 闸门与同链暴露折减
- 必须同时给出：股数/手数、预计金额、止损预计亏损、占可用现金%、剩余现金、有效期、取消与失效条件
- 自选股机会排序器：可解释打分，只保留 Top 1~3 可执行机会，其余仅列观察触发位
"""
from __future__ import annotations

import math
from typing import Any

from quant_studio.analytics.action_ticket import build_action_ticket
from quant_studio.analytics.directional_signal import DirectionalSignalEngine
from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.analytics.v3_portfolio_stress import classify_theme_chain, run_theme_stress_test
from quant_studio.analytics.v3_quality import evaluate_data_quality
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.data.stock_events import fetch_stock_event_calendar
from quant_studio.screener.universe import get_ticker_name


def _analyze_directional_safe(d_eng: DirectionalSignalEngine, sym: str, interval: str = "1h"):
    """优先使用盘中周期，若次新股/港股盘中 K 线不足则自动回退到日线 1d，避免整单报错。"""
    try:
        return d_eng.analyze(sym, interval=interval)
    except Exception:
        return d_eng.analyze(sym, interval="1d")


def generate_v3_order_ticket(
    ticker: str,
    *,
    available_cash_usd: float = 20000.0,
    total_equity_usd: float = 50000.0,
    max_loss_usd: float | None = None,
    reserve_cash_pct: float = 20.0,
    macro_cap_pct: float = 100.0,
    max_single_chain_pct: float = 30.0,
    gap_buffer_mult: float = 1.25,
    min_adv_multiple: float = 20.0,
    existing_holdings: list[dict[str, Any]] | None = None,
    hk_lot_size: int = 100,
    hkd_per_usd: float = 7.78,
    horizon: str = "short_term",
    account_state_known: bool = False,
    mds: MarketDataService | None = None,
) -> dict[str, Any]:
    """生成账户感知的 v3.1 订单票据（只供用户确认，永不自动下单）。"""
    sym = normalize_ticker(ticker)
    cn_name = get_ticker_name(sym)
    is_hk = sym.endswith(".HK")
    ccy = "HKD" if is_hk else "USD"
    fx = float(hkd_per_usd) if is_hk else 1.0
    svc = mds or MarketDataService()

    assumptions: list[str] = []
    if not account_state_known:
        assumptions.append(f"账户状态未知，暂按假设总资产 ${total_equity_usd:,.0f} / 可用现金 ${available_cash_usd:,.0f} 试算")
    if max_loss_usd is None:
        max_loss_usd = round(total_equity_usd * 0.015, 2)
        assumptions.append(f"未设定单笔最大亏损，暂按保守默认值总资产 1.5% (${max_loss_usd:,.0f}) 试算")

    fusion = FusionSignalEngine().evaluate(sym, intraday_interval="1h")
    directional = _analyze_directional_safe(DirectionalSignalEngine(), sym, interval="1h")
    ev_cal = fetch_stock_event_calendar(sym)
    ticket = build_action_ticket(fusion, directional, account_equity_usd=total_equity_usd, hkd_per_usd=hkd_per_usd, hk_lot_size=hk_lot_size, horizon=horizon)

    dq = evaluate_data_quality(
        sym,
        fusion_score=fusion.fusion_score,
        conviction_pct=fusion.conviction_pct,
        conflict_pct=fusion.conflict_pct,
        coverage_pct=fusion.data_coverage_pct,
        hard_veto=fusion.hard_veto,
        event_cal=ev_cal,
        account_state_known=account_state_known,
    )

    px = float(fusion.last_price)
    limit_px = round((ticket.ideal_buy_low + ticket.ideal_buy_high) / 2.0, 2)
    sl = float(ticket.stop_loss_price)
    tp1 = float(ticket.tp1_price)
    tp2 = float(ticket.tp2_price)
    per_share_risk_local = max(limit_px - sl, limit_px * 0.02)

    # 1) Guard 2: 隔夜跳空风险预留定仓（默认 1.25× 跳空穿透系数，防止收盘止损被隔夜跳空击穿）
    eff_gap_mult = max(1.0, float(gap_buffer_mult))
    max_loss_local = float(max_loss_usd) * fx
    shares_by_risk = int(max_loss_local / max(per_share_risk_local * eff_gap_mult, 1e-6))

    # 2) 可用现金与保留现金下限约束 + Day-1 无前视波动率/换手压力缩放（RV 分位 >80% 降半仓、换手 >90% 流动性告警）
    rv_vol_scale = 1.0
    rv_pct_1y: float | None = None
    turnover_pct_60d: float | None = None
    liquidity_stress_warning: str | None = None
    try:
        from quant_studio.jobs.sync_v4_pit_snapshots import read_pit_alpha_history

        pit_info = read_pit_alpha_history(sym, live_fallback=True)
        bs = (pit_info.get("derived_signals") or {}).get("day1_bootstrap_signals") or {}
        if bs.get("rv_20d_percentile_1y") is not None:
            rv_pct_1y = float(bs["rv_20d_percentile_1y"])
            if rv_pct_1y > 80.0:
                rv_vol_scale = 0.5
                assumptions.append(f"高波动状态缩放：20日已实现波动率位于 1 年 {rv_pct_1y:.1f}% 分位（>80%），仓位预算自动降半 (0.5×)")
        if bs.get("turnover_stress_percentile_60d") is not None:
            turnover_pct_60d = float(bs["turnover_stress_percentile_60d"])
            if turnover_pct_60d > 90.0:
                liquidity_stress_warning = f"⚠️ 换手压力极高（60日 {turnover_pct_60d:.1f}% 分位 >90%）：警惕筹码拥挤与盘中冲击滑点，严禁市价单！"
                assumptions.append(liquidity_stress_warning)
    except Exception:
        pass

    reserve_usd = total_equity_usd * (reserve_cash_pct / 100.0)
    deployable_usd = max(0.0, available_cash_usd - reserve_usd)
    macro_cap_usd = total_equity_usd * (macro_cap_pct / 100.0) * (min(max(fusion.max_position_pct, 5.0), 15.0) / 100.0)
    budget_usd = min(deployable_usd, macro_cap_usd) * float(dq["position_multiplier"]) * rv_vol_scale

    # 若触发 C 级或策略本身空仓/观望，或赔率无法覆盖 3 倍往返交易成本，直接锁 0 股并记录原因
    fee_rate = 0.002 if is_hk else 0.0005  # 单边预估综合费率（港股含印花税+佣金+征费）
    round_trip_cost_pct = fee_rate * 2.0 * 100.0
    tp1_upside_pct = ((tp1 - limit_px) / max(limit_px, 1e-6)) * 100.0
    no_trade_reasons: list[str] = []
    if not bool(dq["executable"]):
        no_trade_reasons.append(f"数据质量闸门拦截（{dq['grade']} 级：{dq['summary_reason']}）")
    if fusion.hard_veto:
        no_trade_reasons.append("触发硬避雷熔断 (HARD VETO)")
    if fusion.fusion_score < 20.0:
        no_trade_reasons.append(f"融合分不足入场门槛 ({fusion.fusion_score:+.1f} < +20.0)")
    if tp1_upside_pct < round_trip_cost_pct * 3.0:
        no_trade_reasons.append(
            f"第一止盈空间 ({tp1_upside_pct:.2f}%) 不足以覆盖 3× 往返成本 ({round_trip_cost_pct * 3.0:.2f}%)"
        )

    is_buyable = len(no_trade_reasons) == 0
    if not is_buyable:
        raw_shares = 0
    else:
        budget_local = budget_usd * fx
        shares_by_cash = int(budget_local / max(limit_px, 1e-6))
        raw_shares = min(shares_by_risk, shares_by_cash)
        if is_hk:
            raw_shares = (raw_shares // max(hk_lot_size, 1)) * max(hk_lot_size, 1)
            if raw_shares == 0:
                one_lot_usd = round((hk_lot_size * limit_px) / fx, 2)
                no_trade_reasons.append(
                    f"港股一手门槛过高（1 手={hk_lot_size} 股 ≈ ${one_lot_usd:,.0f}，超出单笔风控或可用预算）"
                )
        elif raw_shares == 0:
            no_trade_reasons.append("按单笔最大亏损或可用现金折算可买股数为 0")

    est_amount_local = round(raw_shares * limit_px, 2)
    est_amount_usd = round(est_amount_local / fx, 2)
    est_fees_local = round(est_amount_local * fee_rate, 2)
    est_max_loss_local = round(raw_shares * per_share_risk_local + est_fees_local * 2.0, 2)
    est_max_loss_usd = round(est_max_loss_local / fx, 2)
    pct_of_cash = round((est_amount_usd / max(available_cash_usd, 1e-6)) * 100.0, 2)
    remaining_cash_usd = round(max(0.0, available_cash_usd - est_amount_usd), 2)

    # Guard 1: 同链集中度硬上限（总仓位严格 <= max_single_chain_pct，超限截断至剩余额度，无额度则锁 0 股）
    stress = run_theme_stress_test(
        existing_holdings or [],
        total_equity_usd=total_equity_usd,
        hkd_per_usd=hkd_per_usd,
        candidate_ticker=sym,
        candidate_amount_usd=est_amount_usd,
        max_single_chain_pct=max_single_chain_pct,
    )
    chain_info = stress.get("candidate_impact") or {}
    if chain_info.get("limit_breached") and raw_shares > 0:
        cur_chain_pct = float(chain_info.get("current_chain_pct") or 0.0)
        rem_chain_usd = max(0.0, total_equity_usd * (float(max_single_chain_pct) - cur_chain_pct) / 100.0)
        max_chain_shares = int((rem_chain_usd * fx) / max(limit_px, 1e-6))
        if is_hk:
            max_chain_shares = (max_chain_shares // max(hk_lot_size, 1)) * max(hk_lot_size, 1)
        raw_shares = min(raw_shares, max(0, max_chain_shares))
        if raw_shares == 0:
            no_trade_reasons.append(
                f"CHAIN_CONCENTRATION_CAP_BLOCKED: 同链已占 {cur_chain_pct:.1f}%，已达硬上限 {max_single_chain_pct:.0f}%，禁止继续加仓同链标的！"
            )
        est_amount_local = round(raw_shares * limit_px, 2)
        est_amount_usd = round(est_amount_local / fx, 2)
        est_fees_local = round(est_amount_local * fee_rate, 2)
        est_max_loss_local = round(raw_shares * per_share_risk_local + est_fees_local * 2.0, 2)
        est_max_loss_usd = round(est_max_loss_local / fx, 2)
        pct_of_cash = round((est_amount_usd / max(available_cash_usd, 1e-6)) * 100.0, 2)
        remaining_cash_usd = round(max(0.0, available_cash_usd - est_amount_usd), 2)

    # Guard 3: 流动性硬门禁（20 日日均成交额必须 >= 拟买金额 × 20 倍，防止买得进卖不出）
    adv20_notional_local: float | None = None
    liquidity_multiple: float | None = None
    try:
        _df_liq = svc.get_ohlcv(sym, period="3mo", interval="1d")
        if _df_liq is None or len(_df_liq) < 5:
            _df_liq = getattr(directional, "df", None)
        if _df_liq is not None and len(_df_liq) >= 5 and "Close" in _df_liq.columns and "Volume" in _df_liq.columns:
            _notional_series = (_df_liq["Close"].astype(float) * _df_liq["Volume"].astype(float)).tail(20)
            _notional_series = _notional_series[_notional_series > 0]
            _adv = float(_notional_series.mean()) if len(_notional_series) > 0 else 0.0
            if _adv > 0:
                adv20_notional_local = round(_adv, 2)
                _ref_notional = est_amount_local if est_amount_local > 0 else round(budget_usd * fx, 2)
                if _ref_notional > 0:
                    liquidity_multiple = round(_adv / max(_ref_notional, 1e-6), 1)
                if est_amount_local > 0 and liquidity_multiple is not None and liquidity_multiple < float(min_adv_multiple):
                    no_trade_reasons.append(
                        f"LIQUIDITY_GATE_BLOCKED: 20日日均成交额 {adv20_notional_local:,.0f} {ccy} 不足拟买金额 "
                        f"{est_amount_local:,.0f} {ccy} 的 {float(min_adv_multiple):.0f} 倍（当前仅 {liquidity_multiple:.1f}×），禁止入场！"
                    )
                    raw_shares = 0
                    est_amount_local = 0.0
                    est_amount_usd = 0.0
                    est_fees_local = 0.0
                    est_max_loss_local = 0.0
                    est_max_loss_usd = 0.0
                    pct_of_cash = 0.0
                    remaining_cash_usd = round(available_cash_usd, 2)
    except Exception:
        pass

    gap_adjusted_max_loss_usd = round(est_max_loss_usd * eff_gap_mult, 2)

    cid, clbl = classify_theme_chain(sym)
    return {
        "ticker": sym,
        "name": cn_name,
        "currency": ccy,
        "executable": raw_shares > 0,
        "direction": "BUY_LIMIT" if raw_shares > 0 else "NO_TRADE_WATCH",
        "no_trade_reasons": no_trade_reasons,
        "round_trip_cost_pct": round(round_trip_cost_pct, 3),
        "tp1_upside_pct": round(tp1_upside_pct, 2),
        "gap_buffer_mult": eff_gap_mult,
        "gap_adjusted_max_loss_usd": gap_adjusted_max_loss_usd,
        "adv20_notional_local": adv20_notional_local,
        "liquidity_multiple": liquidity_multiple,
        "min_adv_multiple": float(min_adv_multiple),
        "position_tier": getattr(ticket, "position_tier", ""),
        "position_tier_pct": getattr(ticket, "position_tier_pct", 0.0),
        "kelly_raw_pct": getattr(ticket, "kelly_raw_pct", 0.0),
        "vol_scale_factor": getattr(ticket, "vol_scale_factor", 1.0),
        "rv_vol_regime_scale": rv_vol_scale,
        "rv_20d_percentile_1y": rv_pct_1y,
        "turnover_stress_percentile_60d": turnover_pct_60d,
        "liquidity_stress_warning": liquidity_stress_warning,
        "entry_timing_mode": getattr(ticket, "entry_timing_mode", "NO_ENTRY"),
        "entry_timing_note": getattr(ticket, "entry_timing_note", ""),
        "data_quality": dq,
        "last_price": px,
        "order_type": "LIMIT（默认限价单，严禁市价追高）",
        "limit_price": limit_px,
        "ideal_entry_zone": [ticket.ideal_buy_low, ticket.ideal_buy_high],
        "breakout_trigger_price": ticket.breakout_buy_price,
        "shares": raw_shares,
        "lots": (raw_shares // hk_lot_size) if is_hk else None,
        "lot_size": hk_lot_size if is_hk else 1,
        "estimated_amount_local": est_amount_local,
        "estimated_amount_usd": est_amount_usd,
        "estimated_fees_local": est_fees_local,
        "estimated_max_loss_local": est_max_loss_local,
        "estimated_max_loss_usd": est_max_loss_usd,
        "pct_of_available_cash": pct_of_cash,
        "remaining_cash_usd": remaining_cash_usd,
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "time_stop_days": 8 if horizon == "short_term" else 50,
        "validity": "当日有效 (DAY) — 收盘未成交自动撤单，次日重新评估",
        "cancel_conditions": [
            f"盘中放量跌破止损位 {sl} 立即撤销挂单",
            f"若未回踩直接拉升超过突破位 {ticket.breakout_buy_price} 且偏离均线过远，禁止追高",
        ],
        "invalidation_conditions": [
            f"日线收盘有效跌破 {sl}（止损离场）",
            "突发财报暴雷 / 折价配股 / 解禁前 7 天窗口触发",
        ],
        "theme_chain": {"chain_id": cid, "chain_label": clbl, "impact": chain_info},
        "event_reminders": {
            "earnings_date": ev_cal.get("earnings_date"),
            "earnings_days": ev_cal.get("earnings_days"),
            "next_lockup_date": ev_cal.get("next_lockup_date"),
            "next_lockup_days": ev_cal.get("next_lockup_days"),
        },
        "pre_trade_checklist": [
            "核对券商实时盘口与买卖价差是否正常",
            "确认账户可用现金与无重复同标的挂单",
            f"确认市场处于正常交易时段（避开竞价前 5 分钟）",
        ],
        "assumptions": assumptions,
    }


def rank_v3_watchlist_opportunities(
    tickers: list[str],
    *,
    available_cash_usd: float = 20000.0,
    total_equity_usd: float = 50000.0,
    existing_holdings: list[dict[str, Any]] | None = None,
    max_executable: int = 3,
    hk_lot_size: int = 100,
    hkd_per_usd: float = 7.78,
    mds: MarketDataService | None = None,
) -> dict[str, Any]:
    """
    v3.1 自选股机会排序器：
    - 可解释打分（融合分 + 置信度 + 数据等级 A/B/C + 距买点距离 + 事件距离 + 同链惩罚 + 是否买得起一手）
    - 只输出 Top 1~3 可执行机会，其余仅列观察触发位，不制造噪音
    """
    svc = mds or MarketDataService()
    f_eng = FusionSignalEngine()
    d_eng = DirectionalSignalEngine()

    # 现有同链暴露用于打分惩罚
    stress_base = run_theme_stress_test(existing_holdings or [], total_equity_usd=total_equity_usd, hkd_per_usd=hkd_per_usd)
    existing_chains = stress_base.get("chain_exposure_before_pct") or {}

    scored: list[dict[str, Any]] = []
    for raw_tk in list(dict.fromkeys(tickers))[:15]:
        sym = normalize_ticker(raw_tk)
        try:
            f = f_eng.evaluate(sym, intraday_interval="1h")
            d = _analyze_directional_safe(d_eng, sym, interval="1h")
            ev = fetch_stock_event_calendar(sym)
            tk = build_action_ticket(f, d, account_equity_usd=total_equity_usd, hkd_per_usd=hkd_per_usd, hk_lot_size=hk_lot_size)
            dq = evaluate_data_quality(
                sym,
                fusion_score=f.fusion_score,
                conviction_pct=f.conviction_pct,
                conflict_pct=f.conflict_pct,
                coverage_pct=f.data_coverage_pct,
                hard_veto=f.hard_veto,
                event_cal=ev,
            )
            px = float(f.last_price)
            is_hk = sym.endswith(".HK")
            min_ticket_usd = (px * hk_lot_size / hkd_per_usd) if is_hk else px
            affordable = min_ticket_usd <= available_cash_usd

            cid, clbl = classify_theme_chain(sym)
            chain_exp = float(existing_chains.get(clbl, 0.0))
            dist_to_entry_pct = round(((px - tk.ideal_buy_high) / max(px, 1e-6)) * 100.0, 2)

            # 可解释综合排序分（0~100）
            grade_pts = 20.0 if dq["grade"] == "A" else (10.0 if dq["grade"] == "B" else 0.0)
            fusion_pts = max(0.0, min(40.0, (float(f.fusion_score) + 20.0) * 0.5))
            conv_pts = max(0.0, min(20.0, float(f.conviction_pct) * 0.2))
            entry_prox_pts = max(0.0, 10.0 - abs(dist_to_entry_pct) * 1.2)
            chain_penalty = -10.0 if chain_exp >= 25.0 else (-4.0 if chain_exp >= 15.0 else 0.0)
            event_penalty = -15.0 if dq["event_guard_triggered"] else 0.0
            rank_score = round(max(0.0, min(100.0, grade_pts + fusion_pts + conv_pts + entry_prox_pts + chain_penalty + event_penalty)), 1)

            can_execute = bool(dq["executable"]) and affordable and (float(f.fusion_score) >= 20.0) and (not f.hard_veto)
            scored.append({
                "ticker": sym,
                "name": get_ticker_name(sym),
                "rank_score": rank_score,
                "executable": can_execute,
                "data_grade": dq["grade"],
                "fusion_score": f.fusion_score,
                "conviction_pct": f.conviction_pct,
                "last_price": px,
                "ideal_entry_zone": [tk.ideal_buy_low, tk.ideal_buy_high],
                "stop_loss": tk.stop_loss_price,
                "tp1": tk.tp1_price,
                "dist_to_entry_pct": dist_to_entry_pct,
                "min_lot_usd": round(min_ticket_usd, 2),
                "affordable": affordable,
                "theme_chain": clbl,
                "existing_chain_exposure_pct": chain_exp,
                "score_breakdown": {
                    "data_grade_pts": grade_pts,
                    "fusion_pts": round(fusion_pts, 1),
                    "conviction_pts": round(conv_pts, 1),
                    "entry_proximity_pts": round(entry_prox_pts, 1),
                    "chain_penalty": chain_penalty,
                    "event_penalty": event_penalty,
                },
                "watch_trigger_note": (
                    f"等回踩至 {tk.ideal_buy_low}~{tk.ideal_buy_high} 或放量突破 {tk.breakout_buy_price} 再评估"
                    if not can_execute
                    else f"可执行候选：限价挂单 {tk.ideal_buy_low}~{tk.ideal_buy_high}，止损 {tk.stop_loss_price}"
                ),
            })
        except Exception:
            continue

    scored.sort(key=lambda x: (x["executable"], x["rank_score"]), reverse=True)
    exec_list = [x for x in scored if x["executable"]][:max_executable]
    exec_set = {x["ticker"] for x in exec_list}
    watch_list = [
        {
            "ticker": x["ticker"],
            "name": x["name"],
            "data_grade": x["data_grade"],
            "fusion_score": x["fusion_score"],
            "last_price": x["last_price"],
            "watch_trigger_note": x["watch_trigger_note"],
        }
        for x in scored
        if x["ticker"] not in exec_set
    ]

    return {
        "total_scanned": len(scored),
        "executable_top_opportunities": exec_list,
        "watch_only_triggers": watch_list,
        "summary": (
            f"共筛选 {len(scored)} 只标的，精选 {len(exec_list)} 只可执行机会（其余 {len(watch_list)} 只仅列观察触发位）。"
        ),
    }
