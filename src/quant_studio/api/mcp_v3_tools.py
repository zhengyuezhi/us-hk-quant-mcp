"""us-hk-quant-mcp v3.1 工具集（统一数据契约 + A/B/C 闸门 + 事件/筹码 + 执行单 + 压力测试 + 决策台账）。"""
from __future__ import annotations

import json
import math
import time
from typing import Any

from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.analytics.v3_decision_ledger import (
    evaluate_v3_calibration,
    record_v3_decision,
    update_v3_execution,
)
from quant_studio.analytics.v3_execution import (
    generate_v3_order_ticket,
    rank_v3_watchlist_opportunities,
)
from quant_studio.analytics.v3_portfolio_stress import run_theme_stress_test
from quant_studio.analytics.v3_quality import build_v3_envelope, evaluate_data_quality
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.alt_fundamentals import fetch_tencent_valuation
from quant_studio.data.cache import MarketDataService
from quant_studio.data.hk_sentiment import load_hk_sentiment
from quant_studio.data.sec_edgar import fetch_sec_edgar_profile
from quant_studio.data.stock_events import fetch_stock_event_calendar
from quant_studio.screener.universe import get_ticker_name


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _to_json(payload: dict[str, Any]) -> str:
    return json.dumps(_sanitize_json(payload), ensure_ascii=False, indent=2, allow_nan=False)


def get_data_quality(ticker: str, intraday_interval: str = "1h") -> str:
    """v3.1 数据可信度 A/B/C 闸门：自动核验融合分歧度、覆盖率、7日事件/解禁硬规避，输出 A/B/C 等级与仓位折算系数。"""
    t0 = time.perf_counter()
    sym = normalize_ticker(ticker)
    try:
        rep = FusionSignalEngine().evaluate(sym, intraday_interval=intraday_interval)
        ev = fetch_stock_event_calendar(sym)
        dq = evaluate_data_quality(
            sym,
            fusion_score=rep.fusion_score,
            conviction_pct=rep.conviction_pct,
            conflict_pct=rep.conflict_pct,
            coverage_pct=rep.data_coverage_pct,
            hard_veto=rep.hard_veto,
            event_cal=ev,
            account_state_known=False,
        )
        return _to_json(
            build_v3_envelope(
                dq,
                source="fusion_engine+stock_events+v3_quality",
                started_ts=t0,
                coverage=rep.data_coverage_pct,
                missing_fields=dq.get("missing_fields"),
                warnings=dq.get("c_blockers") or dq.get("b_discounts"),
            )
        )
    except Exception as exc:
        return _to_json(
            build_v3_envelope(
                {"ticker": sym, "grade": "C", "position_multiplier": 0.0, "executable": False},
                source="v3_quality",
                started_ts=t0,
                coverage=0.0,
                stale=True,
                warnings=[f"质量闸门计算异常，自动降级为 C 级只观察：{exc}"],
                error_code="DATA_QUALITY_ERROR",
            )
        )


def get_event_calendar(ticker: str, force_refresh: bool = False) -> str:
    """v3.1 个股事件与解禁日历：精确 IPO 解禁日（Yahoo v8）、美股财报/除息（Yahoo+Nasdaq 互补）、港交所披露易官方公告与近 90 天排雷。"""
    t0 = time.perf_counter()
    sym = normalize_ticker(ticker)
    try:
        ev = fetch_stock_event_calendar(sym, force_refresh=force_refresh)
        hk_anns: list[dict[str, str]] = []
        if sym.endswith(".HK"):
            hk_rep = load_hk_sentiment(sym)
            if hk_rep:
                hk_anns = list(getattr(hk_rep, "recent_announcements", []) or [])
        e_conf = str(ev.get("earnings_confidence") or "UNKNOWN")
        e_win = ev.get("earnings_window")
        missing = [k for k in ("earnings_date", "ex_dividend_date") if not ev.get(k) and not (k == "earnings_date" and e_conf == "C" and e_win)]
        warnings: list[str] = []
        if not ev.get("earnings_date"):
            if e_conf == "C" and e_win:
                warnings.append(
                    f"财报日采用 C 档季报节律推算窗口（{e_win[0]} ~ {e_win[1]}）：重叠未来 7 天时降半仓防跳空，不误杀禁开仓"
                )
            else:
                warnings.append("财报日缺失 (earnings_date=null)：按 Fail-Closed 纪律在补源确认前禁止新开仓")
        if ev.get("next_lockup_days") is not None and 0 <= int(ev["next_lockup_days"]) <= 7:
            warnings.append(f"解禁前 7 天硬规避窗口：{ev['next_lockup_date']}（距今 {ev['next_lockup_days']} 天），禁止左侧接飞刀")
        if ev.get("earnings_days") is not None and 0 <= int(ev["earnings_days"]) <= 7:
            warnings.append(f"财报前 7 天窗口：{ev['earnings_date']}（距今 {ev['earnings_days']} 天），默认降仓防跳空")

        payload = {**ev, "hkex_official_announcements": hk_anns}
        return _to_json(
            build_v3_envelope(
                payload,
                source="yahoo_v8+nasdaq_api+hkexnews+google_news_rss",
                started_ts=t0,
                coverage=round((1.0 - len(missing) / 4.0) * 100.0, 1),
                missing_fields=missing,
                warnings=warnings,
            )
        )
    except Exception as exc:
        return _to_json(
            build_v3_envelope(
                {"ticker": sym},
                source="stock_events",
                started_ts=t0,
                coverage=0.0,
                stale=True,
                warnings=[str(exc)],
                error_code="EVENT_CALENDAR_ERROR",
            )
        )


def get_flow_and_short_interest(ticker: str) -> str:
    """v3.1 资金筹码与内部人监控：港股（港交所沽空日报 + 披露易南向持股% + 官方公告）；美股（SEC Form 4 + Form 144 拟减持预告 + 腾讯实时估值）。"""
    t0 = time.perf_counter()
    sym = normalize_ticker(ticker)
    try:
        val = fetch_tencent_valuation(sym)
        if sym.endswith(".HK"):
            hk = load_hk_sentiment(sym)
            data = {
                "ticker": sym,
                "name": get_ticker_name(sym),
                "market": "HK",
                "as_of_date": hk.as_of_date if hk else None,
                "short_sell_turnover_hkd_m": hk.short_sell_turnover_hkd_m if hk else None,
                "southbound_hold_ratio_pct": hk.southbound_hold_ratio_pct if hk else None,
                "southbound_5d_chg_pct": hk.southbound_5d_chg_pct if hk else None,
                "hkex_announcements_count": len(getattr(hk, "recent_announcements", []) or []) if hk else 0,
                "valuation_tencent": val,
            }
            missing = [k for k in ("short_sell_turnover_hkd_m", "southbound_hold_ratio_pct") if data.get(k) is None]
            src = "hkex_short_sell+hkexnews_southbound+tencent_quote"
        else:
            sec = fetch_sec_edgar_profile(sym)
            data = {
                "ticker": sym,
                "name": get_ticker_name(sym),
                "market": "US",
                "sec_cik": sec.cik if sec else None,
                "latest_filing": f"{sec.latest_filing_form} ({sec.latest_filing_date})" if sec and sec.latest_filing_form else None,
                "form4_count_30d": sec.form4_count_30d if sec else 0,
                "recent_form4_dates": sec.recent_form4_dates if sec else [],
                "form144_count_30d": getattr(sec, "form144_count_30d", 0) if sec else 0,
                "recent_form144_dates": getattr(sec, "recent_form144_dates", []) if sec else [],
                "valuation_tencent": val,
            }
            missing = [k for k in ("sec_cik",) if data.get(k) is None]
            src = "sec_edgar+tencent_quote"

        return _to_json(
            build_v3_envelope(
                data,
                source=src,
                started_ts=t0,
                coverage=100.0 if not missing else 70.0,
                missing_fields=missing,
            )
        )
    except Exception as exc:
        return _to_json(
            build_v3_envelope(
                {"ticker": sym},
                source="flow_and_short_interest",
                started_ts=t0,
                coverage=0.0,
                stale=True,
                warnings=[str(exc)],
                error_code="FLOW_FETCH_ERROR",
            )
        )


def record_decision(
    ticker: str,
    action_type: str,
    price_at_decision: float,
    data_grade: str = "B",
    scenario: str = "single_stock_analysis",
    macro_cap_pct: float = 100.0,
    p_win_pct: float | None = None,
    ev_r: float | None = None,
    fusion_score: float | None = None,
    conviction_pct: float | None = None,
    conflict_pct: float | None = None,
    coverage_pct: float | None = None,
    entry_low: float | None = None,
    entry_high: float | None = None,
    suggested_shares: int = 0,
    suggested_amount: float = 0.0,
    tp1: float | None = None,
    tp2: float | None = None,
    stop_loss: float | None = None,
    invalidation: str = "",
    event_risk: str = "",
    decision_id_to_update: str | None = None,
    user_action: str | None = None,
    actual_price: float | None = None,
    actual_shares: int | None = None,
    fees: float | None = None,
    review_tag: str | None = None,
) -> str:
    """v3.1 决策台账写入/回填工具：写入新建议生成 decision_id，或传入 decision_id_to_update 回填用户实际成交/改价/跳过记录。"""
    t0 = time.perf_counter()
    try:
        if decision_id_to_update and user_action:
            updated = update_v3_execution(
                decision_id_to_update,
                user_action=user_action,
                actual_price=actual_price,
                actual_shares=actual_shares,
                fees=fees,
                review_tag=review_tag,
            )
            if not updated:
                return _to_json(
                    build_v3_envelope(
                        {"decision_id": decision_id_to_update},
                        source="decision_ledger_v3",
                        started_ts=t0,
                        error_code="DECISION_NOT_FOUND",
                        warnings=[f"未找到 decision_id={decision_id_to_update}"],
                    )
                )
            return _to_json(build_v3_envelope(updated, source="decision_ledger_v3", started_ts=t0))

        rec = record_v3_decision(
            ticker=ticker,
            action_type=action_type,
            price_at_decision=price_at_decision,
            data_grade=data_grade,
            scenario=scenario,
            macro_cap_pct=macro_cap_pct,
            p_win_pct=p_win_pct,
            ev_r=ev_r,
            fusion_score=fusion_score,
            conviction_pct=conviction_pct,
            conflict_pct=conflict_pct,
            coverage_pct=coverage_pct,
            entry_low=entry_low,
            entry_high=entry_high,
            suggested_shares=suggested_shares,
            suggested_amount=suggested_amount,
            tp1=tp1,
            tp2=tp2,
            stop_loss=stop_loss,
            invalidation=invalidation,
            event_risk=event_risk,
        )
        return _to_json(build_v3_envelope(rec, source="decision_ledger_v3", started_ts=t0))
    except Exception as exc:
        return _to_json(
            build_v3_envelope({}, source="decision_ledger_v3", started_ts=t0, error_code="LEDGER_WRITE_ERROR", warnings=[str(exc)])
        )


def get_decision_calibration(min_samples: int = 5) -> str:
    """v4.6 决策台账校准统计：回验 1/5/20 日真实收益，输出 30 条自动校准进度条、forecast Brier/胜率、fusion 胜率/均R、NO-TRADE 机会成本。"""
    t0 = time.perf_counter()
    try:
        res = evaluate_v3_calibration(min_samples=min_samples)
        total_rec = int(res.get("total_decisions") or res.get("sample_count") or 0)
        target_n = 30
        res["calibration_readiness"] = {
            "samples_recorded": total_rec,
            "target_samples": target_n,
            "samples_remaining": max(0, target_n - total_rec),
            "progress_pct": round(min(100.0, (total_rec / target_n) * 100.0), 1),
            "ready_for_param_calibration": total_rec >= target_n,
            "note": (
                "✅ 已满 30 条真实决策样本，可进行 P_win 预测 vs 实际命中率校准"
                if total_rec >= target_n
                else f"⏳ 当前积累 {total_rec}/{target_n} 条样本（未满 30 条严禁自动调参，防止小样本过拟合）"
            ),
        }
        return _to_json(build_v3_envelope(res, source="decision_ledger_v3+ohlcv_verify", started_ts=t0))
    except Exception as exc:
        return _to_json(
            build_v3_envelope({}, source="decision_ledger_v3", started_ts=t0, error_code="CALIBRATION_ERROR", warnings=[str(exc)])
        )


def generate_order_ticket(
    ticker: str,
    available_cash_usd: float = 20000.0,
    total_equity_usd: float = 50000.0,
    max_loss_usd: float | None = None,
    reserve_cash_pct: float = 20.0,
    macro_cap_pct: float = 100.0,
    max_single_chain_pct: float = 30.0,
    existing_holdings_json: str = "[]",
    hk_lot_size: int = 100,
    horizon: str = "short_term",
    account_state_known: bool = False,
) -> str:
    """v3.1 账户感知订单票据生成器：输出限价、股数/手数、预计金额、止损预计亏损、占可用现金%、剩余现金、有效期与失效条件（不自动下单）。"""
    t0 = time.perf_counter()
    try:
        holdings = json.loads(existing_holdings_json) if existing_holdings_json else []
        res = generate_v3_order_ticket(
            ticker,
            available_cash_usd=available_cash_usd,
            total_equity_usd=total_equity_usd,
            max_loss_usd=max_loss_usd,
            reserve_cash_pct=reserve_cash_pct,
            macro_cap_pct=macro_cap_pct,
            max_single_chain_pct=max_single_chain_pct,
            existing_holdings=holdings,
            hk_lot_size=hk_lot_size,
            horizon=horizon,
            account_state_known=account_state_known,
        )
        return _to_json(
            build_v3_envelope(
                res,
                source="action_ticket_v3+v3_quality+theme_stress",
                started_ts=t0,
                warnings=res.get("assumptions"),
            )
        )
    except Exception as exc:
        return _to_json(
            build_v3_envelope({"ticker": ticker}, source="v3_execution", started_ts=t0, error_code="ORDER_TICKET_ERROR", warnings=[str(exc)])
        )


def stress_test_portfolio(
    holdings_json: str,
    total_equity_usd: float = 50000.0,
    candidate_ticker: str | None = None,
    candidate_amount_usd: float = 0.0,
    max_single_chain_pct: float = 30.0,
    daily_loss_limit_pct: float = 3.0,
    weekly_loss_limit_pct: float = 6.0,
    current_daily_pnl_pct: float | None = None,
    current_weekly_pnl_pct: float | None = None,
) -> str:
    """v3.1 组合主题链相关性与四情景压力测试：单票 -10%/-20%、同链 -15%、指数熔断 -7%、隔夜跳空越止损与单日/单周亏损熔断。"""
    t0 = time.perf_counter()
    try:
        holdings = json.loads(holdings_json) if holdings_json else []
        res = run_theme_stress_test(
            holdings,
            total_equity_usd=total_equity_usd,
            candidate_ticker=candidate_ticker,
            candidate_amount_usd=candidate_amount_usd,
            max_single_chain_pct=max_single_chain_pct,
            daily_loss_limit_pct=daily_loss_limit_pct,
            weekly_loss_limit_pct=weekly_loss_limit_pct,
            current_daily_pnl_pct=current_daily_pnl_pct,
            current_weekly_pnl_pct=current_weekly_pnl_pct,
        )
        return _to_json(
            build_v3_envelope(
                res,
                source="v3_portfolio_stress",
                started_ts=t0,
                warnings=res.get("circuit_breaker_alerts"),
            )
        )
    except Exception as exc:
        return _to_json(
            build_v3_envelope({}, source="v3_portfolio_stress", started_ts=t0, error_code="STRESS_TEST_ERROR", warnings=[str(exc)])
        )


def rank_watchlist_opportunities(
    tickers_csv: str,
    available_cash_usd: float = 20000.0,
    total_equity_usd: float = 50000.0,
    existing_holdings_json: str = "[]",
    max_executable: int = 3,
    hk_lot_size: int = 100,
) -> str:
    """v3.1 自选股机会排序器：可解释打分，只返回 Top 1~3 可执行机会，其余仅列观察触发位。"""
    t0 = time.perf_counter()
    try:
        tks = [x.strip() for x in tickers_csv.split(",") if x.strip()]
        holdings = json.loads(existing_holdings_json) if existing_holdings_json else []
        res = rank_v3_watchlist_opportunities(
            tks,
            available_cash_usd=available_cash_usd,
            total_equity_usd=total_equity_usd,
            existing_holdings=holdings,
            max_executable=max_executable,
            hk_lot_size=hk_lot_size,
        )
        return _to_json(build_v3_envelope(res, source="v3_opportunity_ranker", started_ts=t0))
    except Exception as exc:
        return _to_json(
            build_v3_envelope({}, source="v3_opportunity_ranker", started_ts=t0, error_code="RANKER_ERROR", warnings=[str(exc)])
        )


def get_account_state_readonly() -> str:
    """v4.3 券商账户只读状态接口：优先读取本地 FutuOpenD 扫码同步的只读快照（24h 内有效）；未同步或过期时诚实返回 UNKNOWN，绝不猜测持仓。"""
    t0 = time.perf_counter()
    from quant_studio.portfolio.futu_readonly_sync import load_readonly_account_snapshot

    snap, reason = load_readonly_account_snapshot()
    if snap is not None:
        return _to_json(
            build_v3_envelope(
                snap,
                source="futu_opend_readonly_snapshot",
                started_ts=t0,
                coverage=100.0,
                stale=False,
                warnings=[],
                error_code=None,
            )
        )

    payload = {
        "connected": False,
        "status": "UNKNOWN",
        "broker": None,
        "read_only_scopes": [],
        "positions": [],
        "open_orders": [],
        "cash_by_currency": {},
        "note": f"{reason}。请勿根据历史记忆猜测持仓、挂单或可用现金；如需精准定仓请先向用户做一次最小确认。",
    }
    return _to_json(
        build_v3_envelope(
            payload,
            source="account_readonly_placeholder",
            started_ts=t0,
            coverage=0.0,
            stale=True,
            warnings=[reason],
            error_code="ACCOUNT_NOT_CONNECTED",
        )
    )


def get_realtime_quote_orderbook(ticker: str) -> str:
    """v3.1 实时行情与盘口接口（在验收 Futu quote:read 前，提供腾讯+Yahoo 免费准实时快照并明确标注无买卖一档盘口与延迟说明）。"""
    t0 = time.perf_counter()
    sym = normalize_ticker(ticker)
    try:
        import urllib.request

        last_px: float | None = None
        chg_pct: float | None = None
        vol: float | None = None
        quote_time: str | None = None
        src_used = "tencent_quote"

        # 1) 优先 80ms 腾讯财经实时行情（含涨跌幅、成交量、行情时间戳）
        try:
            q_code = f"hk{sym.replace('.HK', '').zfill(5)}" if sym.endswith(".HK") else f"us{sym.replace('-', '.').upper()}"
            raw = urllib.request.urlopen(
                urllib.request.Request(f"https://qt.gtimg.cn/q={q_code}", headers={"User-Agent": "Mozilla/5.0"}),
                timeout=4,
            ).read().decode("gbk", errors="ignore")
            if '"' in raw and "~" in raw:
                parts = raw.split('"')[1].split("~")
                if len(parts) > 36 and parts[3]:
                    last_px = float(parts[3])
                    if parts[32]:
                        chg_pct = float(parts[32])
                    if parts[36]:
                        vol = float(parts[36])
                    if len(parts) > 30 and parts[30]:
                        quote_time = str(parts[30]).strip()
        except Exception:
            pass

        # 2) 兜底 MarketDataService.get_snapshot
        if last_px is None:
            snap = MarketDataService().get_snapshot(sym)
            last_px = getattr(snap, "current_price", None)
            src_used = "yfinance_snapshot"

        val = fetch_tencent_valuation(sym)
        payload = {
            "ticker": sym,
            "name": get_ticker_name(sym),
            "last_price": last_px,
            "change_pct": chg_pct,
            "volume": vol,
            "quote_time": quote_time,
            "bid1": None,
            "ask1": None,
            "orderbook_available": False,
            "quote_mode": "DELAYED_OR_LAST_CLOSE_NO_ORDERBOOK",
            "futu_quote_read_verified": False,
            "valuation_tencent": val,
            "latency_note": "当前为免费准实时/收盘报价源（腾讯财经/Yahoo），无买卖一档盘口，盘中触发请结合券商屏幕价复核。",
        }
        return _to_json(
            build_v3_envelope(
                payload,
                source=src_used,
                started_ts=t0,
                coverage=50.0 if last_px is not None else 0.0,
                missing_fields=["bid1", "ask1"] + (["last_price"] if last_px is None else []),
                stale=(last_px is None),
                warnings=["未验收 Futu quote:read 买卖盘口（无 bid1/ask1 深度），仅作定时检查与参考"],
            )
        )
    except Exception as exc:
        return _to_json(
            build_v3_envelope(
                {"ticker": sym},
                source="free_near_realtime_quote",
                started_ts=t0,
                coverage=0.0,
                stale=True,
                warnings=[str(exc)],
                error_code="QUOTE_FETCH_ERROR",
            )
        )


def register_v3_tools(mcp) -> None:
    """将全部 v3.1 决策闭环工具无损注册到 FastMCP 实例。"""
    mcp.tool()(get_data_quality)
    mcp.tool()(get_event_calendar)
    mcp.tool()(get_flow_and_short_interest)
    mcp.tool()(record_decision)
    mcp.tool()(get_decision_calibration)
    mcp.tool()(generate_order_ticket)
    mcp.tool()(stress_test_portfolio)
    mcp.tool()(rank_watchlist_opportunities)
    mcp.tool()(get_account_state_readonly)
    mcp.tool()(get_realtime_quote_orderbook)
