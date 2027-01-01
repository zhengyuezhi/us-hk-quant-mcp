"""v3.1 决策闭环单元测试（A/B/C 闸门 + 主题链压测 + 决策台账 + MCP 契约）。"""
import json
from pathlib import Path

from quant_studio.analytics.v3_decision_ledger import (
    evaluate_v3_calibration,
    record_v3_decision,
    update_v3_execution,
)
from quant_studio.analytics.v3_portfolio_stress import classify_theme_chain, run_theme_stress_test
from quant_studio.analytics.v3_quality import build_v3_envelope, evaluate_data_quality
from quant_studio.api.mcp_v3_tools import get_account_state_readonly


def test_data_quality_abc_gate_rules():
    # A 级：无冲突、高覆盖、无近 7 日事件
    a = evaluate_data_quality(
        "NVDA",
        fusion_score=30.0,
        conviction_pct=75.0,
        conflict_pct=15.0,
        coverage_pct=90.0,
        forecast_prob_up_pct=62.0,
        event_cal={"earnings_date": "2027-02-24", "earnings_days": 54, "next_lockup_days": None},
    )
    assert a["grade"] == "A" and a["position_multiplier"] == 1.0 and a["executable"] is True

    # B 级：财报前 5 天窗口自动降半仓
    b = evaluate_data_quality(
        "NVDA",
        fusion_score=30.0,
        conviction_pct=75.0,
        conflict_pct=15.0,
        coverage_pct=90.0,
        forecast_prob_up_pct=62.0,
        event_cal={"earnings_date": "2027-01-06", "earnings_days": 5, "next_lockup_days": None},
    )
    assert b["grade"] == "B" and b["position_multiplier"] == 0.5 and b["event_guard_triggered"] is True

    # C 级：解禁前 7 天内禁止左侧接飞刀
    c_lockup = evaluate_data_quality(
        "2513.HK",
        fusion_score=25.0,
        conflict_pct=20.0,
        coverage_pct=85.0,
        event_cal={"next_lockup_date": "2027-01-08", "next_lockup_days": 7, "next_lockup_label": "12个月控股股东解禁"},
    )
    assert c_lockup["grade"] == "C" and c_lockup["position_multiplier"] == 0.0 and c_lockup["executable"] is False

    # C 级：forecast 与 fusion 方向打架
    c_conflict = evaluate_data_quality(
        "AAPL",
        fusion_score=28.0,
        forecast_prob_up_pct=38.0,
        conflict_pct=10.0,
        coverage_pct=95.0,
    )
    assert c_conflict["grade"] == "C" and c_conflict["executable"] is False


def test_theme_chain_stress_test_and_breaker():
    assert classify_theme_chain("NVDA")[0] == "AI_HARDWARE_SEMI"
    assert classify_theme_chain("SOXL")[0] == "LEVERAGED_INVERSE_ETF"

    rep = run_theme_stress_test(
        [
            {"ticker": "NVDA", "market_value_usd": 12000},
            {"ticker": "AMD", "market_value_usd": 6000},
        ],
        total_equity_usd=50000.0,
        candidate_ticker="TSM",
        candidate_amount_usd=5000.0,
        max_single_chain_pct=30.0,
        current_daily_pnl_pct=-3.5,
    )
    assert rep["candidate_impact"]["limit_breached"] is True
    assert rep["circuit_breaker_triggered"] is True
    assert len(rep["stress_scenarios"]) >= 4


def test_v3_decision_ledger_roundtrip(tmp_path: Path):
    lp = tmp_path / "decision_ledger_v3.jsonl"
    rec = record_v3_decision(
        ticker="2513.HK",
        action_type="NO-TRADE",
        price_at_decision=336.4,
        data_grade="C",
        p_win_pct=44.0,
        fusion_score=-19.6,
        stop_loss=299.4,
        tp1=410.4,
        ledger_path=lp,
    )
    assert rec["decision_id"].startswith("DEC-")
    upd = update_v3_execution(rec["decision_id"], user_action="SKIPPED", review_tag="事件冲击", ledger_path=lp)
    assert upd is not None and upd["user_action"] == "SKIPPED"

    cal = evaluate_v3_calibration(ledger_path=lp, min_samples=5)
    assert cal["total_decisions"] == 1
    assert "INSUFFICIENT_SAMPLES" in cal["calibration_status"]


def test_account_readonly_honest_unknown_envelope():
    raw = json.loads(get_account_state_readonly())
    assert raw["error_code"] == "ACCOUNT_NOT_CONNECTED"
    assert raw["data"]["status"] == "UNKNOWN"
    assert raw["data"]["connected"] is False
    assert "as_of" in raw and "model_version" in raw


def test_fractional_kelly_tiers_and_immediate_entry_timing():
    from types import SimpleNamespace
    import pandas as pd
    from quant_studio.analytics.action_ticket import build_action_ticket

    # 场景1：多头共振且现价贴近 EMA20（+0.9%），应允许「立即入仓」且给标准/重仓级别
    px = 100.9
    df = pd.DataFrame({
        "Close": [px] * 15,
        "High": [px + 1.5] * 15,
        "Low": [px - 1.5] * 15,
        "ema20": [100.0] * 15,
        "st_dir": [1] * 15,
        "atr": [1.5] * 15,
    })
    f = SimpleNamespace(
        ticker="AAPL", last_price=px, fusion_score=38.0, conviction_pct=85.0,
        stop_loss=96.0, take_profit_2r=112.0, action="看多", max_position_pct=15.0,
        hard_veto=False, flags=[], summary="", flip_trigger_price=99.0,
    )
    d = SimpleNamespace(df=df, vwap=100.2, direction_score=25.0, flip_price=99.0, signal_label="多头", strategy_adjustment="", action="", flip_status="")
    tk = build_action_ticket(f, d, market_gate_open=True, market_gate_note="OK", horizon="mid_long_term")
    assert tk.entry_timing_mode == "IMMEDIATE_ENTRY"
    assert tk.position_tier_pct >= 6.0

    # 场景2：空头/避雷熔断，应强制 0% 清仓/观望
    f_veto = SimpleNamespace(**{**f.__dict__, "hard_veto": True})
    tk_veto = build_action_ticket(f_veto, d, market_gate_open=True, market_gate_note="OK")
    assert tk_veto.entry_timing_mode == "NO_ENTRY"
    assert tk_veto.position_tier_pct == 0.0
