from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_studio.analytics.v4_chain_graph import compute_chain_lead_lag_signals
from quant_studio.analytics.v4_lifecycle import (
    evaluate_same_chain_rotation,
    evaluate_single_position_lifecycle,
    get_risk_budget,
    run_position_lifecycle_report,
)
from quant_studio.api.mcp_v4_tools import (
    evaluate_position_actions,
    get_position_lifecycle,
    get_risk_budget as mcp_get_risk_budget,
)
from quant_studio.jobs.sync_v4_pit_snapshots import (
    _write_pit_file_append_only,
    read_pit_alpha_history,
)


def test_risk_budget_tiers_and_hysteresis():
    r_ok = get_risk_budget(10000, 10000)
    assert r_ok["tier"] == "NORMAL"
    assert r_ok["new_probe_permission"] == "ALLOWED"
    assert r_ok["risk_multiplier"] == 1.0

    r_caution = get_risk_budget(9400, 10000)
    assert r_caution["tier"] == "CAUTION"
    assert r_caution["new_probe_permission"] == "WATCH_ONLY"
    assert r_caution["risk_multiplier"] == 0.5

    # Hysteresis: -4% from CAUTION must remain CAUTION until >= -3%
    r_hyst = get_risk_budget(9600, 10000, prev_tier="CAUTION")
    assert r_hyst["tier"] == "CAUTION"
    assert r_hyst["rule_id"] == "DD_HYSTERESIS_HOLD"

    # Recovery: -2.5% from CAUTION recovers to NORMAL
    r_rec = get_risk_budget(9750, 10000, prev_tier="CAUTION")
    assert r_rec["tier"] == "NORMAL"

    # Lockdown: <= -10%
    r_lock = get_risk_budget(8900, 10000)
    assert r_lock["tier"] == "LOCKDOWN"
    assert r_lock["new_probe_permission"] == "FORBIDDEN"
    assert r_lock["forced_trim_review"] is True


def test_lifecycle_state_transitions_and_pyramiding_iron_rule():
    # 1) Losing PROBE: never allow pyramiding
    losing = evaluate_single_position_lifecycle(
        {"ticker": "CBRS", "shares": 5, "avg_cost": 120.0, "initial_stop_loss": 100.0, "state": "PROBE"},
        current_price=111.0,
        as_of_date=date(2027, 1, 1),
    )
    assert losing["state"] == "PROBE"
    assert losing["next_triggers"]["pyramiding_allowed"] is False
    assert losing["next_triggers"]["pyramiding_max_new_risk_usd"] == 0.0

    # 2) +1.2R PROBE -> CONFIRMED, stop moves up to entry - 0.3R
    confirmed = evaluate_single_position_lifecycle(
        {"ticker": "NVDA", "shares": 10, "avg_cost": 100.0, "initial_stop_loss": 90.0, "state": "PROBE"},
        current_price=112.0,
        as_of_date=date(2027, 1, 1),
    )
    assert confirmed["state"] == "CONFIRMED"
    assert confirmed["recommended_stop_loss"] == 97.0
    assert confirmed["next_triggers"]["pyramiding_allowed"] is True
    assert confirmed["next_triggers"]["pyramiding_max_new_risk_usd"] == 60.0  # 50% of $120 profit

    # 3) +2.5R CONFIRMED -> HOLD with trailing stop
    hold = evaluate_single_position_lifecycle(
        {"ticker": "NVDA", "shares": 10, "avg_cost": 100.0, "initial_stop_loss": 90.0, "current_stop_loss": 97.0, "state": "CONFIRMED"},
        current_price=125.0,
        atr14=4.0,
        swing_low_10d=118.0,
        as_of_date=date(2027, 1, 1),
    )
    assert hold["state"] == "HOLD"
    assert hold["recommended_stop_loss"] == 118.0  # max(97, 100, 125-8=117, 118)

    # 4) Hard stop breached -> EXIT
    stopped = evaluate_single_position_lifecycle(
        {"ticker": "NVDA", "shares": 10, "avg_cost": 100.0, "initial_stop_loss": 90.0, "state": "PROBE"},
        current_price=89.5,
        as_of_date=date(2027, 1, 1),
    )
    assert stopped["state"] == "EXIT"
    assert stopped["actions"][0]["rule_id"] == "R4_HARD_STOP_BREACHED"

    # 5) Expired swing thesis -> TRIM
    expired = evaluate_single_position_lifecycle(
        {
            "ticker": "0700.HK",
            "shares": 100,
            "avg_cost": 350.0,
            "initial_stop_loss": 320.0,
            "entry_date": "2026-11-01",
            "thesis_type": "swing",
        },
        current_price=352.0,
        as_of_date=date(2027, 1, 1),
    )
    assert expired["thesis_expired"] is True
    assert expired["state"] == "TRIM"
    assert any(a["rule_id"] == "R5_THESIS_EXPIRED" for a in expired["actions"])


def test_same_chain_rotation_and_lockdown_report():
    holdings = [
        {"ticker": "NVDA", "shares": 10, "avg_cost": 120.0, "current_price": 135.0, "rs_20d_pct": 18.0, "initial_stop_loss": 110.0},
        {"ticker": "CBRS", "shares": 5, "avg_cost": 120.0, "current_price": 111.0, "rs_20d_pct": -6.0, "initial_stop_loss": 100.0},
    ]
    report = run_position_lifecycle_report(
        holdings,
        total_equity_usd=1800.0,
        high_water_mark_usd=2100.0,  # -14.29% -> LOCKDOWN
        fetch_events=False,
        as_of_date=date(2027, 1, 1),
    )
    assert report["risk_budget"]["tier"] == "LOCKDOWN"
    assert len(report["same_chain_swaps"]) == 1
    assert report["same_chain_swaps"][0]["sell_laggard"] == "CBRS"
    assert report["same_chain_swaps"][0]["rotate_to_leader"] == "NVDA"
    # Top RS leader (NVDA) is spared from forced LOCKDOWN trim while CBRS gets trimmed
    by_tk = {p["ticker"]: p for p in report["positions"]}
    assert by_tk["CBRS"]["state"] == "TRIM"
    assert by_tk["NVDA"]["state"] == "CONFIRMED"


def test_chain_lead_lag_signals_synthetic():
    idx = pd.date_range("2026-09-01", periods=80, freq="B")
    rng = np.random.default_rng(42)
    base = 100.0 + np.cumsum(rng.normal(0.0, 0.5, size=80))
    # Leader NVDA surges +15% in last 5 days
    leader_close = base.copy()
    leader_close[-5:] = leader_close[-6] * np.linspace(1.03, 1.15, 5)
    # Follower ANET stays flat (+0.2%)
    follower_close = base.copy()
    follower_close[-5:] = follower_close[-6] * 1.002

    ohlcv = {
        "NVDA": pd.DataFrame({"Close": leader_close}, index=idx),
        "ANET": pd.DataFrame({"Close": follower_close}, index=idx),
    }
    res = compute_chain_lead_lag_signals("OPTICAL_INTERCONNECT", lookback_days=5, ohlcv_override=ohlcv)
    assert res["actionable_count"] == 1
    sig = res["actionable_signals"][0]
    assert sig["leader"] == "NVDA"
    assert sig["follower"] == "ANET"
    assert sig["signal_type"] == "CATCH_UP_LONG"
    assert sig["propagation_gap_pct"] > 5.0


def test_pit_snapshot_append_only_and_derived_signals(tmp_path: Path):
    base = tmp_path / "pit_snapshots"
    for day, tgt, iv in [
        ("2027-01-01", 150.0, 0.40),
        ("2027-01-02", 155.0, 0.45),
        ("2027-01-03", 160.0, 0.50),
        ("2027-01-04", 162.0, 0.55),
        ("2027-01-05", 165.0, 0.60),
    ]:
        fp = base / "estimates_options" / f"{day}.jsonl"
        _write_pit_file_append_only(
            fp,
            [
                {
                    "snapshot_date": day,
                    "ticker": "MRVL",
                    "estimates": {"target_mean_price": tgt},
                    "options": {"atm_iv": iv},
                    "status": "ok",
                }
            ],
        )

    # Attempt overwrite of existing date must be ignored (immutable PIT)
    _write_pit_file_append_only(
        base / "estimates_options" / "2027-01-01.jsonl",
        [{"snapshot_date": "2027-01-01", "ticker": "MRVL", "estimates": {"target_mean_price": 999.0}}],
    )

    hist = read_pit_alpha_history("MRVL", base_dir=base, live_fallback=False)
    assert hist["history_days"] == 5
    assert hist["derived_signals"]["target_price_revision_pct"] == 10.0  # 150 -> 165
    assert hist["derived_signals"]["iv_percentile"] == 100.0


def test_v4_mcp_tool_wrappers():
    rb = json.loads(mcp_get_risk_budget(9300, 10000))
    assert rb["error_code"] is None
    from quant_studio import MODEL_VERSION
    assert rb["model_version"] == MODEL_VERSION
    assert rb["data"]["tier"] == "CAUTION"

    holdings_json = json.dumps([
        {"ticker": "NVDA", "shares": 5, "cost_price": 100.0, "stop_loss_price": 90.0, "current_price": 122.0, "event_days": 30}
    ])
    lc = json.loads(get_position_lifecycle(holdings_json))
    assert lc["error_code"] is None
    assert lc["coverage"] == 100.0
    assert lc["data"]["positions"][0]["entry_price"] == 100.0
    assert lc["data"]["positions"][0]["state"] == "HOLD"

    # Missing cost must fail-closed (never pretend entry_price == current_price) and unknown key must warn
    bad_json = json.dumps([
        {"ticker": "CBRS", "shares": 5, "weird_cost_key": 120.0, "current_price": 111.16, "event_days": 30}
    ])
    lc_bad = json.loads(get_position_lifecycle(bad_json))
    assert lc_bad["coverage"] == 0.0
    assert len(lc_bad["warnings"]) >= 2
    pos_bad = lc_bad["data"]["positions"][0]
    assert pos_bad["cost_missing"] is True
    assert pos_bad["entry_price"] is None
    assert pos_bad["r_multiple"] is None
    assert pos_bad["actions"][0]["rule_id"] == "R0_COST_MISSING_FAIL_CLOSED"

    acts = json.loads(evaluate_position_actions(holdings_json, total_equity_usd=2200.0, high_water_mark_usd=2200.0))
    assert acts["error_code"] is None
    assert acts["data"]["risk_budget"]["tier"] == "NORMAL"
    assert "same_chain_rs_audit" in acts["data"]


def test_chain_lead_lag_bearish_overshoot_semantics():
    idx = pd.date_range("2026-09-01", periods=80, freq="B")
    rng = np.random.default_rng(7)
    base = 100.0 + np.cumsum(rng.normal(0.0, 0.4, size=80))
    # Leader COHR drops -8%, follower AXTI drops -16% (overshot down)
    l_close = base.copy()
    l_close[-5:] = l_close[-6] * np.linspace(0.98, 0.92, 5)
    f_close = base.copy()
    f_close[-5:] = f_close[-6] * np.linspace(0.96, 0.84, 5)
    res = compute_chain_lead_lag_signals(
        "OPTICAL_INTERCONNECT",
        lookback_days=5,
        ohlcv_override={
            "COHR": pd.DataFrame({"Close": l_close}, index=idx),
            "AXTI": pd.DataFrame({"Close": f_close}, index=idx),
        },
    )
    assert "gap_formula_note" in res
    sig = res["all_signals"][0]
    assert sig["propagation_gap_pct"] > 2.5
    assert sig["gap_semantics"] == "FOLLOWER_OVERSHOT_DOWN"
    assert sig["signal_type"] != "CATCH_UP_LONG"


def test_tier_c_earnings_window_discounts_without_false_block():
    from quant_studio.analytics.v3_quality import evaluate_data_quality

    dq = evaluate_data_quality(
        "AVGO",
        fusion_score=32.0,
        conviction_pct=70.0,
        conflict_pct=20.0,
        coverage_pct=85.0,
        event_cal={
            "earnings_date": None,
            "earnings_days": None,
            "earnings_confidence": "C",
            "earnings_window": ["2027-01-03", "2027-01-09"],
            "earnings_window_overlaps_7d": True,
        },
    )
    assert dq["grade"] == "B"
    assert dq["position_multiplier"] == 0.5
    assert dq["executable"] is True
    assert dq["event_guard_triggered"] is True
    assert "earnings_date" not in dq["missing_fields"]


def test_feishu_2fa_otp_lifecycle():
    from quant_studio.ui.shared_cache import generate_feishu_otp, verify_feishu_otp

    ch = generate_feishu_otp(ttl_sec=300)
    assert len(ch["code"]) == 6 and ch["code"].isdigit()

    # Wrong code increments attempts
    ok, msg = verify_feishu_otp(ch, "000000" if ch["code"] != "000000" else "999999", now=ch["issued_at"] + 10)
    assert ok is False and "剩余 2 次" in msg

    # Correct code passes
    ok2, _ = verify_feishu_otp(ch, ch["code"], now=ch["issued_at"] + 15)
    assert ok2 is True

    # Expired code fails
    ok_exp, msg_exp = verify_feishu_otp(ch, ch["code"], now=ch["expires_at"] + 1)
    assert ok_exp is False and "过期" in msg_exp


def test_futu_readonly_snapshot_roundtrip(tmp_path: Path):
    from quant_studio.portfolio.futu_readonly_sync import (
        load_readonly_account_snapshot,
        save_readonly_account_snapshot,
    )

    fp = tmp_path / "account_readonly_snapshot.json"
    snap, reason = load_readonly_account_snapshot(fp)
    assert snap is None and "尚未同步" in reason

    save_readonly_account_snapshot(
        positions=[{"ticker": "CBRS", "shares": 5, "entry_price": 137.0}],
        cash_by_currency={"USD": 1671.0, "HKD": 0.0},
        total_equity_usd=2227.0,
        path=fp,
        sync_desk_state=False,
    )
    snap2, status2 = load_readonly_account_snapshot(fp)
    assert status2 == "ok" and snap2 is not None
    assert snap2["status"] == "VERIFIED_READONLY"
    assert snap2["positions"][0]["ticker"] == "CBRS"


def test_v5_chain_cap_and_dual_currency_reconciliation():
    from quant_studio.analytics.v4_lifecycle import run_position_lifecycle_report

    # Guard 1 (同链集中度 > 30% 触发 R8 TRIM) + Guard 4 (USD + HKD 双币种合并对账通过)
    holdings = [
        {"ticker": "NVDA", "shares": 20, "entry_price": 130.0, "stop_loss": 120.0, "current_price": 135.0, "rs_20d_pct": 12.0},
        {"ticker": "AMD", "shares": 20, "entry_price": 120.0, "stop_loss": 110.0, "current_price": 125.0, "rs_20d_pct": 2.0},
    ]
    # Holdings MV = 20*135 + 20*125 = 2700 + 2500 = 5200 USD (52% of 10000 USD equity -> breaches 30% chain cap)
    # Cash = 3800 USD + 7780 HKD / 7.78 (= 1000 USD) = 4800 USD; Total = 5200 + 4800 = 10000 USD (exact match!)
    rep = run_position_lifecycle_report(
        holdings,
        total_equity_usd=10000.0,
        high_water_mark_usd=10000.0,
        available_cash_usd=3800.0,
        available_cash_hkd=7780.0,
        hkd_per_usd=7.78,
        max_chain_weight_pct=30.0,
        fetch_events=False,
    )
    assert rep["account_reconciliation"]["consistent"] is True
    assert rep["account_reconciliation"]["total_cash_usd"] == 4800.0
    breached_chains = [c for c in rep["chain_concentration_audit"] if c["breached"]]
    assert len(breached_chains) == 1
    assert any(a.get("rule_id") == "R8_CHAIN_CONCENTRATION_CAP" for a in rep["action_queue"])


def test_send_feishu_otp_card_signature(monkeypatch):
    from quant_studio.ui import shared_cache

    captured = {}

    def _fake_send(*, title, template="blue", headline="", minimal_mode=False, webhook_url=None, secret=None, **_kwargs):
        captured.update(
            title=title,
            markdown_body=headline,
            template=template,
            minimal_mode=minimal_mode,
            webhook_url=webhook_url,
            secret=secret,
        )
        return {"code": 0, "msg": "success"}

    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://open.feishu.cn/open-apis/bot/v2/hook/test")
    monkeypatch.setenv("FEISHU_WEBHOOK_SECRET", "sec123")
    monkeypatch.setattr("quant_studio.notify.feishu.send_feishu_structured_card", _fake_send)

    ok, msg = shared_cache._send_feishu_otp_card("123456")
    assert ok is True and msg == "ok"
    assert captured["template"] == "indigo" and captured["minimal_mode"] is True
    assert "123456" in captured["markdown_body"]
    assert captured["secret"] == "sec123"


def test_scheme_b_plus_sign_conflict_boundaries():
    import math

    def _calc_conflict(dim_scores: dict[str, float], norm_w: dict[str, float]) -> float:
        raw_fusion = sum(dim_scores[k] * norm_w.get(k, 0.0) for k in dim_scores)
        weighted_var = sum(norm_w.get(k, 0.0) * ((dim_scores[k] - raw_fusion) ** 2) for k in dim_scores)
        raw_std_pct = min(100.0, (math.sqrt(max(0.0, weighted_var)) / 80.0) * 100.0)
        w_pos = sum(norm_w.get(k, 0.0) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v > 0)
        w_neg = sum(norm_w.get(k, 0.0) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v < 0)
        if w_pos > 0 and w_neg > 0:
            pos_mag = sum(norm_w.get(k, 0.0) * v for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v > 0) / w_pos
            neg_mag = sum(norm_w.get(k, 0.0) * abs(v) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v < 0) / w_neg
            intensity = min(1.0, min(pos_mag, neg_mag) / 45.0)
            sign_c = 2.0 * min(w_pos, w_neg) * intensity * 100.0
            pos_var = sum(norm_w.get(k, 0.0) * ((v - pos_mag) ** 2) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v > 0)
            neg_var = sum(norm_w.get(k, 0.0) * ((abs(v) - neg_mag) ** 2) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v < 0)
            within_pct = min(100.0, (math.sqrt(max(0.0, pos_var + neg_var)) / 80.0) * 100.0)
            return round(min(100.0, sign_c + 0.25 * within_pct), 1)
        return round(min(100.0, 0.25 * raw_std_pct), 1)

    w = {"t": 0.556, "f": 0.278, "n": 0.166}
    # 1. AAPL all-positive (+11 / +90 / +48.2): ~10.7%, NOT falsely penalized
    assert 8.0 <= _calc_conflict({"t": 11.0, "f": 90.0, "n": 48.2}, w) <= 14.0
    # 2. NVDA/MSFT (-29 / +90 / +50): >= 55%, still intercepted
    assert _calc_conflict({"t": -29.0, "f": 90.0, "n": 50.0}, w) >= 55.0
    # 3. Mild pullback (-5 / +90 / +50): ~12-16%, allowed to evaluate
    assert 10.0 <= _calc_conflict({"t": -5.0, "f": 90.0, "n": 50.0}, w) <= 18.0
    # 4. Momentum + terrible fundamentals (+90 / -90 / +90): >= 55%, intercepted
    assert _calc_conflict({"t": 90.0, "f": -90.0, "n": 90.0}, w) >= 55.0
    # 5. Tiny noise (+2 / -2 / +2): single digits
    assert _calc_conflict({"t": 2.0, "f": -2.0, "n": 2.0}, w) < 10.0


def test_v52_reconciliation_vwap_and_notional_weighted_slippage():
    from quant_studio.portfolio.reconciliation import ExecutionRecord, reconcile_executions

    # 1. 同日同向分批成交按 VWAP 合并（不覆盖丢数）
    exp = [ExecutionRecord("2027-01-02", "NVDA", "BUY", 200, 100.0, 2.0)]
    act = [
        ExecutionRecord("2027-01-02", "NVDA", "BUY", 100, 100.0, 1.0),
        ExecutionRecord("2027-01-02", "NVDA", "BUY", 100, 100.2, 1.0),
    ]
    rep_vwap = reconcile_executions(exp, act)
    assert rep_vwap.matched_count == 1
    assert rep_vwap.diffs[0].actual_shares == 200
    assert abs(rep_vwap.diffs[0].actual_price - 100.1) < 1e-6

    # 2. 金额加权滑点：$200 小单 100bps + $20,000 大单 5bps -> 约 5.94bps（不被小单绑架到 52.5bps）
    exp2 = [
        ExecutionRecord("2027-01-02", "SMALL", "BUY", 2, 100.0, 0.0, fill_id="F1"),
        ExecutionRecord("2027-01-02", "LARGE", "BUY", 200, 100.0, 0.0, fill_id="F2"),
    ]
    act2 = [
        ExecutionRecord("2027-01-02", "SMALL", "BUY", 2, 101.0, 0.0, fill_id="F1"),   # +100 bps
        ExecutionRecord("2027-01-02", "LARGE", "BUY", 200, 100.05, 0.0, fill_id="F2"), # +5 bps
    ]
    rep_nw = reconcile_executions(exp2, act2)
    assert rep_nw.matched_count == 2
    assert 5.5 <= rep_nw.avg_implementation_shortfall_bps <= 6.5


def test_v53_tracker_multicurrency_fx_fail_closed(tmp_path: Path):
    import pytest
    import pandas as pd
    from quant_studio.portfolio.tracker import HoldingItem, PaperPortfolioLedger

    class _MockMDS:
        def get_ohlcv(self, sym, period="3mo"):
            px = 100.0 if sym == "NVDA" else 77.8
            dates = pd.bdate_range("2026-10-01", periods=30)
            return pd.DataFrame({"Open": px, "High": px * 1.01, "Low": px * 0.99, "Close": px, "Volume": 1e6}, index=dates)

    ledger = PaperPortfolioLedger(storage_path=str(tmp_path / "pp.json"), data_service=_MockMDS())
    ledger.cash = 1000.0
    ledger.holdings = [
        HoldingItem(ticker="NVDA", shares=10, avg_cost=100.0),      # $1,000 USD
        HoldingItem(ticker="0700.HK", shares=100, avg_cost=77.8),   # HK$7,780 = $1,000 USD @ 7.78
    ]
    snap = ledger.evaluate(base_currency="USD", hkd_per_usd=7.78)
    assert abs(snap.total_market_value - 2000.0) < 1e-3
    assert abs(snap.total_equity - 3000.0) < 1e-3

    # Fail-closed when FX missing/invalid
    with pytest.raises(ValueError, match="Fail-Closed"):
        ledger.evaluate(base_currency="USD", hkd_per_usd=0.0)


def test_v54_oms_cash_reservation_and_sortino_finite(tmp_path: Path):
    import math
    import pandas as pd
    from quant_studio.analytics.metrics import compute_performance_metrics
    from quant_studio.execution_oms.broker_adapter import OMSPreTradeRiskConfig, PaperBrokerAdapter, PreTradeRiskGate

    # 1. Sortino 在恒定 +1% / -1% 交替收益下必须有限且准确（不再因为负收益 std=0 归零或无穷大）
    dates = pd.bdate_range("2026-01-02", periods=60)
    rets = pd.Series([0.01 if i % 2 == 0 else -0.01 for i in range(60)], index=dates)
    eq = (1.0 + rets).cumprod() * 10000.0
    m = compute_performance_metrics(eq, rets, trades=[], risk_free_rate=0.04)
    assert math.isfinite(m["sortino"]) and m["sortino"] < 0.0

    # 2. OMS 混仓调仓单：总 BUY 金额严格不超过可用现金（扣减 min_cash_buffer 与费用/汇率缓冲）
    gate = PreTradeRiskGate(OMSPreTradeRiskConfig(max_single_weight_pct=60.0, min_cash_buffer_pct=5.0))
    broker = PaperBrokerAdapter(initial_cash=10000.0, state_path=tmp_path / "oms.json", risk_gate=gate)
    orders, _ = broker.generate_rebalance_orders(
        target_weights_pct={"NVDA": 50.0, "0700.HK": 50.0},
        prices={"NVDA": 100.0, "0700.HK": 77.8},
        hkd_per_usd=7.78,
    )
    total_buy_usd = sum((o.shares * o.ref_price / 7.78 if o.ticker.endswith(".HK") else o.shares * o.ref_price) for o in orders if o.side == "BUY")
    assert total_buy_usd <= 9500.0  # 严守 5% 现金缓冲，绝不把同一笔现金花两次
