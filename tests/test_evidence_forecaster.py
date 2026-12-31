import asyncio
import numpy as np
import pandas as pd
import pytest

from quant_studio.analytics.evidence_forecaster import (
    EvidenceBasedForecaster,
    FEATURE_COLS,
    StrategyForecastReport,
    build_causal_forecast_features,
    compute_beginner_action_plan,
    compute_roc_auc,
    compute_triple_barrier_labels,
)


def _synth_ohlcv(n: int = 320, drift: float = 0.0005, vol: float = 0.015, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    rets = rng.normal(drift, vol, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.005, 0.002, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.005, 0.002, size=n)))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": np.full(n, 1_000_000.0)},
        index=dates,
    )


def test_forecast_features_strictly_causal() -> None:
    """扰动未来 K 线，历史特征（残差动量、低波、趋势、回踩、大盘环境）必须比特级一致。"""
    s = _synth_ohlcv(280, seed=1)
    b = _synth_ohlcv(280, seed=2)
    cutoff = 220

    s_pert = s.copy()
    s_pert.iloc[cutoff:, s_pert.columns.get_loc("Close")] *= 2.5
    b_pert = b.copy()
    b_pert.iloc[cutoff:, b_pert.columns.get_loc("Close")] *= 0.5

    f_orig = build_causal_forecast_features(s, b)
    f_pert = build_causal_forecast_features(s_pert, b_pert)

    pd.testing.assert_frame_equal(f_orig[FEATURE_COLS].iloc[:cutoff], f_pert[FEATURE_COLS].iloc[:cutoff], check_exact=True)


def test_triple_barrier_pessimistic_same_bar_stop() -> None:
    dates = pd.bdate_range("2025-01-02", periods=25)
    df = pd.DataFrame(
        {
            "Open": np.full(25, 100.0),
            "High": np.full(25, 101.0),
            "Low": np.full(25, 99.0),
            "Close": np.full(25, 100.0),
            "atr14": np.full(25, 2.0),
        },
        index=dates,
    )
    # 第 1 根未来 K 线同时触及止盈 (+4 -> 104) 与止损 (-3 -> 97)，必须悲观判为止损 (0.0)
    df.iloc[1, df.columns.get_loc("High")] = 105.0
    df.iloc[1, df.columns.get_loc("Low")] = 96.0
    tb = compute_triple_barrier_labels(df, horizon_days=10, tp_atr_mult=2.0, sl_atr_mult=1.5)
    assert tb["tb_label"].iloc[0] == 0.0
    assert tb["tb_ret"].iloc[0] == pytest.approx(-0.03)


def test_evidence_forecaster_end_to_end_and_mcp_registration() -> None:
    bench = _synth_ohlcv(340, drift=0.0003, vol=0.01, seed=10)
    stock_map = {
        f"STK{i}": _synth_ohlcv(340, drift=-0.0003 + 0.0002 * i, vol=0.014, seed=20 + i)
        for i in range(6)
    }
    fc = EvidenceBasedForecaster(horizon_days=20, tp_atr_mult=2.0, sl_atr_mult=1.5)
    rep = fc.forecast_from_frames("STK5", stock_map, bench, benchmark_symbol="SPY")

    assert 0.0 <= rep.win_prob_pct <= 100.0
    assert rep.stop_loss_price < rep.last_price < rep.take_profit_price
    assert rep.p10_price <= rep.p50_price <= rep.p90_price
    assert len(rep.supporting_evidence) + len(rep.risk_evidence) > 0
    assert compute_roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9])) == 1.0

    from quant_studio.api.mcp_server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert "forecast_stock_with_evidence" in names
    assert len(names) >= 20


def test_beginner_action_plan_lot_sizing_and_holding_coach() -> None:
    # 1. 港股必须按 100 股一手取整，且最坏亏损不得超过预算 * max_loss_pct
    hk_rep = StrategyForecastReport(
        ticker="0700.HK", benchmark="^HSI", as_of_date="2026-12-30", last_price=400.0,
        horizon_days=20, tp_atr_mult=2.0, sl_atr_mult=1.5, win_prob_pct=62.0,
        expected_return_20d_pct=6.0, expected_value_r=0.45, stop_loss_price=380.0,
        take_profit_price=430.0, p10_price=370.0, p50_price=420.0, p90_price=460.0,
        action="🟢 高胜率可建仓", suggested_risk_scale=0.80,
    )
    p_hk = compute_beginner_action_plan(hk_rep, budget=200_000.0, max_loss_pct_of_budget=0.02)
    assert p_hk["recommended_shares"] % 100 == 0
    assert p_hk["recommended_shares"] == 200
    assert p_hk["max_loss_cash"] <= 200_000.0 * 0.02 + 1e-6
    assert p_hk["tp2_profit_cash"] > p_hk["tp1_profit_cash"] > 0

    # 2. 已深套且模型看空时，必须严禁盲目补仓且推荐买入 0 股
    bear_rep = StrategyForecastReport(
        ticker="NVDA", benchmark="SPY", as_of_date="2026-12-30", last_price=100.0,
        horizon_days=20, tp_atr_mult=2.0, sl_atr_mult=1.5, win_prob_pct=42.0,
        expected_return_20d_pct=-2.0, expected_value_r=-0.02, stop_loss_price=92.0,
        take_profit_price=110.0, p10_price=88.0, p50_price=98.0, p90_price=108.0,
        action="🔴 建议观望", suggested_risk_scale=0.0,
    )
    p_loss = compute_beginner_action_plan(bear_rep, budget=10_000.0, already_holding=True, avg_cost=125.0)
    assert p_loss["recommended_shares"] == 0
    assert "严禁盲目补仓" in p_loss["headline"]


def test_beginner_feishu_section_renders_weather_and_buylist(tmp_path) -> None:
    import json
    from types import SimpleNamespace
    from quant_studio.jobs.daily_feishu_brief import build_beginner_feishu_section

    snap_file = tmp_path / "snap.json"
    snap_file.write_text(
        json.dumps({"combined_target_weights_pct": {"NVDA": 15.0, "0700.HK": 12.0}}),
        encoding="utf-8",
    )
    fake_reports = [
        SimpleNamespace(
            ticker="NVDA", last_price=140.0, fusion_score=42.0,
            hard_veto=False, take_profit_2r=155.0, stop_loss=130.0,
        )
    ]
    lines = build_beginner_feishu_section(0.85, fake_reports, snapshot_path=snap_file)
    joined = "\n".join(lines)
    assert "大盘晴天" in joined
    assert "NVDA" in joined
    assert "0700.HK" in joined
    assert "止损" in joined
