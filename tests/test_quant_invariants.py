import numpy as np
import pandas as pd
import pytest

from quant_studio.analytics.hmm_regime import GaussianHMMRegime
from quant_studio.analytics.hrp import compute_hrp_weights
from quant_studio.analytics.institutional_sizing import compute_psr_dsr
from quant_studio.analytics.oos_validator import _compute_point_in_time_features
from quant_studio.portfolio.pretrade_risk import run_historical_stress_tests, simulate_pretrade_impact


def _synthetic_ohlcv(n: int = 360, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    rets = rng.normal(0.0005, 0.015, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, 0.002, size=n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.005, 0.003, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.005, 0.003, size=n)))
    vol = rng.integers(500_000, 3_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )


def test_oos_point_in_time_features_strictly_causal() -> None:
    """扰动未来 K 线后，历史任意时点的 signal_score 与 mid_long_score 必须完全不变（零前视泄漏）。"""
    df_orig = _synthetic_ohlcv(320, seed=7)
    cutoff = 250

    df_perturbed = df_orig.copy()
    df_perturbed.iloc[cutoff:, df_perturbed.columns.get_loc("Close")] *= 2.5
    df_perturbed.iloc[cutoff:, df_perturbed.columns.get_loc("High")] *= 2.6
    df_perturbed.iloc[cutoff:, df_perturbed.columns.get_loc("Low")] *= 2.4
    df_perturbed.iloc[cutoff:, df_perturbed.columns.get_loc("Volume")] *= 10.0

    f_orig = _compute_point_in_time_features(df_orig)
    f_pert = _compute_point_in_time_features(df_perturbed)

    pd.testing.assert_series_equal(
        f_orig["signal_score"].iloc[:cutoff],
        f_pert["signal_score"].iloc[:cutoff],
        check_exact=True,
    )
    pd.testing.assert_series_equal(
        f_orig["mid_long_score"].iloc[:cutoff],
        f_pert["mid_long_score"].iloc[:cutoff],
        check_exact=True,
    )


def test_hmm_expanding_mode_strictly_causal() -> None:
    """HMM expanding 模式下，修改未来行情不得改变历史区间的状态概率与仓位系数。"""
    df_orig = _synthetic_ohlcv(340, seed=11)
    cutoff_idx = 300
    cutoff_date = df_orig.index[cutoff_idx - 1]

    df_perturbed = df_orig.copy()
    df_perturbed.iloc[cutoff_idx:, df_perturbed.columns.get_loc("Close")] *= 0.4

    hmm = GaussianHMMRegime(min_train_days=200, refit_every=21)
    res_orig = hmm.fit_predict_from_df(df_orig, symbol="TEST", causal_mode="expanding")
    res_pert = hmm.fit_predict_from_df(df_perturbed, symbol="TEST", causal_mode="expanding")

    h_orig = res_orig.history_df.loc[:cutoff_date]
    h_pert = res_pert.history_df.loc[:cutoff_date]
    assert len(h_orig) > 50
    pd.testing.assert_frame_equal(h_orig, h_pert, check_exact=True)


def test_hrp_weights_penalize_correlated_cluster() -> None:
    """HRP 权重和必须为 1 且非负，并给高度相关的抱团板块分配显著低于等权的权重。"""
    rng = np.random.default_rng(123)
    n = 300
    factor = rng.normal(0.0, 0.02, size=n)
    rets = pd.DataFrame(
        {
            "TECH_A": factor + rng.normal(0.0, 0.004, size=n),
            "TECH_B": factor + rng.normal(0.0, 0.004, size=n),
            "TECH_C": factor + rng.normal(0.0, 0.004, size=n),
            "DEFENSIVE": rng.normal(0.0, 0.02, size=n),
        }
    )
    w = compute_hrp_weights(rets)
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert (w > 0).all()
    # 3 只高度抱团科技股合计权重应低于等权 0.75，且 HRP 组合方差应严格低于等权组合方差
    assert w["DEFENSIVE"] > 0.25
    assert (w["TECH_A"] + w["TECH_B"] + w["TECH_C"]) < 0.75
    cov = rets.cov().to_numpy()
    w_hrp_arr = w.to_numpy()
    w_eq_arr = np.full(len(w), 1.0 / len(w))
    assert float(w_hrp_arr @ cov @ w_hrp_arr) < float(w_eq_arr @ cov @ w_eq_arr)


def test_psr_dsr_multiple_testing_penalty() -> None:
    """试参次数 n_trials 越多，扣除多重检验偏差后的 DSR 必须严格下降。"""
    rng = np.random.default_rng(99)
    daily_ret = pd.Series(rng.normal(0.0012, 0.01, size=252))

    r1 = compute_psr_dsr(daily_ret, n_trials=1)
    r50 = compute_psr_dsr(daily_ret, n_trials=50)

    assert r1.ann_sharpe > 1.0
    assert r1.psr_pct == r1.dsr_pct
    assert r50.dsr_pct < r1.dsr_pct
    assert r1.min_trl_years is not None and r1.min_trl_years > 0


def test_pretrade_risk_correlation_alert_and_stress_tests() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=120)
    base = rng.normal(0.0, 0.02, size=120)
    returns_df = pd.DataFrame(
        {
            "NVDA": base,
            "AMD": base * 0.95 + rng.normal(0.0, 0.003, size=120),
        },
        index=dates,
    )
    bench = pd.Series(base * 0.6, index=dates)

    rep = simulate_pretrade_impact(
        returns_df=returns_df,
        existing_notionals_usd={"NVDA": 50_000.0},
        candidate_ticker="AMD",
        candidate_notional_usd=20_000.0,
        bench_ret=bench,
    )
    assert rep.max_corr_with_existing >= 0.80
    assert "高度抱团风险" in rep.verdict

    stresses = run_historical_stress_tests(
        notionals_usd={"NVDA": 50_000.0, "0700.HK": 30_000.0},
        betas_by_ticker={"NVDA": 1.4, "0700.HK": 1.1},
    )
    assert len(stresses) == 4
    assert all(s.estimated_pnl_usd < 0 for s in stresses)
