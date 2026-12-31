from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from quant_studio.analytics.cross_sectional_alpha import (
    audit_subfactors_monotonicity,
    build_causal_icir_composite,
)
from quant_studio.analytics.hrp import (
    apply_sector_caps,
    compute_hrp_weights,
    compute_vol_target_leverage,
)
from quant_studio.analytics.metrics import compute_performance_metrics
from quant_studio.config.markets import get_market_rule
from quant_studio.data.pit_store import (
    PITSnapshotStore,
    PointInTimeUniverse,
    UniverseMemberInterval,
)
from quant_studio.data.validator import OHLCVValidator
from quant_studio.engine.execution import ExecutionEngine
from quant_studio.engine.models import BacktestConfig, Order, OrderSide, Position
from quant_studio.portfolio.reconciliation import ExecutionRecord, reconcile_executions


def _make_panel(n_days: int = 280, n_stocks: int = 12, seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    panel: dict[str, pd.DataFrame] = {}
    for k in range(n_stocks):
        # 故意构造不同漂移率，检验动量因子的截面排序识别能力
        drift = -0.0005 + 0.0002 * k
        vol = 0.012 + 0.001 * (k % 4)
        rets = rng.normal(drift, vol, size=n_days)
        close = 100.0 * np.cumprod(1.0 + rets)
        panel[f"STK{k:02d}"] = pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(n_days, 1_000_000.0),
            },
            index=dates,
        )
    return panel


def test_cross_sectional_icir_composite_strictly_causal() -> None:
    """扰动未来行情不得改变历史任意时点的 ICIR 合成 Alpha 与权重（零前视泄漏）。"""
    panel = _make_panel(n_days=260, n_stocks=10, seed=101)
    cutoff = 200

    pert = {}
    for tk, df in panel.items():
        d2 = df.copy()
        d2.iloc[cutoff:, d2.columns.get_loc("Close")] *= 3.0
        pert[tk] = d2

    comp_orig, w_orig = build_causal_icir_composite(panel, forward_days=20, ic_window=40)
    comp_pert, w_pert = build_causal_icir_composite(pert, forward_days=20, ic_window=40)

    pd.testing.assert_frame_equal(comp_orig.iloc[:cutoff], comp_pert.iloc[:cutoff], check_exact=True)
    pd.testing.assert_frame_equal(w_orig.iloc[:cutoff], w_pert.iloc[:cutoff], check_exact=True)

    audits = audit_subfactors_monotonicity(panel, forward_days=20, n_quantiles=5)
    assert "mom_120_skip5" in audits
    assert audits["mom_120_skip5"].rank_ic_mean > 0


def test_metrics_active_return_ir_alpha_beta() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=252)
    bench = pd.Series(rng.normal(0.0004, 0.01, size=252), index=dates)
    strat = bench + 0.0005  # 稳定跑赢基准每天 5bps
    eq = 100_000.0 * (1.0 + strat).cumprod()

    m = compute_performance_metrics(eq, strat, trades=[], benchmark_ret=bench)
    assert m["active_return_ann_pct"] > 10.0
    assert m["beta"] == pytest.approx(1.0, abs=0.05)
    assert m["alpha_ann_pct"] > 10.0


def test_pit_snapshot_store_and_universe_no_lookahead(tmp_path: Path) -> None:
    store = PITSnapshotStore(tmp_path / "pit.jsonl")
    store.append("700", "fundamentals", {"pe": 15.0}, effective_date="2025-03-31", published_at="2025-05-15")
    store.append("0700.HK", "fundamentals", {"pe": 18.0}, effective_date="2025-06-30", published_at="2025-08-15")

    assert store.get_as_of("0700.HK", "fundamentals", "2025-05-14") is None
    r1 = store.get_as_of("700", "fundamentals", "2025-06-01")
    assert r1 is not None and r1.payload["pe"] == 15.0
    r2 = store.get_as_of("0700.HK", "fundamentals", "2025-09-01")
    assert r2 is not None and r2.payload["pe"] == 18.0

    uni = PointInTimeUniverse(
        [
            UniverseMemberInterval("NVDA", "2020-01-01", None, "active"),
            UniverseMemberInterval("DELIST", "2020-01-01", "2023-06-30", "delisted"),
            UniverseMemberInterval("ARM", "2023-09-15", None, "active"),
        ]
    )
    assert uni.members_as_of("2022-01-01") == ["NVDA", "DELIST"]
    assert uni.members_as_of("2024-01-01") == ["NVDA", "ARM"]


def test_ohlcv_validator_repairs_open_close_bounds() -> None:
    dates = pd.bdate_range("2025-01-02", periods=3)
    df = pd.DataFrame(
        {
            "Open": [100.0, 108.0, 102.0],
            "High": [105.0, 104.0, 106.0],  # 第 2 行 High < Open
            "Low": [98.0, 103.0, 99.0],     # 第 2 行 Low > Close
            "Close": [102.0, 101.0, 104.0],
            "Volume": [1000, 1000, 1000],
        },
        index=dates,
    )
    clean, rep = OHLCVValidator.validate_and_clean(df, "TEST")
    assert (clean["High"] >= clean[["Open", "Close"]].max(axis=1)).all()
    assert (clean["Low"] <= clean[["Open", "Close"]].min(axis=1)).all()
    assert any("inconsistent OHLC bounds" in w for w in rep.warnings)


def test_execution_adv_cap_and_square_root_market_impact() -> None:
    rule = get_market_rule("NVDA")
    cfg = BacktestConfig(
        initial_capital=1_000_000.0,
        commission_rate=0.0,
        slippage_rate=0.0005,
        impact_coeff=0.20,
        max_adv_participation=0.05,
    )
    exe = ExecutionEngine(rule=rule, config=cfg)

    fill = exe.execute_order_at_open(
        dt=pd.Timestamp("2025-01-06"),
        open_price=100.0,
        order=Order(side=OrderSide.BUY, target_weight=1.0),
        cash=1_000_000.0,
        position=Position(),
        adv_shares=20_000.0,  # 5% ADV 上限 = 1,000 股（远小于 1M 资金可买的 10,000 股）
        daily_vol=0.03,
    )
    assert fill is not None
    assert fill.shares == 1000
    # 有效滑点必须严格大于基础滑点 0.0005
    assert fill.price > 100.0 * 1.0005


def test_dendrogram_herc_fixes_correlated_cluster_symmetry_and_sector_caps() -> None:
    """树状分叉 HERC 下，3 只完全对称的抱团科技股应拿到相近权重，独立防御资产拿到显著更高权重。"""
    rng = np.random.default_rng(123)
    n = 300
    factor = rng.normal(0.0, 0.02, size=n)
    rets = pd.DataFrame(
        {
            "TECH_A": factor + rng.normal(0.0, 0.003, size=n),
            "TECH_B": factor + rng.normal(0.0, 0.003, size=n),
            "TECH_C": factor + rng.normal(0.0, 0.003, size=n),
            "DEFENSIVE": rng.normal(0.0, 0.02, size=n),
        }
    )
    w = compute_hrp_weights(rets, split_mode="dendrogram")
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    # 树状分叉把 [TECH_A, TECH_B, TECH_C] 放同一子树、[DEFENSIVE] 放另一子树 -> DEFENSIVE 权重应显著高于任意一只科技股
    assert w["DEFENSIVE"] > 0.40
    assert w["DEFENSIVE"] > max(w["TECH_A"], w["TECH_B"], w["TECH_C"])

    # 单票上限测试（保证单票权重绝不超过 0.30）
    w_single = compute_hrp_weights(rets, split_mode="dendrogram", max_single_weight=0.30)
    assert float(w_single.max()) <= 0.30 + 1e-6
    assert w_single.sum() == pytest.approx(1.0, abs=1e-9)

    # 行业上限测试
    w_capped = apply_sector_caps(
        pd.Series({"NVDA": 0.40, "AMD": 0.30, "AAPL": 0.15, "JNJ": 0.15}),
        sector_map={"NVDA": "SEMI", "AMD": "SEMI", "AAPL": "TECH", "JNJ": "HEALTH"},
        max_sector_weight=0.40,
    )
    assert w_capped["NVDA"] + w_capped["AMD"] <= 0.40 + 1e-6
    assert w_capped.sum() == pytest.approx(1.0, abs=1e-9)

    # 动态波动率目标测试：高波降杠杆、低波满仓
    high_vol_rets = pd.Series(rng.normal(0.0, 0.025, size=30))  # ~40% 年化波
    lev = compute_vol_target_leverage(high_vol_rets, target_ann_vol=0.14)
    assert 0.25 <= lev < 0.60


def test_reconciliation_implementation_shortfall_and_missing_fill() -> None:
    expected = [
        ExecutionRecord("2025-01-06", "NVDA", "BUY", 100, 100.0, 5.0),
        ExecutionRecord("2025-01-07", "0700.HK", "SELL", 200, 400.0, 80.0),
    ]
    actual = [
        ExecutionRecord("2025-01-06", "NVDA", "BUY", 100, 100.10, 5.0),  # +10 bps 滑点
        ExecutionRecord("2025-01-07", "700", "SELL", 200, 399.60, 85.0),  # +10 bps 滑点
    ]
    rep = reconcile_executions(expected, actual, alert_bps=15.0)
    assert rep.matched_count == 2
    assert rep.missing_actual_count == 0
    assert rep.avg_implementation_shortfall_bps == pytest.approx(10.0, abs=0.2)
    assert "对账通过" in rep.verdict


def test_mcp_server_registers_dual_factor_rotation_tool() -> None:
    import asyncio
    from quant_studio.api.mcp_server import mcp

    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    assert "run_institutional_dual_factor_rotation" in names
    assert len(names) >= 19
