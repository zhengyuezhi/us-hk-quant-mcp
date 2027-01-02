import asyncio
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from quant_studio.analytics.cross_sectional_alpha import run_market_split_dual_factor_rotation
from quant_studio.data.base import DataProvider, StockSnapshot
from quant_studio.data.provider_registry import MarketDataProviderRouter
from quant_studio.execution_oms import (
    ForwardPaperTracker,
    OMSOrder,
    OMSPreTradeRiskConfig,
    PaperBrokerAdapter,
    PreTradeRiskGate,
)


class _BrokenProvider(DataProvider):
    def fetch_ohlcv(self, ticker, start=None, end=None, period="5y"):
        raise RuntimeError("429 rate limited")

    def fetch_snapshot(self, ticker):
        raise RuntimeError("429 rate limited")


class _HealthyDummyProvider(DataProvider):
    def fetch_ohlcv(self, ticker, start=None, end=None, period="5y"):
        idx = pd.bdate_range("2025-01-02", periods=5)
        return pd.DataFrame(
            {"Open": 100.0, "High": 102.0, "Low": 99.0, "Close": 101.0, "Volume": 1000.0},
            index=idx,
        )

    def fetch_snapshot(self, ticker):
        return StockSnapshot(ticker=ticker, name=ticker, currency="USD", current_price=101.0)


def test_provider_router_failover_gracefully() -> None:
    router = MarketDataProviderRouter(
        providers=[("broken_primary", _BrokenProvider()), ("dummy_fallback", _HealthyDummyProvider())]
    )
    df = router.fetch_ohlcv("NVDA")
    assert len(df) == 5
    assert router.last_used_provider == "dummy_fallback"

    snap = router.fetch_snapshot("NVDA")
    assert snap.current_price == 101.0


def test_oms_pretrade_risk_gate_and_paper_broker_lifecycle(tmp_path: Path) -> None:
    gate = PreTradeRiskGate(
        OMSPreTradeRiskConfig(
            max_single_weight_pct=20.0,
            max_sector_weight_pct=30.0,
            min_cash_buffer_pct=5.0,
            enforce_hk_lot_size=True,
        )
    )
    # 1. 权重风控截断（单票 45% -> 20%；同板块合计 40% -> 30%）
    clean_w, warns = gate.audit_and_sanitize_weights(
        {"NVDA": 45.0, "AMD": 20.0, "0700.HK": 20.0},
        sector_map={"NVDA": "SEMI", "AMD": "SEMI", "0700.HK": "HK_TECH"},
    )
    assert clean_w["NVDA"] <= 20.0
    assert clean_w["NVDA"] + clean_w["AMD"] <= 30.0 + 1e-6
    assert len(warns) >= 2

    # 2. 港股非整手下单必须直接拒绝
    bad_hk = gate.validate_order(OMSOrder(ticker="0700.HK", side="BUY", shares=50, ref_price=400.0))
    assert bad_hk.status == "REJECTED"

    # 3. 模拟盘真实建仓 + 持久化 + 卖出闭环
    state_file = tmp_path / "paper_broker.json"
    broker = PaperBrokerAdapter(state_path=state_file, initial_cash=200_000.0, risk_gate=gate)
    orders, _ = broker.generate_rebalance_orders(
        {"NVDA": 20.0, "0700.HK": 20.0},
        prices={"NVDA": 100.0, "0700.HK": 350.0},
    )
    assert len(orders) == 2
    fills = broker.submit_orders(orders, dry_run=False)
    assert len(fills) == 2
    assert state_file.exists()

    # 重新加载持久化状态验证港股按 100 股一手成交且现金准确扣减
    reloaded = PaperBrokerAdapter(state_path=state_file, initial_cash=200_000.0, risk_gate=gate)
    st = reloaded.get_account_state()
    assert st.positions["0700.HK"] % 100 == 0
    # $200,000 USD * 20% = $40,000 USD = HK$311,200 (@7.78) / HK$350 -> 800 股（8 手）
    assert st.positions["0700.HK"] == 800
    assert st.cash < 200_000.0


def test_forward_paper_tracker_tier2_readiness_gate(tmp_path: Path) -> None:
    tracker = ForwardPaperTracker(tmp_path / "fwd.jsonl", required_days=5, max_slippage_bps=15.0)
    for d in range(1, 4):
        tracker.record_snapshot(100_000 + d * 500, 100_000 + d * 200, avg_slippage_bps=8.0, snap_date=f"2026-12-0{d}")
    r_mid = tracker.evaluate_readiness()
    assert r_mid.tier2_passed is False
    assert r_mid.trading_days_tracked == 3

    for d in range(4, 6):
        tracker.record_snapshot(100_000 + d * 500, 100_000 + d * 200, avg_slippage_bps=9.0, snap_date=f"2026-12-0{d}")
    r_pass = tracker.evaluate_readiness()
    assert r_pass.tier2_passed is True
    assert r_pass.forward_active_return_pct > 0


def test_dual_sleeve_anti_whipsaw_rotation_and_22_mcp_tools() -> None:
    rng = np.random.default_rng(77)
    dates = pd.bdate_range("2024-01-02", periods=260)
    bench = pd.Series(rng.normal(0.0003, 0.01, size=260), index=dates)
    panel = {}
    for k in range(6):
        r = bench * (0.6 + 0.15 * k) + rng.normal(0.0002 * k, 0.01, size=260)
        c = 100.0 * np.cumprod(1.0 + r)
        panel[f"US{k}"] = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6}, index=dates)

    res = run_market_split_dual_factor_rotation(panel, bench, defensive_sleeve_weight=0.30, top_k=3, keep_k=5, oos_days=100)
    assert "cagr_pct" in res["strategy_metrics"]
    assert abs(sum(res["latest_weights"].values()) - 100.0) < 1.0

    from quant_studio.api.mcp_server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert "generate_rebalance_orders_oms" in names
    assert "get_tier2_forward_readiness_audit" in names
    assert "get_daily_market_review" in names
    assert len(names) >= 23


def test_daily_market_review_engine_generates_all_bento_sections() -> None:
    from quant_studio.analytics.daily_review_engine import build_daily_market_review

    rng = np.random.default_rng(12)
    dates = pd.bdate_range("2026-06-01", periods=60)
    ohlcv_map = {}
    for tk, drift in [
        ("NVDA", 0.004), ("AVGO", 0.003), ("AAPL", 0.002), ("MSFT", 0.001),
        ("0700.HK", 0.002), ("9988.HK", -0.002), ("0005.HK", 0.001), ("0939.HK", -0.003),
    ]:
        c = 100.0 * np.cumprod(1.0 + rng.normal(drift, 0.015, size=60))
        ohlcv_map[tk] = pd.DataFrame(
            {"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": np.full(60, 1e6)},
            index=dates,
        )
    idx_map = {
        "SPY": ohlcv_map["AAPL"].copy(),
        "QQQ": ohlcv_map["NVDA"].copy(),
        "^HSI": ohlcv_map["0700.HK"].copy(),
    }
    rev = build_daily_market_review(ohlcv_map, idx_map)
    assert rev["one_line_summary"]
    assert rev["breadth"]["total"] == 8
    assert len(rev["theme_cards"]) >= 4
    assert len(rev["next_day_watch"]) == 3
    assert len(rev["falsification_triggers"]) == 3
    assert rev["risk_level"] in ("低", "中", "中高")
