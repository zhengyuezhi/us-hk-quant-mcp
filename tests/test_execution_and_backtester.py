import numpy as np
import pandas as pd
import pytest

from quant_studio.config.markets import get_market_rule
from quant_studio.engine.backtester import BacktestEngine
from quant_studio.engine.execution import ExecutionEngine
from quant_studio.engine.models import BacktestConfig, Order, OrderSide, Position
from quant_studio.strategies.base import BaseStrategy


class _OneShotBuyHoldStrategy(BaseStrategy):
    name = "oneshot_test"
    display_name = "OneShot Test"

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.copy()

    def on_bar(self, idx: int, data: pd.DataFrame, position: Position) -> Order | None:
        # 第 2 根 K 线收盘触发买入，必须严格在第 3 根 K 线开盘成交
        if idx == 2 and not position.is_open:
            return Order(side=OrderSide.BUY, reason="test buy on bar 2 close")
        if idx == 6 and position.is_open:
            return Order(side=OrderSide.SELL, reason="test sell on bar 6 close")
        return None


def _make_ohlcv(n: int = 15) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=n)
    base = np.linspace(100.0, 114.0, n)
    return pd.DataFrame(
        {
            "Open": base,
            "High": base + 1.5,
            "Low": base - 1.0,
            "Close": base + 0.5,
            "Volume": np.full(n, 1_000_000.0),
        },
        index=dates,
    )


def test_backtester_strict_t_plus_1_open_execution() -> None:
    df = _make_ohlcv(15)
    cfg = BacktestConfig(initial_capital=100_000.0, commission_rate=0.0, slippage_rate=0.001, stop_loss_pct=0.0)
    res = BacktestEngine().run(df, "AAPL", _OneShotBuyHoldStrategy(), config=cfg)

    assert len(res.trades) == 1
    trade = res.trades[0]
    # 信号在 idx=2 收盘发出 -> 必须在 idx=3 开盘价 + 滑点成交
    assert trade.entry_date == df.index[3].strftime("%Y-%m-%d")
    assert trade.entry_price == pytest.approx(df["Open"].iloc[3] * 1.001, rel=1e-4)
    # 卖出在 idx=6 收盘发出 -> 必须在 idx=7 开盘价 - 滑点成交
    assert trade.exit_date == df.index[7].strftime("%Y-%m-%d")
    assert trade.exit_price == pytest.approx(df["Open"].iloc[7] * 0.999, rel=1e-4)


def test_hk_lot_size_and_stamp_duty_applied() -> None:
    rule = get_market_rule("0700.HK")
    cfg = BacktestConfig(initial_capital=50_000.0, enforce_lot_size=True, enable_stamp_duty=True)
    executor = ExecutionEngine(rule=rule, config=cfg)

    pos = Position()
    order = Order(side=OrderSide.BUY, target_weight=1.0, reason="hk lot test")
    fill = executor.execute_order_at_open(
        dt=pd.Timestamp("2025-01-06"),
        open_price=380.0,
        order=order,
        cash=50_000.0,
        position=pos,
    )
    assert fill is not None
    assert fill.shares % 100 == 0
    assert fill.shares == 100
    assert fill.stamp_duty == pytest.approx(fill.shares * fill.price * 0.001)


def test_trailing_stop_causal_no_intrabar_high_before_low_phantom_stop() -> None:
    """日线无法确定当日先高后低还是先低后高：未击穿昨日峰值止损线时，不得因当日冲高而触发幽灵止损。"""
    rule = get_market_rule("NVDA")
    cfg = BacktestConfig(stop_loss_pct=0.05, slippage_rate=0.0, commission_rate=0.0)
    executor = ExecutionEngine(rule=rule, config=cfg)

    pos = Position(shares=100, entry_price=100.0, peak_price=100.0)
    # 昨日止损线 = 95.0；当日 Low=96.0 未破 95.0，但 High=110.0（若先更新 peak=110 则新止损线=104.5 会误判止损）
    fill = executor.check_intraday_trailing_stop(
        dt=pd.Timestamp("2025-01-07"),
        open_price=100.0,
        high_price=110.0,
        low_price=96.0,
        position=pos,
    )
    assert fill is None
    assert pos.peak_price == pytest.approx(110.0)

    # 次日基于昨日已确认的 peak=110（止损线 104.5），若开盘跳空到 101.0，必须按更真实的开盘价 101.0 止损
    gap_fill = executor.check_intraday_trailing_stop(
        dt=pd.Timestamp("2025-01-08"),
        open_price=101.0,
        high_price=103.0,
        low_price=100.0,
        position=pos,
    )
    assert gap_fill is not None
    assert gap_fill.price == pytest.approx(101.0)
