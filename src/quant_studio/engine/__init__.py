"""Event-driven backtesting engine package."""

from .models import BacktestConfig, BacktestResult, Fill, Order, OrderSide, Position, TradeRecord


def __getattr__(name: str):
    if name == "ExecutionEngine":
        from .execution import ExecutionEngine
        return ExecutionEngine
    if name == "PortfolioLedger":
        from .portfolio import PortfolioLedger
        return PortfolioLedger
    if name == "BacktestEngine":
        from .backtester import BacktestEngine
        return BacktestEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "OrderSide",
    "Order",
    "Fill",
    "Position",
    "TradeRecord",
    "BacktestConfig",
    "BacktestResult",
    "ExecutionEngine",
    "PortfolioLedger",
    "BacktestEngine",
]
