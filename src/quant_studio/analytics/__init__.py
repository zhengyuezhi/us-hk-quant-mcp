"""Analytics package (metrics, optimizer, risk)."""

from .metrics import compute_performance_metrics


def __getattr__(name: str):
    if name in ("StrategyOptimizer", "WalkForwardFold", "WalkForwardResult"):
        from . import optimizer
        return getattr(optimizer, name)
    if name == "PortfolioRiskAnalyzer":
        from .risk import PortfolioRiskAnalyzer
        return PortfolioRiskAnalyzer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "compute_performance_metrics",
    "StrategyOptimizer",
    "WalkForwardFold",
    "WalkForwardResult",
    "PortfolioRiskAnalyzer",
]
