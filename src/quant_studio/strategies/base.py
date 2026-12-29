from abc import ABC, abstractmethod
from typing import Any
import pandas as pd
from quant_studio.engine.models import Order, Position


class BaseStrategy(ABC):
    """
    策略抽象基类：
    - prepare_indicators 仅允许使用因果（历史）滚动计算，严禁 shift(-n) 或全样本标准化
    - on_bar 仅在当日收盘后被调用，返回的 Order 将严格在次日开盘价撮合
    """
    name: str = "base"
    display_name: str = "Base Strategy"
    default_params: dict[str, Any] = {}

    def __init__(self, params: dict[str, Any] | None = None):
        merged = dict(self.default_params)
        if params:
            merged.update(params)
        self.params = merged

    @abstractmethod
    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """在历史 OHLCV 上计算策略所需因果指标。"""

    @abstractmethod
    def on_bar(self, idx: int, data: pd.DataFrame, position: Position) -> Order | None:
        """根据第 idx 日收盘状态生成明日开盘指令。"""


class StrategyRegistry:
    """插件化策略注册表，新增策略只需装饰 @StrategyRegistry.register。"""
    _registry: dict[str, type[BaseStrategy]] = {}

    @classmethod
    def register(cls, strategy_cls: type[BaseStrategy]) -> type[BaseStrategy]:
        cls._registry[strategy_cls.name] = strategy_cls
        return strategy_cls

    @classmethod
    def create(cls, name: str, params: dict[str, Any] | None = None) -> BaseStrategy:
        if name not in cls._registry:
            raise ValueError(f"未注册的策略 '{name}'，可用策略: {list(cls._registry.keys())}")
        return cls._registry[name](params=params)

    @classmethod
    def list_strategies(cls) -> dict[str, dict[str, Any]]:
        return {
            k: {"display_name": v.display_name, "default_params": v.default_params}
            for k, v in cls._registry.items()
        }
