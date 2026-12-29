import pandas as pd
from quant_studio.engine.models import Order, OrderSide, Position
from quant_studio.indicators.technical import sma
from .base import BaseStrategy, StrategyRegistry


@StrategyRegistry.register
class MACrossStrategy(BaseStrategy):
    name = "ma_cross"
    display_name = "双均线趋势跟踪 (MA Cross)"
    default_params = {"fast_ma": 20, "slow_ma": 60}

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ind_fast"] = sma(out["Close"], int(self.params["fast_ma"]))
        out["ind_slow"] = sma(out["Close"], int(self.params["slow_ma"]))
        return out

    def on_bar(self, idx: int, data: pd.DataFrame, position: Position) -> Order | None:
        row = data.iloc[idx]
        if pd.isna(row["ind_fast"]) or pd.isna(row["ind_slow"]):
            return None
        if not position.is_open and row["ind_fast"] > row["ind_slow"]:
            return Order(side=OrderSide.BUY, reason="均线金叉")
        if position.is_open and row["ind_fast"] < row["ind_slow"]:
            return Order(side=OrderSide.SELL, reason="均线死叉")
        return None
