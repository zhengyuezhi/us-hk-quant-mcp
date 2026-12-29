import pandas as pd
from quant_studio.engine.models import Order, OrderSide, Position
from quant_studio.indicators.technical import supertrend
from .base import BaseStrategy, StrategyRegistry


@StrategyRegistry.register
class SupertrendStrategy(BaseStrategy):
    name = "supertrend"
    display_name = "超级趋势跟踪 (Supertrend)"
    default_params = {"period": 10, "multiplier": 3.0}

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        st = supertrend(out, int(self.params["period"]), float(self.params["multiplier"]))
        return pd.concat([out, st], axis=1)

    def on_bar(self, idx: int, data: pd.DataFrame, position: Position) -> Order | None:
        row = data.iloc[idx]
        if pd.isna(row["supertrend"]):
            return None
        direction = int(row["supertrend_dir"])
        if not position.is_open and direction == 1:
            return Order(side=OrderSide.BUY, reason="Supertrend转多")
        if position.is_open and direction == -1:
            return Order(side=OrderSide.SELL, reason="Supertrend转空")
        return None
