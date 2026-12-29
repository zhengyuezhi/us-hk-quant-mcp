import pandas as pd
from quant_studio.engine.models import Order, OrderSide, Position
from quant_studio.indicators.technical import rsi, sma
from .base import BaseStrategy, StrategyRegistry


@StrategyRegistry.register
class MARsiStopStrategy(BaseStrategy):
    name = "ma_rsi_stop"
    display_name = "均线趋势 + RSI 过滤 + 盘中止损"
    default_params = {"fast_ma": 20, "slow_ma": 60, "rsi_period": 14, "rsi_buy_max": 70.0}

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ind_fast"] = sma(out["Close"], int(self.params["fast_ma"]))
        out["ind_slow"] = sma(out["Close"], int(self.params["slow_ma"]))
        out["ind_rsi"] = rsi(out["Close"], int(self.params["rsi_period"]))
        return out

    def on_bar(self, idx: int, data: pd.DataFrame, position: Position) -> Order | None:
        row = data.iloc[idx]
        if pd.isna(row["ind_slow"]) or pd.isna(row["ind_rsi"]):
            return None
        if not position.is_open:
            if row["ind_fast"] > row["ind_slow"] and row["ind_rsi"] < float(self.params["rsi_buy_max"]):
                return Order(side=OrderSide.BUY, reason="均线多头且RSI未超买")
        elif row["ind_fast"] < row["ind_slow"]:
            return Order(side=OrderSide.SELL, reason="均线死叉离场")
        return None
