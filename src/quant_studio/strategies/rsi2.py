import pandas as pd
from quant_studio.engine.models import Order, OrderSide, Position
from quant_studio.indicators.technical import rsi, sma
from .base import BaseStrategy, StrategyRegistry


@StrategyRegistry.register
class RSI2ReversionStrategy(BaseStrategy):
    """经典 Larry Connors RSI(2) 短线均值回归：牛市趋势(Close>MA200)下极度超卖抄底，反抽站上 MA5 止盈。"""
    name = "rsi2_reversion"
    display_name = "RSI(2) 短线均值回归 (Connors RSI2)"
    default_params = {"rsi_buy_threshold": 10.0, "exit_ma": 5, "trend_ma": 200}

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ind_rsi2"] = rsi(out["Close"], 2)
        out["ind_exit_ma"] = sma(out["Close"], int(self.params["exit_ma"]))
        out["ind_trend_ma"] = sma(out["Close"], int(self.params["trend_ma"]))
        return out

    def on_bar(self, idx: int, data: pd.DataFrame, position: Position) -> Order | None:
        row = data.iloc[idx]
        if pd.isna(row["ind_rsi2"]) or pd.isna(row["ind_exit_ma"]) or pd.isna(row["ind_trend_ma"]):
            return None
        close = float(row["Close"])
        if not position.is_open:
            if close > float(row["ind_trend_ma"]) and float(row["ind_rsi2"]) < float(self.params["rsi_buy_threshold"]):
                return Order(side=OrderSide.BUY, reason="牛市格局下 RSI(2) 极度超卖")
        elif close > float(row["ind_exit_ma"]):
            return Order(side=OrderSide.SELL, reason=f"反抽站上 MA{int(self.params['exit_ma'])} 止盈")
        return None
