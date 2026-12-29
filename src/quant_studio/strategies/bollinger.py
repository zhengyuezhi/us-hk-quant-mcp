import pandas as pd
from quant_studio.engine.models import Order, OrderSide, Position
from quant_studio.indicators.technical import bollinger_bands, sma
from .base import BaseStrategy, StrategyRegistry


@StrategyRegistry.register
class BollingerReversionStrategy(BaseStrategy):
    name = "bollinger_reversion"
    display_name = "布林带均值回归 (Bollinger Reversion)"
    default_params = {"window": 20, "num_std": 2.0, "use_trend_filter": False}

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        bb = bollinger_bands(out["Close"], int(self.params["window"]), float(self.params["num_std"]))
        out = pd.concat([out, bb], axis=1)
        if self.params.get("use_trend_filter", False):
            out["ma200"] = sma(out["Close"], 200)
        return out

    def on_bar(self, idx: int, data: pd.DataFrame, position: Position) -> Order | None:
        row = data.iloc[idx]
        if pd.isna(row["bb_lower"]) or pd.isna(row["bb_upper"]):
            return None
        close = float(row["Close"])
        if not position.is_open:
            trend_ok = True
            if self.params.get("use_trend_filter", False):
                if pd.isna(row.get("ma200")):
                    return None
                trend_ok = close > float(row["ma200"])
            if close < float(row["bb_lower"]) and trend_ok:
                return Order(side=OrderSide.BUY, reason="跌破布林下轨")
        elif close > float(row["bb_upper"]):
            return Order(side=OrderSide.SELL, reason="触及布林上轨止盈")
        return None
