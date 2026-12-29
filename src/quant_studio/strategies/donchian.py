import pandas as pd
from quant_studio.engine.models import Order, OrderSide, Position
from .base import BaseStrategy, StrategyRegistry


@StrategyRegistry.register
class DonchianBreakoutStrategy(BaseStrategy):
    """经典海龟唐奇安通道突破：收盘突破 N 日新高买入，跌破 M 日新低离场。"""
    name = "donchian_breakout"
    display_name = "海龟唐奇安通道突破 (Donchian Breakout)"
    default_params = {"entry_window": 20, "exit_window": 10}

    def prepare_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        ew = int(self.params["entry_window"])
        xw = int(self.params["exit_window"])
        # 使用 shift(1) 严格确保只与“昨日及之前”的通道高低点对比，零未来函数
        out["donchian_high"] = out["High"].rolling(ew).max().shift(1)
        out["donchian_low"] = out["Low"].rolling(xw).min().shift(1)
        return out

    def on_bar(self, idx: int, data: pd.DataFrame, position: Position) -> Order | None:
        row = data.iloc[idx]
        if pd.isna(row["donchian_high"]) or pd.isna(row["donchian_low"]):
            return None
        close = float(row["Close"])
        if not position.is_open and close > float(row["donchian_high"]):
            return Order(side=OrderSide.BUY, reason=f"突破 {int(self.params['entry_window'])} 日新高")
        if position.is_open and close < float(row["donchian_low"]):
            return Order(side=OrderSide.SELL, reason=f"跌破 {int(self.params['exit_window'])} 日新低")
        return None
