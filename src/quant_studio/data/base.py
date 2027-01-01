from abc import ABC, abstractmethod
from datetime import date
from pydantic import BaseModel
import pandas as pd


class StockSnapshot(BaseModel):
    ticker: str
    name: str
    currency: str | None = None
    current_price: float | None = None
    change_pct: float | None = None
    market_cap: float | None = None
    trailing_pe: float | None = None
    forward_pe: float | None = None
    pb_ratio: float | None = None
    dividend_yield: float | None = None
    week52_high: float | None = None
    week52_low: float | None = None
    sector: str | None = None
    industry: str | None = None


class DataProvider(ABC):
    """数据源抽象基类，后续接入 Futu OpenD / IBKR / Polygon / AkShare 只需实现此接口。"""

    @abstractmethod
    def fetch_ohlcv(
        self,
        ticker: str,
        start: date | None = None,
        end: date | None = None,
        period: str = "5y",
    ) -> pd.DataFrame:
        """返回标准前复权 OHLCV DataFrame，索引为无时区 DatetimeIndex。"""

    @abstractmethod
    def fetch_snapshot(self, ticker: str) -> StockSnapshot:
        """返回最新行情与基础估值快照。"""
