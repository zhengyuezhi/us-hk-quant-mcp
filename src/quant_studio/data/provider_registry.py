from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import json
import logging
import os
import urllib.request
from typing import Any

import pandas as pd

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.base import DataProvider, StockSnapshot
from quant_studio.data.yfinance_source import YFinanceProvider

logger = logging.getLogger(__name__)


def _period_to_start_date(period: str) -> date:
    today = date.today()
    p = (period or "3y").strip().lower()
    mapping = {
        "1mo": 35,
        "3mo": 95,
        "6mo": 185,
        "1y": 370,
        "2y": 740,
        "3y": 1105,
        "5y": 1835,
        "10y": 3660,
    }
    days = mapping.get(p, 1105)
    return today - timedelta(days=days)


class PolygonProvider(DataProvider):
    """零额外依赖的 Polygon.io 机构级美股行情源（配置 POLYGON_API_KEY 即可启用）。"""

    name = "polygon"

    def __init__(self, api_key: str | None = None, timeout: float = 15.0) -> None:
        self.api_key = (api_key or os.environ.get("POLYGON_API_KEY", "")).strip()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def fetch_ohlcv(
        self,
        ticker: str,
        start: date | None = None,
        end: date | None = None,
        period: str = "5y",
    ) -> pd.DataFrame:
        if not self.is_configured:
            raise RuntimeError("POLYGON_API_KEY 未配置。")
        sym = normalize_ticker(ticker)
        if sym.endswith(".HK") or sym.startswith("^"):
            raise ValueError(f"PolygonProvider 仅支持美股个股/ETF，不支持 {sym}。")

        s_dt = start or _period_to_start_date(period)
        e_dt = end or date.today()
        url = (
            f"https://api.polygon.io/v2/aggs/ticker/{sym}/range/1/day/"
            f"{s_dt.isoformat()}/{e_dt.isoformat()}?adjusted=true&sort=asc&limit=50000&apiKey={self.api_key}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "QuantStudioPro/2.5"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        results = payload.get("results") or []
        if not results:
            return pd.DataFrame()

        df = pd.DataFrame(results)
        df["Date"] = pd.to_datetime(df["t"], unit="ms").dt.normalize()
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        return df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float).sort_index()

    def fetch_snapshot(self, ticker: str) -> StockSnapshot:
        sym = normalize_ticker(ticker)
        df = self.fetch_ohlcv(sym, period="1mo")
        last_px = round(float(df["Close"].iloc[-1]), 4) if not df.empty else None
        return StockSnapshot(ticker=sym, name=sym, currency="USD", current_price=last_px)


class TiingoProvider(DataProvider):
    """零额外依赖的 Tiingo 机构级复权行情源（配置 TIINGO_API_KEY 即可启用）。"""

    name = "tiingo"

    def __init__(self, api_key: str | None = None, timeout: float = 15.0) -> None:
        self.api_key = (api_key or os.environ.get("TIINGO_API_KEY", "")).strip()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def fetch_ohlcv(
        self,
        ticker: str,
        start: date | None = None,
        end: date | None = None,
        period: str = "5y",
    ) -> pd.DataFrame:
        if not self.is_configured:
            raise RuntimeError("TIINGO_API_KEY 未配置。")
        sym = normalize_ticker(ticker)
        if sym.endswith(".HK") or sym.startswith("^"):
            raise ValueError(f"TiingoProvider 仅支持美股标的，不支持 {sym}。")

        s_dt = start or _period_to_start_date(period)
        e_dt = end or date.today()
        url = (
            f"https://api.tiingo.com/tiingo/daily/{sym}/prices"
            f"?startDate={s_dt.isoformat()}&endDate={e_dt.isoformat()}&token={self.api_key}"
        )
        req = urllib.request.Request(url, headers={"Content-Type": "application/json", "User-Agent": "QuantStudioPro/2.5"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            rows = json.loads(resp.read().decode("utf-8"))

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df["Date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df = df.rename(
            columns={
                "adjOpen": "Open",
                "adjHigh": "High",
                "adjLow": "Low",
                "adjClose": "Close",
                "adjVolume": "Volume",
            }
        )
        return df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float).sort_index()

    def fetch_snapshot(self, ticker: str) -> StockSnapshot:
        sym = normalize_ticker(ticker)
        df = self.fetch_ohlcv(sym, period="1mo")
        last_px = round(float(df["Close"].iloc[-1]), 4) if not df.empty else None
        return StockSnapshot(ticker=sym, name=sym, currency="USD", current_price=last_px)


@dataclass
class ProviderStatus:
    active_priority: list[str]
    configured_institutional_feeds: list[str]
    fallback_provider: str


class MarketDataProviderRouter(DataProvider):
    """
    多数据源热切换与自动容灾路由器：
    - 优先级：Polygon.io (若配置 POLYGON_API_KEY) -> Tiingo (若配置 TIINGO_API_KEY) -> YFinance 免费兜底；
    - 任一上游限流、报错或不支持港股/指数时，自动无缝切换至下一可用数据源，零业务中断。
    """

    def __init__(self, providers: list[tuple[str, DataProvider]] | None = None) -> None:
        if providers is not None:
            self.providers = providers
        else:
            chain: list[tuple[str, DataProvider]] = []
            poly = PolygonProvider()
            if poly.is_configured:
                chain.append(("polygon", poly))
            tiin = TiingoProvider()
            if tiin.is_configured:
                chain.append(("tiingo", tiin))
            chain.append(("yfinance", YFinanceProvider()))
            self.providers = chain
        self.last_used_provider: str = ""

    def status(self) -> ProviderStatus:
        names = [n for n, _ in self.providers]
        inst = [n for n in names if n in ("polygon", "tiingo")]
        return ProviderStatus(
            active_priority=names,
            configured_institutional_feeds=inst,
            fallback_provider=names[-1] if names else "none",
        )

    def fetch_ohlcv(
        self,
        ticker: str,
        start: date | None = None,
        end: date | None = None,
        period: str = "5y",
    ) -> pd.DataFrame:
        last_err: Exception | None = None
        for name, prov in self.providers:
            try:
                df = prov.fetch_ohlcv(ticker, start=start, end=end, period=period)
                if df is not None and not df.empty:
                    self.last_used_provider = name
                    return df
            except Exception as exc:
                last_err = exc
                logger.debug("Provider %s skipped for %s: %s", name, ticker, exc)
                continue
        if last_err:
            raise RuntimeError(f"所有数据源均未能获取 {ticker} 行情: {last_err}") from last_err
        return pd.DataFrame()

    def fetch_snapshot(self, ticker: str) -> StockSnapshot:
        last_err: Exception | None = None
        for name, prov in self.providers:
            try:
                snap = prov.fetch_snapshot(ticker)
                if snap is not None and snap.current_price is not None:
                    self.last_used_provider = name
                    return snap
            except Exception as exc:
                last_err = exc
                continue
        if last_err:
            raise RuntimeError(f"所有数据源均未能获取 {ticker} 快照: {last_err}") from last_err
        return StockSnapshot(ticker=normalize_ticker(ticker), name=ticker, currency="USD")
