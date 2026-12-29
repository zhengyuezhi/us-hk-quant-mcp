import logging
import time
from datetime import date, timedelta
import pandas as pd
import yfinance as yf

from quant_studio.config.markets import normalize_ticker
from quant_studio.config.settings import get_settings
from .base import DataProvider, StockSnapshot

logger = logging.getLogger(__name__)


class YFinanceProvider(DataProvider):
    """带指数退避重试与 fast_info 抗拦截兜底的 Yahoo Finance 数据源。"""

    def __init__(self, max_retries: int | None = None, backoff_sec: float | None = None):
        settings = get_settings()
        self.max_retries = max_retries or settings.quant_max_retries
        self.backoff_sec = backoff_sec or settings.quant_retry_backoff_sec

    def fetch_ohlcv(
        self,
        ticker: str,
        start: date | None = None,
        end: date | None = None,
        period: str = "5y",
    ) -> pd.DataFrame:
        symbol = normalize_ticker(ticker)
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                if start is not None:
                    # yfinance end 参数为开区间，加 1 天确保包含 end 当日
                    end_str = (end + timedelta(days=1)).isoformat() if end else None
                    df = yf.download(
                        symbol,
                        start=start.isoformat(),
                        end=end_str,
                        auto_adjust=True,
                        progress=False,
                        threads=False,
                    )
                else:
                    df = yf.download(
                        symbol,
                        period=period,
                        auto_adjust=True,
                        progress=False,
                        threads=False,
                    )
                if df is not None and not df.empty:
                    return df
                logger.warning("Attempt %d/%d: empty OHLCV for %s", attempt, self.max_retries, symbol)
            except Exception as exc:
                last_err = exc
                logger.warning("Attempt %d/%d failed for %s: %s", attempt, self.max_retries, symbol, exc)

            if attempt < self.max_retries:
                time.sleep(self.backoff_sec * attempt)

        if last_err:
            raise RuntimeError(f"拉取 {symbol} 行情失败（已重试 {self.max_retries} 次）: {last_err}") from last_err
        return pd.DataFrame()

    def fetch_snapshot(self, ticker: str) -> StockSnapshot:
        symbol = normalize_ticker(ticker)
        t = yf.Ticker(symbol)

        fi: dict = {}
        try:
            fast = t.fast_info
            fi = {
                "currency": fast.get("currency"),
                "current_price": fast.get("lastPrice"),
                "market_cap": fast.get("marketCap"),
                "week52_high": fast.get("yearHigh"),
                "week52_low": fast.get("yearLow"),
            }
        except Exception as exc:
            logger.debug("fast_info failed for %s: %s", symbol, exc)

        if not fi.get("current_price"):
            try:
                hist = t.history(period="5d", auto_adjust=True)
                if not hist.empty:
                    fi["current_price"] = round(float(hist["Close"].iloc[-1]), 4)
            except Exception as exc:
                logger.debug("history fallback failed for %s: %s", symbol, exc)

        info: dict = {}
        try:
            info = t.info or {}
        except Exception as exc:
            logger.debug("info endpoint rate-limited for %s: %s", symbol, exc)

        return StockSnapshot(
            ticker=symbol,
            name=info.get("shortName") or info.get("longName") or symbol,
            currency=fi.get("currency") or info.get("currency"),
            current_price=fi.get("current_price") or info.get("currentPrice") or info.get("regularMarketPrice"),
            market_cap=fi.get("market_cap") or info.get("marketCap"),
            trailing_pe=info.get("trailingPE"),
            forward_pe=info.get("forwardPE"),
            pb_ratio=info.get("priceToBook"),
            dividend_yield=info.get("dividendYield"),
            week52_high=fi.get("week52_high") or info.get("fiftyTwoWeekHigh"),
            week52_low=fi.get("week52_low") or info.get("fiftyTwoWeekLow"),
            sector=info.get("sector"),
            industry=info.get("industry"),
        )
