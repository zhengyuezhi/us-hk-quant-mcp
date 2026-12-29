import logging
import time
from datetime import date, timedelta
import pandas as pd
import yfinance as yf

from quant_studio.config.markets import get_market_rule, normalize_ticker
from quant_studio.config.settings import get_settings
from .base import DataProvider, StockSnapshot

logger = logging.getLogger(__name__)


class YFinanceProvider(DataProvider):
    """带指数退避重试与 401/429 熔断兜底的 Yahoo Finance 数据源。"""

    # 类级别熔断计时器：info 接口触发 401/429 时暂停请求 10 分钟，避免批量扫描刷屏卡顿
    _info_blocked_until: float = 0.0

    def __init__(self, max_retries: int | None = None, backoff_sec: float | None = None):
        settings = get_settings()
        self.max_retries = max_retries or settings.quant_max_retries
        self.backoff_sec = backoff_sec or settings.quant_retry_backoff_sec

    def _safe_get_info(self, t: yf.Ticker, symbol: str) -> dict:
        now = time.monotonic()
        if now < self.__class__._info_blocked_until:
            return {}
        try:
            info = t.info or {}
            # Yahoo 401 降级时常返回空字典或仅含 1~2 个空字段
            if len(info) <= 2:
                self.__class__._info_blocked_until = now + 600
                logger.warning("Yahoo info 返回空数据（疑似 401/429 限流），已熔断 10 分钟并使用行情兜底。")
                return {}
            return info
        except Exception as exc:
            err_msg = str(exc)
            if any(k in err_msg for k in ("401", "429", "Crumb", "Unauthorized")):
                self.__class__._info_blocked_until = now + 600
                logger.warning("Yahoo info 触发限流/401，已熔断 10 分钟并使用行情兜底。")
            else:
                logger.debug("info endpoint failed for %s: %s", symbol, exc)
            return {}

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
        rule = get_market_rule(symbol)
        t = yf.Ticker(symbol)

        info = self._safe_get_info(t, symbol)
        current_price = info.get("currentPrice") or info.get("regularMarketPrice")

        # 若 info 被熔断或未返回价格，直接用不依赖 Crumb 的 5 日 K 线收盘价兜底
        if current_price is None:
            try:
                hist = t.history(period="5d", auto_adjust=True)
                if hist is not None and not hist.empty:
                    current_price = round(float(hist["Close"].iloc[-1]), 4)
            except Exception as exc:
                logger.debug("history fallback failed for %s: %s", symbol, exc)

        return StockSnapshot(
            ticker=symbol,
            name=info.get("shortName") or info.get("longName") or symbol,
            currency=info.get("currency") or rule.currency,
            current_price=current_price,
            market_cap=info.get("marketCap"),
            trailing_pe=info.get("trailingPE"),
            forward_pe=info.get("forwardPE"),
            pb_ratio=info.get("priceToBook"),
            dividend_yield=info.get("dividendYield"),
            week52_high=info.get("fiftyTwoWeekHigh"),
            week52_low=info.get("fiftyTwoWeekLow"),
            sector=info.get("sector"),
            industry=info.get("industry"),
        )
