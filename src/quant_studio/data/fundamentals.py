from datetime import datetime, timezone
from functools import lru_cache
import logging
from pydantic import BaseModel
import yfinance as yf

from quant_studio.config.markets import normalize_ticker

logger = logging.getLogger(__name__)


class FundamentalProfile(BaseModel):
    ticker: str
    market_cap_b: float | None = None
    pe_ttm: float | None = None
    forward_pe: float | None = None
    pb: float | None = None
    roe_pct: float | None = None
    dividend_yield_pct: float | None = None
    revenue_growth_pct: float | None = None
    next_earnings_date: str | None = None
    days_to_earnings: int | None = None
    earnings_warning: str | None = None


def _clean_num(val, scale: float = 1.0, digits: int = 2) -> float | None:
    try:
        if val is None:
            return None
        f = float(val) * scale
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=256)
def _fetch_cached(symbol: str, day_key: str) -> FundamentalProfile:
    try:
        info = yf.Ticker(symbol).info or {}
    except Exception as exc:
        logger.warning("Fundamentals unavailable for %s (rate-limited or 401): %s", symbol, exc)
        return FundamentalProfile(ticker=symbol)

    if not info:
        return FundamentalProfile(ticker=symbol)

    raw_div = info.get("trailingAnnualDividendYield")
    if raw_div is not None:
        div_pct = _clean_num(raw_div, scale=100.0)
    else:
        raw_div_alt = info.get("dividendYield")
        if raw_div_alt is not None and float(raw_div_alt) > 1.0:
            div_pct = _clean_num(raw_div_alt, scale=1.0)
        else:
            div_pct = _clean_num(raw_div_alt, scale=100.0)

    next_date_str = None
    days_to = None
    warning = None
    ts = info.get("earningsTimestampStart") or info.get("earningsTimestamp")
    if ts:
        try:
            e_date = datetime.fromtimestamp(int(ts), tz=timezone.utc).date()
            today = datetime.now(tz=timezone.utc).date()
            diff = (e_date - today).days
            if -1 <= diff <= 120:
                next_date_str = e_date.strftime("%Y-%m-%d")
                days_to = diff
                if 0 <= diff <= 7:
                    warning = f"临近财报（{next_date_str}，仅剩 {diff} 天），谨防业绩公布引发大幅跳空"
        except Exception:
            pass

    return FundamentalProfile(
        ticker=symbol,
        market_cap_b=_clean_num(info.get("marketCap"), scale=1e-9, digits=2),
        pe_ttm=_clean_num(info.get("trailingPE")),
        forward_pe=_clean_num(info.get("forwardPE")),
        pb=_clean_num(info.get("priceToBook")),
        roe_pct=_clean_num(info.get("returnOnEquity"), scale=100.0),
        dividend_yield_pct=div_pct,
        revenue_growth_pct=_clean_num(info.get("revenueGrowth"), scale=100.0),
        next_earnings_date=next_date_str,
        days_to_earnings=days_to,
        earnings_warning=warning,
    )


def fetch_fundamental_profile(ticker: str) -> FundamentalProfile:
    """按交易日缓存个股基本面估值与财报日历，避免重复触发 Yahoo 限流。"""
    symbol = normalize_ticker(ticker)
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _fetch_cached(symbol, day_key)
