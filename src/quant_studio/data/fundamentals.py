from datetime import datetime, timezone
from functools import lru_cache
import logging
from pydantic import BaseModel
import yfinance as yf

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.alt_fundamentals import (
    fetch_eastmoney_hk_fundamentals,
    fetch_nasdaq_earnings_date,
    fetch_tencent_valuation,
)
from quant_studio.data.yf_guard import safe_yf_info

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
    info = safe_yf_info(yf.Ticker(symbol))
    alt_val = fetch_tencent_valuation(symbol)

    if not info and not alt_val:
        return FundamentalProfile(ticker=symbol)

    raw_div = info.get("trailingAnnualDividendYield") if info else None
    if raw_div is not None:
        div_pct = _clean_num(raw_div, scale=100.0)
    else:
        raw_div_alt = info.get("dividendYield") if info else None
        if raw_div_alt is not None and float(raw_div_alt) > 1.0:
            div_pct = _clean_num(raw_div_alt, scale=1.0)
        elif raw_div_alt is not None:
            div_pct = _clean_num(raw_div_alt, scale=100.0)
        else:
            div_pct = alt_val.get("dividend_yield_pct")

    next_date_str = None
    days_to = None
    warning = None
    ts = (info.get("earningsTimestampStart") or info.get("earningsTimestamp")) if info else None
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

    if next_date_str is None and not symbol.endswith(".HK"):
        n_days, n_date = fetch_nasdaq_earnings_date(symbol)
        if n_date is not None and n_days is not None and -1 <= n_days <= 120:
            next_date_str = n_date
            days_to = n_days
            if 0 <= n_days <= 7:
                warning = f"临近财报（{next_date_str}，仅剩 {n_days} 天），谨防业绩公布引发大幅跳空"

    em_hk = fetch_eastmoney_hk_fundamentals(symbol) if symbol.endswith(".HK") else {}
    pe_ttm_val = _clean_num(info.get("trailingPE")) if info.get("trailingPE") else alt_val.get("pe_ttm")
    pb_val = _clean_num(info.get("priceToBook")) if info.get("priceToBook") else (alt_val.get("pb") or em_hk.get("pb"))
    roe_val = _clean_num(info.get("returnOnEquity"), scale=100.0) if info else None
    if roe_val is None:
        roe_val = em_hk.get("roe_pct")
    # 会计恒等式兜底：ROE = (E/P) / (B/P) = PB / PE（当 Yahoo 与东财均缺失 ROE 但 PB/PE 有效时）
    if roe_val is None and pb_val is not None and pe_ttm_val is not None and pb_val > 0 and pe_ttm_val > 0:
        implied_roe = (pb_val / pe_ttm_val) * 100.0
        if 0.0 < implied_roe < 150.0:
            roe_val = round(implied_roe, 2)

    return FundamentalProfile(
        ticker=symbol,
        market_cap_b=_clean_num(info.get("marketCap"), scale=1e-9, digits=2) if info.get("marketCap") else alt_val.get("market_cap_b"),
        pe_ttm=pe_ttm_val,
        forward_pe=_clean_num(info.get("forwardPE")) if info else None,
        pb=pb_val,
        roe_pct=roe_val,
        dividend_yield_pct=div_pct,
        revenue_growth_pct=_clean_num(info.get("revenueGrowth"), scale=100.0) if info else None,
        next_earnings_date=next_date_str,
        days_to_earnings=days_to,
        earnings_warning=warning,
    )


def fetch_fundamental_profile(ticker: str) -> FundamentalProfile:
    """按交易日缓存个股基本面估值与财报日历，避免重复触发 Yahoo 限流。"""
    symbol = normalize_ticker(ticker)
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _fetch_cached(symbol, day_key)
