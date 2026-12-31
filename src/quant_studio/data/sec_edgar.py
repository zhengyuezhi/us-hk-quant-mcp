from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
import logging
import os
import urllib.request
from pydantic import BaseModel

from quant_studio.config.markets import normalize_ticker

logger = logging.getLogger(__name__)
_SEC_EDGAR_REV = 2

# SEC 官方强制要求合规 User-Agent（可在 Render/Streamlit Secrets 配置 SEC_USER_AGENT）
DEFAULT_SEC_UA = "QuantStudioPro/1.0 (quantstudio@example.com)"


class SECEdgarProfile(BaseModel):
    ticker: str
    cik: str | None = None
    company_name: str | None = None
    latest_filing_form: str | None = None
    latest_filing_date: str | None = None
    revenue_b: float | None = None
    revenue_yoy_pct: float | None = None
    net_income_b: float | None = None
    eps_diluted: float | None = None
    roe_pct: float | None = None
    cash_b: float | None = None
    form4_count_30d: int = 0
    recent_form4_dates: list[str] = []
    form144_count_30d: int = 0
    recent_form144_dates: list[str] = []


def _sec_get_json(url: str, timeout: int = 12) -> dict:
    ua = os.environ.get("SEC_USER_AGENT", DEFAULT_SEC_UA).strip() or DEFAULT_SEC_UA
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": ua,
            "Accept-Encoding": "identity",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@lru_cache(maxsize=2)
def _load_ticker_cik_map(day_key: str) -> dict[str, str]:
    try:
        raw = _sec_get_json("https://www.sec.gov/files/company_tickers.json")
        mapping: dict[str, str] = {}
        for item in raw.values():
            tk = str(item.get("ticker", "")).upper().strip()
            cik = str(item.get("cik_str", "")).zfill(10)
            if tk and cik:
                mapping[tk] = cik
        return mapping
    except Exception as exc:
        logger.warning("Failed to load SEC ticker-CIK map: %s", exc)
        return {}


def _extract_annual_series(us_gaap: dict, tag_candidates: list[str], unit: str = "USD") -> list[dict]:
    """按财报截止日去重，提取最近若干年 10-K / 20-F 年度数据（含精确公告日 filed）。"""
    for tag in tag_candidates:
        node = us_gaap.get(tag)
        if not node:
            continue
        records = node.get("units", {}).get(unit, [])
        annual = [
            r for r in records
            if r.get("form") in ("10-K", "20-F") and r.get("val") is not None and r.get("end")
        ]
        if not annual:
            continue
        # 同一个会计期末保留最新披露值
        by_end: dict[str, dict] = {}
        for r in annual:
            end = r["end"]
            if end not in by_end or r.get("filed", "") > by_end[end].get("filed", ""):
                by_end[end] = r
        ordered = sorted(by_end.values(), key=lambda x: x["end"], reverse=True)
        if ordered:
            return ordered
    return []


@lru_cache(maxsize=128)
def _fetch_sec_cached(symbol: str, day_key: str) -> SECEdgarProfile | None:
    if symbol.endswith(".HK") or symbol.startswith("^"):
        return None

    cik_map = _load_ticker_cik_map(day_key)
    cik = cik_map.get(symbol.upper()) or cik_map.get(symbol.upper().replace("-", "."))
    if not cik:
        return None

    profile = SECEdgarProfile(ticker=symbol, cik=cik)

    # 1. 拉取公司申报记录（最新 10-K/10-Q 与近 30 天高管 Form 4 变动）
    try:
        sub = _sec_get_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
        profile.company_name = sub.get("name")
        recent = sub.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        cutoff = (datetime.now(tz=timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")

        form4_dates: list[str] = []
        form144_dates: list[str] = []
        for f, d in zip(forms, dates):
            if profile.latest_filing_form is None and f in ("10-K", "10-Q", "20-F", "6-K"):
                profile.latest_filing_form = f
                profile.latest_filing_date = d
            if f == "4" and d >= cutoff:
                form4_dates.append(d)
            elif f in ("144", "144/A") and d >= cutoff:
                form144_dates.append(d)

        profile.form4_count_30d = len(form4_dates)
        profile.recent_form4_dates = form4_dates[:5]
        profile.form144_count_30d = len(form144_dates)
        profile.recent_form144_dates = form144_dates[:5]
    except Exception as exc:
        logger.warning("SEC submissions failed for %s: %s", symbol, exc)

    # 2. 拉取 XBRL 审计财务事实（PIT 精确口径）
    try:
        facts = _sec_get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
        gaap = facts.get("facts", {}).get("us-gaap", {})

        rev_list = _extract_annual_series(
            gaap,
            ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
            "USD",
        )
        if rev_list:
            latest_rev = float(rev_list[0]["val"])
            profile.revenue_b = round(latest_rev / 1e9, 2)
            if len(rev_list) >= 2 and float(rev_list[1]["val"]) > 0:
                prev_rev = float(rev_list[1]["val"])
                profile.revenue_yoy_pct = round((latest_rev / prev_rev - 1.0) * 100.0, 2)

        ni_list = _extract_annual_series(gaap, ["NetIncomeLoss", "ProfitLoss"], "USD")
        if ni_list:
            profile.net_income_b = round(float(ni_list[0]["val"]) / 1e9, 2)

        eps_list = _extract_annual_series(gaap, ["EarningsPerShareDiluted"], "USD/shares")
        if eps_list:
            profile.eps_diluted = round(float(eps_list[0]["val"]), 2)

        eq_list = _extract_annual_series(
            gaap, ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "USD"
        )
        if ni_list and eq_list and float(eq_list[0]["val"]) > 0:
            profile.roe_pct = round(float(ni_list[0]["val"]) / float(eq_list[0]["val"]) * 100.0, 2)

        cash_list = _extract_annual_series(
            gaap, ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments"], "USD"
        )
        if cash_list:
            profile.cash_b = round(float(cash_list[0]["val"]) / 1e9, 2)
    except Exception as exc:
        logger.warning("SEC companyfacts failed for %s: %s", symbol, exc)

    return profile


def fetch_sec_edgar_profile(ticker: str) -> SECEdgarProfile | None:
    """获取美股 SEC EDGAR 官方审计财务与近 30 天高管 Form 4 申报动态。"""
    symbol = normalize_ticker(ticker)
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _fetch_sec_cached(symbol, day_key)
