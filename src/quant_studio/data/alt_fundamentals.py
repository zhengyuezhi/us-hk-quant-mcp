"""免 Yahoo Crumb 的互补数据源（Nasdaq 官方 API + 腾讯财经实时估值）。

当 Yahoo Finance `.info` / `.calendar` 在云端共享 IP 触发 401 Invalid Crumb 熔断时，
自动无缝补位以下核心字段，实现美港股双活互补、零单点故障：
1. 美股下次财报日：Nasdaq 官方 API (`/api/analyst/{SYM}/earnings-date`)
2. 美股除权除息日：Nasdaq 官方 API (`/api/quote/{SYM}/summary?assetclass=stocks`)
3. 美港股实时估值（总市值 / PE TTM / PB / 股息率）：腾讯财经 (`qt.gtimg.cn`)
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import logging
import re
import urllib.request
from typing import Any

from quant_studio.config.markets import normalize_ticker

logger = logging.getLogger(__name__)

_NASDAQ_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}


def _nasdaq_get_json(path: str, timeout: int = 6) -> dict[str, Any]:
    url = f"https://api.nasdaq.com/api/{path}"
    try:
        from curl_cffi import requests as c_req

        resp = c_req.get(url, impersonate="chrome120", headers=_NASDAQ_HEADERS, timeout=timeout)
        if resp.status_code == 200:
            return resp.json() or {}
    except Exception as exc:
        logger.debug("Nasdaq API failed (%s): %s", path, exc)
    return {}


@lru_cache(maxsize=256)
def _nasdaq_earnings_cached(sym: str, day_key: str) -> tuple[int | None, str | None]:
    if sym.endswith(".HK") or sym.startswith("^"):
        return None, None
    data = (_nasdaq_get_json(f"analyst/{sym}/earnings-date") or {}).get("data") or {}
    ann = str(data.get("announcement") or "").strip()
    if not ann:
        return None, None
    # 例如 "Earnings announcement* for NVDA: Feb 24, 2027"
    m = re.search(r"([A-Z][a-z]{2}\s+\d{1,2},\s+\d{4})", ann)
    if not m:
        return None, None
    try:
        dt = datetime.strptime(m.group(1), "%b %d, %Y").date()
        today = datetime.now(tz=timezone.utc).date()
        if dt >= today:
            return int((dt - today).days), dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    return None, None


def fetch_nasdaq_earnings_date(ticker: str) -> tuple[int | None, str | None]:
    """从 Nasdaq 官方公开 API 获取美股下次财报日（免 Key、免 Yahoo Crumb）。"""
    sym = normalize_ticker(ticker)
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _nasdaq_earnings_cached(sym, day_key)


@lru_cache(maxsize=256)
def _nasdaq_ex_div_cached(sym: str, day_key: str) -> str | None:
    if sym.endswith(".HK") or sym.startswith("^"):
        return None
    data = (_nasdaq_get_json(f"quote/{sym}/summary?assetclass=stocks") or {}).get("data") or {}
    sd = data.get("summaryData") or {}
    raw = str(((sd.get("ExDividendDate") or {}).get("value")) or "").strip()
    if not raw or raw.upper() in ("N/A", "NONE", "--"):
        return None
    for fmt in ("%b %d, %Y", "%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def fetch_nasdaq_ex_dividend(ticker: str) -> str | None:
    """从 Nasdaq 官方公开 API 获取美股除权除息日。"""
    sym = normalize_ticker(ticker)
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _nasdaq_ex_div_cached(sym, day_key)


def _to_float(val: str) -> float | None:
    try:
        f = float(val)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    except Exception:
        return None


@lru_cache(maxsize=256)
def _tencent_val_cached(sym: str, day_key: str) -> dict[str, float | None]:
    if sym.startswith("^"):
        return {}
    if sym.endswith(".HK"):
        q_code = f"hk{sym.replace('.HK', '').zfill(5)}"
    else:
        q_code = f"us{sym.replace('-', '.').upper()}"

    url = f"https://qt.gtimg.cn/q={q_code}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        raw = urllib.request.urlopen(req, timeout=5).read().decode("gbk", errors="ignore")
        if '"' not in raw or "~" not in raw:
            return {}
        parts = raw.split('"')[1].split("~")
        if len(parts) < 48:
            return {}

        pe_ttm = _to_float(parts[39])
        # parts[45] 为总市值（单位：亿，港股为亿港元，美股为亿美元），除以 10 折算为 Billion (B)
        mv_yi = _to_float(parts[45])
        market_cap_b = round(mv_yi / 10.0, 2) if (mv_yi is not None and mv_yi > 0) else None

        pb = None
        div_yield = None
        if sym.endswith(".HK"):
            dy = _to_float(parts[47])
            if dy is not None and 0 < dy < 50:
                div_yield = round(dy, 2)
            if len(parts) > 58:
                pb_v = _to_float(parts[58])
                if pb_v is not None and 0 < pb_v < 100:
                    pb = round(pb_v, 2)
        else:
            if len(parts) > 51:
                pb_v = _to_float(parts[51])
                if pb_v is not None and pb_v > 0:
                    pb = round(pb_v, 2)
            if len(parts) > 52:
                dy_v = _to_float(parts[52])
                if dy_v is not None and 0 < dy_v < 50:
                    div_yield = round(dy_v, 2)

        return {
            "market_cap_b": market_cap_b,
            "pe_ttm": round(pe_ttm, 2) if (pe_ttm is not None and pe_ttm != 0) else None,
            "pb": pb,
            "dividend_yield_pct": div_yield,
        }
    except Exception as exc:
        logger.debug("Tencent valuation failed for %s: %s", sym, exc)
        return {}


def fetch_tencent_valuation(ticker: str) -> dict[str, float | None]:
    """从腾讯财经实时接口获取美港股估值（总市值 B / PE TTM / PB / 股息率），80ms 秒回、零 401。"""
    sym = normalize_ticker(ticker)
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return dict(_tencent_val_cached(sym, day_key))


@lru_cache(maxsize=256)
def _eastmoney_hk_fund_cached(sym: str, day_key: str) -> dict[str, float | None]:
    """从东方财富免 Key 公开接口补齐港股 ROE (%) 与 PB，解决 Yahoo 401 时港股基本面缺源。"""
    if not sym.endswith(".HK"):
        return {}
    code5 = sym.replace(".HK", "").zfill(5)
    url = f"https://push2.eastmoney.com/api/qt/stock/get?secid=116.{code5}&fields=f167,f173"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        import json as _json

        raw = urllib.request.urlopen(req, timeout=4).read().decode("utf-8", errors="ignore")
        data = (_json.loads(raw) or {}).get("data") or {}
        if not isinstance(data, dict):
            return {}
        out: dict[str, float | None] = {}
        pb_raw = _to_float(str(data.get("f167", "")))
        if pb_raw is not None and pb_raw > 0:
            # 东财 f167 放大了 100 倍（例如 226 -> 2.26）
            pb_val = pb_raw / 100.0 if pb_raw > 30 else pb_raw
            if 0 < pb_val < 100:
                out["pb"] = round(pb_val, 2)
        roe_raw = _to_float(str(data.get("f173", "")))
        if roe_raw is not None and -150.0 < roe_raw < 200.0 and roe_raw != 0.0:
            out["roe_pct"] = round(roe_raw, 2)
        return out
    except Exception as exc:
        logger.debug("EastMoney HK fundamentals failed for %s: %s", sym, exc)
        return {}


def fetch_eastmoney_hk_fundamentals(ticker: str) -> dict[str, float | None]:
    """获取港股 ROE (%) 与 PB 互补字段（按交易日缓存）。"""
    sym = normalize_ticker(ticker)
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return dict(_eastmoney_hk_fund_cached(sym, day_key))
