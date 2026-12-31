"""个股重大事件日历与风险动态监测（财报日 · 除息日 · 解禁/减持/配股/回购/最新公告，零 Key）。"""
from __future__ import annotations

from datetime import datetime, timezone
import logging
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

import pandas as pd
import yfinance as yf

from quant_studio.analytics.institutional_sizing import fetch_upcoming_earnings_days
from quant_studio.config.markets import normalize_ticker
from quant_studio.screener.universe import get_ticker_name

logger = logging.getLogger(__name__)

_EVENT_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_EVENT_TTL_SEC = 600.0

_RISK_EVENT_KW = (
    "解禁", "减持", "配股", "增发", "供股", "折价配售", "大股东出售", "业绩预警", "盈警",
    "lock-up", "lockup", "insider selling", "secondary offering", "dilution", "profit warning", "downgrade",
)
_POSITIVE_EVENT_KW = (
    "回购", "增持", "盈喜", "超预期", "分红", "特别股息",
    "buyback", "repurchase", "beats estimates", "raises guidance", "upgrade",
)


def _fetch_stock_rss(query: str, *, hl: str = "zh-CN", gl: str = "CN", ceid: str = "CN:zh-Hans", limit: int = 8) -> list[dict[str, str]]:
    q = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={q}&hl={hl}&gl={gl}&ceid={ceid}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    out: list[dict[str, str]] = []
    try:
        raw = urllib.request.urlopen(req, timeout=4).read()
        root = ET.fromstring(raw)
        for it in root.findall(".//item")[:limit]:
            title = (it.findtext("title") or "").strip()
            pub = (it.findtext("pubDate") or "").strip()
            if title:
                out.append({"time": pub[:16], "title": title})
    except Exception as exc:
        logger.debug("Stock RSS failed (%s): %s", query, exc)
    return out


def fetch_stock_event_calendar(ticker: str, *, force_refresh: bool = False) -> dict[str, Any]:
    """
    获取单只美港股的事件日历与最新风险动态（10 分钟缓存）：
    - earnings_days / earnings_date: 距离下次财报天数与日期
    - ex_dividend_date: 下次除权除息日（若有）
    - risk_flags: 自动识别的解禁 / 减持 / 配股 / 盈警 / 评级下调提醒
    - positive_flags: 回购 / 增持 / 盈喜 / 业绩超预期动态
    - recent_news: 最新 5 条个股重要动态
    """
    sym = normalize_ticker(ticker)
    now = time.time()
    cached = _EVENT_CACHE.get(sym)
    if not force_refresh and cached and (now - cached[0]) < _EVENT_TTL_SEC:
        return dict(cached[1])

    cn_name = get_ticker_name(sym)
    from quant_studio.analytics.evidence_forecaster import LEVERAGED_ETF_CATALOG

    is_etf = sym in LEVERAGED_ETF_CATALOG or sym in {"SPY", "QQQ", "SOXX", "SMH", "FXI", "XBI", "2800.HK", "3033.HK"}
    earnings_days, earnings_date = (None, None) if is_etf else fetch_upcoming_earnings_days(sym)

    ex_div_date: str | None = None
    if not is_etf:
        try:
            cal = getattr(yf.Ticker(sym), "calendar", None)
            if isinstance(cal, dict):
                raw_ex = cal.get("Ex-Dividend Date")
                if raw_ex is not None:
                    ex_div_date = str(pd.Timestamp(raw_ex).date())
        except Exception:
            pass

    # 定向拉取个股动态（解禁/减持/配股/回购/财报）
    news_items: list[dict[str, str]] = []
    if sym.endswith(".HK"):
        q_cn = f'"{cn_name}" OR "{sym.replace(".HK", "")}" 解禁 OR 减持 OR 配股 OR 回购 OR 财报 OR 业绩'
        news_items.extend(_fetch_stock_rss(q_cn, hl="zh-CN", gl="CN", ceid="CN:zh-Hans", limit=6))
    else:
        q_en = f'"{sym}" earnings OR lockup OR "insider selling" OR offering OR buyback OR guidance'
        news_items.extend(_fetch_stock_rss(q_en, hl="en-US", gl="US", ceid="US:en", limit=6))
        if cn_name != sym:
            news_items.extend(_fetch_stock_rss(f'"{cn_name}" 财报 OR 减持 OR 回购 OR 业绩', limit=4))

    seen: set[str] = set()
    dedup_news: list[dict[str, str]] = []
    risk_flags: list[str] = []
    pos_flags: list[str] = []

    for it in news_items:
        t = it["title"]
        if t[:35] in seen:
            continue
        seen.add(t[:35])
        dedup_news.append(it)
        low = t.lower()
        if any(k in low for k in _RISK_EVENT_KW):
            risk_flags.append(f"⚠️ {t}")
        elif any(k in low for k in _POSITIVE_EVENT_KW):
            pos_flags.append(f"🟢 {t}")

    res = {
        "ticker": sym,
        "name": cn_name,
        "earnings_days": earnings_days,
        "earnings_date": earnings_date,
        "ex_dividend_date": ex_div_date,
        "risk_flags": risk_flags[:4],
        "positive_flags": pos_flags[:3],
        "recent_news": dedup_news[:5],
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    _EVENT_CACHE[sym] = (now, res)
    return dict(res)
