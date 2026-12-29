from datetime import datetime, timezone
from functools import lru_cache
import logging
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pydantic import BaseModel, Field

from quant_studio.config.markets import normalize_ticker

logger = logging.getLogger(__name__)

# 硬风控一票否决关键词（命中任意一条直接触发避雷熔断）
HARD_VETO_KEYWORDS = [
    "配股", "供股", "折让配售", "盈利警告", "盈警", "停牌", "可换股债券", "清盘", "调查", "退市", "造假",
    "offering", "dilution", "delisting", "sec investigation", "restatement", "bankruptcy",
    "subpoena", "fraud", "going concern", "chapter 11",
]

BULLISH_KEYWORDS = [
    "超预期", "盈喜", "回购", "增持", "上调评级", "新高", "突破", "大涨", "合作", "订单",
    "beat", "upgrade", "buyback", "repurchase", "surge", "record high", "raises guidance", "outperform",
]

BEARISH_KEYWORDS = [
    "不及预期", "下调评级", "减持", "裁员", "亏损", "暴跌", "诉讼", "下调指引", "处罚",
    "miss", "downgrade", "plunge", "lawsuit", "layoff", "cuts guidance", "underperform", "slump",
]


class EventSentimentReport(BaseModel):
    ticker: str
    as_of_date: str
    sentiment_score: float = 50.0        # 0(极度利空) ~ 100(极度利多)
    sentiment_label: str = "中性"
    hard_veto: bool = False              # True = 触发重大事件避雷熔断
    veto_reasons: list[str] = Field(default_factory=list)
    headlines: list[str] = Field(default_factory=list)


def _fetch_google_news_rss(query: str, is_hk: bool, limit: int = 12, timeout: int = 10) -> list[str]:
    encoded = urllib.parse.quote(query)
    if is_hk:
        url = f"https://news.google.com/rss/search?q={encoded}&hl=zh-HK&gl=HK&ceid=HK:zh-Hant"
    else:
        url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; QuantStudioPro/1.0)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        titles: list[str] = []
        for item in root.findall(".//item")[:limit]:
            t = item.findtext("title")
            if t:
                titles.append(t.strip())
        return titles
    except Exception as exc:
        logger.warning("Google News RSS failed for %s: %s", query, exc)
        return []


@lru_cache(maxsize=128)
def _analyze_news_cached(symbol: str, day_key: str) -> EventSentimentReport:
    is_hk = symbol.endswith(".HK")
    query = f"{symbol.replace('.HK', '')} 港股" if is_hk else f"{symbol} stock"
    headlines = _fetch_google_news_rss(query, is_hk=is_hk)

    veto_reasons: list[str] = []
    bull_hits = 0
    bear_hits = 0

    for h in headlines:
        hl = h.lower()
        for kw in HARD_VETO_KEYWORDS:
            if kw in hl:
                veto_reasons.append(f"命中高危词[{kw}]：{h[:60]}")
                break
        if any(kw in hl for kw in BULLISH_KEYWORDS):
            bull_hits += 1
        if any(kw in hl for kw in BEARISH_KEYWORDS):
            bear_hits += 1

    raw_score = 50.0 + (bull_hits - bear_hits) * 8.0 - len(veto_reasons) * 20.0
    score = round(max(0.0, min(100.0, raw_score)), 1)

    if veto_reasons:
        label = "🚨 重大风险避雷 (VETO)"
    elif score >= 65:
        label = "🟢 舆情偏多"
    elif score <= 35:
        label = "🔴 舆情偏空"
    else:
        label = "⚪ 舆情中性"

    return EventSentimentReport(
        ticker=symbol,
        as_of_date=day_key,
        sentiment_score=score,
        sentiment_label=label,
        hard_veto=len(veto_reasons) > 0,
        veto_reasons=veto_reasons[:3],
        headlines=headlines[:6],
    )


def fetch_news_event_report(ticker: str) -> EventSentimentReport:
    sym = normalize_ticker(ticker)
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _analyze_news_cached(sym, day_key)
