from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
import logging
import math
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pydantic import BaseModel, Field

from quant_studio.config.markets import normalize_ticker
from quant_studio.screener.universe import get_ticker_name

logger = logging.getLogger(__name__)
_NEWS_EVENTS_REV = 2

# P1 高危硬核词：单条非澄清新闻即触发硬风控避雷（英文走词边界匹配，避免 mission 误命中 miss）
P1_VETO_KEYWORDS = [
    "盈利警告", "盈警", "供股", "折让配售", "配售新股", "停牌", "可换股债券", "清盘呈请",
    "立案调查", "证监会调查", "退市警告", "强制退市", "财务造假",
    "chapter 11", "bankruptcy", "delisting notice", "sec investigation", "sec charges",
    "doj investigation", "accounting fraud", "restatement", "going concern",
    "subpoena", "secondary offering", "follow-on offering", "dilutive offering", "trading halt",
]

# P2 软风险词：单条仅减分；跨 >=2 条近期新闻才升级为硬避雷
P2_SOFT_RISK_KEYWORDS = [
    "配股", "减持", "调查", "诉讼", "处罚", "违规", "亏损扩大",
    "offering", "dilution", "probe", "lawsuit", "class action", "recall", "warning",
]

# 否定/辟谣/已结束语境：命中时降级处理，显著减少澄清公告误报
NEGATION_PATTERNS = [
    "澄清", "辟谣", "否认", "不实", "假消息", "谣言", "无配股", "无计划", "未接获", "已结束", "无重大",
    "product offering", "service offering", "job offering", "cloud offering",
    "denies", "refutes", "dismissed", "clears", "ends investigation", "no evidence", "rumor", "false report",
]

BULLISH_KEYWORDS = [
    "超预期", "盈喜", "回购", "增持", "上调评级", "上调目标价", "新高", "大涨", "中标", "订单",
    "beats", "beat expectations", "upgrade", "raises guidance", "buyback", "repurchase",
    "record high", "outperform", "surge", "strong demand",
]

BEARISH_KEYWORDS = [
    "不及预期", "下调评级", "下调目标价", "下调指引", "大跌", "暴跌", "裁员", "盈利下滑", "失守",
    "misses", "missed estimates", "downgrade", "cuts guidance", "lowers outlook",
    "plunge", "layoff", "layoffs", "underperform", "slump", "disappoints",
]

# 常见港股简称映射，提升新闻实体相关性（统一使用 normalize_ticker 后的 4 位代码）
HK_NAME_ALIASES = {
    "0700.HK": ["腾讯", "tencent", "0700", "700"],
    "9988.HK": ["阿里", "alibaba", "baba", "9988"],
    "1810.HK": ["小米", "xiaomi", "1810"],
    "9868.HK": ["小鹏", "xpeng", "9868"],
    "2015.HK": ["理想", "li auto", "2015"],
    "6166.HK": ["剑桥", "cambridge", "cig", "6166"],
    "1211.HK": ["比亚迪", "byd", "1211"],
    "0941.HK": ["中移动", "中国移动", "china mobile", "0941"],
    "2513.HK": ["智谱", "zhipu", "z.ai", "2513"],
    "0100.HK": ["minimax", "稀宇", "0100"],
}


class EventSentimentReport(BaseModel):
    ticker: str
    as_of_date: str
    sentiment_score: float = 50.0        # 0(极度利空) ~ 100(极度利多)
    sentiment_label: str = "中性"
    hard_veto: bool = False              # True = 触发重大事件避雷熔断
    matched_count: int = 0               # 实体校验后的有效新闻数
    veto_reasons: list[str] = Field(default_factory=list)
    headlines: list[str] = Field(default_factory=list)


def _match_kw(text_lower: str, kw: str) -> bool:
    kw_l = kw.lower()
    if kw_l.isascii():
        return re.search(rf"\b{re.escape(kw_l)}\b", text_lower) is not None
    return kw_l in text_lower


def _is_negated(text_lower: str) -> bool:
    return any(_match_kw(text_lower, p) for p in NEGATION_PATTERNS)


def _is_relevant_headline(title: str, symbol: str, company_name: str | None) -> bool:
    tl = title.lower()
    candidates: list[str] = []
    if symbol.endswith(".HK"):
        digits = re.sub(r"\D", "", symbol)
        no_zero = digits.lstrip("0") or digits
        candidates.extend([digits.zfill(5), digits.zfill(4), no_zero])
        candidates.extend(HK_NAME_ALIASES.get(symbol, []))
        dyn_cn = get_ticker_name(symbol)
        if dyn_cn and dyn_cn != symbol:
            candidates.append(dyn_cn.lower())
            short_cn = dyn_cn.split("-")[0].split("－")[0].strip().lower()
            if len(short_cn) >= 2:
                candidates.append(short_cn)
    else:
        candidates.append(symbol.lower())
        dyn_cn = get_ticker_name(symbol)
        if dyn_cn and dyn_cn != symbol:
            candidates.append(dyn_cn.lower())

    if company_name:
        clean_cn = re.sub(r"\b(inc\.?|corp\.?|corporation|ltd\.?|limited|plc|holdings?|group|co\.?)\b", "", company_name, flags=re.I).strip()
        first_word = clean_cn.split()[0] if clean_cn else ""
        if len(first_word) >= 3:
            candidates.append(first_word.lower())

    return any(_match_kw(tl, c) for c in candidates if c)


def evaluate_headline_risk(items: list[tuple[str, float]], now_utc: datetime | None = None) -> tuple[float, bool, list[str]]:
    """对已过滤的 (标题, 距今天数) 列表执行分级避雷与时间衰减情绪打分。可独立单测。"""
    p1_hits: list[str] = []
    p2_hits: list[str] = []
    weighted_delta = 0.0
    total_w = 0.0

    for title, age_days in items:
        tl = title.lower()
        # 半衰期约 3 天：越近期的新闻权重越高
        w = math.exp(-max(0.0, age_days) / 4.3)
        total_w += w
        negated = _is_negated(tl)

        if not negated:
            hit_p1 = next((kw for kw in P1_VETO_KEYWORDS if _match_kw(tl, kw)), None)
            if hit_p1:
                p1_hits.append(f"P1高危[{hit_p1}]：{title[:68]}")
                weighted_delta -= 22.0 * w
                continue

            hit_p2 = next((kw for kw in P2_SOFT_RISK_KEYWORDS if _match_kw(tl, kw)), None)
            if hit_p2:
                p2_hits.append(f"P2风险[{hit_p2}]：{title[:68]}")
                weighted_delta -= 8.0 * w

        if any(_match_kw(tl, kw) for kw in BULLISH_KEYWORDS) and not negated:
            weighted_delta += 12.0 * w
        if any(_match_kw(tl, kw) for kw in BEARISH_KEYWORDS) and not negated:
            weighted_delta -= 12.0 * w

    veto_reasons = p1_hits + (p2_hits if len(p2_hits) >= 2 else [])
    hard_veto = len(p1_hits) > 0 or len(p2_hits) >= 2

    # 阻尼缩放：避免单一无关媒体刷屏造成 0/100 极端值
    damp = min(1.0, total_w / 3.0) if total_w > 0 else 0.0
    adj = (weighted_delta / max(total_w, 1.0)) * 2.2 * damp
    score = round(max(0.0, min(100.0, 50.0 + adj - (18.0 if hard_veto else 0.0))), 1)
    return score, hard_veto, veto_reasons[:3]


def _fetch_google_news_rss(
    query: str,
    is_hk: bool,
    limit: int = 18,
    timeout: int = 10,
    *,
    lang_cn: bool = False,
    max_age_days: float = 30.0,
) -> list[tuple[str, float]]:
    encoded = urllib.parse.quote(query)
    if lang_cn:
        url = f"https://news.google.com/rss/search?q={encoded}&hl=zh-CN&gl=CN&ceid=CN:zh-Hans"
    elif is_hk:
        url = f"https://news.google.com/rss/search?q={encoded}&hl=zh-HK&gl=HK&ceid=HK:zh-Hant"
    else:
        url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; QuantStudioPro/1.0)"})
    now = datetime.now(tz=timezone.utc)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        out: list[tuple[str, float]] = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            if not title:
                continue
            pub_raw = (item.findtext("pubDate") or "").strip()
            age_days = 3.0
            if pub_raw:
                try:
                    dt = parsedate_to_datetime(pub_raw)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_days = max(0.0, (now - dt.astimezone(timezone.utc)).total_seconds() / 86400.0)
                except Exception:
                    pass
            if age_days <= max_age_days:
                out.append((title, age_days))
        return out
    except Exception as exc:
        logger.warning("Google News RSS failed for %s: %s", query, exc)
        return []


@lru_cache(maxsize=128)
def _analyze_news_cached(symbol: str, company_name: str, day_key: str) -> EventSentimentReport:
    is_hk = symbol.endswith(".HK")
    dyn_cn = get_ticker_name(symbol)
    cn_clean = dyn_cn.split("-")[0].split("－")[0].strip() if (dyn_cn and dyn_cn != symbol) else ""
    if is_hk:
        aliases = HK_NAME_ALIASES.get(symbol, [])
        q_name = cn_clean or (aliases[0] if aliases else symbol.replace(".HK", ""))
        code5 = symbol.replace(".HK", "").zfill(5)
        query = f'("{q_name}" OR "{code5}")' if q_name != symbol.replace(".HK", "") else f'"{code5}"'
        raw_items = _fetch_google_news_rss(query, is_hk=True, lang_cn=True)
        if len(raw_items) < 3:
            raw_items.extend(_fetch_google_news_rss(f"{q_name} {code5}", is_hk=True, lang_cn=False))
    else:
        query = f"{symbol} stock"
        raw_items = _fetch_google_news_rss(query, is_hk=False)

    # v5.5.0 新闻缺失备源填充：当 Google RSS 返回不足 3 条时，回退扫描新浪 7x24 / 金十快讯中与本标的相关的实时快讯
    if len(raw_items) < 3:
        try:
            from quant_studio.data.cn_free_feeds import fetch_jin10_macro_flash, fetch_sina_7x24_flash

            for fl in fetch_sina_7x24_flash(limit=30, timeout=3) or []:
                if fl.content and _is_relevant_headline(fl.content, symbol, company_name or None):
                    raw_items.append((fl.content[:140], 0.2))
            for fl in fetch_jin10_macro_flash(limit=30, only_macro_relevant=False, timeout=3) or []:
                if fl.content and _is_relevant_headline(fl.content, symbol, company_name or None):
                    raw_items.append((fl.content[:140], 0.2))
        except Exception:
            pass
    # 实体相关性过滤 + 标题去重
    seen: set[str] = set()
    relevant: list[tuple[str, float]] = []
    for title, age in raw_items:
        norm_t = re.sub(r"\s+", " ", title.split(" - ")[0].lower()).strip()
        if norm_t in seen:
            continue
        if _is_relevant_headline(title, symbol, company_name or None):
            seen.add(norm_t)
            relevant.append((title, age))

    score, hard_veto, veto_reasons = evaluate_headline_risk(relevant)

    if hard_veto:
        label = "🚨 重大风险避雷 (VETO)"
    elif not relevant:
        label = "⚪ 近期无高相关新闻"
    elif score >= 63:
        label = "🟢 舆情偏多"
    elif score <= 37:
        label = "🔴 舆情偏空"
    else:
        label = "⚪ 舆情中性"

    return EventSentimentReport(
        ticker=symbol,
        as_of_date=day_key,
        sentiment_score=score,
        sentiment_label=label,
        hard_veto=hard_veto,
        matched_count=len(relevant),
        veto_reasons=veto_reasons,
        headlines=[t for t, _ in relevant[:6]],
    )


def fetch_news_event_report(ticker: str, company_name: str | None = None) -> EventSentimentReport:
    sym = normalize_ticker(ticker)
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _analyze_news_cached(sym, (company_name or "").strip(), day_key)
