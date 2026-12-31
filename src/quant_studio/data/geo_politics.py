from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import logging
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pydantic import BaseModel, Field

from quant_studio.data.cn_free_feeds import (
    fetch_cross_asset_pulse,
    fetch_jin10_macro_flash,
    fetch_live_vix_analysis,
    fetch_sina_7x24_flash,
)
from quant_studio.data.macro_fred import _fetch_fred_series

logger = logging.getLogger(__name__)

_RSS_CACHE: dict[str, tuple[float, list[dict[str, str]]]] = {}
_RSS_TTL_SEC = 600.0

_TRUMP_POLICY_KW = (
    "特朗普", "川普", "关税", "白宫", "制裁", "贸易战", "芯片禁令", "出口管制",
    "民主党", "共和党", "国会", "参议院", "众议院", "政府关门", "债务上限", "法案", "推特",
    "trump", "tariff", "tariffs", "white house", "sanction", "trade war", "export control", "truth social",
    "democrat", "democrats", "senate", "congress", "shutdown", "debt ceiling", "bipartisan", "twitter", "x.com",
)
_MACRO_DATA_KW = (
    "非农", "失业率", "cpi", "pce", "通胀", "美联储", "鲍威尔", "降息", "加息", "美债", "fomc", "gdp",
    "nonfarm", "payroll", "payrolls", "inflation", "federal reserve", "powell", "rate cut", "rate hike", "treasury",
)
_BLACK_SWAN_KW = (
    "黑天鹅", "崩盘", "熔断", "暴跌", "战争", "空袭", "导弹", "核", "银行倒闭", "违约", "流动性危机", "紧急降息", "闪崩",
    "black swan", "market crash", "circuit breaker", "airstrike", "missile", "bank failure", "default", "emergency cut", "flash crash",
)


class GeoPoliticalReport(BaseModel):
    as_of_date: str
    us_epu_latest: float | None = None
    us_epu_30d_avg: float | None = None
    cn_epu_latest: float | None = None
    stress_score: int = 25                                     # 0~100 综合政治/非农/黑天鹅压力分（永不 N/A）
    risk_level: str = "NORMAL"                                 # NORMAL / ELEVATED / HIGH_ALERT
    position_haircut: float = 1.0                              # 政治面仓位折算系数 (1.0 / 0.85 / 0.70)
    summary: str = "政策与地缘不确定性处于常规区间。"
    trump_policy_alerts: list[dict[str, str]] = Field(default_factory=list)
    macro_event_alerts: list[dict[str, str]] = Field(default_factory=list)
    black_swan_alerts: list[dict[str, str]] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)


def _fetch_google_news_rss(query: str, *, limit: int = 12, timeout: int = 6) -> list[dict[str, str]]:
    """免 Key 拉取 Google News 实时美国政策/特朗普/非农/黑天鹅英文头条（带 10 分钟缓存）。"""
    now = time.time()
    cached = _RSS_CACHE.get(query)
    if cached and (now - cached[0]) < _RSS_TTL_SEC:
        return list(cached[1])[:limit]

    q = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
    )
    items: list[dict[str, str]] = []
    try:
        raw = urllib.request.urlopen(req, timeout=timeout).read()
        root = ET.fromstring(raw)
        for it in root.findall(".//item")[: max(limit, 15)]:
            title = (it.findtext("title") or "").strip()
            pub = (it.findtext("pubDate") or "").strip()
            if title:
                items.append({"time": pub[:22], "title": title, "source": "US Wire / X-News"})
        _RSS_CACHE[query] = (now, items)
    except Exception as exc:
        logger.debug("Google News RSS failed (%s): %s", query, exc)
    return items[:limit]


def _classify_headlines(
    raw_items: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    trump_list: list[dict[str, str]] = []
    macro_list: list[dict[str, str]] = []
    swan_list: list[dict[str, str]] = []
    seen_titles: set[str] = set()

    for it in raw_items:
        txt = str(it.get("title") or "").strip()
        if not txt or txt[:45] in seen_titles:
            continue
        seen_titles.add(txt[:45])
        low = txt.lower()
        if any(k in low for k in _BLACK_SWAN_KW):
            swan_list.append(it)
        if any(k in low for k in _TRUMP_POLICY_KW):
            trump_list.append(it)
        if any(k in low for k in _MACRO_DATA_KW):
            macro_list.append(it)

    return trump_list[:6], macro_list[:6], swan_list[:6]


def fetch_geopolitical_report(*, force_refresh: bool = False, include_fred: bool = True) -> GeoPoliticalReport:
    """
    综合政治面、美国重磅宏观（非农/CPI/美联储）与黑天鹅实时监听雷达：
    1) 金十数据实时快讯（中文非农/美联储/特朗普/关税/地缘突发）
    2) Google News US RSS（英文白宫/特朗普/X舆情/非农/黑天鹅）
    3) FRED 政策不确定性指数（include_fred=True 时联网增强；前端准实时模式默认 False，避免 FRED 超时拖慢首屏）
    """
    if not include_fred:
        return _fetch_live_radar_fast(force_refresh=force_refresh)
    now_bucket = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d-%H")
    if force_refresh:
        _fetch_geo_cached.cache_clear()
        _RSS_CACHE.clear()
    return _fetch_geo_cached(now_bucket)


def _fetch_live_radar_fast(*, force_refresh: bool = False) -> GeoPoliticalReport:
    """准实时快讯雷达（~1秒返回）：直连金十快讯 + US实时新闻/特朗普/非农/黑天鹅，不阻塞等待 FRED。"""
    if force_refresh:
        _RSS_CACHE.clear()
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    sources: list[str] = []
    raw_news: list[dict[str, str]] = []

    try:
        flashes = fetch_jin10_macro_flash(limit=40, only_macro_relevant=False, timeout=4)
        if flashes:
            sources.append("金十实时快讯")
            for f in flashes:
                raw_news.append(
                    {
                        "time": str(f.time)[-8:] if f.time else "",
                        "title": f.content[:150],
                        "source": "金十数据",
                    }
                )
    except Exception as exc:
        logger.debug("Jin10 fast feed error: %s", exc)

    try:
        sina_flashes = fetch_sina_7x24_flash(limit=25, timeout=4)
        if sina_flashes:
            sources.append("新浪7×24快讯")
            for f in sina_flashes:
                raw_news.append(
                    {
                        "time": str(f.time)[-8:] if f.time else "",
                        "title": f.content[:150],
                        "source": "新浪财经",
                    }
                )
    except Exception as exc:
        logger.debug("Sina 7x24 fast feed error: %s", exc)

    rss_trump = _fetch_google_news_rss("Trump OR White House OR tariff OR trade war OR sanctions", limit=8, timeout=4)
    rss_dem = _fetch_google_news_rss("US Democrats OR Senate OR Congress OR debt ceiling OR China tech bill", limit=8, timeout=4)
    rss_x = _fetch_google_news_rss("site:x.com Trump OR Fed OR tariff OR Democrats OR stock market", limit=6, timeout=4)
    rss_macro = _fetch_google_news_rss("US nonfarm payrolls OR CPI OR Federal Reserve OR market crash", limit=8, timeout=4)
    if rss_trump or rss_dem or rss_x or rss_macro:
        sources.append("US两党/国会/X舆情专线")
        raw_news.extend(rss_trump)
        raw_news.extend(rss_dem)
        raw_news.extend(rss_x)
        raw_news.extend(rss_macro)

    trump_alerts, macro_alerts, swan_alerts = _classify_headlines(raw_news)

    # 跨资产真金白银共振验证（黄金/原油/纳指期货/汇率）+ VIX 恐慌指数联动
    cross_boost = 0
    try:
        ca = fetch_cross_asset_pulse(timeout=4, force_refresh=force_refresh)
        if ca.get("items"):
            sources.append("跨资产秒级期货/汇率")
        cross_boost = int(ca.get("risk_boost") or 0)
        for msg in ca.get("resonance_alerts") or []:
            if "黑天鹅" in msg or "冲击" in msg:
                swan_alerts.insert(0, {"time": "实时", "title": msg, "source": "跨资产共振"})
    except Exception:
        pass

    try:
        vix_info = fetch_live_vix_analysis(force_refresh=force_refresh)
        if vix_info:
            sources.append(f"VIX({vix_info['vix']})")
            if float(vix_info["vix"]) >= 25.0 or float(vix_info["chg_pct"]) >= 15.0:
                cross_boost += 18
                swan_alerts.insert(
                    0,
                    {
                        "time": "实时",
                        "title": f"⚠️ VIX 恐慌指数异动：{vix_info['vix']}（{vix_info['chg_pct']:+.2f}% · {vix_info['zone']}）— {vix_info['advice']}",
                        "source": "VIX恐慌指数",
                    },
                )
    except Exception:
        pass

    news_stress = len(swan_alerts) * 14.0 + len(trump_alerts) * 5.0 + min(len(macro_alerts), 4) * 2.5
    stress_score = int(round(min(100.0, max(12.0, 22.0 + news_stress * 0.6 + cross_boost))))

    risk = "NORMAL"
    haircut = 1.0
    notes: list[str] = []
    if len(swan_alerts) >= 3 or stress_score >= 72:
        risk, haircut = "HIGH_ALERT", 0.70
        notes.append(f"准实时政治/黑天鹅风险指数飙升至 {stress_score}/100，检测到高危突发事件，建议严控仓位")
    elif len(swan_alerts) >= 1 or len(trump_alerts) >= 3 or stress_score >= 50:
        risk, haircut = "ELEVATED", 0.85
        notes.append(f"准实时政治/政策波动指数偏高（{stress_score}/100），特朗普政策/关税或重磅宏观扰动增多，谨防隔夜跳空")
    else:
        notes.append(
            f"准实时政治与黑天鹅压力指数 {stress_score}/100（平稳），已实时抓取 {len(macro_alerts)} 条非农/美联储动态、"
            f"{len(trump_alerts)} 条特朗普/美国政策动态、{len(swan_alerts)} 条黑天鹅预警"
        )

    return GeoPoliticalReport(
        as_of_date=day_key,
        stress_score=stress_score,
        risk_level=risk,
        position_haircut=haircut,
        summary="；".join(notes) + "。",
        trump_policy_alerts=trump_alerts,
        macro_event_alerts=macro_alerts,
        black_swan_alerts=swan_alerts,
        sources_used=sources or ["离线兜底"],
    )


@lru_cache(maxsize=8)
def _fetch_geo_cached(hour_key: str) -> GeoPoliticalReport:
    day_key = hour_key[:10]
    us_epu, us_avg30, cn_epu = None, None, None
    sources: list[str] = []

    # 1. FRED 政策不确定性（若海外网络正常则补充精确数值）
    try:
        s_us = _fetch_fred_series("USEPUINDXD")
        if not s_us.empty:
            us_epu = round(float(s_us.iloc[-1]), 1)
            us_avg30 = round(float(s_us.tail(30).mean()), 1)
            sources.append("FRED_EPU")
    except Exception as exc:
        logger.debug("FRED USEPUINDXD unavailable: %s", exc)

    try:
        s_cn = _fetch_fred_series("CHNMAINLANDEPU")
        if not s_cn.empty:
            cn_epu = round(float(s_cn.iloc[-1]), 1)
    except Exception as exc:
        logger.debug("FRED CHNMAINLANDEPU unavailable: %s", exc)

    # 2. 金十数据 + 新浪 7×24 双活实时快讯（涵盖非农、CPI、美债、美联储、特朗普、港股政策与突发黑天鹅）
    raw_news: list[dict[str, str]] = []
    try:
        flashes = fetch_jin10_macro_flash(limit=35, only_macro_relevant=False, timeout=5)
        if flashes:
            sources.append("金十快讯")
            for f in flashes:
                raw_news.append(
                    {
                        "time": str(f.time)[-8:] if f.time else "",
                        "title": f.content[:140],
                        "source": "金十数据",
                    }
                )
    except Exception as exc:
        logger.debug("Jin10 feed error: %s", exc)

    try:
        sina_flashes = fetch_sina_7x24_flash(limit=25, timeout=5)
        if sina_flashes:
            sources.append("新浪7×24快讯")
            for f in sina_flashes:
                raw_news.append(
                    {
                        "time": str(f.time)[-8:] if f.time else "",
                        "title": f.content[:140],
                        "source": "新浪财经",
                    }
                )
    except Exception as exc:
        logger.debug("Sina 7x24 feed error: %s", exc)

    # 3. 实时美国政策/特朗普/民主党/国会/X舆情/非农/黑天鹅英文专线（Google News RSS，零 Key）
    rss_trump = _fetch_google_news_rss("Trump OR White House OR tariff OR trade war OR sanctions", limit=8)
    rss_dem = _fetch_google_news_rss("US Democrats OR Senate OR Congress OR debt ceiling OR China tech bill", limit=8)
    rss_x = _fetch_google_news_rss("site:x.com Trump OR Fed OR tariff OR Democrats OR stock market", limit=6)
    rss_macro = _fetch_google_news_rss("US nonfarm payrolls OR CPI OR Federal Reserve OR market crash", limit=8)
    if rss_trump or rss_dem or rss_x or rss_macro:
        sources.append("US两党/国会/X舆情专线")
        raw_news.extend(rss_trump)
        raw_news.extend(rss_dem)
        raw_news.extend(rss_x)
        raw_news.extend(rss_macro)

    trump_alerts, macro_alerts, swan_alerts = _classify_headlines(raw_news)

    # 4. 计算综合政治与黑天鹅压力分（0 ~ 100，彻底告别 N/A）
    base_score = 22.0
    if us_avg30 is not None:
        base_score = min(85.0, max(15.0, (us_avg30 / 300.0) * 70.0))
    news_stress = len(swan_alerts) * 14.0 + len(trump_alerts) * 5.0 + min(len(macro_alerts), 4) * 2.5
    stress_score = int(round(min(100.0, max(10.0, base_score + news_stress * 0.6))))

    risk = "NORMAL"
    haircut = 1.0
    notes: list[str] = []

    if (us_avg30 is not None and us_avg30 >= 250) or len(swan_alerts) >= 3 or stress_score >= 72:
        risk, haircut = "HIGH_ALERT", 0.70
        notes.append(f"综合政治/黑天鹅风险指数飙升至 {stress_score}/100，检测到高危突发事件或极端关税冲击，建议强制压缩仓位")
    elif (us_avg30 is not None and us_avg30 >= 180) or len(swan_alerts) >= 1 or len(trump_alerts) >= 3 or stress_score >= 50:
        risk, haircut = "ELEVATED", 0.85
        notes.append(f"综合政治/政策波动指数偏高（{stress_score}/100），特朗普政策/关税或重磅宏观数据扰动增多，谨防隔夜跳空")

    if cn_epu is not None and cn_epu >= 400:
        risk = "HIGH_ALERT" if risk == "HIGH_ALERT" else "ELEVATED"
        haircut = min(haircut, 0.80)
        notes.append(f"中国政策不确定性处于高位（{cn_epu}），港股风险溢价承压")

    if not notes:
        notes.append(
            f"实时政治与黑天鹅压力指数 {stress_score}/100（正常区间），已监听 {len(macro_alerts)} 条非农/美联储动态、"
            f"{len(trump_alerts)} 条特朗普/美国政策动态、{len(swan_alerts)} 条黑天鹅预警"
        )

    return GeoPoliticalReport(
        as_of_date=day_key,
        us_epu_latest=us_epu,
        us_epu_30d_avg=us_avg30,
        cn_epu_latest=cn_epu,
        stress_score=stress_score,
        risk_level=risk,
        position_haircut=haircut,
        summary="；".join(notes) + "。",
        trump_policy_alerts=trump_alerts,
        macro_event_alerts=macro_alerts,
        black_swan_alerts=swan_alerts,
        sources_used=sources or ["离线兜底"],
    )
