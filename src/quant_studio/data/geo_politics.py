from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
import json
import logging
import math
import re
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
_GEO_REV = 4

_RSS_CACHE: dict[str, tuple[float, list[dict[str, str]]]] = {}
_RSS_TTL_SEC = 600.0
_RETROSPECTIVE_KW = ("looking back", "year in review", "impact on stock markets", "how to trade", "what to know")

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


@lru_cache(maxsize=512)
def _translate_en_to_zh(text: str) -> str:
    """免 Key 将英文头条翻译为中文（带进程内缓存，超时或异常时静默保留英文原文）。"""
    s = (text or "").strip()
    if not s:
        return s
    # 若本身已包含足够中文字符则跳过翻译
    zh_chars = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    if zh_chars >= 4:
        return s
    url = (
        "https://translate.googleapis.com/translate_a/single?"
        "client=gtx&sl=en&tl=zh-CN&dt=t&q=" + urllib.parse.quote(s[:240])
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        raw = urllib.request.urlopen(req, timeout=2.5).read().decode("utf-8", errors="ignore")
        data = json.loads(raw)
        zh = "".join(seg[0] for seg in (data[0] or []) if seg and seg[0]).strip()
        return zh or s
    except Exception:
        return s


def _translate_alert_lists(
    *lists: list[dict[str, str]],
) -> None:
    """并发翻译所有英文预警标题（~250ms 完成，且命中缓存后 0ms）。"""
    targets: list[dict[str, str]] = []
    for lst in lists:
        for item in lst:
            t = str(item.get("title") or "")
            if sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff") < 4:
                targets.append(item)
    if not targets:
        return
    with ThreadPoolExecutor(max_workers=6) as ex:
        translated = list(ex.map(lambda it: _translate_en_to_zh(str(it.get("title") or "")), targets))
    for item, zh in zip(targets, translated):
        if zh:
            item["title"] = zh


def _fetch_google_news_rss(
    query: str,
    *,
    limit: int = 12,
    timeout: int = 6,
    max_age_days: int = 7,
) -> list[dict[str, str]]:
    """免 Key 拉取最近 max_age_days（默认 7 天）内的美国政策/特朗普/非农/黑天鹅英文头条，过滤陈年旧闻。"""
    cache_key = f"{query}|d={max_age_days}"
    now = time.time()
    cached = _RSS_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _RSS_TTL_SEC:
        return [dict(x) for x in cached[1][:limit]]

    q = urllib.parse.quote(f"{query} when:{max_age_days}d")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
    )
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    parsed: list[tuple[datetime, dict[str, str]]] = []
    try:
        raw = urllib.request.urlopen(req, timeout=timeout).read()
        root = ET.fromstring(raw)
        for it in root.findall(".//item")[: max(limit * 2, 18)]:
            title = (it.findtext("title") or "").strip()
            pub = (it.findtext("pubDate") or "").strip()
            if not title:
                continue
            low = title.lower()
            if any(rk in low for rk in _RETROSPECTIVE_KW):
                continue
            pub_dt = datetime.now(timezone.utc)
            time_str = "近期"
            if pub:
                try:
                    pub_dt = parsedate_to_datetime(pub)
                    if pub_dt.tzinfo is None:
                        pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                    if pub_dt < cutoff:
                        continue
                    time_str = pub_dt.strftime("%m-%d %H:%M")
                except Exception:
                    time_str = pub[:16]
            parsed.append((pub_dt, {"time": time_str, "title": title, "source": "US Wire / X-News", "_age_h": f"{max(0.0, (datetime.now(timezone.utc) - pub_dt).total_seconds() / 3600.0):.2f}"}))
        parsed.sort(key=lambda x: x[0], reverse=True)
        items = [x[1] for x in parsed]
        _RSS_CACHE[cache_key] = (now, items)
    except Exception as exc:
        logger.debug("Google News RSS failed (%s): %s", query, exc)
        items = []
    return [dict(x) for x in items[:limit]]


def _classify_headlines(
    raw_items: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    trump_list: list[dict[str, str]] = []
    macro_list: list[dict[str, str]] = []
    swan_list: list[dict[str, str]] = []
    seen_sigs: set[str] = set()

    for it in raw_items:
        txt = str(it.get("title") or "").strip()
        # 去重：去掉媒体后缀后按核心词签名去重，避免同一事件被多家媒体重复计分
        core = re.sub(r"\s*-\s*[^-]+$", "", txt).lower()
        sig = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", core)[:28]
        if not txt or not sig or sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        low = txt.lower()
        if any(k in low for k in _BLACK_SWAN_KW):
            swan_list.append(dict(it))
        if any(k in low for k in _TRUMP_POLICY_KW):
            trump_list.append(dict(it))
        if any(k in low for k in _MACRO_DATA_KW):
            macro_list.append(dict(it))

    return trump_list[:6], macro_list[:6], swan_list[:6]


def _item_decay_weight(item: dict[str, str], half_life_hours: float = 12.0) -> float:
    """指数时间衰减权重：w(t) = exp(-ln(2) * age_h / half_life_h)，12h 半衰期。"""
    raw_age = item.get("_age_h")
    age_h: float | None = None
    if raw_age is not None:
        try:
            age_h = max(0.0, float(raw_age))
        except Exception:
            age_h = None
    if age_h is None:
        t_str = str(item.get("time") or "").strip()
        if t_str == "实时":
            age_h = 0.0
        elif re.match(r"^\d{2}:\d{2}(:\d{2})?$", t_str):
            # 金十 / 新浪当日快讯 HH:MM:SS（北京时间）
            try:
                now_bjt = datetime.now(timezone.utc) + timedelta(hours=8)
                parts = [int(x) for x in t_str.split(":")]
                dt_bjt = now_bjt.replace(hour=parts[0], minute=parts[1], second=parts[2] if len(parts) > 2 else 0)
                diff_h = (now_bjt - dt_bjt).total_seconds() / 3600.0
                if diff_h < -1.0:
                    diff_h += 24.0
                age_h = max(0.0, diff_h)
            except Exception:
                age_h = 3.0
        else:
            age_h = 18.0
    return math.exp(-math.log(2.0) * min(age_h, 168.0) / half_life_hours)


def _compute_institutional_stress(
    *,
    trump_alerts: list[dict[str, str]],
    macro_alerts: list[dict[str, str]],
    swan_alerts: list[dict[str, str]],
    cross_boost: int = 0,
    vix_val: float | None = None,
    vix_chg_pct: float | None = None,
    us_epu_avg30: float | None = None,
) -> tuple[int, str, float, str]:
    """
    华尔街机构级风控压力指数（0 ~ 100）：
    1) 连续 VIX Z-Score（中枢 16.5, σ=5.5）+ 跨资产饱和曲线（市场定价分，上限 48）
    2) 12 小时半衰期指数时间衰减 + 边际递减饱和函数 1 - exp(-x/k)（新闻事件分，上限 30）
    3) 贝叶斯市场确认乘子：市场平静时抑制纯新闻噪音（×0.70），共振飙升时放大（×1.15）
    """
    base_pts = 15.0
    if us_epu_avg30 is not None and us_epu_avg30 > 150.0:
        base_pts = min(24.0, 15.0 + 9.0 * (1.0 - math.exp(-(us_epu_avg30 - 150.0) / 120.0)))

    # 1) 市场真金白银连续映射（STLFSI Z-Score 思想，消除阶梯跳变）
    vix_pts = 0.0
    if vix_val is not None:
        z_vix = max(0.0, (vix_val - 16.5) / 5.5)
        if vix_chg_pct is not None and vix_chg_pct > 5.0:
            z_vix += max(0.0, (vix_chg_pct - 5.0) / 25.0)
        vix_pts = 30.0 * (1.0 - math.exp(-0.55 * z_vix))

    ca_pts = 20.0 * (1.0 - math.exp(-max(0.0, float(cross_boost)) / 14.0))
    market_pts = min(48.0, vix_pts + ca_pts)

    # 2) 新闻事件：12h 指数时间衰减 + 饱和压缩曲线
    news_swan = [a for a in swan_alerts if a.get("source") not in ("跨资产共振", "VIX恐慌指数")]
    raw_intensity = (
        sum(1.00 * _item_decay_weight(a) for a in news_swan)
        + sum(0.35 * _item_decay_weight(a) for a in trump_alerts)
        + sum(0.25 * _item_decay_weight(a) for a in macro_alerts)
    )
    raw_news_pts = 30.0 * (1.0 - math.exp(-raw_intensity / 2.2))

    # 3) 贝叶斯市场确认乘子（市场未动 -> 抑制标题党；真金白银共振 -> 放大）
    if market_pts < 6.0:
        confirm_mult = 0.70
        confirm_tag = "市场平静·抑制噪音"
    elif market_pts >= 20.0 and raw_news_pts >= 14.0:
        confirm_mult = 1.15
        confirm_tag = "市场共振放大"
    else:
        confirm_mult = 1.00
        confirm_tag = "中性验证"

    eff_news_pts = min(34.0, raw_news_pts * confirm_mult)
    score = int(round(min(100.0, max(12.0, base_pts + market_pts + eff_news_pts))))
    breakdown = (
        f"基准{int(round(base_pts))} + 市场Z-Score定价{int(round(market_pts))} "
        f"+ 衰减新闻{int(round(eff_news_pts))}｜{confirm_tag}"
    )

    market_confirmed = (market_pts >= 16.0) or (vix_val is not None and vix_val >= 22.0)
    if score >= 70 and market_confirmed:
        return (
            score,
            "HIGH_ALERT",
            0.70,
            f"高危黑天鹅/市场共振预警（{score}/100：{breakdown}），跨资产/VIX 与突发事件同步升级，建议严控仓位。",
        )
    if score >= 48:
        return (
            score,
            "ELEVATED",
            0.85,
            f"局部政策/地缘扰动升温（{score}/100：{breakdown}），市场整体尚未恐慌但存在隔夜跳空风险，建议控制单票仓位。",
        )
    return (
        score,
        "NORMAL",
        1.0,
        f"宏观与政治风控平稳（{score}/100：{breakdown}），已实时监听 {len(macro_alerts)} 条宏观、{len(trump_alerts)} 条两党/关税及 {len(swan_alerts)} 条突发动态。",
    )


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

    vix_val: float | None = None
    vix_chg: float | None = None
    try:
        vix_info = fetch_live_vix_analysis(force_refresh=force_refresh)
        if vix_info:
            vix_val = float(vix_info["vix"])
            vix_chg = float(vix_info["chg_pct"])
            sources.append(f"VIX({vix_info['vix']})")
            if vix_val >= 25.0 or vix_chg >= 15.0:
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

    # 自动将英文头条并发翻译为中文（带缓存）
    _translate_alert_lists(trump_alerts, macro_alerts, swan_alerts)

    stress_score, risk, haircut, summary_txt = _compute_institutional_stress(
        trump_alerts=trump_alerts,
        macro_alerts=macro_alerts,
        swan_alerts=swan_alerts,
        cross_boost=cross_boost,
        vix_val=vix_val,
        vix_chg_pct=vix_chg,
    )

    return GeoPoliticalReport(
        as_of_date=day_key,
        stress_score=stress_score,
        risk_level=risk,
        position_haircut=haircut,
        summary=summary_txt,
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

    _translate_alert_lists(trump_alerts, macro_alerts, swan_alerts)

    # 4. 计算市场锚定型综合政治与黑天鹅压力分（0 ~ 100）
    stress_score, risk, haircut, summary_txt = _compute_institutional_stress(
        trump_alerts=trump_alerts,
        macro_alerts=macro_alerts,
        swan_alerts=swan_alerts,
        us_epu_avg30=us_avg30,
    )
    if cn_epu is not None and cn_epu >= 400:
        risk = "HIGH_ALERT" if risk == "HIGH_ALERT" else "ELEVATED"
        haircut = min(haircut, 0.80)
        summary_txt += f" 中国政策不确定性偏高（{cn_epu}），港股风险溢价承压。"

    return GeoPoliticalReport(
        as_of_date=day_key,
        us_epu_latest=us_epu,
        us_epu_30d_avg=us_avg30,
        cn_epu_latest=cn_epu,
        stress_score=stress_score,
        risk_level=risk,
        position_haircut=haircut,
        summary=summary_txt,
        trump_policy_alerts=trump_alerts,
        macro_event_alerts=macro_alerts,
        black_swan_alerts=swan_alerts,
        sources_used=sources or ["离线兜底"],
    )
