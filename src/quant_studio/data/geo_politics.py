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
    fetch_weekend_and_credit_proxies,
)
from quant_studio.data.macro_fred import _fetch_fred_series

logger = logging.getLogger(__name__)
_GEO_REV = 5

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
    "伊朗", "以色列", "中东", "霍尔木兹", "海峡", "报复", "袭击", "打击", "油价暴涨", "台海",
    "black swan", "market crash", "circuit breaker", "airstrike", "missile", "bank failure", "default", "emergency cut", "flash crash",
    "iran", "israel", "middle east", "hormuz", "retaliation", "airstrikes", "oil shock", "oil surge", "taiwan strait", "military strike",
)

_EVENT_CLUSTER_TOPICS: list[tuple[str, tuple[str, ...]]] = [
    ("middle_east_iran", ("伊朗", "以色列", "中东", "霍尔木兹", "iran", "israel", "middle east", "hormuz", "tehran")),
    ("taiwan_strait", ("台海", "台湾海峡", "taiwan strait")),
    ("us_tariff_trade", ("关税", "贸易战", "出口管制", "芯片禁令", "tariff", "tariffs", "trade war", "export control")),
    ("fed_rates", ("美联储", "鲍威尔", "降息", "加息", "fomc", "federal reserve", "powell", "rate cut", "rate hike")),
    ("us_macro_jobs_cpi", ("非农", "失业率", "cpi", "pce", "nonfarm", "payroll", "inflation")),
    ("banking_credit", ("银行倒闭", "违约", "流动性危机", "bank failure", "default", "credit crisis")),
]


class GeoPoliticalReport(BaseModel):
    as_of_date: str
    us_epu_latest: float | None = None
    us_epu_30d_avg: float | None = None
    cn_epu_latest: float | None = None
    stress_score: int = 25                                     # 0~100 综合政治/非农/黑天鹅压力分（永不 N/A）
    risk_level: str = "NORMAL"                                 # NORMAL / ELEVATED / HIGH_ALERT
    position_haircut: float = 1.0                              # 连续仓位折算系数 (1.00 ~ 0.35)
    session_state: str = "US_OPEN"                             # US_OPEN / HK_OPEN / EXTENDED_FUTURES / WEEKEND_CLOSED
    freeze_new_entries: bool = False                           # score >= 60 或周末未定价 Tier-0 事件 -> 冻结新开仓
    existing_position_audit_required: bool = False             # score >= 70 -> 触发存量持仓跳空/对冲体检
    unpriced_events_count: int = 0                             # 休市期尚未被市场定价的突发黑天鹅事件数
    data_freshness: dict[str, object] = Field(default_factory=dict)
    summary: str = "政策与地缘不确定性处于常规区间。"
    trump_policy_alerts: list[dict[str, str]] = Field(default_factory=list)
    macro_event_alerts: list[dict[str, str]] = Field(default_factory=list)
    black_swan_alerts: list[dict[str, str]] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)


def detect_market_session(now_utc: datetime | None = None) -> str:
    """v5.5.0 交易时段状态机（UTC 口径）：区分周末休市、美股盘中、港股盘中与盘外期货时段。"""
    dt = now_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    wd = dt.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
    h = dt.hour + dt.minute / 60.0
    # 周五 21:00 UTC 至 周日 22:00 UTC 为全球股市/股指期货周末休市窗口
    if (wd == 4 and h >= 21.0) or wd == 5 or (wd == 6 and h < 22.0):
        return "WEEKEND_CLOSED"
    # 美股常规交易时间（约 13:30 - 21:00 UTC，兼容夏令/冬令时）
    if 0 <= wd <= 4 and 13.5 <= h < 21.0:
        return "US_OPEN"
    # 港股常规交易时间（01:30 - 08:00 UTC = 09:30 - 16:00 HKT）
    if 0 <= wd <= 4 and 1.5 <= h < 8.0:
        return "HK_OPEN"
    return "EXTENDED_FUTURES"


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


def _item_decay_weight(
    item: dict[str, str],
    half_life_hours: float = 12.0,
    *,
    session_state: str = "US_OPEN",
) -> float:
    """v5.5.0 交易时间指数衰减：休市/周末期间冻结衰减（防止周六突发战争到周一开盘前衰减归零）。"""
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

    # 周末休市期间冻结衰减（48 小时内的事件按未定价事件保留满权重）；盘外期货时段衰减速率减半
    if session_state == "WEEKEND_CLOSED" and age_h <= 60.0:
        eff_age_h = 0.0
    elif session_state == "EXTENDED_FUTURES" and age_h <= 24.0:
        eff_age_h = age_h * 0.5
    else:
        eff_age_h = age_h
    return math.exp(-math.log(2.0) * min(eff_age_h, 168.0) / half_life_hours)


def _cluster_event_intensity(
    items: list[dict[str, str]],
    base_weight: float,
    *,
    session_state: str,
) -> tuple[float, int]:
    """
    v5.5.0 事件聚类去重：同一实体/主题被多家媒体转载时，只计一次核心烈度，
    额外来源仅给予小幅确认度加权（+15%/源，封顶 +30%），避免 3 家转述虚增 3 倍烈度。
    """
    clusters: dict[str, list[dict[str, str]]] = {}
    for idx, it in enumerate(items):
        low = str(it.get("title") or "").lower()
        topic = None
        for cid, kws in _EVENT_CLUSTER_TOPICS:
            if any(k in low for k in kws):
                topic = cid
                break
        key = topic or f"unique_{idx}"
        clusters.setdefault(key, []).append(it)

    total_intensity = 0.0
    for grp in clusters.values():
        max_w = max(_item_decay_weight(a, session_state=session_state) for a in grp)
        distinct_sources = len({str(a.get("source") or "") for a in grp})
        source_confirm = 1.0 + 0.15 * min(2, max(0, distinct_sources - 1))
        total_intensity += base_weight * max_w * source_confirm
    return total_intensity, len(clusters)


def _continuous_position_haircut(score: int) -> float:
    """v5.5.0 连续仓位折算函数：<=35 为 1.00，35~80 线性收紧至 0.50，80~100 线性收紧至 0.35。"""
    s = float(score)
    if s <= 35.0:
        return 1.0
    if s <= 80.0:
        return round(1.0 - (s - 35.0) / 45.0 * 0.50, 2)
    return round(max(0.35, 0.50 - (s - 80.0) / 20.0 * 0.15), 2)


def _compute_institutional_stress(
    *,
    trump_alerts: list[dict[str, str]],
    macro_alerts: list[dict[str, str]],
    swan_alerts: list[dict[str, str]],
    cross_boost: int = 0,
    vix_val: float | None = None,
    vix_chg_pct: float | None = None,
    us_epu_avg30: float | None = None,
    session_state: str = "US_OPEN",
    btc_24h_chg_pct: float | None = None,
    vix_stale: bool = False,
) -> tuple[int, str, float, str, bool, bool, int]:
    """
    v5.5.0 华尔街机构级风控压力指数（0 ~ 100）：
    1) 市场定价分（上限 48）：VIX Z-Score（若 stale 则显式降权披露）+ 波动率标准化跨资产 Z 共振 + BTC/信用代理
    2) 事件聚类分（上限 38）：休市冻结衰减 + 同事件聚类去重 + 饱和函数
    3) 分时段贝叶斯确认乘子：
       - 开盘平静 (US_OPEN/HK_OPEN 且 market_pts < 6) -> ×0.70 抑制标题党
       - 周末/休市 (WEEKEND_CLOSED/EXTENDED_FUTURES) -> ×1.00 中性（绝不把无报价误判为平静！）
       - 开盘共振 (market_pts >= 20 且 raw_news >= 14) -> ×1.15 共振放大
    4) 连续仓位折算 + 硬风控规则：score >= 60 或周末未定价黑天鹅 -> 冻结新开仓；score >= 70 -> 存量跳空体检
    """
    base_pts = 15.0
    if us_epu_avg30 is not None and us_epu_avg30 > 150.0:
        base_pts = min(24.0, 15.0 + 9.0 * (1.0 - math.exp(-(us_epu_avg30 - 150.0) / 120.0)))

    # 1) 市场真金白银连续映射
    vix_pts = 0.0
    if vix_val is not None:
        z_vix = max(0.0, (vix_val - 16.5) / 5.5)
        if vix_chg_pct is not None and vix_chg_pct > 5.0:
            z_vix += max(0.0, (vix_chg_pct - 5.0) / 25.0)
        vix_pts = 30.0 * (1.0 - math.exp(-0.55 * z_vix))
        if vix_stale:
            vix_pts *= 0.65

    ca_pts = 24.0 * (1.0 - math.exp(-max(0.0, float(cross_boost)) / 15.0))
    market_pts = min(48.0, vix_pts + ca_pts)

    # 2) 新闻事件：交易时间衰减 + 主题聚类去重
    news_swan = [a for a in swan_alerts if a.get("source") not in ("跨资产共振", "VIX恐慌指数", "24/7风险代理")]
    swan_int, swan_clusters = _cluster_event_intensity(news_swan, 1.15, session_state=session_state)
    trump_int, _ = _cluster_event_intensity(trump_alerts, 0.35, session_state=session_state)
    macro_int, _ = _cluster_event_intensity(macro_alerts, 0.25, session_state=session_state)
    raw_intensity = swan_int + trump_int + macro_int
    raw_news_pts = 36.0 * (1.0 - math.exp(-raw_intensity / 2.0))

    market_is_open = session_state in ("US_OPEN", "HK_OPEN")
    unpriced_events_count = swan_clusters if (not market_is_open and swan_clusters > 0) else 0

    # 3) 分时段贝叶斯确认乘子
    if not market_is_open:
        confirm_mult = 1.00
        confirm_tag = f"{session_state}·未定价中性保留"
    elif market_pts < 6.0:
        confirm_mult = 0.70
        confirm_tag = "盘中平静·抑制噪音"
    elif market_pts >= 20.0 and raw_news_pts >= 14.0:
        confirm_mult = 1.15
        confirm_tag = "盘中共振放大"
    else:
        confirm_mult = 1.00
        confirm_tag = "中性验证"

    eff_news_pts = min(38.0, raw_news_pts * confirm_mult)
    score = int(round(min(100.0, max(12.0, base_pts + market_pts + eff_news_pts))))
    haircut = _continuous_position_haircut(score)

    stale_note = "｜VIX过期(休市僵尸值)" if vix_stale else ""
    breakdown = (
        f"基准{int(round(base_pts))} + 市场Z-Score定价{int(round(market_pts))} "
        f"+ 聚类事件{int(round(eff_news_pts))}｜{confirm_tag}{stale_note}"
    )

    btc_shock = btc_24h_chg_pct is not None and btc_24h_chg_pct <= -4.0
    market_confirmed = (market_pts >= 16.0) or (vix_val is not None and not vix_stale and vix_val >= 22.0) or btc_shock
    weekend_severe = (not market_is_open) and unpriced_events_count >= 2

    freeze_new_entries = (score >= 60) or ((not market_is_open) and unpriced_events_count >= 1 and score >= 48)
    existing_audit_req = (score >= 70) or (weekend_severe and btc_shock)

    if (score >= 70 and (market_confirmed or weekend_severe)) or existing_audit_req:
        risk_level = "HIGH_ALERT"
        haircut = min(haircut, 0.55)
        summary = (
            f"高危黑天鹅/跨资产共振预警（{score}/100：{breakdown}），"
            f"已冻结新开仓并要求存量持仓跳空/对冲体检，建议总仓位上限折算至 {int(round(haircut * 100))}%。"
        )
    elif score >= 48 or ((not market_is_open) and unpriced_events_count >= 1):
        risk_level = "ELEVATED"
        haircut = min(haircut, 0.85)
        unpriced_note = f"含 {unpriced_events_count} 类休市未定价突发事件，" if unpriced_events_count > 0 else ""
        freeze_note = "已冻结新开仓，" if freeze_new_entries else ""
        summary = (
            f"地缘/政策风险升温（{score}/100：{breakdown}），{unpriced_note}{freeze_note}"
            f"存在显著隔夜/周一跳空风险，建议仓位上限折算至 {int(round(haircut * 100))}%。"
        )
    else:
        risk_level = "NORMAL"
        summary = (
            f"宏观与地缘风控平稳（{score}/100：{breakdown}），已实时监听 {len(macro_alerts)} 条宏观、"
            f"{len(trump_alerts)} 条两党/关税及 {len(swan_alerts)} 条突发动态。"
        )
    return score, risk_level, haircut, summary, freeze_new_entries, existing_audit_req, unpriced_events_count


_GEO_SNAPSHOT_LOCK_TS: float = 0.0
_GEO_SNAPSHOT_CACHE: GeoPoliticalReport | None = None
_GEO_SNAPSHOT_TTL_SEC = 120.0
_FRED_EPU_DAY_CACHE: dict[str, tuple[float | None, float | None, float | None]] = {}


def fetch_geopolitical_report(*, force_refresh: bool = False, include_fred: bool = True) -> GeoPoliticalReport:
    """
    v5.7.1 进程内单一事实源快照（TTL 120 秒）：
    - run_macro_hmm_regime、recommend_long_short、FusionSignalEngine、常驻巡检线程与飞书首报
      共用同一份带时间戳的 GeoPoliticalReport，彻底消灭 62 vs 63 vs 73 三口径分叉；
    - FRED EPU 按交易日缓存（绝不阻塞实时巡检），无论 include_fred True/False 基准分完全一致。
    """
    global _GEO_SNAPSHOT_LOCK_TS, _GEO_SNAPSHOT_CACHE
    now = time.time()
    if (not force_refresh) and _GEO_SNAPSHOT_CACHE is not None and (now - _GEO_SNAPSHOT_LOCK_TS) < _GEO_SNAPSHOT_TTL_SEC:
        return _GEO_SNAPSHOT_CACHE
    if force_refresh:
        _RSS_CACHE.clear()
    rep = _build_geopolitical_report(include_fred=True, force_refresh=force_refresh)
    _GEO_SNAPSHOT_CACHE = rep
    _GEO_SNAPSHOT_LOCK_TS = now
    return rep


def _build_geopolitical_report(*, include_fred: bool = True, force_refresh: bool = False) -> GeoPoliticalReport:
    if force_refresh:
        _RSS_CACHE.clear()
    now_utc = datetime.now(tz=timezone.utc)
    day_key = now_utc.strftime("%Y-%m-%d")
    session_state = detect_market_session(now_utc)
    us_epu, us_avg30, cn_epu = None, None, None
    sources: list[str] = []
    raw_news: list[dict[str, str]] = []

    if include_fred:
        if day_key in _FRED_EPU_DAY_CACHE:
            us_epu, us_avg30, cn_epu = _FRED_EPU_DAY_CACHE[day_key]
            if us_epu is not None:
                sources.append("FRED_EPU")
        else:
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
            _FRED_EPU_DAY_CACHE[day_key] = (us_epu, us_avg30, cn_epu)

    # 1. 中文双活实时快讯（金十 + 新浪 7×24）
    try:
        flashes = fetch_jin10_macro_flash(limit=40, only_macro_relevant=False, timeout=4)
        if flashes:
            sources.append("金十实时快讯")
            for f in flashes:
                raw_news.append({"time": str(f.time)[-8:] if f.time else "", "title": f.content[:150], "source": "金十数据"})
    except Exception as exc:
        logger.debug("Jin10 feed error: %s", exc)

    try:
        sina_flashes = fetch_sina_7x24_flash(limit=25, timeout=4)
        if sina_flashes:
            sources.append("新浪7×24快讯")
            for f in sina_flashes:
                raw_news.append({"time": str(f.time)[-8:] if f.time else "", "title": f.content[:150], "source": "新浪财经"})
    except Exception as exc:
        logger.debug("Sina 7x24 feed error: %s", exc)

    # 2. 英文 5 条专线（新增中东/伊朗/战争/霍尔木兹海峡/能源冲击专线）
    rss_queries = [
        ("Trump OR White House OR tariff OR trade war OR sanctions", 8),
        ("US Democrats OR Senate OR Congress OR debt ceiling OR China tech bill", 6),
        ("site:x.com Trump OR Fed OR tariff OR Iran OR stock market", 6),
        ("US nonfarm payrolls OR CPI OR Federal Reserve OR market crash", 8),
        ("Iran OR Israel OR Middle East OR airstrike OR missile OR Strait of Hormuz OR oil shock OR Taiwan Strait", 10),
    ]
    rss_hits = 0
    for q, lim in rss_queries:
        items = _fetch_google_news_rss(q, limit=lim, timeout=4)
        if items:
            rss_hits += len(items)
            raw_news.extend(items)
    if rss_hits > 0:
        sources.append("US政治/宏观/地缘冲突专线")

    trump_alerts, macro_alerts, swan_alerts = _classify_headlines(raw_news)

    # 3. 跨资产真金白银脉冲（黄金/布伦特/纳指/恒指/汇率）+ 24/7 BTC 代理 + 信用利差 + VIX 新鲜度检验
    cross_boost = 0
    brent_chg: float | None = None
    try:
        ca = fetch_cross_asset_pulse(timeout=4, force_refresh=force_refresh)
        if ca.get("items"):
            sources.append("跨资产Z-Score期货/汇率")
        cross_boost += int(ca.get("risk_boost") or 0)
        brent_chg = ca.get("brent_chg_pct")
        for msg in ca.get("resonance_alerts") or []:
            if "黑天鹅" in msg or "冲击" in msg:
                swan_alerts.insert(0, {"time": "实时", "title": msg, "source": "跨资产共振"})
    except Exception:
        pass

    btc_chg: float | None = None
    hyg_lqd_chg: float | None = None
    us10y_bps: float | None = None
    try:
        proxies = fetch_weekend_and_credit_proxies(timeout=4, force_refresh=force_refresh)
        btc_chg = proxies.get("btc_24h_chg_pct")
        hyg_lqd_chg = proxies.get("hyg_lqd_chg_pct")
        us10y_bps = proxies.get("us10y_chg_bps")
        cross_boost += int(proxies.get("risk_boost") or 0)
        if btc_chg is not None:
            sources.append(f"BTC_24h({btc_chg:+.1f}%)")
        for msg in proxies.get("alerts") or []:
            swan_alerts.insert(0, {"time": "实时", "title": msg, "source": "24/7风险代理"})
    except Exception:
        pass

    vix_val: float | None = None
    vix_chg: float | None = None
    vix_stale = session_state == "WEEKEND_CLOSED"
    try:
        vix_info = fetch_live_vix_analysis(force_refresh=force_refresh)
        if vix_info:
            vix_val = float(vix_info["vix"])
            vix_chg = float(vix_info["chg_pct"])
            as_of_ts = float(vix_info.get("as_of_ts") or 0.0)
            if as_of_ts > 0 and (time.time() - as_of_ts) > 36 * 3600:
                vix_stale = True
            sources.append(f"VIX({vix_info['vix']}{'*stale' if vix_stale else ''})")
            if (not vix_stale) and (vix_val >= 25.0 or vix_chg >= 15.0):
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

    _translate_alert_lists(trump_alerts, macro_alerts, swan_alerts)

    stress_score, risk, haircut, summary_txt, freeze_new, audit_req, unpriced_cnt = _compute_institutional_stress(
        trump_alerts=trump_alerts,
        macro_alerts=macro_alerts,
        swan_alerts=swan_alerts,
        cross_boost=cross_boost,
        vix_val=vix_val,
        vix_chg_pct=vix_chg,
        us_epu_avg30=us_avg30,
        session_state=session_state,
        btc_24h_chg_pct=btc_chg,
        vix_stale=vix_stale,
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
        session_state=session_state,
        freeze_new_entries=freeze_new,
        existing_position_audit_required=audit_req,
        unpriced_events_count=unpriced_cnt,
        data_freshness={
            "session_state": session_state,
            "vix_stale": vix_stale,
            "vix_val": vix_val,
            "brent_chg_pct": brent_chg,
            "btc_24h_chg_pct": btc_chg,
            "hyg_lqd_chg_pct": hyg_lqd_chg,
            "us10y_chg_bps": us10y_bps,
        },
        summary=summary_txt,
        trump_policy_alerts=trump_alerts,
        macro_event_alerts=macro_alerts,
        black_swan_alerts=swan_alerts,
        sources_used=sources or ["离线兜底"],
    )
