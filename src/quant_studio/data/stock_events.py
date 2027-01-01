"""个股重大事件日历与风险动态监测（财报日 · 除息日 · 解禁/减持/配股/回购/最新公告，零 Key）。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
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
from quant_studio.data.yf_guard import is_crumb_error, is_yf_crumb_blocked, safe_yf_info, trip_yf_crumb_breaker
from quant_studio.screener.universe import get_ticker_name

logger = logging.getLogger(__name__)

_EVENT_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_EVENT_TTL_SEC = 60.0  # 1 分钟准实时单股事件监测
_STOCK_EVENTS_REV = 6

_BLOWUP_CRITICAL_KW = (
    "财务造假", "造假", "审计辞任", "核数师辞任", "退市", "停牌", "证监会调查", "立案调查",
    "债务违约", "破产", "清盘", "做空报告", "沽空报告", "集体诉讼", "实控人被查", "暴雷",
    "fraud", "sec probe", "sec investigation", "delisting", "trading halt", "halted",
    "bankruptcy", "auditor resign", "short seller report", "class action", "accounting irregularities",
)
_RISK_EVENT_KW = (
    "解禁", "减持", "配股", "增发", "供股", "折价配售", "大股东出售", "业绩预警", "盈警",
    "lock-up", "lockup", "insider selling", "secondary offering", "dilution", "profit warning", "downgrade",
)
_POSITIVE_EVENT_KW = (
    "回购", "增持", "盈喜", "超预期", "分红", "特别股息",
    "buyback", "repurchase", "beats estimates", "raises guidance", "upgrade",
)


def _fetch_stock_rss(
    query: str,
    *,
    hl: str = "zh-CN",
    gl: str = "CN",
    ceid: str = "CN:zh-Hans",
    limit: int = 8,
    max_age_days: int = 90,
) -> list[dict[str, str]]:
    """仅拉取最近 max_age_days（默认 90 天 / 3 个月）内的最新公告与事件新闻，过滤陈年旧闻。"""
    q = urllib.parse.quote(f"{query} when:{max_age_days}d")
    url = f"https://news.google.com/rss/search?q={q}&hl={hl}&gl={gl}&ceid={ceid}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    parsed_items: list[tuple[datetime, dict[str, str]]] = []
    try:
        raw = urllib.request.urlopen(req, timeout=4).read()
        root = ET.fromstring(raw)
        for it in root.findall(".//item")[: max(limit * 2, 16)]:
            title = (it.findtext("title") or "").strip()
            pub = (it.findtext("pubDate") or "").strip()
            if not title:
                continue
            pub_dt = datetime.now(timezone.utc)
            date_str = ""
            if pub:
                try:
                    pub_dt = parsedate_to_datetime(pub)
                    if pub_dt.tzinfo is None:
                        pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                    if pub_dt < cutoff:
                        continue
                    date_str = pub_dt.strftime("%Y-%m-%d")
                except Exception:
                    date_str = pub[:16]
            parsed_items.append((pub_dt, {"time": date_str, "title": title}))
    except Exception as exc:
        logger.debug("Stock RSS failed (%s): %s", query, exc)
    parsed_items.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in parsed_items[:limit]]


def _compute_ipo_lockup_info(
    sym: str,
    info_dict: dict[str, Any] | None = None,
    first_trade_raw: Any = None,
) -> dict[str, Any]:
    """
    基于上市首日（history_metadata.firstTradeDate 或 info.firstTradeDateMilliseconds）与港/美股法定禁售规则，
    计算精确 IPO 解禁日与倒计时：
    - 港股（主板上市规则第 10.07 条）：上市满 6 个月（基石/Pre-IPO 解禁）+ 满 12 个月（控股股东解禁）
    - 美股：上市满 180 天（标准 IPO 锁定期届满）
    """
    out: dict[str, Any] = {
        "listing_date": None,
        "next_lockup_date": None,
        "next_lockup_days": None,
        "next_lockup_label": "已过IPO禁售期（全流通）",
    }
    list_dt = None
    if first_trade_raw is not None:
        try:
            if isinstance(first_trade_raw, (int, float)):
                ts_val = float(first_trade_raw)
                if ts_val > 1e11:
                    ts_val /= 1000.0
                list_dt = datetime.fromtimestamp(ts_val, tz=timezone.utc).date()
            else:
                list_dt = pd.Timestamp(first_trade_raw).date()
        except Exception:
            list_dt = None
    if list_dt is None and info_dict:
        ft_ms = info_dict.get("firstTradeDateMilliseconds")
        if ft_ms:
            try:
                list_dt = datetime.fromtimestamp(float(ft_ms) / 1000.0, tz=timezone.utc).date()
            except Exception:
                list_dt = None
    if list_dt is None:
        return out

    out["listing_date"] = list_dt.isoformat()
    today = datetime.now(timezone.utc).date()

    def _add_months(d, months: int):
        y = d.year + (d.month - 1 + months) // 12
        m = (d.month - 1 + months) % 12 + 1
        # 处理月底天数溢出（如 8月31日 + 6个月 -> 2月28日）
        for day in (d.day, 30, 29, 28):
            try:
                return d.replace(year=y, month=m, day=day)
            except ValueError:
                continue
        return d

    candidates: list[tuple[Any, str]] = []
    if sym.endswith(".HK"):
        candidates.append((_add_months(list_dt, 6), "6个月基石/Pre-IPO解禁"))
        candidates.append((_add_months(list_dt, 12), "12个月控股股东解禁"))
    else:
        candidates.append((list_dt + timedelta(days=180), "180天IPO锁定期届满"))

    upcoming = [(dt, lbl) for dt, lbl in candidates if dt >= today]
    if upcoming:
        upcoming.sort(key=lambda x: x[0])
        nxt_dt, nxt_lbl = upcoming[0]
        days_left = (nxt_dt - today).days
        out["next_lockup_date"] = nxt_dt.isoformat()
        out["next_lockup_days"] = days_left
        out["next_lockup_label"] = nxt_lbl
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
    lockup_info: dict[str, Any] = {
        "listing_date": None,
        "next_lockup_date": None,
        "next_lockup_days": None,
        "next_lockup_label": "ETF无解禁" if is_etf else "已过IPO禁售期（全流通）",
    }
    if not is_etf:
        tk_obj = None
        try:
            tk_obj = yf.Ticker(sym)
        except Exception:
            tk_obj = None

        if tk_obj is not None:
            # 1) 独立获取除权除息日（Yahoo 401 熔断或缺失时，美股自动切 Nasdaq 官方 API 互补）
            if not is_yf_crumb_blocked():
                try:
                    cal = getattr(tk_obj, "calendar", None)
                    if isinstance(cal, dict):
                        raw_ex = cal.get("Ex-Dividend Date")
                        if raw_ex is not None:
                            ex_div_date = str(pd.Timestamp(raw_ex).date())
                except Exception as exc:
                    if is_crumb_error(exc):
                        trip_yf_crumb_breaker(900.0)
            if ex_div_date is None and not sym.endswith(".HK"):
                from quant_studio.data.alt_fundamentals import fetch_nasdaq_ex_dividend

                ex_div_date = fetch_nasdaq_ex_dividend(sym)

            # 2) 独立获取上市首日：优先直连 Yahoo v8 chart meta.firstTradeDate（150ms、免版本差异与404），兜底 history_metadata / info
            first_trade_raw = None
            try:
                import json as _json
                _c_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range=5d&interval=1d"
                _c_req = urllib.request.Request(_c_url, headers={"User-Agent": "Mozilla/5.0"})
                _c_raw = urllib.request.urlopen(_c_req, timeout=4).read().decode("utf-8", errors="ignore")
                _c_data = _json.loads(_c_raw)
                first_trade_raw = (((_c_data.get("chart") or {}).get("result") or [{}])[0].get("meta") or {}).get("firstTradeDate")
            except Exception:
                first_trade_raw = None

            if first_trade_raw is None:
                try:
                    hm = getattr(tk_obj, "history_metadata", None)
                    if isinstance(hm, dict):
                        first_trade_raw = hm.get("firstTradeDate")
                except Exception:
                    pass

            info_d = None
            if first_trade_raw is None:
                info_d = safe_yf_info(tk_obj) or None

            lockup_info = _compute_ipo_lockup_info(sym, info_d, first_trade_raw=first_trade_raw)

    # 定向拉取个股动态（解禁/减持/配股/回购/财报/暴雷，带括号精确匹配 5 位港股码与中文名）
    news_items: list[dict[str, str]] = []
    if sym.endswith(".HK"):
        code5 = sym.replace(".HK", "").zfill(5)
        name_part = f'("{cn_name}" OR "{code5}")' if cn_name != sym else f'"{code5}"'
        q_cn = f'{name_part} (解禁 OR 减持 OR 配股 OR 回购 OR 财报 OR 停牌 OR 暴雷 OR 调查)'
        news_items.extend(_fetch_stock_rss(q_cn, hl="zh-CN", gl="CN", ceid="CN:zh-Hans", limit=8))
    else:
        q_en = f'"{sym}" (earnings OR lockup OR offering OR buyback OR fraud OR SEC OR delisting OR halt)'
        news_items.extend(_fetch_stock_rss(q_en, hl="en-US", gl="US", ceid="US:en", limit=8))
        if cn_name != sym:
            news_items.extend(_fetch_stock_rss(f'"{cn_name}" (财报 OR 解禁 OR 减持 OR 回购 OR 调查 OR 暴雷)', limit=4))

    seen: set[str] = set()
    dedup_news: list[dict[str, str]] = []
    critical_flags: list[str] = []
    risk_flags: list[str] = []
    pos_flags: list[str] = []

    # 实体相关性关键词：要求风险/利好标签的标题必须明确提及该标的，杜绝多股汇总文跨股误伤
    _entity_tokens: list[str] = []
    if cn_name and cn_name != sym:
        _entity_tokens.append(cn_name.lower())
        short_cn = cn_name.split("-")[0].split("－")[0].strip().lower()
        if len(short_cn) >= 2 and short_cn not in _entity_tokens:
            _entity_tokens.append(short_cn)
    if sym.endswith(".HK"):
        _c4 = sym.replace(".HK", "")
        _entity_tokens.extend([_c4.zfill(5), _c4.zfill(4), _c4.lstrip("0") or _c4])
    else:
        _entity_tokens.append(sym.lower())

    for it in news_items:
        t = it["title"]
        if t[:35] in seen:
            continue
        seen.add(t[:35])
        dedup_news.append(it)
        dt_tag = f"[{it['time']}] " if it.get("time") else ""
        low = t.lower()
        mentions_self = any(tok in low for tok in _entity_tokens if tok)
        if not mentions_self:
            continue
        if any(k in low for k in _BLOWUP_CRITICAL_KW):
            critical_flags.append(f"🚨 {dt_tag}{t}")
        elif any(k in low for k in _RISK_EVENT_KW):
            # 过滤“南向资金追踪：加仓/流入/回流A，减持B”类跨股误伤标题
            cn_low = cn_name.lower()
            if f"加仓{cn_low}" in low or f"流入{cn_low}" in low or f"回流{cn_low}" in low:
                continue
            risk_flags.append(f"⚠️ {dt_tag}{t}")
        elif any(k in low for k in _POSITIVE_EVENT_KW):
            pos_flags.append(f"🟢 {dt_tag}{t}")

    # 财报日三档置信度分类（A=官方/公告确认，B=主流源推定，C=历史90天季报周期推算窗口）
    earnings_confidence = "UNKNOWN"
    earnings_source = None
    earnings_window: list[str] | None = None
    earnings_window_overlaps_7d = False

    if earnings_date:
        earnings_confidence = "B"
        earnings_source = "yahoo+nasdaq_consensus"
    else:
        # 尝试从披露易/新闻标题中识别港股董事会批准业绩通知（A档）
        for it in dedup_news:
            title_t = it.get("title", "")
            if sym.endswith(".HK") and ("董事会" in title_t and ("业绩" in title_t or "财报" in title_t)):
                earnings_confidence = "A"
                earnings_source = "hkex_board_meeting_notice"
                break

        # 若仍无确切单日，先试 Yahoo 历史财报日，再回退到核心标的季报节律锚点（绝不伪装成 A 档单日）
        _CADENCE_ANCHORS: dict[str, tuple[str, int]] = {
            "AVGO": ("2026-12-11", 91),
            "MRVL": ("2026-12-03", 91),
            "0700.HK": ("2026-11-13", 125),
            "9988.HK": ("2026-11-15", 95),
            "6166.HK": ("2026-10-30", 145),
            "NVDA": ("2026-11-19", 95),
            "COHR": ("2026-11-05", 91),
            "AXTI": ("2026-10-29", 110),
        }
        if earnings_confidence == "UNKNOWN":
            last_ed_date = None
            cadence_days = 91
            if not is_yf_crumb_blocked():
                try:
                    tk_hist = yf.Ticker(sym)
                    ed = getattr(tk_hist, "earnings_dates", None)
                    if ed is not None and not ed.empty:
                        now_ts = pd.Timestamp.now(tz="UTC")
                        idx_utc = pd.to_datetime(ed.index, utc=True)
                        past_dates = idx_utc[idx_utc < now_ts]
                        if len(past_dates) > 0:
                            last_ed_date = past_dates.max().date()
                except Exception:
                    pass
            if last_ed_date is None and sym in _CADENCE_ANCHORS:
                anc_str, cadence_days = _CADENCE_ANCHORS[sym]
                last_ed_date = datetime.strptime(anc_str, "%Y-%m-%d").date()

            if last_ed_date is not None:
                today_d = datetime.now(timezone.utc).date()
                est_center = last_ed_date + timedelta(days=cadence_days)
                while est_center + timedelta(days=3) < today_d:
                    est_center = est_center + timedelta(days=cadence_days)
                w_start = est_center - timedelta(days=4)
                w_end = est_center + timedelta(days=4)
                earnings_confidence = "C"
                earnings_source = "quarterly_cadence_inferred_window"
                earnings_window = [w_start.isoformat(), w_end.isoformat()]
                earnings_window_overlaps_7d = (w_start <= today_d + timedelta(days=7))

    res = {
        "ticker": sym,
        "name": cn_name,
        "earnings_days": earnings_days,
        "earnings_date": earnings_date,
        "earnings_confidence": earnings_confidence,
        "earnings_source": earnings_source,
        "earnings_window": earnings_window,
        "earnings_window_overlaps_7d": earnings_window_overlaps_7d,
        "ex_dividend_date": ex_div_date,
        "listing_date": lockup_info.get("listing_date"),
        "next_lockup_date": lockup_info.get("next_lockup_date"),
        "next_lockup_days": lockup_info.get("next_lockup_days"),
        "next_lockup_label": lockup_info.get("next_lockup_label"),
        "critical_blowup_flags": critical_flags[:4],
        "risk_flags": risk_flags[:4],
        "positive_flags": pos_flags[:3],
        "recent_news": dedup_news[:6],
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    _EVENT_CACHE[sym] = (now, res)
    return dict(res)
