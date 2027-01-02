from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import time
import urllib.request
import json
from typing import Any

import pandas as pd

from quant_studio.config.markets import normalize_ticker

try:
    from quant_studio.ops.health_monitor import ProviderHealthMonitor
except Exception:
    ProviderHealthMonitor = None  # type: ignore

logger = logging.getLogger(__name__)

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"

_QUOTE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_QUOTE_TTL_SEC = 20.0

_JIN10_CACHE: dict[str, Any] = {"ts": 0.0, "data": []}
_JIN10_COOLDOWN_UNTIL = 0.0
_JIN10_TTL_SEC = 180.0

_SOUTHBOUND_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_SOUTHBOUND_TTL_SEC = 120.0

_NS_BOARDS_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_NS_BOARDS_TTL_SEC = 60.0

_SINA_IDX_CACHE: dict[str, Any] = {"ts": 0.0, "data": []}
_SINA_FLASH_CACHE: dict[str, Any] = {"ts": 0.0, "data": []}
_CROSS_ASSET_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_VIX_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_SINA_LIVE_TTL_SEC = 60.0

_MACRO_KEYWORDS = (
    "美联储", "鲍威尔", "降息", "加息", "CPI", "PCE", "非农", "美债",
    "关税", "特朗普", "芯片", "半导体", "英伟达", "恒生", "港股", "南向", "汇率", "原油",
)


def _record_health(provider: str, *, ok: bool, latency_ms: float = 0.0, degraded: bool = False, error: str = "") -> None:
    if ProviderHealthMonitor is None:
        return
    try:
        ProviderHealthMonitor.record(provider, ok=ok, latency_ms=latency_ms, degraded=degraded, error=error)
    except Exception:
        pass


def _http_get_bytes(url: str, headers: dict[str, str] | None = None, timeout: int = 6) -> bytes:
    hdrs = {"User-Agent": _UA}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _to_tencent_candidates(ticker: str) -> list[str]:
    sym = normalize_ticker(ticker).upper()
    if sym.endswith(".HK"):
        code = sym.replace(".HK", "").zfill(5)
        return [f"hk{code}"]
    # 美股在腾讯接口下可能带交易所后缀，按常见顺序探测
    base = sym.replace("-", ".")
    return [f"us{base}.OQ", f"us{base}.N", f"us{base}.AM", f"us{base}"]


def _to_sina_code(ticker: str) -> str:
    sym = normalize_ticker(ticker).upper()
    if sym.endswith(".HK"):
        return f"rt_hk{sym.replace('.HK', '').zfill(5)}"
    return f"gb_{sym.lower().replace('-', '.')}"


def fetch_tencent_daily_ohlcv(ticker: str, count: int = 320, timeout: int = 6) -> pd.DataFrame:
    """
    通过腾讯财经免费接口拉取港股/美股前复权日线 OHLCV（Yahoo 401/429 时的第一备源）。
    注意：腾讯返回列顺序为 [date, open, close, high, low, volume]。
    """
    t0 = time.perf_counter()
    sym = normalize_ticker(ticker).upper()
    is_hk = sym.endswith(".HK")
    endpoint = "fqkline" if is_hk else "usfqkline"

    for cand in _to_tencent_candidates(sym):
        url = f"https://web.ifzq.gtimg.cn/appstock/app/{endpoint}/get?param={cand},day,,,{int(count)},qfq"
        try:
            raw = _http_get_bytes(url, timeout=timeout)
            payload = json.loads(raw.decode("utf-8", errors="ignore"))
            data_node = (payload.get("data") or {}).get(cand)
            if not isinstance(data_node, dict):
                continue
            rows = data_node.get("qfqday") or data_node.get("day") or []
            if not rows:
                continue

            parsed = []
            for r in rows:
                if not isinstance(r, list) or len(r) < 6:
                    continue
                parsed.append(
                    {
                        "Date": r[0],
                        "Open": float(r[1]),
                        "Close": float(r[2]),
                        "High": float(r[3]),
                        "Low": float(r[4]),
                        "Volume": float(r[5]),
                    }
                )
            if not parsed:
                continue

            df = pd.DataFrame(parsed)
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date", "Close"]).set_index("Date").sort_index()
            df = df[~df.index.duplicated(keep="last")]
            _record_health("tencent_kline", ok=True, latency_ms=(time.perf_counter() - t0) * 1000.0)
            return df[["Open", "High", "Low", "Close", "Volume"]]
        except Exception as exc:
            logger.debug("Tencent kline candidate %s failed: %s", cand, exc)
            continue

    _record_health(
        "tencent_kline",
        ok=False,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        degraded=True,
        error=f"No kline returned for {sym}",
    )
    return pd.DataFrame()


def fetch_realtime_quote(ticker: str, timeout: int = 4) -> dict[str, Any] | None:
    """
    轻量获取港美股最新价（腾讯 qt.gtimg.cn 主源 + 新浪 hq.sinajs.cn 备源），带 20 秒缓存。
    返回: {"ticker", "price", "prev_close", "change_pct", "source"}
    """
    sym = normalize_ticker(ticker).upper()
    now = time.time()
    cached = _QUOTE_CACHE.get(sym)
    if cached and (now - cached[0]) < _QUOTE_TTL_SEC:
        return cached[1]

    # 1. 腾讯实时接口
    q_code = f"r_hk{sym.replace('.HK', '').zfill(5)}" if sym.endswith(".HK") else f"us{sym}"
    try:
        text = _http_get_bytes(f"https://qt.gtimg.cn/q={q_code}", timeout=timeout).decode("gb18030", errors="ignore")
        m = re.search(r'"([^"]+)"', text)
        if m:
            parts = m.group(1).split("~")
            if len(parts) > 5:
                px = float(parts[3])
                prev_c = float(parts[4]) if parts[4] else px
                if px > 0:
                    res = {
                        "ticker": sym,
                        "price": round(px, 4),
                        "prev_close": round(prev_c, 4),
                        "change_pct": round((px / prev_c - 1.0) * 100.0, 2) if prev_c > 0 else 0.0,
                        "source": "tencent_qt",
                    }
                    _QUOTE_CACHE[sym] = (now, res)
                    return res
    except Exception as exc:
        logger.debug("Tencent realtime quote failed for %s: %s", sym, exc)

    # 2. 新浪财经备源（必须带 Referer）
    s_code = _to_sina_code(sym)
    try:
        text = _http_get_bytes(
            f"https://hq.sinajs.cn/list={s_code}",
            headers={"Referer": "https://finance.sina.com.cn"},
            timeout=timeout,
        ).decode("gb18030", errors="ignore")
        m = re.search(r'"([^"]+)"', text)
        if m:
            parts = m.group(1).split(",")
            if sym.endswith(".HK") and len(parts) > 7:
                px, prev_c = float(parts[6]), float(parts[3])
            elif (not sym.endswith(".HK")) and len(parts) > 26:
                px, prev_c = float(parts[1]), float(parts[26])
            else:
                px, prev_c = 0.0, 0.0

            if px > 0:
                res = {
                    "ticker": sym,
                    "price": round(px, 4),
                    "prev_close": round(prev_c, 4),
                    "change_pct": round((px / prev_c - 1.0) * 100.0, 2) if prev_c > 0 else 0.0,
                    "source": "sina_hq",
                }
                _QUOTE_CACHE[sym] = (now, res)
                return res
    except Exception as exc:
        logger.debug("Sina realtime quote failed for %s: %s", sym, exc)

    return None


@dataclass
class FlashNewsItem:
    time: str
    content: str
    important: bool


def fetch_jin10_macro_flash(limit: int = 12, only_macro_relevant: bool = True, timeout: int = 5) -> list[FlashNewsItem]:
    """
    拉取金十数据宏观/美港股快讯（非官方接口，带 3 分钟缓存与异常冷却，绝不阻塞主页面）。
    """
    global _JIN10_COOLDOWN_UNTIL
    now = time.time()
    if (now - float(_JIN10_CACHE["ts"])) < _JIN10_TTL_SEC and _JIN10_CACHE["data"]:
        return list(_JIN10_CACHE["data"])[:limit]
    if now < _JIN10_COOLDOWN_UNTIL:
        return list(_JIN10_CACHE["data"])[:limit]

    t0 = time.perf_counter()
    url = "https://flash-api.jin10.com/get_flash_list?channel=-8200&vip=1"
    headers = {
        "x-app-id": "bVBF4FyRTn5NJF5n",
        "x-version": "1.0.0",
        "Referer": "https://www.jin10.com/",
    }
    try:
        raw = _http_get_bytes(url, headers=headers, timeout=timeout)
        payload = json.loads(raw.decode("utf-8", errors="ignore"))
        items: list[FlashNewsItem] = []
        for row in payload.get("data") or []:
            body = (row.get("data") or {}).get("content") or ""
            clean = re.sub(r"<[^>]+>", "", str(body)).strip()
            if not clean:
                continue
            imp = int(row.get("important") or 0) == 1
            if only_macro_relevant and (not imp) and (not any(k in clean for k in _MACRO_KEYWORDS)):
                continue
            items.append(FlashNewsItem(time=str(row.get("time") or ""), content=clean, important=imp))
            if len(items) >= max(limit, 20):
                break

        _JIN10_CACHE["ts"] = now
        _JIN10_CACHE["data"] = items
        _record_health("jin10_flash", ok=True, latency_ms=(time.perf_counter() - t0) * 1000.0)
        return items[:limit]
    except Exception as exc:
        _JIN10_COOLDOWN_UNTIL = now + 600.0
        _record_health(
            "jin10_flash",
            ok=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            degraded=True,
            error=str(exc),
        )
        logger.warning("Jin10 flash unavailable (%s); cooling down 10m", exc)
        return list(_JIN10_CACHE["data"])[:limit]


def fetch_hk_southbound_flow(timeout: int = 5) -> dict[str, Any] | None:
    """
    免 Key 实时拉取港股通南向资金今日净买入（东方财富 push2.eastmoney.com，单位：亿元，带重试与 2 分钟缓存兜底）。
    """
    now = time.time()
    if (now - float(_SOUTHBOUND_CACHE["ts"])) < _SOUTHBOUND_TTL_SEC and _SOUTHBOUND_CACHE["data"]:
        return dict(_SOUTHBOUND_CACHE["data"])

    url = "https://push2.eastmoney.com/api/qt/kamt/get?fields1=f1,f2,f3,f4&fields2=f51,f52,f53,f54,f62,f63,f64"
    t0 = time.perf_counter()
    for attempt in range(2):
        try:
            raw = _http_get_bytes(url, headers={"Referer": "https://data.eastmoney.com/"}, timeout=timeout)
            payload = json.loads(raw.decode("utf-8", errors="ignore"))
            data = payload.get("data") or {}
            sh2hk = data.get("sh2hk") or {}
            sz2hk = data.get("sz2hk") or {}
            # 东方财富 netBuyAmt / buySellAmt 单位为万元，除以 10000 转为亿元
            sh_net = float(sh2hk.get("netBuyAmt") or 0.0) / 10000.0
            sz_net = float(sz2hk.get("netBuyAmt") or 0.0) / 10000.0
            sh_turn = float(sh2hk.get("buySellAmt") or 0.0) / 10000.0
            sz_turn = float(sz2hk.get("buySellAmt") or 0.0) / 10000.0
            total_net = sh_net + sz_net
            total_turn = sh_turn + sz_turn
            if total_turn <= 0 and abs(total_net) <= 1e-6:
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                return dict(_SOUTHBOUND_CACHE["data"]) if _SOUTHBOUND_CACHE["data"] else None


            res = {
                "total_net_buy_yi": round(total_net, 2),
                "sh2hk_net_buy_yi": round(sh_net, 2),
                "sz2hk_net_buy_yi": round(sz_net, 2),
                "total_turnover_yi": round(total_turn, 2),
                "source": "eastmoney_kamt",
            }
            _SOUTHBOUND_CACHE["ts"] = now
            _SOUTHBOUND_CACHE["data"] = res
            _record_health("eastmoney_southbound", ok=True, latency_ms=(time.perf_counter() - t0) * 1000.0)
            return dict(res)
        except Exception as exc:
            logger.debug("Eastmoney HK southbound attempt %d failed: %s", attempt + 1, exc)
            if attempt == 0:
                time.sleep(0.5)
    return dict(_SOUTHBOUND_CACHE["data"]) if _SOUTHBOUND_CACHE["data"] else None


def _fetch_em_datacenter(url: str, timeout: int = 6) -> list[dict[str, Any]]:
    for attempt in range(2):
        try:
            raw = _http_get_bytes(url, headers={"Referer": "https://data.eastmoney.com/"}, timeout=timeout)
            payload = json.loads(raw.decode("utf-8", errors="ignore"))
            rows = (payload.get("result") or {}).get("data") or []
            if isinstance(rows, list):
                return rows
        except Exception as exc:
            logger.debug("Eastmoney datacenter attempt %d failed: %s", attempt + 1, exc)
            if attempt == 0:
                time.sleep(0.4)
    return []


def fetch_north_south_boards(timeout: int = 6, force_refresh: bool = False) -> dict[str, Any]:
    """
    免 Key 拉取「南向资金（港股通）+ 北向资金（沪深股通）」双看板数据与流入/流出前 10（带重试与 5 分钟缓存兜底）：
    - 南向资金：实时总净流入 + 沪/深港股通合并后的净流入 Top 10 & 净流出 Top 10
    - 北向资金：最新交易日总成交额（注：交易所 2024-08 起停止披露北向净买额）+ 强势活跃(偏流入) Top 10 & 承压活跃(偏流出) Top 10
    """
    now = time.time()
    if not force_refresh and (now - float(_NS_BOARDS_CACHE["ts"])) < _NS_BOARDS_TTL_SEC and _NS_BOARDS_CACHE["data"]:
        return dict(_NS_BOARDS_CACHE["data"])

    base = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    sb_live = fetch_hk_southbound_flow(timeout=min(timeout, 5))

    # 1. 拉取南向十大成交活跃股（002=港股通沪, 004=港股通深），按股票代码合并沪深两路净买入
    sb_merged: dict[str, dict[str, Any]] = {}
    sb_trade_date = ""
    for mtype in ("002", "004"):
        url = (
            f"{base}?sortColumns=TRADE_DATE,RANK&sortTypes=-1,1&pageSize=10&pageNumber=1"
            f"&reportName=RPT_MUTUAL_TOP10DEAL&columns=ALL&filter=(MUTUAL_TYPE=%22{mtype}%22)"
        )
        rows = _fetch_em_datacenter(url, timeout=timeout)
        if not rows:
            continue
        latest_dt = str(rows[0].get("TRADE_DATE") or "")[:10]
        if latest_dt > sb_trade_date:
            sb_trade_date = latest_dt
        for r in rows:
            if str(r.get("TRADE_DATE") or "")[:10] != latest_dt:
                continue
            code = str(r.get("SECURITY_CODE") or "").strip()
            if not code:
                continue
            hk_code = f"{code.lstrip('0').zfill(4)}.HK"
            net_yi = float(r.get("NET_BUY_AMT") or 0.0) / 1e8
            deal_yi = float(r.get("DEAL_AMT") or 0.0) / 1e8
            if hk_code in sb_merged:
                sb_merged[hk_code]["net_buy_yi"] = round(sb_merged[hk_code]["net_buy_yi"] + net_yi, 2)
                sb_merged[hk_code]["deal_yi"] = round(sb_merged[hk_code]["deal_yi"] + deal_yi, 2)
            else:
                sb_merged[hk_code] = {
                    "代码": hk_code,
                    "名称": str(r.get("SECURITY_NAME") or hk_code),
                    "最新价": round(float(r.get("CLOSE_PRICE") or 0.0), 2),
                    "涨跌幅(%)": round(float(r.get("CHANGE_RATE") or 0.0), 2),
                    "net_buy_yi": round(net_yi, 2),
                    "deal_yi": round(deal_yi, 2),
                }

    sb_all = list(sb_merged.values())
    # 用新浪秒级实时行情覆盖南向活跃股的「最新价」与「涨跌幅(%)」，确保即使盘后榜单尚未更新，价格也永远是今日实时价
    if sb_all:
        try:
            hk_codes = [f"rt_hk{x['代码'].replace('.HK', '').zfill(5)}" for x in sb_all]
            raw_hk = _http_get_bytes(
                f"https://hq.sinajs.cn/list={','.join(hk_codes)}",
                headers={"Referer": "https://finance.sina.com.cn"},
                timeout=4,
            ).decode("gb18030", errors="ignore")
            live_hk: dict[str, tuple[float, float]] = {}
            for line in raw_hk.strip().splitlines():
                m = re.search(r'hq_str_rt_hk(\d+)="([^"]+)"', line)
                if not m:
                    continue
                parts = m.group(2).split(",")
                if len(parts) > 8 and parts[6]:
                    px = float(parts[6])
                    chg = float(parts[8] or 0.0)
                    if px > 0:
                        k_hk = f"{m.group(1).lstrip('0').zfill(4)}.HK"
                        live_hk[k_hk] = (round(px, 2), round(chg, 2))
            for x in sb_all:
                if x["代码"] in live_hk:
                    x["最新价"], x["涨跌幅(%)"] = live_hk[x["代码"]]
        except Exception:
            pass

    sb_inflow = sorted([x for x in sb_all if x["net_buy_yi"] > 0], key=lambda x: x["net_buy_yi"], reverse=True)[:10]
    sb_outflow = sorted([x for x in sb_all if x["net_buy_yi"] < 0], key=lambda x: x["net_buy_yi"])[:10]

    # 2. 拉取北向总成交额（005=北向合计, 001=沪股通, 003=深股通）
    nb_summary: dict[str, Any] = {"trade_date": "", "total_deal_yi": None, "sh_deal_yi": None, "sz_deal_yi": None}
    hist_url = f"{base}?sortColumns=TRADE_DATE&sortTypes=-1&pageSize=6&pageNumber=1&reportName=RPT_MUTUAL_DEAL_HISTORY&columns=ALL"
    for r in _fetch_em_datacenter(hist_url, timeout=timeout):
        mt = str(r.get("MUTUAL_TYPE") or "")
        dt = str(r.get("TRADE_DATE") or "")[:10]
        # DEAL_AMT 单位为百万元，除以 100 转为亿元
        amt_yi = round(float(r.get("DEAL_AMT") or 0.0) / 100.0, 2)
        if mt == "005" and nb_summary["total_deal_yi"] is None:
            nb_summary["trade_date"] = dt
            nb_summary["total_deal_yi"] = amt_yi
        elif mt == "001" and nb_summary["sh_deal_yi"] is None:
            nb_summary["sh_deal_yi"] = amt_yi
        elif mt == "003" and nb_summary["sz_deal_yi"] is None:
            nb_summary["sz_deal_yi"] = amt_yi

    # 3. 拉取北向十大成交活跃股（001=沪股通, 003=深股通）
    nb_all: list[dict[str, Any]] = []
    nb_trade_date = nb_summary["trade_date"]
    for mtype, ch_lbl in (("001", "沪股通"), ("003", "深股通")):
        url = (
            f"{base}?sortColumns=TRADE_DATE,RANK&sortTypes=-1,1&pageSize=10&pageNumber=1"
            f"&reportName=RPT_MUTUAL_TOP10DEAL&columns=ALL&filter=(MUTUAL_TYPE=%22{mtype}%22)"
        )
        rows = _fetch_em_datacenter(url, timeout=timeout)
        if not rows:
            continue
        latest_dt = str(rows[0].get("TRADE_DATE") or "")[:10]
        if latest_dt > nb_trade_date:
            nb_trade_date = latest_dt
        for r in rows:
            if str(r.get("TRADE_DATE") or "")[:10] != latest_dt:
                continue
            code = str(r.get("SECURITY_CODE") or "").strip()
            chg = round(float(r.get("CHANGE_RATE") or 0.0), 2)
            deal_yi = round(float(r.get("DEAL_AMT") or 0.0) / 1e8, 2)
            nb_all.append(
                {
                    "代码": code,
                    "名称": str(r.get("SECURITY_NAME") or code),
                    "通道": ch_lbl,
                    "最新价": round(float(r.get("CLOSE_PRICE") or 0.0), 2),
                    "涨跌幅(%)": chg,
                    "成交额(亿)": deal_yi,
                }
            )

    # 用新浪秒级实时行情覆盖北向活跃股的「最新价」与「涨跌幅(%)」
    if nb_all:
        try:
            a_codes = [f"{'sh' if x['代码'].startswith('6') else 'sz'}{x['代码']}" for x in nb_all]
            raw_a = _http_get_bytes(
                f"https://hq.sinajs.cn/list={','.join(a_codes)}",
                headers={"Referer": "https://finance.sina.com.cn"},
                timeout=4,
            ).decode("gb18030", errors="ignore")
            live_a: dict[str, tuple[float, float]] = {}
            for line in raw_a.strip().splitlines():
                m = re.search(r'hq_str_(?:sh|sz)(\d+)="([^"]+)"', line)
                if not m:
                    continue
                parts = m.group(2).split(",")
                if len(parts) > 3 and parts[3] and parts[2]:
                    px, prev = float(parts[3]), float(parts[2])
                    if px > 0 and prev > 0:
                        live_a[m.group(1)] = (round(px, 2), round(((px / prev) - 1.0) * 100.0, 2))
            for x in nb_all:
                if x["代码"] in live_a:
                    x["最新价"], x["涨跌幅(%)"] = live_a[x["代码"]]
        except Exception:
            pass

    nb_up = sorted([x for x in nb_all if x["涨跌幅(%)"] >= 0], key=lambda x: x["成交额(亿)"], reverse=True)[:10]
    nb_down = sorted([x for x in nb_all if x["涨跌幅(%)"] < 0], key=lambda x: x["成交额(亿)"], reverse=True)[:10]

    result = {
        "southbound_live": sb_live,
        "southbound_trade_date": sb_trade_date,
        "southbound_inflow_top10": [
            {
                "代码": x["代码"],
                "名称": x["名称"],
                "最新价": x["最新价"],
                "涨跌幅(%)": x["涨跌幅(%)"],
                "净流入(亿)": x["net_buy_yi"],
                "成交额(亿)": x["deal_yi"],
            }
            for x in sb_inflow
        ],
        "southbound_outflow_top10": [
            {
                "代码": x["代码"],
                "名称": x["名称"],
                "最新价": x["最新价"],
                "涨跌幅(%)": x["涨跌幅(%)"],
                "净流出(亿)": x["net_buy_yi"],
                "成交额(亿)": x["deal_yi"],
            }
            for x in sb_outflow
        ],
        "northbound_summary": nb_summary,
        "northbound_trade_date": nb_trade_date,
        "northbound_up_top10": nb_up,
        "northbound_down_top10": nb_down,
    }
    if sb_all or nb_all or sb_live:
        _NS_BOARDS_CACHE["ts"] = now
        _NS_BOARDS_CACHE["data"] = result
        return dict(result)
    return dict(_NS_BOARDS_CACHE["data"]) if _NS_BOARDS_CACHE["data"] else result


def fetch_sina_live_indices(timeout: int = 4) -> list[dict[str, Any]]:
    """
    免 Key 秒级拉取美港三大核心指数实时点位（新浪财经 hq.sinajs.cn，2 分钟缓存）：
    标普500 (gb_inx)、纳斯达克 (gb_ixic)、恒生指数 (int_hangseng)。
    """
    now = time.time()
    if (now - float(_SINA_IDX_CACHE["ts"])) < _SINA_LIVE_TTL_SEC and _SINA_IDX_CACHE["data"]:
        return list(_SINA_IDX_CACHE["data"])

    url = "https://hq.sinajs.cn/list=gb_inx,gb_ixic,int_hangseng"
    headers = {"Referer": "https://finance.sina.com.cn"}
    out: list[dict[str, Any]] = []
    try:
        text = _http_get_bytes(url, headers=headers, timeout=timeout).decode("gb18030", errors="ignore")
        for line in text.strip().splitlines():
            m = re.search(r'hq_str_(\w+)="([^"]+)"', line)
            if not m:
                continue
            code, body = m.group(1), m.group(2)
            parts = body.split(",")
            if code == "gb_inx" and len(parts) > 2:
                out.append({"ticker": "SPY", "name": "标普500指数", "last_price": round(float(parts[1]), 2), "chg_1d_pct": round(float(parts[2]), 2), "source": "sina_live"})
            elif code == "gb_ixic" and len(parts) > 2:
                out.append({"ticker": "QQQ", "name": "纳斯达克指数", "last_price": round(float(parts[1]), 2), "chg_1d_pct": round(float(parts[2]), 2), "source": "sina_live"})
            elif code == "int_hangseng" and len(parts) > 3:
                out.append({"ticker": "^HSI", "name": "恒生指数", "last_price": round(float(parts[1]), 2), "chg_1d_pct": round(float(parts[3]), 2), "source": "sina_live"})
        if out:
            _SINA_IDX_CACHE["ts"] = now
            _SINA_IDX_CACHE["data"] = out
            return list(out)
    except Exception as exc:
        logger.debug("Sina live indices failed: %s", exc)
    return list(_SINA_IDX_CACHE["data"]) if _SINA_IDX_CACHE["data"] else []


def fetch_sina_7x24_flash(limit: int = 25, timeout: int = 5) -> list[FlashNewsItem]:
    """
    免 Key 拉取新浪财经 7x24 全球实时快讯（与金十快讯组成双活热备，2 分钟缓存）。
    """
    now = time.time()
    if (now - float(_SINA_FLASH_CACHE["ts"])) < _SINA_LIVE_TTL_SEC and _SINA_FLASH_CACHE["data"]:
        return list(_SINA_FLASH_CACHE["data"])[:limit]

    url = f"https://zhibo.sina.com.cn/api/zhibo/feed?page=1&page_size={max(limit, 25)}&zhibo_id=152&tag_id=0&dire=f&dpc=1"
    headers = {"Referer": "https://finance.sina.com.cn"}
    try:
        raw = _http_get_bytes(url, headers=headers, timeout=timeout)
        payload = json.loads(raw.decode("utf-8", errors="ignore"))
        rows = (((payload.get("result") or {}).get("data") or {}).get("feed") or {}).get("list") or []
        items: list[FlashNewsItem] = []
        for row in rows:
            txt = re.sub(r"<[^>]+>", "", str(row.get("rich_text") or "")).strip()
            if not txt:
                continue
            items.append(FlashNewsItem(time=str(row.get("create_time") or ""), content=txt, important=False))
        if items:
            _SINA_FLASH_CACHE["ts"] = now
            _SINA_FLASH_CACHE["data"] = items
            return items[:limit]
    except Exception as exc:
        logger.debug("Sina 7x24 flash failed: %s", exc)
    return list(_SINA_FLASH_CACHE["data"])[:limit]


def fetch_cross_asset_pulse(timeout: int = 4, force_refresh: bool = False) -> dict[str, Any]:
    """
    免 Key 秒级拉取 4 大正交跨资产领先指标（新浪财经单请求 ~150ms，60 秒缓存 + 自动重试兜底）：
    1) 汇率流动性：离岸人民币 (USD/CNH) + 美元指数 (DXY)
    2) 美股盘前先导：纳指100期货 (NQ) + 标普500期货 (ES)
    3) 港股/中概夜盘先导：恒指期货 (HSI) + 富时A50期指 (CHA50)
    4) 避险与通胀投票：纽约黄金 (GC) + 纽约原油 (CL)
    同时自动计算跨资产避险共振预警（真黑天鹅验证）。
    """
    now = time.time()
    if not force_refresh and (now - float(_CROSS_ASSET_CACHE["ts"])) < _SINA_LIVE_TTL_SEC and _CROSS_ASSET_CACHE["data"]:
        return dict(_CROSS_ASSET_CACHE["data"])

    url = "https://hq.sinajs.cn/list=fx_susdcnh,DINIW,hf_NQ,hf_ES,hf_HSI,hf_CHA50CFD,hf_GC,hf_CL,hf_OIL"
    headers = {"Referer": "https://finance.sina.com.cn"}
    items: dict[str, dict[str, Any]] = {}

    for attempt in range(2):
        try:
            text = _http_get_bytes(url, headers=headers, timeout=timeout).decode("gb18030", errors="ignore")
            for line in text.strip().splitlines():
                m = re.search(r'hq_str_(\w+)="([^"]+)"', line)
                if not m:
                    continue
                code, body = m.group(1), m.group(2)
                parts = body.split(",")
                if code in ("fx_susdcnh", "DINIW") and len(parts) > 8:
                    px = float(parts[1] or 0.0)
                    prev = float(parts[3] or 0.0)
                    chg = round(((px / prev) - 1.0) * 100.0, 2) if prev > 0 else 0.0
                    lbl = "离岸人民币" if code == "fx_susdcnh" else "美元指数 DXY"
                    items[code] = {"name": lbl, "price": round(px, 4 if code == "fx_susdcnh" else 2), "chg_pct": chg, "time": parts[0]}
                elif code.startswith("hf_") and len(parts) > 8:
                    px = float(parts[0] or 0.0)
                    prev = float(parts[7] or parts[8] or 0.0)
                    chg = round(((px / prev) - 1.0) * 100.0, 2) if prev > 0 else 0.0
                    name_map = {
                        "hf_NQ": "纳指期货",
                        "hf_ES": "标普期货",
                        "hf_HSI": "恒指期货",
                        "hf_CHA50CFD": "富时A50期指",
                        "hf_GC": "纽约黄金",
                        "hf_CL": "WTI原油",
                        "hf_OIL": "布伦特原油",
                    }
                    items[code] = {"name": name_map.get(code, code), "price": round(px, 2), "chg_pct": chg, "time": parts[6]}
            if items:
                break
        except Exception as exc:
            logger.debug("Sina cross-asset attempt %d failed: %s", attempt + 1, exc)
            if attempt == 0:
                time.sleep(0.3)

    if not items and _CROSS_ASSET_CACHE["data"]:
        return dict(_CROSS_ASSET_CACHE["data"])

    # v5.5.0 波动率标准化跨资产风险厌恶 Z-Score 共振（消除绝对百分比阈值与 NQ 重复计分）
    alerts: list[str] = []
    gc_chg = float((items.get("hf_GC") or {}).get("chg_pct", 0.0))
    cl_chg = float((items.get("hf_CL") or {}).get("chg_pct", 0.0))
    brent_chg = float((items.get("hf_OIL") or {}).get("chg_pct", cl_chg))
    oil_chg = brent_chg if "hf_OIL" in items else cl_chg
    nq_chg = float((items.get("hf_NQ") or {}).get("chg_pct", 0.0))
    hsi_chg = float((items.get("hf_HSI") or {}).get("chg_pct", 0.0))
    cnh_chg = float((items.get("fx_susdcnh") or {}).get("chg_pct", 0.0))
    dxy_chg = float((items.get("DINIW") or {}).get("chg_pct", 0.0))

    # 各资产 60 日基准日波动率参考标尺（风险厌恶方向取正）
    z_map = {
        "gold": max(0.0, gc_chg / 1.0),
        "oil": max(0.0, oil_chg / 2.2),
        "nq_drop": max(0.0, -nq_chg / 1.3),
        "fx_tight": max(0.0, max(cnh_chg / 0.35, dxy_chg / 0.45)),
    }
    active_risk_off_dims = sum(1 for z in z_map.values() if z >= 1.1)
    # 方向一致性投影：单资产异动降权，多资产同向风险厌恶共振放大，且每个资产只计分一次
    raw_z_sum = sum(min(3.5, z) for z in z_map.values() if z >= 0.8)
    coherence = 1.25 if active_risk_off_dims >= 3 else (1.0 if active_risk_off_dims >= 2 else 0.55)
    risk_boost = int(round(min(38.0, raw_z_sum * 5.2 * coherence)))

    if z_map["gold"] >= 1.3 and z_map["nq_drop"] >= 0.8:
        alerts.append(f"🚨 避险黑天鹅共振：纽约黄金急涨 {gc_chg:+.2f}% 且纳指期货下挫 {nq_chg:+.2f}%，市场正在真金白银定价风险事件！")
    if oil_chg >= 2.8:
        oil_lbl = "布伦特原油" if "hf_OIL" in items else "纽约原油"
        alerts.append(f"⚠️ 通胀/地缘能源冲击：{oil_lbl}飙升 {oil_chg:+.2f}%，警惕中东能源供给与通胀预期抬头。")
    if abs(nq_chg) >= 1.2:
        direction = "大幅高开预期" if nq_chg > 0 else "显著低开承压"
        alerts.append(f"美股盘前先导：纳指期货 {nq_chg:+.2f}%（{direction}）。")
    if abs(hsi_chg) >= 1.2:
        direction = "偏强" if hsi_chg > 0 else "偏弱承压"
        alerts.append(f"港股期指先导：恒指期货 {hsi_chg:+.2f}%（次日港股开盘{direction}）。")
    if z_map["fx_tight"] >= 1.25:
        alerts.append(f"⚠️ 汇率流动性收紧：离岸人民币 {cnh_chg:+.2f}% / 美元指数 {dxy_chg:+.2f}%，港股与中概外资易承压。")

    res = {
        "items": items,
        "resonance_alerts": alerts,
        "risk_boost": risk_boost,
        "z_scores": {k: round(v, 2) for k, v in z_map.items()},
        "active_risk_off_dims": active_risk_off_dims,
        "brent_chg_pct": round(oil_chg, 2),
    }
    if items:
        _CROSS_ASSET_CACHE["ts"] = now
        _CROSS_ASSET_CACHE["data"] = res
    return res


def fetch_live_vix_analysis(force_refresh: bool = False) -> dict[str, Any] | None:
    """
    准实时拉取 VIX 恐慌指数（^VIX，60 秒缓存 + 断网兜底）并输出华尔街分级解读与仓位建议。
    """
    now = time.time()
    if not force_refresh and (now - float(_VIX_CACHE["ts"])) < _SINA_LIVE_TTL_SEC and _VIX_CACHE["data"]:
        return dict(_VIX_CACHE["data"])

    try:
        import yfinance as yf

        hist = yf.Ticker("^VIX").history(period="5d")
        if hist is None or hist.empty:
            return dict(_VIX_CACHE["data"]) if _VIX_CACHE["data"] else None
        vix = round(float(hist["Close"].iloc[-1]), 2)
        prev = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else vix
        chg_pct = round(((vix / prev) - 1.0) * 100.0, 2) if prev > 0 else 0.0

        if vix < 15.0:
            zone = "极度平静（自满区）"
            level = "green"
            advice = "市场波动极低，顺势持有为主，但需防高位突发回撤。"
        elif vix < 20.0:
            zone = "温和可控（正常区）"
            level = "green" if chg_pct < 8.0 else "amber"
            advice = (
                "波动处于健康区间，可按策略正常分批操作。"
                if chg_pct < 8.0
                else f"虽在 20 下方但单日急拉 {chg_pct:+.1f}%，短线避险情绪抬头，别追高。"
            )
        elif vix < 25.0:
            zone = "恐慌抬头（警戒区）"
            level = "amber"
            advice = "机构避险情绪升温，收紧止损、严禁追高与加杠杆。"
        elif vix < 32.0:
            zone = "明显恐慌（防御区）"
            level = "red"
            advice = "市场进入剧烈震荡，建议总仓位压至半仓以下，只盯高确定性低吸。"
        else:
            zone = "极端恐慌（危机/左侧区）"
            level = "red"
            advice = "流动性踩踏高发，严禁碰 3 倍杠杆 ETF；但优质蓝筹逐步出现中长线错杀机会。"

        res = {
            "vix": vix,
            "chg_pct": chg_pct,
            "zone": zone,
            "level": level,
            "advice": advice,
            "as_of_ts": float(hist.index[-1].timestamp()) if len(hist) > 0 else now,
        }
        _VIX_CACHE["ts"] = now
        _VIX_CACHE["data"] = res
        return dict(res)
    except Exception as exc:
        logger.debug("Live VIX fetch failed: %s", exc)
        return dict(_VIX_CACHE["data"]) if _VIX_CACHE["data"] else None


_PROXY_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_PROXY_TTL_SEC = 180.0


def fetch_weekend_and_credit_proxies(timeout: int = 4, force_refresh: bool = False) -> dict[str, Any]:
    """
    v5.5.0 补齐周末 24/7 风险代理（BTC）与机构领先指标（HYG/LQD 信用利差、10Y 美债收益率日内变化）。
    """
    now = time.time()
    if not force_refresh and (now - float(_PROXY_CACHE["ts"])) < _PROXY_TTL_SEC and _PROXY_CACHE["data"]:
        return dict(_PROXY_CACHE["data"])

    out: dict[str, Any] = {
        "btc_24h_chg_pct": None,
        "btc_price": None,
        "hyg_lqd_chg_pct": None,
        "us10y_chg_bps": None,
        "risk_boost": 0,
        "alerts": [],
    }

    # 1. BTC 24/7 风险偏好代理（优先 Binance 公共行情，失败回退 Yahoo BTC-USD）
    try:
        raw = _http_get_bytes("https://api.binance.com/api/v3/ticker/24hr?symbol=BTCUSDT", timeout=timeout)
        d = json.loads(raw.decode("utf-8", errors="ignore"))
        if d.get("priceChangePercent") is not None:
            out["btc_24h_chg_pct"] = round(float(d["priceChangePercent"]), 2)
            out["btc_price"] = round(float(d.get("lastPrice") or 0.0), 1)
    except Exception:
        try:
            import yfinance as yf

            bh = yf.Ticker("BTC-USD").history(period="3d")
            if bh is not None and len(bh) >= 2:
                c1, c0 = float(bh["Close"].iloc[-1]), float(bh["Close"].iloc[-2])
                if c0 > 0:
                    out["btc_24h_chg_pct"] = round((c1 / c0 - 1.0) * 100.0, 2)
                    out["btc_price"] = round(c1, 1)
        except Exception:
            pass

    # 2. HYG/LQD 信用利差比值 & ^TNX 10Y 美债收益率（bps 变动）
    try:
        import yfinance as yf

        hyg = yf.Ticker("HYG").history(period="5d")
        lqd = yf.Ticker("LQD").history(period="5d")
        if hyg is not None and lqd is not None and len(hyg) >= 2 and len(lqd) >= 2:
            r1 = float(hyg["Close"].iloc[-1]) / max(float(lqd["Close"].iloc[-1]), 1e-6)
            r0 = float(hyg["Close"].iloc[-2]) / max(float(lqd["Close"].iloc[-2]), 1e-6)
            if r0 > 0:
                out["hyg_lqd_chg_pct"] = round((r1 / r0 - 1.0) * 100.0, 2)
        tnx = yf.Ticker("^TNX").history(period="5d")
        if tnx is not None and len(tnx) >= 2:
            # ^TNX 报价为百分比（如 4.35），×100 为 bps
            y1, y0 = float(tnx["Close"].iloc[-1]), float(tnx["Close"].iloc[-2])
            out["us10y_chg_bps"] = round((y1 - y0) * 100.0, 1)
    except Exception:
        pass

    boost = 0
    if out["btc_24h_chg_pct"] is not None and out["btc_24h_chg_pct"] <= -4.0:
        boost += 12 if out["btc_24h_chg_pct"] <= -6.0 else 7
        out["alerts"].append(f"⚠️ 24/7 风险代理异动：BTC 24h 下挫 {out['btc_24h_chg_pct']:+.2f}%（休市期市场风险偏好骤降）")
    if out["hyg_lqd_chg_pct"] is not None and out["hyg_lqd_chg_pct"] <= -0.60:
        boost += 8
        out["alerts"].append(f"⚠️ 信用利差走阔：HYG/LQD 比值单日下行 {out['hyg_lqd_chg_pct']:+.2f}%，高收益债避险承压")
    if out["us10y_chg_bps"] is not None and abs(out["us10y_chg_bps"]) >= 12.0:
        boost += 6
        out["alerts"].append(f"⚠️ 美债 10Y 收益率剧烈波动：{out['us10y_chg_bps']:+.1f} bps")
    out["risk_boost"] = boost

    _PROXY_CACHE["ts"] = now
    _PROXY_CACHE["data"] = out
    return dict(out)
