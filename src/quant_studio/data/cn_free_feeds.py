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
