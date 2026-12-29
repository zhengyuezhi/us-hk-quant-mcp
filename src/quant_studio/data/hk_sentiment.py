from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import time
import urllib.request
from pydantic import BaseModel

from quant_studio.config.markets import normalize_ticker

logger = logging.getLogger(__name__)

HKEX_SHORT_SELL_URL = "https://www.hkex.com.hk/eng/stat/smstat/ssturnover/ncms/MSHTMAIN.HTM"
DEFAULT_CACHE_PATH = Path("data/hk_flow_cache.json")


class HKSentimentSnapshot(BaseModel):
    ticker: str
    as_of_date: str | None = None
    short_sell_shares: int | None = None
    short_sell_turnover_hkd_m: float | None = None
    southbound_hold_ratio_pct: float | None = None
    southbound_5d_chg_pct: float | None = None
    signal_note: str = "暂无最新港股筹码缓存"


def _hk_code_5digit(ticker: str) -> str:
    sym = normalize_ticker(ticker)
    digits = re.sub(r"\D", "", sym)
    return digits.zfill(5)


def fetch_hkex_daily_short_sell(timeout: int = 15) -> tuple[str | None, dict[str, dict]]:
    """直接解析港交所官网每日主板沽空成交日报（MSHTMAIN.HTM，海外机房直连极稳）。"""
    req = urllib.request.Request(
        HKEX_SHORT_SELL_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; QuantStudioPro/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    # 提取报告日期，如 "29 DEC 2026"
    date_match = re.search(r"DATE\s*:\s*(\d{1,2}\s+[A-Z]{3}\s+\d{4})", html, re.IGNORECASE)
    as_of = None
    if date_match:
        try:
            as_of = datetime.strptime(date_match.group(1).title(), "%d %b %Y").strftime("%Y-%m-%d")
        except Exception:
            as_of = date_match.group(1)

    # 匹配正文表格行:  700  TENCENT  1,234,500  512,345,600
    pattern = re.compile(r"^\s*(\d{1,5})\s+([A-Z0-9\-\.\s&/]+?)\s+([\d,]+)\s+([\d,]+)\s*$", re.MULTILINE)
    results: dict[str, dict] = {}
    for m in pattern.finditer(html):
        code5 = m.group(1).zfill(5)
        shares = int(m.group(3).replace(",", ""))
        turnover_hkd = int(m.group(4).replace(",", ""))
        results[code5] = {
            "short_sell_shares": shares,
            "short_sell_turnover_hkd_m": round(turnover_hkd / 1e6, 2),
        }
    return as_of, results


def fetch_eastmoney_southbound_single(code5: str, timeout: int = 8) -> dict:
    """拉取单只港股通标的南向资金持股比例及近 5 日变化（东方财富公开接口，失败自动降级）。"""
    url = (
        "https://datacenter-web.eastmoney.com/api/data/v1/get?"
        "sortColumns=TRADE_DATE&sortTypes=-1&pageSize=6&pageNumber=1"
        "&reportName=RPT_MUTUAL_HOLD_DET&columns=TRADE_DATE,SECURITY_CODE,HOLD_SHARES_RATIO"
        f"&filter=(SECURITY_CODE%3D%22{code5}%22)(MUTUAL_TYPE%3D%22002%22)"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://data.eastmoney.com/",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = (payload.get("result") or {}).get("data") or []
        if not rows:
            return {}
        latest = float(rows[0].get("HOLD_SHARES_RATIO") or 0.0)
        chg_5d = None
        if len(rows) >= 2 and rows[-1].get("HOLD_SHARES_RATIO") is not None:
            chg_5d = round(latest - float(rows[-1]["HOLD_SHARES_RATIO"]), 3)
        return {
            "southbound_hold_ratio_pct": round(latest, 2),
            "southbound_5d_chg_pct": chg_5d,
        }
    except Exception as exc:
        logger.debug("Southbound unavailable for %s: %s", code5, exc)
        return {}


def sync_hk_sentiment_cache(tickers: list[str], cache_path: Path = DEFAULT_CACHE_PATH) -> dict:
    """由 GitHub Actions 盘后调用，抓取港交所沽空与南向持股并落盘到 JSON 缓存。"""
    as_of_hkex, short_map = None, {}
    try:
        as_of_hkex, short_map = fetch_hkex_daily_short_sell()
        logger.info("HKEX short-sell parsed: %d tickers (as_of=%s)", len(short_map), as_of_hkex)
    except Exception as exc:
        logger.warning("HKEX short-sell fetch failed: %s", exc)

    now_str = as_of_hkex or datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    items: dict[str, dict] = {}

    for raw_t in tickers:
        sym = normalize_ticker(raw_t)
        if not sym.endswith(".HK"):
            continue
        code5 = _hk_code_5digit(sym)
        ss = short_map.get(code5, {})
        sb = fetch_eastmoney_southbound_single(code5)
        time.sleep(0.35)

        notes = []
        if ss.get("short_sell_turnover_hkd_m") is not None:
            notes.append(f"当日沽空额 {ss['short_sell_turnover_hkd_m']}M HKD")
        if sb.get("southbound_hold_ratio_pct") is not None:
            chg = sb.get("southbound_5d_chg_pct")
            chg_str = f"（近5日 {chg:+.3f}%）" if chg is not None else ""
            notes.append(f"南向持股 {sb['southbound_hold_ratio_pct']}%{chg_str}")

        snap = HKSentimentSnapshot(
            ticker=sym,
            as_of_date=now_str,
            short_sell_shares=ss.get("short_sell_shares"),
            short_sell_turnover_hkd_m=ss.get("short_sell_turnover_hkd_m"),
            southbound_hold_ratio_pct=sb.get("southbound_hold_ratio_pct"),
            southbound_5d_chg_pct=sb.get("southbound_5d_chg_pct"),
            signal_note=" | ".join(notes) if notes else "当日未进入沽空或南向核心统计",
        )
        items[sym] = snap.model_dump()

    payload = {
        "updated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "as_of_date": now_str,
        "items": items,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_hk_sentiment(ticker: str, cache_path: Path = DEFAULT_CACHE_PATH) -> HKSentimentSnapshot | None:
    """前端毫秒级读取港股筹码缓存（无网络阻塞）。"""
    sym = normalize_ticker(ticker)
    if not sym.endswith(".HK"):
        return None
    if not cache_path.exists():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        item = (raw.get("items") or {}).get(sym)
        if item:
            return HKSentimentSnapshot(**item)
    except Exception:
        pass
    return None
