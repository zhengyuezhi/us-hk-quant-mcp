from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
import logging
import os
from pathlib import Path
import time
from typing import Any
import urllib.request

import pandas as pd
from pydantic import BaseModel
import yfinance as yf

try:
    from quant_studio.ops.health_monitor import ProviderHealthMonitor
except Exception:
    ProviderHealthMonitor = None  # type: ignore

logger = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
SNAPSHOT_PATHS = (
    Path("data/macro_snapshot.json"),
    Path("/tmp/quant_studio_macro_snapshot.json"),
)

_MACRO_CACHE: dict[str, object] = {"ts": 0.0, "ttl": 0.0, "data": None}
_FRED_COOLDOWN_SEC = 600.0
_FRED_COOLDOWN_UNTIL: dict[str, float] = {}


class MacroSnapshot(BaseModel):
    as_of_date: str | None = None
    us10y_yield_pct: float | None = None
    us10y_chg_20d_bps: float | None = None
    yield_curve_10y2y_pct: float | None = None
    hy_credit_spread_pct: float | None = None
    stress_level: str = "NORMAL"  # NORMAL / ELEVATED / HIGH
    summary: str = "宏观利率数据暂不可用"


def _record_health(provider: str, *, ok: bool, latency_ms: float = 0.0, degraded: bool = False, error: str = "") -> None:
    if ProviderHealthMonitor is None:
        return
    try:
        ProviderHealthMonitor.record(
            provider,
            ok=ok,
            latency_ms=latency_ms,
            degraded=degraded,
            error=error,
        )
    except Exception:
        pass


def _load_local_snapshot() -> tuple[dict[str, dict[str, Any]], str | None]:
    """优先读取 scripts/fetch_macro_snapshot.py 生成的离线宏观快照。"""
    t0 = time.perf_counter()
    for path in SNAPSHOT_PATHS:
        if not path.exists():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            values = raw.get("values") or raw.get("series") or {}
            updated_at = raw.get("updated_at") or raw.get("as_of_utc")
            if isinstance(values, dict) and values:
                _record_health("fred_snapshot", ok=True, latency_ms=(time.perf_counter() - t0) * 1000.0)
                return values, (str(updated_at) if updated_at else None)
        except Exception as exc:
            logger.warning("Failed to read macro snapshot %s: %s", path, exc)

    _record_health(
        "fred_snapshot",
        ok=False,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        degraded=True,
        error="macro_snapshot.json missing or empty",
    )
    return {}, None


def _extract_snapshot_item(values: dict[str, dict[str, Any]], series_id: str) -> tuple[float | None, str | None, float | None]:
    item = values.get(series_id)
    if not isinstance(item, dict):
        return None, None, None
    val = item.get("value")
    obs_date = item.get("obs_date") or item.get("date")
    chg_bps = item.get("chg_20d_bps")
    try:
        f_val = round(float(val), 2) if val is not None else None
    except Exception:
        f_val = None
    try:
        f_chg = round(float(chg_bps), 1) if chg_bps is not None else None
    except Exception:
        f_chg = None
    return f_val, (str(obs_date) if obs_date else None), f_chg


def _fetch_fred_series(
    series_id: str,
    timeout: int = 8,
    lookback_days: int = 450,
    retries: int = 1,
) -> pd.Series:
    """
    兼容 geo_politics.py 等模块调用：拉取 FRED 序列并带按指标独立冷却（10 分钟）。
    超时或失败时进入冷却并返回空 Series，避免反复阻塞 Render / Streamlit 启动与渲染。
    """
    sid = str(series_id).strip().upper()
    now = time.time()
    if now < _FRED_COOLDOWN_UNTIL.get(sid, 0.0):
        return pd.Series(dtype=float, name=sid)

    start_date = (datetime.now(tz=timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    url = FRED_CSV_URL.format(series_id=sid, start_date=start_date)
    last_exc: Exception | None = None

    for attempt in range(max(int(retries), 1)):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "QuantStudioPro/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", errors="ignore")
            df = pd.read_csv(io.StringIO(text))
            if df.shape[1] < 2:
                return pd.Series(dtype=float, name=sid)
            df.columns = ["date", "value"]
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.dropna(subset=["value"])
            if df.empty:
                return pd.Series(dtype=float, name=sid)
            df["date"] = pd.to_datetime(df["date"])
            return df.set_index("date")["value"].sort_index()
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(0.5)

    _FRED_COOLDOWN_UNTIL[sid] = time.time() + _FRED_COOLDOWN_SEC
    logger.warning("FRED %s unavailable (%s); cooling down for %ds", sid, last_exc, int(_FRED_COOLDOWN_SEC))
    return pd.Series(dtype=float, name=sid)


def _fetch_us10y_yf_fallback() -> pd.Series:
    """离线快照缺失 DGS10 时，用 Yahoo Finance ^TNX 兜底获取 10Y 美债收益率。"""
    raw = yf.download("^TNX", period="3mo", auto_adjust=False, progress=False, threads=False)
    if raw is None or raw.empty:
        return pd.Series(dtype=float)
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns = raw.columns.get_level_values(0)
    s = pd.to_numeric(raw["Close"], errors="coerce").dropna()
    if s.empty:
        return pd.Series(dtype=float)
    if float(s.iloc[-1]) > 20.0:
        s = s / 10.0
    return s.sort_index()


def fetch_fred_macro(allow_live_fallback: bool | None = None) -> MacroSnapshot:
    """
    优先读取 data/macro_snapshot.json（零阻塞）；
    默认不向 FRED 发起同步慢请求（可通过环境变量 QS_FRED_LIVE_FALLBACK=1 开启快速兜底）。
    """
    now = time.time()
    cached = _MACRO_CACHE.get("data")
    if isinstance(cached, MacroSnapshot) and (now - float(_MACRO_CACHE["ts"])) < float(_MACRO_CACHE["ttl"]):
        return cached

    if allow_live_fallback is None:
        allow_live_fallback = os.getenv("QS_FRED_LIVE_FALLBACK", "0").strip() == "1"

    snap_values, snap_updated = _load_local_snapshot()
    us10y, dt_10y, chg_bps = _extract_snapshot_item(snap_values, "DGS10")
    curve_10y2y, dt_curve, _ = _extract_snapshot_item(snap_values, "T10Y2Y")
    hy_oas, dt_hy, _ = _extract_snapshot_item(snap_values, "BAMLH0A0HYM2")

    latest_dt = dt_10y or dt_hy or dt_curve or (snap_updated[:10] if snap_updated else None)

    # 1. DGS10 若快照缺失：仅在允许兜底时短超时查 FRED，再回退 Yahoo ^TNX
    if us10y is None:
        if allow_live_fallback:
            s10 = _fetch_fred_series("DGS10", timeout=4, retries=1)
            if not s10.empty:
                us10y = round(float(s10.iloc[-1]), 2)
                latest_dt = s10.index[-1].strftime("%Y-%m-%d")
                if len(s10) >= 21:
                    chg_bps = round((float(s10.iloc[-1]) - float(s10.iloc[-21])) * 100.0, 1)

        if us10y is None:
            try:
                s10_fb = _fetch_us10y_yf_fallback()
                if not s10_fb.empty:
                    us10y = round(float(s10_fb.iloc[-1]), 2)
                    latest_dt = latest_dt or s10_fb.index[-1].strftime("%Y-%m-%d")
                    if len(s10_fb) >= 21:
                        chg_bps = round((float(s10_fb.iloc[-1]) - float(s10_fb.iloc[-21])) * 100.0, 1)
            except Exception as fb_exc:
                logger.warning("Yahoo ^TNX fallback unavailable: %s", fb_exc)

    # 2. T10Y2Y / BAMLH0A0HYM2 仅在快照缺失且显式开启兜底时短超时查 FRED
    if curve_10y2y is None and allow_live_fallback:
        s_curve = _fetch_fred_series("T10Y2Y", timeout=4, retries=1)
        if not s_curve.empty:
            curve_10y2y = round(float(s_curve.iloc[-1]), 2)
            latest_dt = latest_dt or s_curve.index[-1].strftime("%Y-%m-%d")

    if hy_oas is None and allow_live_fallback:
        s_hy = _fetch_fred_series("BAMLH0A0HYM2", timeout=4, retries=1)
        if not s_hy.empty:
            hy_oas = round(float(s_hy.iloc[-1]), 2)
            latest_dt = latest_dt or s_hy.index[-1].strftime("%Y-%m-%d")

    notes: list[str] = []
    stress = "NORMAL"

    if hy_oas is not None and hy_oas >= 5.0:
        stress = "HIGH"
        notes.append(f"高收益债信用利差扩大至 {hy_oas}%（≥5%），信用风险升温")
    elif hy_oas is not None and hy_oas >= 4.0:
        stress = "ELEVATED"
        notes.append(f"信用利差 {hy_oas}% 偏高")

    if us10y is not None and us10y >= 4.8:
        stress = "HIGH" if stress == "HIGH" else "ELEVATED"
        notes.append(f"10Y 美债利率 {us10y}% 压制科技与港股估值")
    elif chg_bps is not None and chg_bps >= 35:
        stress = "ELEVATED" if stress == "NORMAL" else stress
        notes.append(f"10Y 美债近 20 日急升 +{chg_bps}bps")

    if curve_10y2y is not None and curve_10y2y < 0:
        notes.append(f"10Y-2Y 收益率曲线倒挂（{curve_10y2y}%）")

    if not notes and (us10y is not None or hy_oas is not None):
        summary = f"美债 10Y={us10y}%，信用利差={hy_oas}%，美元流动性环境相对平稳。"
    elif notes:
        summary = "；".join(notes) + "。"
    else:
        summary = "宏观利率数据暂不可用，当前仅依赖股指与 VIX 评估。"

    snap = MacroSnapshot(
        as_of_date=latest_dt,
        us10y_yield_pct=us10y,
        us10y_chg_20d_bps=chg_bps,
        yield_curve_10y2y_pct=curve_10y2y,
        hy_credit_spread_pct=hy_oas,
        stress_level=stress,
        summary=summary,
    )

    # 成功拿到数据缓存 6 小时；全失败仅缓存 3 分钟便于自动恢复
    _MACRO_CACHE["ts"] = now
    _MACRO_CACHE["ttl"] = 21600.0 if (us10y is not None or hy_oas is not None) else 180.0
    _MACRO_CACHE["data"] = snap
    return snap
