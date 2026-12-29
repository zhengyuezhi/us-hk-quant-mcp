from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

DEFAULT_SNAPSHOT_PATH = Path("data/macro_snapshot.json")
FRED_SERIES = {
    "DGS10": "美债10年期收益率",
    "T10Y2Y": "美债10Y-2Y利差",
    "BAMLH0A0HYM2": "美国高收益债信用利差",
    "USEPUINDXD": "美国经济政策不确定性(EPU)",
    "CHNMAINLANDEPU": "中国经济政策不确定性(EPU)",
}


def _fetch_single_fred(series_id: str, timeout: float = 4.0) -> dict[str, Any]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "QuantStudioPro/2.0"})
    resp.raise_for_status()
    lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
    for ln in reversed(lines[1:]):
        parts = ln.split(",")
        if len(parts) >= 2 and parts[1] not in {".", "", "NaN"}:
            return {
                "value": float(parts[1]),
                "date": parts[0],
                "status": "ok",
            }
    raise ValueError(f"FRED {series_id} 无有效数值")


def load_macro_snapshot(path: Path | str = DEFAULT_SNAPSHOT_PATH) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"as_of_utc": None, "series": {}}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("读取宏观快照失败: %s", exc)
        return {"as_of_utc": None, "series": {}}


def refresh_macro_snapshot(
    path: Path | str = DEFAULT_SNAPSHOT_PATH,
    timeout: float = 4.0,
) -> dict[str, Any]:
    """并发刷新 FRED 快照；单条超时保留上次有效值，适合 GitHub Actions 定时调用。"""
    p = Path(path)
    prev = load_macro_snapshot(p)
    prev_series = prev.get("series", {})
    out_series: dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=len(FRED_SERIES)) as pool:
        fut_map = {pool.submit(_fetch_single_fred, sid, timeout): sid for sid in FRED_SERIES}
        for fut in as_completed(fut_map):
            sid = fut_map[fut]
            try:
                out_series[sid] = fut.result()
            except Exception as exc:
                logger.warning("FRED %s 拉取失败，沿用历史快照: %s", sid, exc)
                if sid in prev_series:
                    carried = dict(prev_series[sid])
                    carried["status"] = "stale_carried"
                    out_series[sid] = carried
                else:
                    out_series[sid] = {"value": None, "date": None, "status": "unavailable"}

    payload = {
        "as_of_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "series": out_series,
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def get_macro_value(series_id: str, default: float | None = None) -> tuple[float | None, str]:
    """给 regime.py 调用的非阻塞读取入口。"""
    snap = load_macro_snapshot()
    item = snap.get("series", {}).get(series_id, {})
    val = item.get("value")
    status = item.get("status", "missing")
    return (float(val) if val is not None else default), status
