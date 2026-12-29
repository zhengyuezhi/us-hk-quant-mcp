from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_STATE_PATH = Path(os.getenv("QS_HEALTH_STATE_PATH", "/tmp/qs_provider_health.json"))
_LOCK = threading.Lock()


class ProviderHealthMonitor:
    """轻量级数据源健康遥测：记录各数据源成功率、平均耗时、降级次数与最近错误。"""

    _stats: dict[str, dict[str, Any]] = {}

    @classmethod
    def _load_if_empty(cls) -> None:
        if cls._stats:
            return
        if _STATE_PATH.exists():
            try:
                cls._stats = json.loads(_STATE_PATH.read_text(encoding="utf-8"))
            except Exception:
                cls._stats = {}

    @classmethod
    def _persist(cls) -> None:
        try:
            _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            _STATE_PATH.write_text(json.dumps(cls._stats, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    @classmethod
    def record(
        cls,
        provider: str,
        *,
        ok: bool,
        latency_ms: float = 0.0,
        degraded: bool = False,
        error: str = "",
    ) -> None:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with _LOCK:
            cls._load_if_empty()
            rec = cls._stats.setdefault(
                provider,
                {
                    "calls": 0,
                    "ok_calls": 0,
                    "degraded_calls": 0,
                    "avg_latency_ms": 0.0,
                    "last_ok_utc": None,
                    "last_error": "",
                    "last_update_utc": now_str,
                },
            )
            rec["calls"] += 1
            if ok:
                rec["ok_calls"] += 1
                rec["last_ok_utc"] = now_str
                rec["last_error"] = ""
            else:
                rec["last_error"] = str(error)[:160]
            if degraded:
                rec["degraded_calls"] += 1
            prev_n = max(rec["calls"] - 1, 0)
            rec["avg_latency_ms"] = round((rec["avg_latency_ms"] * prev_n + float(latency_ms)) / rec["calls"], 1)
            rec["last_update_utc"] = now_str
            cls._persist()

    @classmethod
    def snapshot(cls) -> dict[str, dict[str, Any]]:
        with _LOCK:
            cls._load_if_empty()
            return {k: dict(v) for k, v in cls._stats.items()}

    @classmethod
    def reset(cls) -> None:
        with _LOCK:
            cls._stats = {}
            if _STATE_PATH.exists():
                try:
                    _STATE_PATH.unlink()
                except Exception:
                    pass


def _read_macro_snapshot_summary(macro_snapshot_path: str) -> str:
    """兼容 updated_at/values（scripts/fetch_macro_snapshot.py）与 as_of_utc/series 两种快照格式。"""
    candidates = [Path(macro_snapshot_path), Path("/tmp/quant_studio_macro_snapshot.json")]
    for p in candidates:
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ts = data.get("updated_at") or data.get("as_of_utc") or "未知"
            items = data.get("values") or data.get("series") or {}
            valid_cnt = sum(1 for v in items.values() if isinstance(v, dict) and v.get("value") is not None)
            return f"{ts} ({valid_cnt}项)" if items else str(ts)
        except Exception:
            continue
    return "未生成"


def render_system_health_bar(macro_snapshot_path: str = "data/macro_snapshot.json") -> None:
    """在 Home.py 顶部调用，一行展示全站数据源与宏观快照健康度。"""
    import streamlit as st

    snap = ProviderHealthMonitor.snapshot()
    macro_summary = _read_macro_snapshot_summary(macro_snapshot_path)

    providers = ["yfinance", "stooq", "akshare", "fred_snapshot", "sec", "hkex"]
    chips: list[str] = []
    for name in providers:
        item = snap.get(name)
        if not item or item.get("calls", 0) == 0:
            chips.append(f"⚪ `{name}` 待命")
            continue
        rate = 100.0 * item["ok_calls"] / max(item["calls"], 1)
        icon = "🟢" if rate >= 90 and not item.get("last_error") else ("🟡" if rate >= 50 else "🔴")
        chips.append(f"{icon} `{name}` {rate:.0f}% ({item['avg_latency_ms']:.0f}ms)")

    st.caption(f"🩺 **系统数据健康**：{' ｜ '.join(chips)} ｜ 宏观快照 `{macro_summary}`")
