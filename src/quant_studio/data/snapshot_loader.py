"""Lightweight remote-first snapshot loader (decouples data refreshes from Render/Streamlit rebuilds).

Reads precomputed JSON/JSONL snapshots from the dedicated `data-snapshots` branch on GitHub
(with 5-minute in-memory TTL cache) and seamlessly falls back to local `data/<filename>`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

import requests

_DEFAULT_REPO = os.getenv("QS_SNAPSHOT_REPO", "zhengyuezhi/us-hk-quant-mcp").strip()
_DEFAULT_BRANCH = os.getenv("QS_SNAPSHOT_BRANCH", "data-snapshots").strip()
_RAW_CACHE: dict[str, tuple[float, str]] = {}


def _get_github_token() -> str:
    tok = os.getenv("GITHUB_TOKEN", "").strip() or os.getenv("QS_GITHUB_TOKEN", "").strip()
    if tok:
        return tok
    try:
        import streamlit as st

        tok = str(st.secrets.get("GITHUB_TOKEN", "") or st.secrets.get("QS_GITHUB_TOKEN", "")).strip()
        if tok:
            return tok
    except Exception:
        pass
    return ""


def _fetch_remote_text(filename: str, ttl_sec: int = 300) -> str | None:
    if os.getenv("QS_DISABLE_REMOTE_SNAPSHOTS", "").strip() in {"1", "true", "TRUE"}:
        return None
    now = time.time()
    cached = _RAW_CACHE.get(filename)
    if cached is not None and (now - cached[0]) < ttl_sec:
        return cached[1]

    url = f"https://raw.githubusercontent.com/{_DEFAULT_REPO}/{_DEFAULT_BRANCH}/data/{filename}"
    headers = {"Accept": "application/json, text/plain"}
    tok = _get_github_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    try:
        resp = requests.get(url, timeout=3.5, headers=headers)
        if resp.status_code == 200 and resp.text.strip():
            _RAW_CACHE[filename] = (now, resp.text)
            return resp.text
    except Exception:
        pass
    return None


def load_json_snapshot(
    filename: str,
    local_path: str | Path | None = None,
    *,
    ttl_sec: int = 300,
) -> dict[str, Any] | None:
    """Load a precomputed JSON snapshot, preferring the fresher remote `data-snapshots` copy."""
    lp = Path(local_path) if local_path is not None else Path("data") / filename
    local_data: dict[str, Any] | None = None
    if lp.exists():
        try:
            local_data = json.loads(lp.read_text(encoding="utf-8"))
        except Exception:
            local_data = None

    remote_data: dict[str, Any] | None = None
    raw = _fetch_remote_text(filename, ttl_sec=ttl_sec)
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                remote_data = parsed
        except Exception:
            remote_data = None

    if remote_data and local_data:
        r_ts = str(remote_data.get("generated_at_utc") or remote_data.get("as_of_date") or "")
        l_ts = str(local_data.get("generated_at_utc") or local_data.get("as_of_date") or "")
        return remote_data if r_ts >= l_ts else local_data
    return remote_data or local_data


def load_jsonl_snapshot(
    filename: str,
    local_path: str | Path | None = None,
    *,
    ttl_sec: int = 300,
) -> list[dict[str, Any]]:
    """Load a JSONL snapshot ledger, preferring remote `data-snapshots` when it has more rows."""
    lp = Path(local_path) if local_path is not None else Path("data") / filename

    def _parse(text: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
                if isinstance(item, dict):
                    out.append(item)
            except Exception:
                continue
        return out

    local_rows = _parse(lp.read_text(encoding="utf-8")) if lp.exists() else []
    raw = _fetch_remote_text(filename, ttl_sec=ttl_sec)
    remote_rows = _parse(raw) if raw else []
    return remote_rows if len(remote_rows) >= len(local_rows) and remote_rows else local_rows
