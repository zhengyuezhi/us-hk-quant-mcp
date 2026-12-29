from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

SERIES_IDS = ("DGS10", "T10Y2Y", "BAMLH0A0HYM2")
OUT_PATH = Path("data/macro_snapshot.json")
TMP_PATH = Path("/tmp/quant_studio_macro_snapshot.json")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; QuantStudioBot/1.0; +https://github.com)",
    "Accept": "text/csv,text/plain,*/*",
}


def _load_existing() -> dict:
    for p in (OUT_PATH, TMP_PATH):
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {"updated_at": None, "values": {}}


def _fetch_fred_csv(series_id: str, timeout: float = 12.0, retries: int = 3) -> tuple[float, str] | None:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
            for ln in reversed(lines[1:]):
                parts = ln.split(",")
                if len(parts) == 2 and parts[1] not in {".", "", "NaN"}:
                    return float(parts[1]), parts[0]
        except Exception:
            if attempt < retries - 1:
                time.sleep(1.5 * (2**attempt))
    return None


def main() -> None:
    existing = _load_existing()
    values: dict[str, dict] = dict(existing.get("values") or {})

    with ThreadPoolExecutor(max_workers=len(SERIES_IDS)) as pool:
        futures = {pool.submit(_fetch_fred_csv, sid): sid for sid in SERIES_IDS}
        for fut in as_completed(futures):
            sid = futures[fut]
            res = fut.result()
            if res is not None:
                val, obs_date = res
                values[sid] = {
                    "value": val,
                    "obs_date": obs_date,
                    "source": "fred_csv",
                }

    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "values": values,
    }
    raw = json.dumps(payload, ensure_ascii=False, indent=2)

    for target in (OUT_PATH, TMP_PATH):
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(raw, encoding="utf-8")
        except Exception:
            pass

    print(f"Snapshot updated: {payload['updated_at']} | keys={list(values.keys())}")


if __name__ == "__main__":
    main()
