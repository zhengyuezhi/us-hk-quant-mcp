from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from quant_studio.analytics.oos_validator import run_dual_horizon_validation
from quant_studio.config.leveraged_etfs import LEVERAGED_ETF_MAP


def run_market_split_calibration(
    ohlcv_map: dict[str, pd.DataFrame],
    bench_map: dict[str, pd.DataFrame],
    *,
    oos_days: int = 252,
    calibrated_path: Path = Path("data/calibrated_weights.json"),
) -> dict[str, Any]:
    """
    美股与港股拆开独立样本外校准：
    - 避免港股 0.40% 双边高摩擦拖累美股寻优；
    - 仅将各市场通过治理门禁的参数高原写入 calibrated_weights.json -> market_horizon_profiles。
    """
    us_map = {
        tk: df
        for tk, df in ohlcv_map.items()
        if (not tk.startswith("^")) and (not tk.endswith(".HK")) and (tk not in LEVERAGED_ETF_MAP)
    }
    hk_map = {
        tk: df
        for tk, df in ohlcv_map.items()
        if tk.endswith(".HK") and (tk not in LEVERAGED_ETF_MAP)
    }

    split_reports: dict[str, Any] = {}
    for mkt, sub_map, bm_key in [("US", us_map, "SPY"), ("HK", hk_map, "^HSI")]:
        if len(sub_map) < 8:
            split_reports[mkt] = {"ok": False, "reason": f"{mkt} 有效标的不足 8 只（当前 {len(sub_map)} 只）"}
            continue
        sub_bm = {bm_key: bench_map[bm_key]} if bm_key in bench_map else {}
        try:
            res = run_dual_horizon_validation(sub_map, sub_bm, oos_days=oos_days)
            split_reports[mkt] = {"ok": True, "report": res}
        except Exception as exc:
            split_reports[mkt] = {"ok": False, "reason": str(exc)}

    # 按治理门禁写回 market_horizon_profiles
    existing: dict[str, Any] = {}
    if calibrated_path.exists():
        try:
            existing = json.loads(calibrated_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    mkt_profiles = dict(existing.get("market_horizon_profiles") or {})
    notes: list[str] = []
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for mkt in ("US", "HK"):
        item = split_reports.get(mkt) or {}
        if not item.get("ok"):
            notes.append(f"⏸️ `{mkt}` 分市场校准跳过：{item.get('reason')}")
            continue
        mkt_slot = dict(mkt_profiles.get(mkt) or {})
        horizons = (item["report"].get("horizons") or {})
        for h_key, h_data in horizons.items():
            if h_data.get("governance_passed"):
                mkt_slot[h_key] = {
                    "updated_at_utc": now_utc,
                    "oos_period": h_data["oos_period"],
                    "params": h_data["selected_params"],
                    "oos_summary": h_data["oos_metrics"],
                }
                notes.append(
                    f"✅ `{mkt}/{h_key}` 独立校准过门禁（年化 {h_data['oos_metrics']['ann_return_pct']:+.2f}% / PF {h_data['oos_metrics']['profit_factor']}），已写回"
                )
            else:
                notes.append(f"⏸️ `{mkt}/{h_key}` 独立校准未过门禁，保留原配置")
        mkt_profiles[mkt] = mkt_slot

    existing["market_horizon_profiles"] = mkt_profiles
    calibrated_path.parent.mkdir(parents=True, exist_ok=True)
    calibrated_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {"generated_at_utc": now_utc, "notes": notes, "markets": split_reports}
