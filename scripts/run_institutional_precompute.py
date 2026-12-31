"""
Offline Institutional Precompute Script (Designed for GitHub Actions Free 7GB RAM)
Precomputes:
  - US + HK Market-Split Dual-Factor HERC Rotation weights & metrics
  - Orthogonal 4-Factor Rank IC / ICIR audit
Saves a lightweight (< 100KB) JSON snapshot to data/institutional_snapshot.json so
Render Free (512MB RAM) and Streamlit Cloud Free load in <50ms with zero timeout/OOM risk.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from quant_studio.analytics.cross_sectional_alpha import (
    audit_subfactors_monotonicity,
    run_market_split_dual_factor_rotation,
)
from quant_studio.analytics.daily_review_engine import (
    build_daily_market_review,
    save_daily_review_snapshot,
)
from quant_studio.analytics.metrics import compute_performance_metrics
from quant_studio.analytics.oos_validator import _strip_tz_index
from quant_studio.data.cache import MarketDataService
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.execution_oms.forward_tracker import ForwardPaperTracker
from quant_studio.screener.universe import UniverseManager

SNAPSHOT_PATH = Path("data/institutional_snapshot.json")


def _run_market_leg(ds: MarketDataService, universe_name: str, bench_sym: str) -> dict:
    tks = UniverseManager.resolve(universe_name)
    ohlcv_map = {}
    for tk in tks:
        try:
            df = ds.get_ohlcv(tk, period="3y")
            if df is not None and len(df) >= 200:
                ohlcv_map[tk] = df
        except Exception:
            continue
    bm_df = ds.get_ohlcv(bench_sym, period="3y")
    bm_ret = _strip_tz_index(bm_df)["Close"].pct_change().fillna(0.0)

    rot = run_market_split_dual_factor_rotation(ohlcv_map, bm_ret, oos_days=500)
    audits = audit_subfactors_monotonicity(ohlcv_map, forward_days=20, n_quantiles=5, min_icir=0.10)
    return {
        "valid_tickers": len(ohlcv_map),
        "benchmark": bench_sym,
        "strategy_metrics": rot["strategy_metrics"],
        "benchmark_metrics": rot["benchmark_metrics"],
        "avg_oneway_turnover_pct": rot["avg_oneway_turnover_pct"],
        "latest_target_weights_pct": rot["latest_weights"],
        "subfactor_ic_audit": {k: asdict(v) for k, v in audits.items()},
        "_daily_returns": rot["daily_returns"],
        "_bench_returns": bm_ret,
    }


def main() -> None:
    ds = MarketDataService()
    us_leg = _run_market_leg(ds, "ALL_US", "SPY")
    hk_leg = _run_market_leg(ds, "ALL_HK", "^HSI")

    idx = us_leg["_daily_returns"].index.union(hk_leg["_daily_returns"].index).sort_values()
    s_us = us_leg["_daily_returns"].reindex(idx).fillna(0.0)
    s_hk = hk_leg["_daily_returns"].reindex(idx).fillna(0.0)
    b_us = us_leg["_bench_returns"].reindex(idx).fillna(0.0)
    b_hk = hk_leg["_bench_returns"].reindex(idx).fillna(0.0)

    comb_ret = 0.60 * s_us + 0.40 * s_hk
    comb_bm = 0.60 * b_us + 0.40 * b_hk
    comb_eq = 100_000.0 * (1.0 + comb_ret).cumprod()
    comb_bm_eq = 100_000.0 * (1.0 + comb_bm).cumprod()

    comb_w: dict[str, float] = {}
    for tk, w in us_leg["latest_target_weights_pct"].items():
        comb_w[tk] = round(w * 0.60, 2)
    for tk, w in hk_leg["latest_target_weights_pct"].items():
        comb_w[tk] = round(w * 0.40, 2)

    for leg in (us_leg, hk_leg):
        leg.pop("_daily_returns", None)
        leg.pop("_bench_returns", None)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "market": "BOTH (60% US / 40% HK)",
        "combined_metrics": compute_performance_metrics(comb_eq, comb_ret, [], benchmark_ret=comb_bm),
        "combined_benchmark_metrics": compute_performance_metrics(comb_bm_eq, comb_bm, []),
        "combined_target_weights_pct": dict(sorted(comb_w.items(), key=lambda x: x[1], reverse=True)),
        "us_leg": us_leg,
        "hk_leg": hk_leg,
    }
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {SNAPSHOT_PATH} ({SNAPSHOT_PATH.stat().st_size} bytes)")

    # 自动向 Tier-2 前向模拟盘账本打卡（每个交易日去重记录 1 条，稳步累积 20 交易日准入证明）
    if len(comb_eq) > 0 and len(comb_bm_eq) > 0:
        latest_trade_dt = comb_eq.index[-1].strftime("%Y-%m-%d")
        latest_nav = round(float(comb_eq.iloc[-1]), 2)
        latest_bm_nav = round(float(comb_bm_eq.iloc[-1]), 2)
        tracker = ForwardPaperTracker("data/forward_oos_ledger.jsonl")
        existing = {r.date: r for r in tracker.load_records()}
        prev_rec = existing.get(latest_trade_dt)
        if prev_rec is None or abs(prev_rec.nav - latest_nav) > 0.01 or abs(prev_rec.benchmark_nav - latest_bm_nav) > 0.01:
            tracker.record_snapshot(
                nav=latest_nav,
                benchmark_nav=latest_bm_nav,
                avg_slippage_bps=0.0,
                risk_breaches=0,
                snap_date=latest_trade_dt,
                note="auto_precompute_60_40",
            )
            rd = tracker.evaluate_readiness()
            print(f"Updated forward_oos_ledger.jsonl ({latest_trade_dt}, {rd.trading_days_tracked}/{rd.required_trading_days} days)")

    # 同步生成《每日正式收复盘一图流》轻量快照 data/daily_market_review.json
    all_tks = list(dict.fromkeys(UniverseManager.resolve("ALL_US") + UniverseManager.resolve("ALL_HK")))
    review_ohlcv = {}
    for tk in all_tks:
        try:
            df = ds.get_ohlcv(tk, period="6mo")
            if df is not None and len(df) >= 25:
                review_ohlcv[tk] = df
        except Exception:
            continue
    review_idx = {}
    for bm in ("SPY", "QQQ", "^HSI"):
        try:
            df = ds.get_ohlcv(bm, period="6mo")
            if df is not None and len(df) >= 10:
                review_idx[bm] = df
        except Exception:
            continue
    review_payload = build_daily_market_review(review_ohlcv, review_idx)
    rev_path = save_daily_review_snapshot(review_payload, "data/daily_market_review.json")
    print(f"Wrote {rev_path} ({rev_path.stat().st_size} bytes)")

    # 同步生成《实时宏观/非农/特朗普/黑天鹅监控雷达》快照 data/geo_macro_radar.json
    try:
        geo_rep = fetch_geopolitical_report(force_refresh=True)
        radar_payload = {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            **geo_rep.model_dump(),
        }
        radar_path = Path("data/geo_macro_radar.json")
        radar_path.write_text(json.dumps(radar_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {radar_path} ({radar_path.stat().st_size} bytes)")
    except Exception as exc:
        print("Geo macro radar snapshot warning:", exc)


if __name__ == "__main__":
    main()
