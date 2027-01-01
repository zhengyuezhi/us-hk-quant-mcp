"""v4.0 每日 Point-in-Time (PIT) 数据资产管线（只追加、永不覆盖历史）。

两条最高 ROI 免费公开源管线：
- 管线 A（美股为主）：一致预期 EPS/目标价/分析师覆盖 + 期权链聚合指标（ATM IV、25d Skew 代理、期限斜率、Put/Call OI、最大 OI 行权价）
- 管线 B（港股供给与席位）：南向持股/沽空成交比例/解禁窗口与供给脆弱性评分

设计纪律：
- 每天收盘后落盘 data/pit_snapshots/<pipeline>/YYYY-MM-DD.jsonl，永不覆盖历史日期
- 抓取失败显式落盘 status="failed" 与 missing_fields，杜绝幸存者偏差
- 积累 60-90 天后自动解锁 estimate_revision_momentum 与 iv_percentile
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.alt_fundamentals import fetch_tencent_valuation
from quant_studio.data.yf_guard import is_yf_crumb_blocked, safe_yf_info
from quant_studio.screener.universe import get_ticker_name

logger = logging.getLogger(__name__)

PIT_BASE_DIR = Path("data/pit_snapshots")

PIT_US_WATCHLIST: tuple[str, ...] = (
    "NVDA", "AVGO", "TSM", "MRVL", "ANET", "COHR", "AXTI", "CBRS",
    "AMD", "MU", "ASML", "MSFT", "META", "GOOGL", "PLTR", "TSLA",
    "AAPL", "AMZN", "BABA", "JD", "PDD", "LI",
)

PIT_HK_WATCHLIST: tuple[str, ...] = (
    "0700.HK", "9988.HK", "3690.HK", "9618.HK", "1810.HK", "6166.HK",
    "0100.HK", "2513.HK", "0981.HK", "1347.HK", "1211.HK", "9868.HK",
    "9888.HK", "2015.HK",
)


def _extract_options_aggregates(sym: str, spot: float | None) -> tuple[dict[str, Any], list[str]]:
    """仅提取聚合期权定位指标（不存全链，控制体积）。"""
    out: dict[str, Any] = {
        "atm_iv": None,
        "next_exp_iv": None,
        "term_slope": None,
        "skew_25d_proxy": None,
        "put_call_oi_ratio": None,
        "top_oi_strike": None,
        "near_expiry": None,
    }
    missing: list[str] = []
    if sym.endswith(".HK") or is_yf_crumb_blocked():
        return out, ["options_not_applicable_or_blocked"]
    try:
        import yfinance as yf

        t = yf.Ticker(sym)
        exps = list(t.options or [])
        if not exps:
            return out, ["options_empty"]

        near_exp = exps[0]
        out["near_expiry"] = near_exp
        chain = t.option_chain(near_exp)
        calls = chain.calls
        puts = chain.puts
        if calls is None or puts is None or calls.empty or puts.empty:
            return out, ["options_chain_empty"]

        ref_spot = float(spot) if (spot and spot > 0) else float(calls["strike"].median())
        c_oi = float(calls["openInterest"].fillna(0).sum())
        p_oi = float(puts["openInterest"].fillna(0).sum())
        if c_oi > 0:
            out["put_call_oi_ratio"] = round(p_oi / c_oi, 3)

        # 最大 OI 行权价（Gamma/定位磁铁参考）
        combined_oi = calls[["strike", "openInterest"]].merge(
            puts[["strike", "openInterest"]], on="strike", how="outer", suffixes=("_c", "_p")
        ).fillna(0)
        combined_oi["tot_oi"] = combined_oi["openInterest_c"] + combined_oi["openInterest_p"]
        if not combined_oi.empty and combined_oi["tot_oi"].max() > 0:
            top_row = combined_oi.loc[combined_oi["tot_oi"].idxmax()]
            out["top_oi_strike"] = round(float(top_row["strike"]), 2)

        # ATM IV 与 25d Skew 代理（10% OTM Put IV - 10% OTM Call IV）
        calls_valid = calls[calls["impliedVolatility"].notna() & (calls["impliedVolatility"] > 0.01)]
        puts_valid = puts[puts["impliedVolatility"].notna() & (puts["impliedVolatility"] > 0.01)]
        if not calls_valid.empty:
            atm_c = calls_valid.iloc[(calls_valid["strike"] - ref_spot).abs().argsort()[:1]]
            out["atm_iv"] = round(float(atm_c["impliedVolatility"].iloc[0]), 4)
        if not puts_valid.empty and not calls_valid.empty:
            otm_put = puts_valid.iloc[(puts_valid["strike"] - ref_spot * 0.90).abs().argsort()[:1]]
            otm_call = calls_valid.iloc[(calls_valid["strike"] - ref_spot * 1.10).abs().argsort()[:1]]
            out["skew_25d_proxy"] = round(
                float(otm_put["impliedVolatility"].iloc[0]) - float(otm_call["impliedVolatility"].iloc[0]),
                4,
            )

        # 期限结构斜率（远月 IV - 近月 IV）
        if len(exps) >= 2 and out["atm_iv"] is not None:
            far_exp = exps[min(2, len(exps) - 1)]
            far_calls = t.option_chain(far_exp).calls
            if far_calls is not None and not far_calls.empty:
                fc_valid = far_calls[far_calls["impliedVolatility"].notna() & (far_calls["impliedVolatility"] > 0.01)]
                if not fc_valid.empty:
                    far_iv = float(fc_valid.iloc[(fc_valid["strike"] - ref_spot).abs().argsort()[:1]]["impliedVolatility"].iloc[0])
                    out["next_exp_iv"] = round(far_iv, 4)
                    out["term_slope"] = round(far_iv - float(out["atm_iv"]), 4)
    except Exception as exc:
        missing.append(f"options_error:{type(exc).__name__}")
    return out, missing


def capture_estimates_options_record(ticker: str, snapshot_date: str) -> dict[str, Any]:
    """抓取单只标的一条 PIT 预期与期权定位记录。"""
    sym = normalize_ticker(ticker)
    captured_at = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    missing: list[str] = []

    val = fetch_tencent_valuation(sym)
    info = safe_yf_info(sym) or {}
    spot = info.get("currentPrice") or info.get("regularMarketPrice")
    if spot is None:
        try:
            from quant_studio.data.cache import MarketDataService

            snap = MarketDataService().get_snapshot(sym)
            spot = snap.current_price
        except Exception:
            spot = None

    est = {
        "target_mean_price": info.get("targetMeanPrice"),
        "target_high_price": info.get("targetHighPrice"),
        "target_low_price": info.get("targetLowPrice"),
        "analyst_count": info.get("numberOfAnalystOpinions"),
        "recommendation_mean": info.get("recommendationMean"),
        "forward_eps": info.get("forwardEps"),
        "trailing_eps": info.get("trailingEps"),
        "pe_ttm": val.get("pe_ttm") or info.get("trailingPE"),
        "market_cap_b": val.get("market_cap_b"),
    }
    for k in ("target_mean_price", "forward_eps", "pe_ttm"):
        if est.get(k) is None:
            missing.append(k)

    opt, opt_miss = _extract_options_aggregates(sym, spot)
    missing.extend(opt_miss)

    has_core = (spot is not None) or (est["pe_ttm"] is not None) or (est["target_mean_price"] is not None)
    status = "ok" if (has_core and len(missing) <= 2) else ("partial" if has_core else "failed")

    return {
        "snapshot_date": snapshot_date,
        "captured_at_utc": captured_at,
        "pipeline": "estimates_options",
        "ticker": sym,
        "name": get_ticker_name(sym),
        "spot_price": round(float(spot), 4) if spot is not None else None,
        "estimates": est,
        "options": opt,
        "status": status,
        "missing_fields": missing,
        "source": "yfinance+tencent_val",
    }


def capture_hk_supply_record(ticker: str, snapshot_date: str) -> dict[str, Any]:
    """抓取单只港股 PIT 供给与席位结构记录（南向 + 沽空 + 解禁）。"""
    sym = normalize_ticker(ticker)
    captured_at = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    missing: list[str] = []

    val = fetch_tencent_valuation(sym)
    flow: dict[str, Any] = {}
    try:
        from quant_studio.data.hk_flow import fetch_hk_stock_flow

        flow = fetch_hk_stock_flow(sym) or {}
    except Exception:
        missing.append("hk_flow_unavailable")

    ev: dict[str, Any] = {}
    try:
        from quant_studio.data.stock_events import fetch_stock_event_calendar

        ev = fetch_stock_event_calendar(sym) or {}
    except Exception:
        missing.append("event_calendar_unavailable")

    short_ratio = flow.get("short_sell_ratio_pct")
    southbound_pct = flow.get("southbound_hold_pct")
    lockup_days = ev.get("next_lockup_days")
    blowup_cnt = len(ev.get("critical_blowup_flags") or [])

    if short_ratio is None:
        missing.append("short_sell_ratio_pct")
    if southbound_pct is None:
        missing.append("southbound_hold_pct")

    # 供给脆弱性评分（0~100，越高越脆弱）；若沽空、南向与解禁均缺失则返回 None，拒绝伪精确低分
    has_frag_input = any(x is not None for x in (short_ratio, southbound_pct, lockup_days)) or (blowup_cnt > 0)
    fragility: float | None = None
    fragility_note = "缺少沽空/南向/解禁有效输入，不输出伪精确脆弱性评分"
    if has_frag_input:
        f_score = 15.0
        if short_ratio is not None:
            f_score += min(35.0, max(0.0, float(short_ratio) - 10.0) * 1.8)
        if lockup_days is not None and 0 <= int(lockup_days) <= 30:
            f_score += 30.0 if int(lockup_days) <= 7 else 18.0
        if blowup_cnt > 0:
            f_score += 30.0
        fragility = round(min(100.0, f_score), 1)
        fragility_note = "0~100 分（越高越脆弱）：基准15 + 沽空超10%惩罚(最高35) + 30日内解禁(18~30) + 暴雷标志(30)"

    has_any = any(x is not None for x in (short_ratio, southbound_pct, val.get("market_cap_b"), lockup_days))
    status = "ok" if (has_any and len(missing) <= 1) else ("partial" if has_any else "failed")

    return {
        "snapshot_date": snapshot_date,
        "captured_at_utc": captured_at,
        "pipeline": "hk_supply",
        "ticker": sym,
        "name": get_ticker_name(sym),
        "market_cap_b_hkd": val.get("market_cap_b"),
        "short_sell_ratio_pct": short_ratio,
        "short_sell_amount_hkd": flow.get("short_sell_amount_hkd"),
        "southbound_hold_pct": southbound_pct,
        "southbound_hold_denom_note": flow.get("southbound_denom_note", "港交所披露占已发行股份/H股口径（以最新披露为准）"),
        "next_lockup_date": ev.get("next_lockup_date"),
        "next_lockup_days": lockup_days,
        "blowup_flags_count": blowup_cnt,
        "supply_fragility_score": fragility,
        "fragility_methodology": fragility_note,
        "status": status,
        "missing_fields": missing,
        "source": "hkex_flow+stock_events+tencent",
    }


def _write_pit_file_append_only(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 同一天若已落盘，不覆盖旧文件；仅在不存在时写入，保证 PIT 不可篡改
    if path.exists():
        logger.info("PIT snapshot already exists (immutable): %s", path)
        return path
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def sync_all_v4_pit_snapshots(
    *,
    base_dir: Path = PIT_BASE_DIR,
    us_tickers: tuple[str, ...] = PIT_US_WATCHLIST,
    hk_tickers: tuple[str, ...] = PIT_HK_WATCHLIST,
    snapshot_date: str | None = None,
) -> dict[str, Any]:
    """执行每日 PIT 双管线落盘（供 GitHub Actions 或手动 CLI 调用）。"""
    snap_day = snapshot_date or datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    est_records = [capture_estimates_options_record(tk, snap_day) for tk in us_tickers]
    hk_records = [capture_hk_supply_record(tk, snap_day) for tk in hk_tickers]

    p_est = _write_pit_file_append_only(base_dir / "estimates_options" / f"{snap_day}.jsonl", est_records)
    p_hk = _write_pit_file_append_only(base_dir / "hk_supply" / f"{snap_day}.jsonl", hk_records)

    # 同步预计算产业链传导缓存，供 MCP 与 Streamlit 驾驶舱秒读
    chain_cache_saved = False
    try:
        from quant_studio.analytics.v4_chain_graph import (
            compute_chain_lead_lag_signals,
            save_chain_signals_cache,
        )

        chain_payload = compute_chain_lead_lag_signals("ALL", use_precomputed_cache=False)
        save_chain_signals_cache(chain_payload)
        chain_cache_saved = True
    except Exception as exc:
        logger.warning("Failed to precompute v4 chain signals cache: %s", exc)

    # 落盘每日管线健康监控日志（pit_health.jsonl），便于检测连续失败或覆盖率异常
    est_ok = sum(1 for r in est_records if r["status"] != "failed")
    hk_ok = sum(1 for r in hk_records if r["status"] != "failed")
    est_rate = round((est_ok / max(len(est_records), 1)) * 100.0, 1)
    hk_rate = round((hk_ok / max(len(hk_records), 1)) * 100.0, 1)
    health_rec = {
        "snapshot_date": snap_day,
        "recorded_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "estimates_options_ok": est_ok,
        "estimates_options_total": len(est_records),
        "estimates_options_ok_pct": est_rate,
        "hk_supply_ok": hk_ok,
        "hk_supply_total": len(hk_records),
        "hk_supply_ok_pct": hk_rate,
        "chain_cache_saved": chain_cache_saved,
        "health_alert": (est_rate < 50.0) or (hk_rate < 50.0),
    }
    health_path = base_dir / "pit_health.jsonl"
    health_path.parent.mkdir(parents=True, exist_ok=True)
    with health_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(health_rec, ensure_ascii=False) + "\n")

    return {
        "snapshot_date": snap_day,
        "estimates_options_file": str(p_est),
        "estimates_options_count": len(est_records),
        "estimates_options_ok": est_ok,
        "hk_supply_file": str(p_hk),
        "hk_supply_count": len(hk_records),
        "hk_supply_ok": hk_ok,
        "chain_cache_saved": chain_cache_saved,
        "health_alert": health_rec["health_alert"],
    }


def get_pit_store_health_summary(base_dir: Path = PIT_BASE_DIR) -> dict[str, Any]:
    """汇总 PIT 数据资产库的积累天数、最新完整率与健康告警（供 Streamlit 驾驶舱展示）。"""
    est_files = sorted((base_dir / "estimates_options").glob("*.jsonl")) if (base_dir / "estimates_options").exists() else []
    hk_files = sorted((base_dir / "hk_supply").glob("*.jsonl")) if (base_dir / "hk_supply").exists() else []
    health_path = base_dir / "pit_health.jsonl"
    recent_health: list[dict[str, Any]] = []
    if health_path.exists():
        for line in health_path.read_text(encoding="utf-8").splitlines()[-10:]:
            if line.strip():
                try:
                    recent_health.append(json.loads(line))
                except Exception:
                    continue
    est_days = len(est_files)
    hk_days = len(hk_files)
    target_days = 60
    return {
        "estimates_options_days": est_days,
        "hk_supply_days": hk_days,
        "target_maturity_days": target_days,
        "days_to_unlock_estimates": max(0, target_days - est_days),
        "days_to_unlock_hk_supply": max(0, target_days - hk_days),
        "latest_est_date": est_files[-1].stem if est_files else None,
        "latest_hk_date": hk_files[-1].stem if hk_files else None,
        "recent_health_logs": recent_health,
    }


def read_pit_alpha_history(
    ticker: str,
    *,
    base_dir: Path = PIT_BASE_DIR,
    live_fallback: bool = True,
) -> dict[str, Any]:
    """读取单只标的的 PIT 历史快照序列，计算预期修正动量、IV 历史分位与港股供给脆弱性。"""
    sym = normalize_ticker(ticker)
    is_hk = sym.endswith(".HK")
    sub = "hk_supply" if is_hk else "estimates_options"
    folder = base_dir / sub

    history: list[dict[str, Any]] = []
    if folder.exists():
        for fp in sorted(folder.glob("*.jsonl")):
            try:
                for line in fp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if normalize_ticker(str(rec.get("ticker") or "")) == sym:
                        history.append(rec)
            except Exception:
                continue

    history.sort(key=lambda x: str(x.get("snapshot_date") or ""))
    n_days = len(history)
    maturity = "MATURE (>=60d)" if n_days >= 60 else ("BUILDING (10-59d)" if n_days >= 10 else f"COLD_START ({n_days}d)")

    latest = history[-1] if history else None
    if latest is None and live_fallback:
        snap_day = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        latest = capture_hk_supply_record(sym, snap_day) if is_hk else capture_estimates_options_record(sym, snap_day)

    derived: dict[str, Any] = {}
    if not is_hk:
        targets = [float(r["estimates"]["target_mean_price"]) for r in history if (r.get("estimates") or {}).get("target_mean_price")]
        ivs = [float(r["options"]["atm_iv"]) for r in history if (r.get("options") or {}).get("atm_iv")]
        if len(targets) >= 2:
            derived["target_price_revision_pct"] = round(((targets[-1] / targets[0]) - 1.0) * 100.0, 2)
        if len(ivs) >= 5:
            cur_iv = ivs[-1]
            derived["iv_percentile"] = round(float(np.mean([v <= cur_iv for v in ivs])) * 100.0, 1)
        if isinstance(latest, dict):
            spot_v = latest.get("spot_price")
            tgt_v = (latest.get("estimates") or {}).get("target_mean_price")
            if spot_v and tgt_v and float(spot_v) > 0:
                derived["consensus_target_upside_pct"] = round(((float(tgt_v) / float(spot_v)) - 1.0) * 100.0, 2)
    else:
        frags = [float(r["supply_fragility_score"]) for r in history if r.get("supply_fragility_score") is not None]
        if frags:
            derived["latest_supply_fragility_score"] = frags[-1]
            if len(frags) >= 2:
                derived["supply_fragility_delta"] = round(frags[-1] - frags[0], 1)

    # Day-1 无前视历史冷启动增强（严格与 PIT 修订历史隔离标注，不伪造历史一致预期）
    bootstrap_signals: dict[str, Any] = {}
    if live_fallback:
        try:
            from quant_studio.data.cache import MarketDataService

            df_1y = MarketDataService().get_ohlcv(sym, period="1y")
            if df_1y is not None and len(df_1y) >= 35:
                closes = df_1y["Close"].astype(float).values
                log_ret = np.diff(np.log(np.maximum(closes, 1e-6)))
                if len(log_ret) >= 25:
                    rv_series = [float(np.std(log_ret[i - 20 : i]) * np.sqrt(252.0) * 100.0) for i in range(20, len(log_ret) + 1)]
                    cur_rv = round(rv_series[-1], 2)
                    rv_pct_rank = round(float(np.mean([v <= cur_rv for v in rv_series])) * 100.0, 1)
                    bootstrap_signals["rv_20d_ann_pct"] = cur_rv
                    bootstrap_signals["rv_20d_percentile_1y"] = rv_pct_rank
                    bootstrap_signals["vol_regime"] = (
                        "HIGH_VOL (>=80%分位)" if rv_pct_rank >= 80.0
                        else ("LOW_VOL (<=20%分位)" if rv_pct_rank <= 20.0 else "NORMAL_VOL")
                    )
                    atm_iv = ((latest or {}).get("options") or {}).get("atm_iv") if isinstance(latest, dict) else None
                    if atm_iv is not None and cur_rv > 1.0:
                        bootstrap_signals["iv_vs_rv_ratio"] = round((float(atm_iv) * 100.0) / cur_rv, 2)

                if "Volume" in df_1y.columns and len(df_1y) >= 30:
                    vols = df_1y["Volume"].astype(float).values[-60:]
                    pos_vols = vols[vols > 0]
                    if len(pos_vols) >= 15:
                        cur_v = float(pos_vols[-1])
                        bootstrap_signals["turnover_stress_percentile_60d"] = round(
                            float(np.mean(pos_vols <= cur_v)) * 100.0, 1
                        )
        except Exception:
            pass

    if bootstrap_signals:
        derived["day1_bootstrap_signals"] = bootstrap_signals

    # 诚实计算字段覆盖率与警告，杜绝冷启动/残缺快照报 coverage=100
    latest_missing = list((latest or {}).get("missing_fields") or [])
    latest_status = str((latest or {}).get("status") or "failed")
    if not is_hk and isinstance(latest, dict):
        est_d = latest.get("estimates") or {}
        opt_d = latest.get("options") or {}
        check_vals = [
            latest.get("spot_price"),
            est_d.get("pe_ttm"),
            est_d.get("target_mean_price"),
            est_d.get("forward_eps"),
            opt_d.get("atm_iv"),
            opt_d.get("put_call_oi_ratio"),
        ]
        field_coverage = round((sum(1 for v in check_vals if v is not None) / len(check_vals)) * 100.0, 1)
    elif is_hk and isinstance(latest, dict):
        check_vals = [
            latest.get("market_cap_b_hkd"),
            latest.get("short_sell_ratio_pct"),
            latest.get("southbound_hold_pct"),
            latest.get("next_lockup_days") if latest.get("next_lockup_date") else "ok_post_lockup",
        ]
        field_coverage = round((sum(1 for v in check_vals if v is not None) / len(check_vals)) * 100.0, 1)
    else:
        field_coverage = 0.0

    pit_warnings: list[str] = []
    if n_days == 0:
        pit_warnings.append("尚无历史落盘 PIT 快照（当前为冷启动 live_fallback），待每日定时任务积累 10~60 天后解锁修订动量与分位信号。")
    if latest_status != "ok":
        pit_warnings.append(f"最新快照状态为 {latest_status}，缺失字段: {latest_missing}")

    return {
        "ticker": sym,
        "name": get_ticker_name(sym),
        "pipeline": sub,
        "history_days": n_days,
        "data_maturity": maturity,
        "field_coverage_pct": field_coverage,
        "missing_fields": latest_missing,
        "warnings": pit_warnings,
        "derived_signals": derived,
        "latest_snapshot": latest,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    res = sync_all_v4_pit_snapshots()
    try:
        from quant_studio.analytics.v3_decision_ledger import backfill_v3_ledger_outcomes

        res["decision_ledger_backfill"] = backfill_v3_ledger_outcomes(auto_calibrate_min_samples=30)
    except Exception as exc:
        res["decision_ledger_backfill"] = {"error": str(exc)}
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
