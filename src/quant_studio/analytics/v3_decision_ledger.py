"""v3.1 决策台账与模型校准闭环（record_decision & get_decision_calibration）。

落实规格第 3.3 节：
- 为每条明确建议（买入/加仓/减仓/卖出/观望/NO-TRADE）生成唯一 decision_id 写入 JSONL 台账
- 支持补录实际动作（EXECUTED / MODIFIED / SKIPPED / REVERSED）、实际成交价/股数/费用
- 自动回填 1 日 / 5 日 / 20 日真实收益、先触 TP 还是 SL、最大有利/不利波动（MFE/MAE）
- 分别统计 forecast（P_win Brier/胜率）、fusion（胜率/均R）与 NO-TRADE 机会成本；样本不足时拒绝瞎下结论
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.screener.universe import get_ticker_name

V3_LEDGER_PATH = Path("data/decision_ledger_v3.jsonl")


def _load_ledger_rows(ledger_path: Path = V3_LEDGER_PATH) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def _write_ledger_rows(rows: list[dict[str, Any]], ledger_path: Path = V3_LEDGER_PATH) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    ledger_path.write_text((text + "\n") if text else "", encoding="utf-8")


def record_v3_decision(
    *,
    ticker: str,
    action_type: str,
    price_at_decision: float,
    data_grade: str = "B",
    scenario: str = "single_stock_analysis",
    macro_cap_pct: float = 100.0,
    p_win_pct: float | None = None,
    ev_r: float | None = None,
    fusion_score: float | None = None,
    conviction_pct: float | None = None,
    conflict_pct: float | None = None,
    coverage_pct: float | None = None,
    entry_low: float | None = None,
    entry_high: float | None = None,
    suggested_shares: int = 0,
    suggested_amount: float = 0.0,
    tp1: float | None = None,
    tp2: float | None = None,
    stop_loss: float | None = None,
    invalidation: str = "",
    event_risk: str = "",
    model_version: str = "quant-studio-v3.1",
    ledger_path: Path = V3_LEDGER_PATH,
) -> dict[str, Any]:
    """记录一条 v3.1 决策到 JSONL 台账，返回包含 decision_id 的完整记录。"""
    sym = normalize_ticker(ticker)
    now = datetime.now(tz=timezone.utc)
    dec_id = f"DEC-{now.strftime('%Y%m%d')}-{sym.replace('.', '')}-{uuid.uuid4().hex[:6].upper()}"
    rec: dict[str, Any] = {
        "decision_id": dec_id,
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date": now.strftime("%Y-%m-%d"),
        "ticker": sym,
        "name": get_ticker_name(sym),
        "scenario": scenario,
        "action_type": action_type.upper(),
        "price_at_decision": round(float(price_at_decision), 4),
        "data_grade": data_grade.upper(),
        "macro_cap_pct": round(float(macro_cap_pct), 1),
        "p_win_pct": round(float(p_win_pct), 2) if p_win_pct is not None else None,
        "ev_r": round(float(ev_r), 3) if ev_r is not None else None,
        "fusion_score": round(float(fusion_score), 2) if fusion_score is not None else None,
        "conviction_pct": round(float(conviction_pct), 1) if conviction_pct is not None else None,
        "conflict_pct": round(float(conflict_pct), 1) if conflict_pct is not None else None,
        "coverage_pct": round(float(coverage_pct), 1) if coverage_pct is not None else None,
        "model_version": model_version,
        "entry_low": entry_low,
        "entry_high": entry_high,
        "suggested_shares": int(suggested_shares),
        "suggested_amount": round(float(suggested_amount), 2),
        "tp1": tp1,
        "tp2": tp2,
        "stop_loss": stop_loss,
        "invalidation": invalidation,
        "event_risk": event_risk,
        "user_action": "PENDING",
        "actual_price": None,
        "actual_shares": None,
        "fees": None,
        "review_tag": None,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def update_v3_execution(
    decision_id: str,
    *,
    user_action: str,
    actual_price: float | None = None,
    actual_shares: int | None = None,
    fees: float | None = None,
    review_tag: str | None = None,
    ledger_path: Path = V3_LEDGER_PATH,
) -> dict[str, Any] | None:
    """按 decision_id 回填用户实际执行情况（EXECUTED / MODIFIED / SKIPPED / REVERSED）。"""
    rows = _load_ledger_rows(ledger_path)
    target = None
    for r in rows:
        if r.get("decision_id") == decision_id:
            r["user_action"] = user_action.upper()
            if actual_price is not None:
                r["actual_price"] = round(float(actual_price), 4)
            if actual_shares is not None:
                r["actual_shares"] = int(actual_shares)
            if fees is not None:
                r["fees"] = round(float(fees), 2)
            if review_tag is not None:
                r["review_tag"] = review_tag
            target = r
            break
    if target is not None:
        _write_ledger_rows(rows, ledger_path)
    return target


def evaluate_v3_calibration(
    *,
    ledger_path: Path = V3_LEDGER_PATH,
    mds: MarketDataService | None = None,
    min_samples: int = 5,
    max_rows: int = 200,
) -> dict[str, Any]:
    """
    核对历史决策的 1 日 / 5 日 / 20 日真实结果，并分别统计：
    - forecast 校准（P_win 实际胜率、Brier 分数）
    - fusion 校准（执行建议胜率、平均 R 倍数）
    - NO-TRADE 机会成本（5 日 / 20 日后续涨幅）
    """
    rows = _load_ledger_rows(ledger_path)[-max_rows:]
    if not rows:
        return {
            "total_decisions": 0,
            "matured_5d": 0,
            "matured_20d": 0,
            "calibration_status": "INSUFFICIENT_SAMPLES",
            "note": "决策台账尚无记录；使用 record_decision 写入建议后将自动追踪 1/5/20 日表现。",
            "forecast_calibration": {},
            "fusion_calibration": {},
            "no_trade_opportunity_cost": {},
            "recent_decisions": [],
        }

    svc = mds or MarketDataService()
    price_cache: dict[str, Any] = {}
    enriched: list[dict[str, Any]] = []

    forecast_briers: list[float] = []
    forecast_hits: list[int] = []
    fusion_rets_5d: list[float] = []
    fusion_r_mults: list[float] = []
    no_trade_5d: list[float] = []
    no_trade_20d: list[float] = []
    executed_cnt = 0

    for rec in rows:
        sym = rec.get("ticker", "")
        dt_str = str(rec.get("date") or "")
        px0 = float(rec.get("actual_price") or rec.get("price_at_decision") or 0.0)
        act = str(rec.get("action_type") or "").upper()
        if str(rec.get("user_action") or "").upper() in ("EXECUTED", "MODIFIED"):
            executed_cnt += 1

        if sym and sym not in price_cache:
            try:
                price_cache[sym] = svc.get_ohlcv(sym, period="6mo", interval="1d")
            except Exception:
                price_cache[sym] = None

        df = price_cache.get(sym)
        ret_1d = ret_5d = ret_20d = None
        first_hit = "NONE"
        mfe_pct = mae_pct = None

        if df is not None and not df.empty and px0 > 0 and dt_str:
            try:
                sub = df.loc[df.index.strftime("%Y-%m-%d") > dt_str]
                if len(sub) >= 1:
                    ret_1d = round((float(sub["Close"].iloc[0]) / px0 - 1.0) * 100.0, 2)
                if len(sub) >= 5:
                    ret_5d = round((float(sub["Close"].iloc[4]) / px0 - 1.0) * 100.0, 2)
                if len(sub) >= 20:
                    ret_20d = round((float(sub["Close"].iloc[19]) / px0 - 1.0) * 100.0, 2)

                win20 = sub.head(20)
                if not win20.empty:
                    mfe_pct = round((float(win20["High"].max()) / px0 - 1.0) * 100.0, 2)
                    mae_pct = round((float(win20["Low"].min()) / px0 - 1.0) * 100.0, 2)
                    tp1_v = rec.get("tp1")
                    sl_v = rec.get("stop_loss")
                    for _, bar in win20.iterrows():
                        if sl_v is not None and float(bar["Low"]) <= float(sl_v):
                            first_hit = "SL_FIRST"
                            break
                        if tp1_v is not None and float(bar["High"]) >= float(tp1_v):
                            first_hit = "TP1_FIRST"
                            break
            except Exception:
                pass

        is_no_trade = any(k in act for k in ("NO-TRADE", "NO_TRADE", "WATCH", "HOLD", "观望"))
        if ret_5d is not None:
            if is_no_trade:
                no_trade_5d.append(ret_5d)
            elif any(k in act for k in ("BUY", "LONG", "ADD", "买", "多")):
                fusion_rets_5d.append(ret_5d)
                sl_v = rec.get("stop_loss")
                if sl_v is not None and float(sl_v) < px0:
                    r_pct = (px0 - float(sl_v)) / px0 * 100.0
                    if r_pct > 0.2:
                        fusion_r_mults.append(round(ret_5d / r_pct, 2))
            p_win = rec.get("p_win_pct")
            if p_win is not None:
                p = max(0.0, min(1.0, float(p_win) / 100.0))
                y = 1.0 if ret_5d > 0 else 0.0
                forecast_briers.append((p - y) ** 2)
                forecast_hits.append(1 if ((p >= 0.5 and y == 1.0) or (p < 0.5 and y == 0.0)) else 0)

        if ret_20d is not None and is_no_trade:
            no_trade_20d.append(ret_20d)

        enriched.append({
            "decision_id": rec.get("decision_id"),
            "date": dt_str,
            "ticker": sym,
            "name": rec.get("name"),
            "action_type": act,
            "data_grade": rec.get("data_grade"),
            "user_action": rec.get("user_action"),
            "ret_1d_pct": ret_1d,
            "ret_5d_pct": ret_5d,
            "ret_20d_pct": ret_20d,
            "first_hit": first_hit,
            "mfe_pct": mfe_pct,
            "mae_pct": mae_pct,
        })

    matured_5d = sum(1 for x in enriched if x["ret_5d_pct"] is not None)
    matured_20d = sum(1 for x in enriched if x["ret_20d_pct"] is not None)
    enough = matured_5d >= min_samples

    return {
        "total_decisions": len(rows),
        "executed_decisions": executed_cnt,
        "matured_5d": matured_5d,
        "matured_20d": matured_20d,
        "calibration_status": "CALIBRATED" if enough else f"INSUFFICIENT_SAMPLES (< {min_samples})",
        "note": (
            "已完成样本外校准统计，可据此微调模型权重与阈值。"
            if enough
            else f"当前满 5 日可验样本仅 {matured_5d} 笔（不足 {min_samples} 笔），仅报告样本量，不下校准结论。"
        ),
        "forecast_calibration": {
            "samples": len(forecast_briers),
            "directional_accuracy_pct": round(sum(forecast_hits) / len(forecast_hits) * 100.0, 1) if forecast_hits else None,
            "brier_score": round(sum(forecast_briers) / len(forecast_briers), 4) if forecast_briers else None,
        },
        "fusion_calibration": {
            "long_samples": len(fusion_rets_5d),
            "win_rate_5d_pct": round(sum(1 for r in fusion_rets_5d if r > 0) / len(fusion_rets_5d) * 100.0, 1) if fusion_rets_5d else None,
            "avg_ret_5d_pct": round(sum(fusion_rets_5d) / len(fusion_rets_5d), 2) if fusion_rets_5d else None,
            "avg_r_multiple": round(sum(fusion_r_mults) / len(fusion_r_mults), 2) if fusion_r_mults else None,
        },
        "no_trade_opportunity_cost": {
            "samples_5d": len(no_trade_5d),
            "avg_missed_ret_5d_pct": round(sum(no_trade_5d) / len(no_trade_5d), 2) if no_trade_5d else None,
            "samples_20d": len(no_trade_20d),
            "avg_missed_ret_20d_pct": round(sum(no_trade_20d) / len(no_trade_20d), 2) if no_trade_20d else None,
        },
        "recent_decisions": enriched[-15:],
    }


CALIBRATION_REPORT_PATH = Path("data/calibration_report_v3.json")


def backfill_v3_ledger_outcomes(
    *,
    ledger_path: Path = V3_LEDGER_PATH,
    report_path: Path = CALIBRATION_REPORT_PATH,
    mds: MarketDataService | None = None,
    auto_calibrate_min_samples: int = 30,
) -> dict[str, Any]:
    """
    自动回填 decision_ledger_v3.jsonl 中满 1/5/20 个交易日的真实收益（ret_1d/5d/20d, first_hit, MFE/MAE），
    并在满 5 日可验样本 >= 30 笔时自动生成 data/calibration_report_v3.json 校准报告。
    """
    rows = _load_ledger_rows(ledger_path)
    if not rows:
        summary = {
            "updated_rows": 0,
            "total_decisions": 0,
            "matured_5d": 0,
            "matured_20d": 0,
            "target_samples": auto_calibrate_min_samples,
            "auto_report_generated": False,
            "status": f"WARMING_UP (0/{auto_calibrate_min_samples})",
        }
        return summary

    svc = mds or MarketDataService()
    price_cache: dict[str, Any] = {}
    updated_rows = 0
    now_iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for rec in rows:
        if rec.get("ret_5d_pct") is not None and rec.get("ret_20d_pct") is not None:
            continue
        sym = str(rec.get("ticker") or "")
        dt_str = str(rec.get("date") or "")
        px0 = float(rec.get("actual_price") or rec.get("price_at_decision") or 0.0)
        if not sym or not dt_str or px0 <= 0:
            continue
        if sym not in price_cache:
            try:
                price_cache[sym] = svc.get_ohlcv(sym, period="6mo", interval="1d")
            except Exception:
                price_cache[sym] = None
        df = price_cache.get(sym)
        if df is None or df.empty:
            continue
        try:
            sub = df.loc[df.index.strftime("%Y-%m-%d") > dt_str]
            changed = False
            if len(sub) >= 1 and rec.get("ret_1d_pct") is None:
                rec["ret_1d_pct"] = round((float(sub["Close"].iloc[0]) / px0 - 1.0) * 100.0, 2)
                changed = True
            if len(sub) >= 5 and rec.get("ret_5d_pct") is None:
                rec["ret_5d_pct"] = round((float(sub["Close"].iloc[4]) / px0 - 1.0) * 100.0, 2)
                changed = True
            if len(sub) >= 20 and rec.get("ret_20d_pct") is None:
                rec["ret_20d_pct"] = round((float(sub["Close"].iloc[19]) / px0 - 1.0) * 100.0, 2)
                changed = True
            win20 = sub.head(20)
            if not win20.empty and changed:
                rec["mfe_pct"] = round((float(win20["High"].max()) / px0 - 1.0) * 100.0, 2)
                rec["mae_pct"] = round((float(win20["Low"].min()) / px0 - 1.0) * 100.0, 2)
                first_hit = "NONE"
                tp1_v = rec.get("tp1")
                sl_v = rec.get("stop_loss")
                for _, bar in win20.iterrows():
                    if sl_v is not None and float(bar["Low"]) <= float(sl_v):
                        first_hit = "SL_FIRST"
                        break
                    if tp1_v is not None and float(bar["High"]) >= float(tp1_v):
                        first_hit = "TP1_FIRST"
                        break
                rec["first_hit"] = first_hit
                rec["backfilled_at_utc"] = now_iso
                updated_rows += 1
        except Exception:
            continue

    if updated_rows > 0:
        _write_ledger_rows(rows, ledger_path)

    cal = evaluate_v3_calibration(
        ledger_path=ledger_path,
        mds=svc,
        min_samples=auto_calibrate_min_samples,
    )
    matured_5d = int(cal.get("matured_5d") or 0)
    matured_20d = int(cal.get("matured_20d") or 0)
    auto_gen = matured_5d >= auto_calibrate_min_samples
    if auto_gen:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        cal_payload = {
            "generated_at_utc": now_iso,
            "auto_triggered_at_samples": auto_calibrate_min_samples,
            **cal,
        }
        report_path.write_text(json.dumps(cal_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "updated_rows": updated_rows,
        "total_decisions": len(rows),
        "matured_5d": matured_5d,
        "matured_20d": matured_20d,
        "target_samples": auto_calibrate_min_samples,
        "auto_report_generated": auto_gen,
        "report_path": str(report_path) if auto_gen else None,
        "status": "CALIBRATED_30+" if auto_gen else f"WARMING_UP ({matured_5d}/{auto_calibrate_min_samples})",
        "calibration": cal,
    }
