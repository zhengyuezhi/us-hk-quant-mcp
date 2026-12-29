from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd

from quant_studio.analytics.fusion_engine import FusedDecisionReport
from quant_studio.data.cache import MarketDataService

LEDGER_PATH = Path("data/signal_ledger.jsonl")
CALIBRATED_WEIGHTS_PATH = Path("data/calibrated_weights.json")

DEFAULT_PRIOR_WEIGHTS: dict[str, float] = {
    "趋势与多周期": 0.40,
    "5日概率漂移": 0.22,
    "基本面质量": 0.20,
    "新闻舆情": 0.12,
    "港股筹码": 0.15,
}


def append_signal_records(reports: list[FusedDecisionReport], ledger_path: Path = LEDGER_PATH) -> int:
    """将当日融合信号（含各正交维度得分）追加写入 JSONL 台账，按 日期+代码 去重。"""
    today = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    existing_keys: set[tuple[str, str]] = set()

    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                existing_keys.add((str(rec.get("date")), str(rec.get("ticker"))))
            except Exception:
                continue

    new_lines: list[str] = []
    for r in reports:
        key = (today, r.ticker)
        if key in existing_keys:
            continue
        row = {
            "date": today,
            "ticker": r.ticker,
            "entry_price": r.last_price,
            "fusion_score": r.fusion_score,
            "conviction_pct": r.conviction_pct,
            "conflict_pct": r.conflict_pct,
            "action": r.action,
            "hard_veto": r.hard_veto,
            "dimension_scores": dict(r.dimension_scores),
        }
        new_lines.append(json.dumps(row, ensure_ascii=False))
        existing_keys.add(key)

    if new_lines:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(new_lines) + "\n")
    return len(new_lines)


def _load_realized_records(
    ledger_path: Path = LEDGER_PATH,
    horizon_days: int = 5,
    max_rows: int = 240,
) -> list[dict]:
    if not ledger_path.exists():
        return []

    raw_rows = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines()[-max_rows:]:
        if line.strip():
            try:
                raw_rows.append(json.loads(line))
            except Exception:
                continue

    if not raw_rows:
        return []

    svc = MarketDataService()
    px_cache: dict[str, pd.Series] = {}
    enriched = []

    for rec in raw_rows:
        tk = rec["ticker"]
        if tk not in px_cache:
            df = svc.get_ohlcv(tk, period="6mo")
            if df is not None and not df.empty:
                s = df["Close"].astype(float)
                idx = pd.to_datetime(s.index)
                if idx.tz is not None:
                    idx = idx.tz_localize(None)
                s.index = idx.normalize()
                px_cache[tk] = s[~s.index.duplicated(keep="last")].sort_index()
            else:
                px_cache[tk] = pd.Series(dtype=float)

        s = px_cache[tk]
        sig_dt = pd.Timestamp(rec["date"]).normalize()
        realized_ret = None

        if not s.empty:
            idx_after = s.index[s.index >= sig_dt]
            if len(idx_after) > horizon_days:
                p0 = float(rec["entry_price"])
                p_end = float(s.loc[idx_after[horizon_days]])
                if p0 > 0:
                    realized_ret = round((p_end / p0 - 1.0) * 100.0, 2)

        item = dict(rec)
        item["realized_ret_pct"] = realized_ret
        enriched.append(item)

    return enriched


def evaluate_signal_ledger(
    ledger_path: Path = LEDGER_PATH,
    horizon_days: int = 5,
    max_rows: int = 120,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """回验历史信号在 T+horizon_days 后的真实涨跌幅与方向胜率。"""
    enriched = _load_realized_records(ledger_path=ledger_path, horizon_days=horizon_days, max_rows=max_rows)
    if not enriched:
        return {"total": 0, "matured": 0, "win_rate_pct": 0.0, "avg_long_ret_pct": 0.0}, pd.DataFrame()

    evaluated = []
    for rec in enriched:
        realized_ret = rec["realized_ret_pct"]
        hit = None
        if realized_ret is not None:
            score = float(rec["fusion_score"])
            if abs(score) >= 20 and not rec.get("hard_veto"):
                hit = (score > 0 and realized_ret > 0) or (score < 0 and realized_ret < 0)

        evaluated.append(
            {
                "信号日期": rec["date"],
                "代码": rec["ticker"],
                "发信号价": rec["entry_price"],
                "融合总分": rec["fusion_score"],
                "当时建议": rec["action"],
                f"T+{horizon_days}日真实涨跌%": realized_ret,
                "方向命中": "✅" if hit is True else ("❌" if hit is False else "待满期/中性"),
            }
        )

    out_df = pd.DataFrame(evaluated).iloc[::-1]
    matured_hits = [r for r in evaluated if r["方向命中"] in ("✅", "❌")]
    win_rate = round(sum(1 for r in matured_hits if r["方向命中"] == "✅") / len(matured_hits) * 100.0, 1) if matured_hits else 0.0
    long_rets = [
        r[f"T+{horizon_days}日真实涨跌%"]
        for r in evaluated
        if r[f"T+{horizon_days}日真实涨跌%"] is not None and r["融合总分"] >= 20
    ]
    avg_long = round(sum(long_rets) / len(long_rets), 2) if long_rets else 0.0

    stats = {
        "total": len(evaluated),
        "matured": len(matured_hits),
        "win_rate_pct": win_rate,
        "avg_long_ret_pct": avg_long,
    }
    return stats, out_df


def calibrate_dimension_weights(
    ledger_path: Path = LEDGER_PATH,
    output_path: Path = CALIBRATED_WEIGHTS_PATH,
    horizon_days: int = 5,
    min_samples: int = 20,
    save: bool = True,
) -> dict:
    """按各正交维度在实盘台账中的 T+5 RankIC 执行贝叶斯收缩校准，防止失效因子长期拖累胜率。"""
    enriched = _load_realized_records(ledger_path=ledger_path, horizon_days=horizon_days, max_rows=300)
    matured = [r for r in enriched if r["realized_ret_pct"] is not None and isinstance(r.get("dimension_scores"), dict)]

    dim_audit: dict[str, dict] = {}
    calibrated = dict(DEFAULT_PRIOR_WEIGHTS)

    for dim_name, prior_w in DEFAULT_PRIOR_WEIGHTS.items():
        xs, ys = [], []
        for r in matured:
            ds = r["dimension_scores"]
            if dim_name in ds and ds[dim_name] is not None:
                xs.append(float(ds[dim_name]))
                ys.append(float(r["realized_ret_pct"]))

        n_s = len(xs)
        if n_s >= min_samples and np.std(xs) > 1e-6 and np.std(ys) > 1e-6:
            rank_ic = float(pd.Series(xs).rank().corr(pd.Series(ys).rank()))
            rank_ic = rank_ic if np.isfinite(rank_ic) else 0.0
            hit_mask = [abs(x) >= 15.0 for x in xs]
            active_hits = [
                (x > 0 and y > 0) or (x < 0 and y < 0)
                for x, y, ok in zip(xs, ys, hit_mask)
                if ok
            ]
            hit_rate = round(sum(active_hits) / len(active_hits) * 100.0, 1) if active_hits else 50.0

            # 贝叶斯收缩：满 60 笔成熟样本时最多允许偏离先验权重 ±50%，避免过拟合噪音
            shrink = min(0.50, n_s / 120.0)
            ic_mult = float(np.clip(1.0 + rank_ic * 3.0, 0.45, 1.55))
            new_w = round(prior_w * ((1.0 - shrink) + shrink * ic_mult), 4)
            calibrated[dim_name] = new_w
            status = "🟢 已按实盘 IC 校准"
        else:
            rank_ic = 0.0
            hit_rate = 50.0
            status = f"⚪ 样本不足 ({n_s}/{min_samples})，沿用先验"

        dim_audit[dim_name] = {
            "samples": n_s,
            "rank_ic": round(rank_ic, 4),
            "hit_rate_pct": hit_rate,
            "prior_weight": prior_w,
            "calibrated_weight": calibrated[dim_name],
            "status": status,
        }

    payload = {
        "updated_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "matured_total": len(matured),
        "weights": calibrated,
        "audit": dim_audit,
    }
    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def load_calibrated_weights(path: Path = CALIBRATED_WEIGHTS_PATH) -> dict[str, float]:
    """供 FusionSignalEngine 读取最新校准后的维度基础权重，缺失时安全回退默认先验。"""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            w = data.get("weights")
            if isinstance(w, dict) and w:
                merged = dict(DEFAULT_PRIOR_WEIGHTS)
                for k, v in w.items():
                    if k in merged and isinstance(v, (int, float)) and 0.02 <= float(v) <= 0.65:
                        merged[k] = float(v)
                return merged
        except Exception:
            pass
    return dict(DEFAULT_PRIOR_WEIGHTS)
