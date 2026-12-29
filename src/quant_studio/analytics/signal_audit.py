from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd

from quant_studio.analytics.fusion_engine import FusedDecisionReport
from quant_studio.data.cache import MarketDataService

LEDGER_PATH = Path("data/signal_ledger.jsonl")


def append_signal_records(reports: list[FusedDecisionReport], ledger_path: Path = LEDGER_PATH) -> int:
    """将当日融合信号追加写入 JSONL 台账（按 日期+代码 去重）。"""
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
            "action": r.action,
            "hard_veto": r.hard_veto,
        }
        new_lines.append(json.dumps(row, ensure_ascii=False))
        existing_keys.add(key)

    if new_lines:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(new_lines) + "\n")
    return len(new_lines)


def evaluate_signal_ledger(
    ledger_path: Path = LEDGER_PATH,
    horizon_days: int = 5,
    max_rows: int = 120,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """回验历史信号在 T+horizon_days 后的真实涨跌幅与方向胜率。"""
    if not ledger_path.exists():
        return {"total": 0, "matured": 0, "win_rate_pct": 0.0, "avg_long_ret_pct": 0.0}, pd.DataFrame()

    raw_rows = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines()[-max_rows:]:
        if line.strip():
            try:
                raw_rows.append(json.loads(line))
            except Exception:
                continue

    if not raw_rows:
        return {"total": 0, "matured": 0, "win_rate_pct": 0.0, "avg_long_ret_pct": 0.0}, pd.DataFrame()

    svc = MarketDataService()
    px_cache: dict[str, pd.Series] = {}
    evaluated = []

    for rec in raw_rows:
        tk = rec["ticker"]
        if tk not in px_cache:
            df = svc.get_ohlcv(tk, period="6mo")
            px_cache[tk] = df["Close"].astype(float) if (df is not None and not df.empty) else pd.Series(dtype=float)

        s = px_cache[tk]
        sig_dt = pd.Timestamp(rec["date"])
        realized_ret = None
        hit = None

        if not s.empty:
            idx_after = s.index[s.index >= sig_dt]
            if len(idx_after) > horizon_days:
                p0 = float(rec["entry_price"])
                p_end = float(s.loc[idx_after[horizon_days]])
                if p0 > 0:
                    realized_ret = round((p_end / p0 - 1.0) * 100.0, 2)
                    score = float(rec["fusion_score"])
                    if abs(score) >= 20 and not rec.get("hard_veto"):
                        hit = (score > 0 and realized_ret > 0) or (score < 0 and realized_ret < 0)

        evaluated.append(
            {
                "信号日期": rec["date"],
                "代码": tk,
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
    long_rets = [r[f"T+{horizon_days}日真实涨跌%"] for r in evaluated if r[f"T+{horizon_days}日真实涨跌%"] is not None and r["融合总分"] >= 20]
    avg_long = round(sum(long_rets) / len(long_rets), 2) if long_rets else 0.0

    stats = {
        "total": len(evaluated),
        "matured": len(matured_hits),
        "win_rate_pct": win_rate,
        "avg_long_ret_pct": avg_long,
    }
    return stats, out_df
