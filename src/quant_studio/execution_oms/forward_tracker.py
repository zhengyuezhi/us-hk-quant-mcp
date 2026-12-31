from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ForwardSnapshotRecord:
    date: str
    nav: float
    benchmark_nav: float
    avg_slippage_bps: float = 0.0
    risk_breaches: int = 0
    note: str = ""


@dataclass
class Tier2ReadinessReport:
    trading_days_tracked: int
    required_trading_days: int
    progress_pct: float
    forward_return_pct: float
    benchmark_return_pct: float
    forward_active_return_pct: float
    avg_slippage_bps: float
    max_allowed_slippage_bps: float
    total_risk_breaches: int
    tier2_passed: bool
    gate_checks: list[dict[str, Any]] = field(default_factory=list)
    verdict: str = ""


class ForwardPaperTracker:
    """
    Tier-2 实盘准入前向模拟盘追踪器（True Forward OOS Tracker）：
    每日/每次调仓追加落盘真实前向净值、基准净值、实际成交滑点（bps）与风控违规次数，
    自动评估是否达到“小额真钱实盘试跑”的硬性准入门禁（默认：满 20 个交易日、滑点 <= 15 bps、零风控违规）。
    """

    def __init__(
        self,
        ledger_path: str | Path = "data/forward_oos_ledger.jsonl",
        *,
        required_days: int = 20,
        max_slippage_bps: float = 15.0,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.required_days = required_days
        self.max_slippage_bps = max_slippage_bps

    def record_snapshot(
        self,
        nav: float,
        benchmark_nav: float,
        *,
        avg_slippage_bps: float = 0.0,
        risk_breaches: int = 0,
        snap_date: str | None = None,
        note: str = "",
    ) -> ForwardSnapshotRecord:
        dt = (snap_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
        rec = ForwardSnapshotRecord(
            date=dt,
            nav=round(float(nav), 2),
            benchmark_nav=round(float(benchmark_nav), 2),
            avg_slippage_bps=round(float(avg_slippage_bps), 2),
            risk_breaches=int(risk_breaches),
            note=note,
        )
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        return rec

    def load_records(self) -> list[ForwardSnapshotRecord]:
        raw_rows: list[dict[str, Any]] = []
        if self.ledger_path == Path("data/forward_oos_ledger.jsonl"):
            try:
                from quant_studio.data.snapshot_loader import load_jsonl_snapshot

                raw_rows = load_jsonl_snapshot("forward_oos_ledger.jsonl", local_path=self.ledger_path)
            except Exception:
                raw_rows = []
        if not raw_rows and self.ledger_path.exists():
            for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                raw_rows.append(json.loads(line))
        if not raw_rows:
            return []
        by_date: dict[str, ForwardSnapshotRecord] = {}
        for raw in raw_rows:
            rec = ForwardSnapshotRecord(
                date=str(raw["date"])[:10],
                nav=float(raw["nav"]),
                benchmark_nav=float(raw["benchmark_nav"]),
                avg_slippage_bps=float(raw.get("avg_slippage_bps", 0.0)),
                risk_breaches=int(raw.get("risk_breaches", 0)),
                note=str(raw.get("note", "")),
            )
            by_date[rec.date] = rec
        return [by_date[k] for k in sorted(by_date.keys())]

    def evaluate_readiness(self) -> Tier2ReadinessReport:
        recs = self.load_records()
        n = len(recs)
        progress = min(100.0, round((n / max(self.required_days, 1)) * 100.0, 1))

        if n >= 2 and recs[0].nav > 0 and recs[0].benchmark_nav > 0:
            fwd_ret = ((recs[-1].nav / recs[0].nav) - 1.0) * 100.0
            bm_ret = ((recs[-1].benchmark_nav / recs[0].benchmark_nav) - 1.0) * 100.0
        else:
            fwd_ret = 0.0
            bm_ret = 0.0
        active_ret = fwd_ret - bm_ret

        slips = [r.avg_slippage_bps for r in recs if r.avg_slippage_bps > 0]
        avg_slip = float(np.mean(slips)) if slips else 0.0
        breaches = sum(r.risk_breaches for r in recs)

        c_days = n >= self.required_days
        c_slip = avg_slip <= self.max_slippage_bps
        c_risk = breaches == 0
        passed = bool(c_days and c_slip and c_risk)

        checks = [
            {
                "gate": f"前向模拟盘天数 ≥ {self.required_days} 交易日",
                "current": f"{n} 天 ({progress:.0f}%)",
                "passed": c_days,
            },
            {
                "gate": f"实盘平均滑点 ≤ {self.max_slippage_bps:.0f} bps",
                "current": f"{avg_slip:.1f} bps",
                "passed": c_slip,
            },
            {
                "gate": "事前硬风控零违规",
                "current": f"{breaches} 次违规",
                "passed": c_risk,
            },
        ]

        if passed:
            verdict = "🟢 已满足全部 Tier-2 准入门禁，可启动 10%–20% 小额实盘试跑！"
        else:
            verdict = f"🟡 模拟盘前向追踪中（已完成 {n}/{self.required_days} 交易日），达标后自动亮绿灯放行实盘。"

        return Tier2ReadinessReport(
            trading_days_tracked=n,
            required_trading_days=self.required_days,
            progress_pct=progress,
            forward_return_pct=round(fwd_ret, 2),
            benchmark_return_pct=round(bm_ret, 2),
            forward_active_return_pct=round(active_ret, 2),
            avg_slippage_bps=round(avg_slip, 2),
            max_allowed_slippage_bps=self.max_slippage_bps,
            total_risk_breaches=breaches,
            tier2_passed=passed,
            gate_checks=checks,
            verdict=verdict,
        )
