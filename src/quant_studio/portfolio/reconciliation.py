from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from quant_studio.config.markets import normalize_ticker


@dataclass(frozen=True)
class ExecutionRecord:
    trade_date: str
    ticker: str
    side: str               # "BUY" | "SELL"
    shares: int
    price: float
    fees: float = 0.0


@dataclass
class FillDiff:
    trade_date: str
    ticker: str
    side: str
    expected_shares: int
    actual_shares: int
    expected_price: float
    actual_price: float
    slippage_bps: float     # 正值 = 实际成交比理论更差（实现落差 Implementation Shortfall）
    share_gap: int


@dataclass
class ReconciliationReport:
    matched_count: int
    missing_actual_count: int
    unexpected_actual_count: int
    avg_implementation_shortfall_bps: float
    max_implementation_shortfall_bps: float
    total_fee_drift: float
    diffs: list[FillDiff] = field(default_factory=list)
    verdict: str = ""


def reconcile_executions(
    expected_fills: list[ExecutionRecord],
    actual_fills: list[ExecutionRecord],
    *,
    alert_bps: float = 15.0,
) -> ReconciliationReport:
    """
    实盘/模拟盘对账引擎（Paper / Live vs Backtest Reconciliation）：
    核对理论信号成交与券商实际成交之间的滑点落差（Implementation Shortfall, bps）、
    漏单/多单及费用偏差，形成投研-交易闭环。
    """
    exp_map: dict[tuple[str, str, str], ExecutionRecord] = {
        (r.trade_date[:10], normalize_ticker(r.ticker), r.side.upper()): r
        for r in expected_fills
    }
    act_map: dict[tuple[str, str, str], ExecutionRecord] = {
        (r.trade_date[:10], normalize_ticker(r.ticker), r.side.upper()): r
        for r in actual_fills
    }

    diffs: list[FillDiff] = []
    shortfalls: list[float] = []
    fee_drift = 0.0

    for key, exp in exp_map.items():
        act = act_map.get(key)
        if act is None:
            continue
        sign = 1.0 if key[2] == "BUY" else -1.0
        slip_bps = sign * ((act.price - exp.price) / max(exp.price, 1e-12)) * 10_000.0
        shortfalls.append(slip_bps)
        fee_drift += act.fees - exp.fees
        diffs.append(
            FillDiff(
                trade_date=key[0],
                ticker=key[1],
                side=key[2],
                expected_shares=exp.shares,
                actual_shares=act.shares,
                expected_price=round(exp.price, 4),
                actual_price=round(act.price, 4),
                slippage_bps=round(slip_bps, 2),
                share_gap=act.shares - exp.shares,
            )
        )

    missing = sum(1 for k in exp_map if k not in act_map)
    unexpected = sum(1 for k in act_map if k not in exp_map)

    avg_is = float(np.mean(shortfalls)) if shortfalls else 0.0
    max_is = float(np.max(np.abs(shortfalls))) if shortfalls else 0.0

    if missing > 0 or unexpected > 0:
        verdict = f"🔴 对账异常：漏单 {missing} 笔 / 意外成交 {unexpected} 笔，请核查执行通道。"
    elif avg_is > alert_bps:
        verdict = f"🟡 滑点偏高：平均实现落差 {avg_is:.1f} bps（超过 {alert_bps:.0f} bps 警戒线），建议调大回测冲击系数。"
    else:
        verdict = f"🟢 对账通过：全部 {len(diffs)} 笔成交匹配，平均实现落差 {avg_is:.1f} bps。"

    return ReconciliationReport(
        matched_count=len(diffs),
        missing_actual_count=missing,
        unexpected_actual_count=unexpected,
        avg_implementation_shortfall_bps=round(avg_is, 2),
        max_implementation_shortfall_bps=round(max_is, 2),
        total_fee_drift=round(fee_drift, 2),
        diffs=diffs,
        verdict=verdict,
    )
