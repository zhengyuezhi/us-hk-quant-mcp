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
    fill_id: str = ""       # 可选成交/订单号；缺省时同日同向分批成交按 VWAP 合并，杜绝覆盖丢数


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
    notional: float = 0.0


@dataclass
class ReconciliationReport:
    matched_count: int
    missing_actual_count: int
    unexpected_actual_count: int
    avg_implementation_shortfall_bps: float  # 金额加权平均实现落差 (bps)
    max_implementation_shortfall_bps: float
    total_fee_drift: float
    median_shortfall_bps: float = 0.0
    p90_shortfall_bps: float = 0.0
    diffs: list[FillDiff] = field(default_factory=list)
    verdict: str = ""


def _aggregate_fills(records: list[ExecutionRecord]) -> dict[tuple[str, str, str, str], ExecutionRecord]:
    """优先按 fill_id 精确匹配；无 fill_id 时将同日同方向分批成交按 VWAP 合并，杜绝 dict 覆盖丢数。"""
    grouped: dict[tuple[str, str, str, str], list[ExecutionRecord]] = {}
    for r in records:
        fid = (r.fill_id or "").strip()
        key = (r.trade_date[:10], normalize_ticker(r.ticker), r.side.upper(), fid)
        grouped.setdefault(key, []).append(r)

    out: dict[tuple[str, str, str, str], ExecutionRecord] = {}
    for key, grp in grouped.items():
        if len(grp) == 1:
            out[key] = grp[0]
            continue
        tot_sh = sum(int(x.shares) for x in grp)
        tot_notional = sum(float(x.shares) * float(x.price) for x in grp)
        vwap = (tot_notional / tot_sh) if tot_sh > 0 else float(np.mean([x.price for x in grp]))
        tot_fees = sum(float(x.fees) for x in grp)
        out[key] = ExecutionRecord(
            trade_date=key[0],
            ticker=key[1],
            side=key[2],
            shares=tot_sh,
            price=vwap,
            fees=tot_fees,
            fill_id=key[3],
        )
    return out


def reconcile_executions(
    expected_fills: list[ExecutionRecord],
    actual_fills: list[ExecutionRecord],
    *,
    alert_bps: float = 15.0,
) -> ReconciliationReport:
    """
    实盘/模拟盘对账引擎（Paper / Live vs Backtest Reconciliation）：
    - 支持 fill_id 精确对账，无 fill_id 时自动按 VWAP 合并同日同向分批成交（不覆盖丢数）；
    - 按成交金额加权计算平均实现落差（Implementation Shortfall, bps），并输出中位数与 P90。
    """
    exp_map = _aggregate_fills(expected_fills)
    act_map = _aggregate_fills(actual_fills)

    diffs: list[FillDiff] = []
    shortfalls: list[float] = []
    notionals: list[float] = []
    fee_drift = 0.0

    for key, exp in exp_map.items():
        act = act_map.get(key)
        if act is None:
            continue
        sign = 1.0 if key[2] == "BUY" else -1.0
        slip_bps = sign * ((act.price - exp.price) / max(exp.price, 1e-12)) * 10_000.0
        notional = max(float(act.shares) * float(act.price), float(exp.shares) * float(exp.price), 1e-6)
        shortfalls.append(slip_bps)
        notionals.append(notional)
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
                notional=round(notional, 2),
            )
        )

    missing = sum(1 for k in exp_map if k not in act_map)
    unexpected = sum(1 for k in act_map if k not in exp_map)

    # 金额加权平均滑点 + 中位数 + P90（防止小额碎单绑架整体滑点指标）
    tot_n = float(np.sum(notionals)) if notionals else 0.0
    avg_is = float(np.sum(np.asarray(shortfalls) * np.asarray(notionals)) / tot_n) if tot_n > 0 else 0.0
    med_is = float(np.median(shortfalls)) if shortfalls else 0.0
    p90_is = float(np.percentile(shortfalls, 90)) if shortfalls else 0.0
    max_is = float(np.max(np.abs(shortfalls))) if shortfalls else 0.0

    if missing > 0 or unexpected > 0:
        verdict = f"🔴 对账异常：漏单 {missing} 笔 / 意外成交 {unexpected} 笔，请核查执行通道。"
    elif avg_is > alert_bps:
        verdict = f"🟡 滑点偏高：金额加权实现落差 {avg_is:.1f} bps（中位 {med_is:.1f} / P90 {p90_is:.1f}，超过 {alert_bps:.0f} bps 警戒线），建议调大回测冲击系数。"
    else:
        verdict = f"🟢 对账通过：全部 {len(diffs)} 笔成交匹配，金额加权实现落差 {avg_is:.1f} bps（中位 {med_is:.1f} / P90 {p90_is:.1f}）。"

    return ReconciliationReport(
        matched_count=len(diffs),
        missing_actual_count=missing,
        unexpected_actual_count=unexpected,
        avg_implementation_shortfall_bps=round(avg_is, 2),
        max_implementation_shortfall_bps=round(max_is, 2),
        total_fee_drift=round(fee_drift, 2),
        median_shortfall_bps=round(med_is, 2),
        p90_shortfall_bps=round(p90_is, 2),
        diffs=diffs,
        verdict=verdict,
    )
