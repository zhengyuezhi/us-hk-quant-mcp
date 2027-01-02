from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PreTradeImpactReport:
    candidate_ticker: str
    candidate_notional_usd: float
    vol_before_pct: float
    vol_after_pct: float
    vol_delta_pct: float
    var95_before_usd: float
    var95_after_usd: float
    incremental_var95_usd: float
    cvar95_after_usd: float
    beta_before: float
    beta_after: float
    max_corr_with_existing: float
    most_correlated_peer: str
    verdict: str


@dataclass
class StressScenarioResult:
    scenario: str
    shock_desc: str
    estimated_pnl_usd: float
    estimated_drawdown_pct: float


def _portfolio_stats(
    returns_df: pd.DataFrame,
    notionals_usd: dict[str, float],
    bench_ret: pd.Series,
) -> tuple[float, float, float, float]:
    total_nav = sum(notionals_usd.values())
    if total_nav <= 0 or returns_df.empty:
        return 0.0, 0.0, 0.0, 0.0

    cols = [t for t in notionals_usd if t in returns_df.columns and notionals_usd[t] > 0]
    if not cols:
        return 0.0, 0.0, 0.0, 0.0

    weights = np.array([notionals_usd[t] / total_nav for t in cols], dtype=float)
    # P0 B1: 仅使用共同交易日（dropna），禁止美港休市日 fillna(0.0) 人为压低波动率/VaR/CVaR/Beta
    common_df = returns_df[cols].dropna(how="any")
    if len(common_df) < 20:
        common_df = returns_df[cols].dropna(how="all").fillna(0.0)
    port_ret = common_df.values @ weights
    ann_vol = float(np.std(port_ret, ddof=1) * np.sqrt(252) * 100.0) if len(port_ret) > 2 else 0.0

    q5 = float(np.percentile(port_ret, 5))
    var95_usd = max(-q5 * total_nav, 0.0)
    tail = port_ret[port_ret <= q5]
    cvar95_usd = max(-float(np.mean(tail)) * total_nav, 0.0) if len(tail) > 0 else var95_usd

    aligned = pd.DataFrame({"p": port_ret, "b": bench_ret.reindex(common_df.index)}, index=common_df.index).dropna()
    b_var = float(np.var(aligned["b"], ddof=1)) if len(aligned) > 2 else 0.0
    beta = float(np.cov(aligned["p"], aligned["b"], ddof=1)[0, 1] / b_var) if b_var > 1e-12 else 0.0
    return ann_vol, var95_usd, cvar95_usd, beta


def simulate_pretrade_impact(
    returns_df: pd.DataFrame,
    existing_notionals_usd: dict[str, float],
    candidate_ticker: str,
    candidate_notional_usd: float,
    bench_ret: pd.Series,
) -> PreTradeImpactReport:
    """下单前事前风控模拟：测算拟买入仓位对组合波动率、增量 VaR、Beta 及抱团相关性的冲击。"""
    vol_b, var_b, _, beta_b = _portfolio_stats(returns_df, existing_notionals_usd, bench_ret)

    after_map = dict(existing_notionals_usd)
    after_map[candidate_ticker] = after_map.get(candidate_ticker, 0.0) + float(candidate_notional_usd)
    vol_a, var_a, cvar_a, beta_a = _portfolio_stats(returns_df, after_map, bench_ret)

    max_corr = 0.0
    peer = "无"
    if candidate_ticker in returns_df.columns:
        for tk, val in existing_notionals_usd.items():
            if val <= 0 or tk == candidate_ticker or tk not in returns_df.columns:
                continue
            pair_df = returns_df[[candidate_ticker, tk]].dropna()
            c = float(pair_df[candidate_ticker].corr(pair_df[tk])) if len(pair_df) >= 15 else float("nan")
            if pd.notna(c) and abs(c) > abs(max_corr):
                max_corr = c
                peer = tk

    inc_var = var_a - var_b
    vol_delta = vol_a - vol_b
    if max_corr >= 0.80:
        verdict = f"⚠️ 高度抱团风险：与 {peer} 相关性达 {max_corr:.2f}，建议减半或替换"
    elif vol_delta > 2.0:
        verdict = f"⚠️ 组合波动显著抬升 (+{vol_delta:.2f}%)，建议分批建仓"
    else:
        verdict = "🟢 事前风控通过：增量风险与相关性处于可控区间"

    return PreTradeImpactReport(
        candidate_ticker=candidate_ticker,
        candidate_notional_usd=round(candidate_notional_usd, 2),
        vol_before_pct=round(vol_b, 2),
        vol_after_pct=round(vol_a, 2),
        vol_delta_pct=round(vol_delta, 2),
        var95_before_usd=round(var_b, 2),
        var95_after_usd=round(var_a, 2),
        incremental_var95_usd=round(inc_var, 2),
        cvar95_after_usd=round(cvar_a, 2),
        beta_before=round(beta_b, 2),
        beta_after=round(beta_a, 2),
        max_corr_with_existing=round(max_corr, 2),
        most_correlated_peer=peer,
        verdict=verdict,
    )


def run_historical_stress_tests(
    notionals_usd: dict[str, float],
    betas_by_ticker: dict[str, float],
) -> list[StressScenarioResult]:
    """基于 Beta 与市场暴露的极端危机压力测试（弥补常规 VaR 尾部盲区）。"""
    total_nav = sum(notionals_usd.values())
    if total_nav <= 0:
        return []

    scenarios = [
        ("2020 流动性危机冲击", "美股 -30% / 港股 -22%", -0.30, -0.22),
        ("2022 美债飙升杀估值", "美股科技 -35% / 港股 -28%", -0.35, -0.28),
        ("港股系统性去杠杆", "美股 -8% / 港股 -30%", -0.08, -0.30),
        ("单周黑天鹅闪崩", "全市场无差别 -12%", -0.12, -0.12),
    ]

    results: list[StressScenarioResult] = []
    for name, desc, us_shock, hk_shock in scenarios:
        pnl = 0.0
        for tk, val in notionals_usd.items():
            if val <= 0:
                continue
            beta = float(betas_by_ticker.get(tk, 1.0))
            shock = hk_shock if tk.upper().endswith(".HK") else us_shock
            pnl += val * max(shock * max(beta, 0.5), -0.85)
        results.append(
            StressScenarioResult(
                scenario=name,
                shock_desc=desc,
                estimated_pnl_usd=round(pnl, 2),
                estimated_drawdown_pct=round((pnl / total_nav) * 100.0, 2),
            )
        )
    return results
