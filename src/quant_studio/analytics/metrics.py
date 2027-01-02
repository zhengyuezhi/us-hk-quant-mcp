from __future__ import annotations
from typing import TYPE_CHECKING
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from quant_studio.engine.models import TradeRecord


def compute_performance_metrics(
    equity: pd.Series,
    daily_ret: pd.Series,
    trades: list[TradeRecord],
    trading_days_per_year: int = 252,
    risk_free_rate: float = 0.04,
    benchmark_ret: pd.Series | None = None,
) -> dict[str, float]:
    """按真实日历年计算机构级绩效指标（可选基准相对超额收益、跟踪误差、信息比率、Beta 与 Jensen Alpha）。"""
    total_days = max((equity.index[-1] - equity.index[0]).days, 1)
    years = total_days / 365.25
    total_return = float(equity.iloc[-1] / equity.iloc[0]) - 1.0
    cagr = (float(equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0

    std = float(daily_ret.std())
    ann_vol = std * np.sqrt(trading_days_per_year)
    rf_daily = risk_free_rate / trading_days_per_year
    excess = daily_ret - rf_daily
    sharpe = float((excess.mean() / std) * np.sqrt(trading_days_per_year)) if std > 0 else 0.0

    # P1: 标准机构 Sortino 下行偏差（全样本 N 对 MAR=rf_daily 算均方根，避免恒定负收益时 std=0 爆炸）
    downside_diff = np.minimum(0.0, daily_ret.to_numpy(dtype=float) - rf_daily)
    down_std = float(np.sqrt(np.mean(downside_diff ** 2))) if len(downside_diff) > 0 else 0.0
    sortino = float((excess.mean() / down_std) * np.sqrt(trading_days_per_year)) if down_std > 1e-12 else 0.0

    dd = equity / equity.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    n_trades = len(trades)
    if n_trades > 0:
        wins = [t for t in trades if t.net_pnl > 0]
        losses = [t for t in trades if t.net_pnl <= 0]
        win_rate = len(wins) / n_trades * 100.0
        gross_profit = sum(t.net_pnl for t in wins)
        gross_loss = abs(sum(t.net_pnl for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 99.9
        avg_hold = float(np.mean([t.holding_days for t in trades]))
        best_trade = max(t.return_pct for t in trades)
        worst_trade = min(t.return_pct for t in trades)
    else:
        win_rate = profit_factor = avg_hold = best_trade = worst_trade = 0.0

    result = {
        "total_return_pct": round(total_return * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "ann_vol_pct": round(ann_vol * 100, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "trade_count": n_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(min(profit_factor, 99.9), 2),
        "avg_holding_days": round(avg_hold, 1),
        "best_trade_pct": round(best_trade, 2),
        "worst_trade_pct": round(worst_trade, 2),
    }

    if benchmark_ret is not None and len(benchmark_ret) > 2:
        aligned = pd.concat(
            [daily_ret.rename("s"), benchmark_ret.reindex(daily_ret.index).rename("b")],
            axis=1,
        ).dropna()
        if len(aligned) > 2:
            active_daily = aligned["s"] - aligned["b"]
            active_ann = float(active_daily.mean() * trading_days_per_year)
            te_ann = float(active_daily.std(ddof=1) * np.sqrt(trading_days_per_year))
            info_ratio = (active_ann / te_ann) if te_ann > 1e-12 else 0.0

            b_var = float(np.var(aligned["b"], ddof=1))
            beta = float(np.cov(aligned["s"], aligned["b"], ddof=1)[0, 1] / b_var) if b_var > 1e-12 else 0.0
            jensen_alpha_ann = float(
                ((aligned["s"] - rf_daily).mean() - beta * (aligned["b"] - rf_daily).mean())
                * trading_days_per_year
            )

            result.update(
                {
                    "active_return_ann_pct": round(active_ann * 100.0, 2),
                    "tracking_error_pct": round(te_ann * 100.0, 2),
                    "information_ratio": round(info_ratio, 2),
                    "beta": round(beta, 2),
                    "alpha_ann_pct": round(jensen_alpha_ann * 100.0, 2),
                }
            )

    return result
