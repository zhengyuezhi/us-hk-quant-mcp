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
) -> dict[str, float]:
    """按真实日历年计算机构级绩效指标。"""
    total_days = max((equity.index[-1] - equity.index[0]).days, 1)
    years = total_days / 365.25
    total_return = float(equity.iloc[-1] / equity.iloc[0]) - 1.0
    cagr = (float(equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0

    std = float(daily_ret.std())
    ann_vol = std * np.sqrt(trading_days_per_year)
    rf_daily = risk_free_rate / trading_days_per_year
    excess = daily_ret - rf_daily
    sharpe = float((excess.mean() / std) * np.sqrt(trading_days_per_year)) if std > 0 else 0.0

    downside = daily_ret[daily_ret < 0]
    down_std = float(downside.std()) if len(downside) > 1 else 0.0
    sortino = float((excess.mean() / down_std) * np.sqrt(trading_days_per_year)) if down_std > 0 else 0.0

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

    return {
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
