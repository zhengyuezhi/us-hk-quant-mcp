from dataclasses import dataclass
from itertools import product
from typing import Any
import numpy as np
import pandas as pd

from quant_studio.engine.backtester import BacktestEngine
from quant_studio.engine.models import BacktestConfig
from quant_studio.strategies.base import StrategyRegistry


@dataclass
class WalkForwardFold:
    fold_id: int
    train_range: str
    test_range: str
    best_params: dict[str, Any]
    in_sample_sharpe: float
    out_of_sample_sharpe: float
    out_of_sample_cagr_pct: float
    out_of_sample_max_dd_pct: float


@dataclass
class WalkForwardReport:
    ticker: str
    strategy_name: str
    folds: list[WalkForwardFold]
    avg_is_sharpe: float
    avg_oos_sharpe: float
    oos_degradation_ratio: float  # OOS / IS 夏普比，越接近 1 越稳健
    overfit_verdict: str


class StrategyOptimizer:
    """网格参数寻优 + Walk-Forward 滚动样本外防过拟合验证。"""

    def __init__(self, backtester: BacktestEngine | None = None):
        self.backtester = backtester or BacktestEngine()

    def grid_search(
        self,
        df: pd.DataFrame,
        ticker: str,
        strategy_name: str,
        param_grid: dict[str, list[Any]],
        config: BacktestConfig | None = None,
    ) -> pd.DataFrame:
        keys = list(param_grid.keys())
        records: list[dict[str, Any]] = []

        for values in product(*param_grid.values()):
            params = dict(zip(keys, values))
            if "fast_ma" in params and "slow_ma" in params and params["fast_ma"] >= params["slow_ma"]:
                continue
            strat = StrategyRegistry.create(strategy_name, params=params)
            res = self.backtester.run(df, ticker, strat, config=config)
            records.append({**params, **res.metrics})

        if not records:
            return pd.DataFrame()
        return pd.DataFrame(records).sort_values("sharpe", ascending=False).reset_index(drop=True)

    def walk_forward_analysis(
        self,
        df: pd.DataFrame,
        ticker: str,
        strategy_name: str,
        param_grid: dict[str, list[Any]],
        n_splits: int = 3,
        train_ratio: float = 0.7,
        config: BacktestConfig | None = None,
    ) -> WalkForwardReport:
        """
        滚动窗口 Walk-Forward 验证：
        在每折训练集上选出夏普最高的参数，严格带入未见过的测试集验证真实表现。
        """
        n = len(df)
        window_size = int(n / (1 + (n_splits - 1) * (1 - train_ratio)))
        train_len = int(window_size * train_ratio)
        test_len = window_size - train_len

        if train_len < 60 or test_len < 20:
            raise ValueError("样本长度不足以执行多折 Walk-Forward 验证，请拉长历史数据周期（建议 3y 及以上）。")

        folds: list[WalkForwardFold] = []
        param_keys = list(param_grid.keys())

        for fold_idx in range(n_splits):
            start_i = fold_idx * test_len
            mid_i = start_i + train_len
            end_i = min(mid_i + test_len, n)
            if end_i - mid_i < 20:
                break

            train_df = df.iloc[start_i:mid_i]
            # 测试集包含前 60 根 K 线用于预热均线，但仅统计测试期表现（直接从切片起始跑以确保严格隔离）
            test_df = df.iloc[mid_i:end_i]

            grid_df = self.grid_search(train_df, ticker, strategy_name, param_grid, config=config)
            if grid_df.empty:
                continue

            best_row = grid_df.iloc[0]
            best_params = {k: best_row[k].item() if hasattr(best_row[k], "item") else best_row[k] for k in param_keys}
            strat = StrategyRegistry.create(strategy_name, params=best_params)
            oos_res = self.backtester.run(test_df, ticker, strat, config=config)

            folds.append(
                WalkForwardFold(
                    fold_id=fold_idx + 1,
                    train_range=f"{train_df.index[0].strftime('%Y-%m-%d')} ~ {train_df.index[-1].strftime('%Y-%m-%d')}",
                    test_range=f"{test_df.index[0].strftime('%Y-%m-%d')} ~ {test_df.index[-1].strftime('%Y-%m-%d')}",
                    best_params=best_params,
                    in_sample_sharpe=float(best_row["sharpe"]),
                    out_of_sample_sharpe=float(oos_res.metrics["sharpe"]),
                    out_of_sample_cagr_pct=float(oos_res.metrics["cagr_pct"]),
                    out_of_sample_max_dd_pct=float(oos_res.metrics["max_dd_pct"]),
                )
            )

        avg_is = float(np.mean([f.in_sample_sharpe for f in folds])) if folds else 0.0
        avg_oos = float(np.mean([f.out_of_sample_sharpe for f in folds])) if folds else 0.0
        ratio = round(avg_oos / avg_is, 2) if avg_is > 0.1 else 0.0

        if avg_oos <= 0:
            verdict = "高过拟合风险（样本外平均夏普为负，策略不具备外推稳定性）"
        elif ratio >= 0.6:
            verdict = "稳健（样本外保留了超过 60% 的样本内夏普表现）"
        else:
            verdict = "中度衰减（样本外表现明显弱于样本内，建议降低参数敏感度）"

        return WalkForwardReport(
            ticker=ticker,
            strategy_name=strategy_name,
            folds=folds,
            avg_is_sharpe=round(avg_is, 2),
            avg_oos_sharpe=round(avg_oos, 2),
            oos_degradation_ratio=ratio,
            overfit_verdict=verdict,
        )
