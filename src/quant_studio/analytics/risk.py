import numpy as np
import pandas as pd
from quant_studio.data.cache import MarketDataService


class PortfolioRiskAnalyzer:
    """多标的组合相关性矩阵、波动率倒数配权与蒙特卡洛最大回撤模拟。"""

    def __init__(self, data_service: MarketDataService | None = None):
        self.data_service = data_service or MarketDataService()

    def analyze_portfolio(self, tickers: list[str], period: str = "2y") -> dict:
        close_map: dict[str, pd.Series] = {}
        for t in tickers:
            df = self.data_service.get_ohlcv(t, period=period)
            if not df.empty:
                close_map[t] = df["Close"]

        if len(close_map) < 2:
            raise ValueError("组合分析至少需要 2 只有效标的。")

        prices = pd.DataFrame(close_map).dropna()
        rets = prices.pct_change().dropna()

        corr_matrix = rets.corr().round(3)
        ann_vols = (rets.std() * np.sqrt(252)).replace(0, np.nan)
        inv_vol_weights = (1.0 / ann_vols) / (1.0 / ann_vols).sum()
        eq_weights = pd.Series(1.0 / len(prices.columns), index=prices.columns)

        port_ret_inv = (rets * inv_vol_weights).sum(axis=1)
        port_ret_eq = (rets * eq_weights).sum(axis=1)

        return {
            "tickers": list(prices.columns),
            "date_range": f"{prices.index[0].strftime('%Y-%m-%d')} to {prices.index[-1].strftime('%Y-%m-%d')}",
            "correlation_matrix": corr_matrix,
            "inverse_vol_weights_pct": (inv_vol_weights * 100).round(2).to_dict(),
            "ann_volatility_pct": (ann_vols * 100).round(2).to_dict(),
            "portfolio_inv_vol_ann_vol_pct": round(float(port_ret_inv.std() * np.sqrt(252) * 100), 2),
            "portfolio_eq_weight_ann_vol_pct": round(float(port_ret_eq.std() * np.sqrt(252) * 100), 2),
            "inv_vol_equity": (1 + port_ret_inv).cumprod(),
            "eq_weight_equity": (1 + port_ret_eq).cumprod(),
        }

    @staticmethod
    def monte_carlo_drawdown(
        daily_ret: pd.Series,
        n_simulations: int = 1000,
        horizon_days: int = 252,
        seed: int = 42,
    ) -> dict[str, float]:
        """自助法（Bootstrap）蒙特卡洛模拟未来 1 年的极端回撤分布。"""
        clean_ret = daily_ret.dropna().to_numpy()
        if len(clean_ret) < 20:
            return {"median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "p99_max_dd_pct": 0.0}

        rng = np.random.default_rng(seed)
        sampled = rng.choice(clean_ret, size=(n_simulations, horizon_days), replace=True)
        paths = np.cumprod(1.0 + sampled, axis=1)
        running_max = np.maximum.accumulate(paths, axis=1)
        max_dds = np.min(paths / running_max - 1.0, axis=1) * 100.0

        return {
            "median_max_dd_pct": round(float(np.percentile(max_dds, 50)), 2),
            "p95_max_dd_pct": round(float(np.percentile(max_dds, 5)), 2),
            "p99_max_dd_pct": round(float(np.percentile(max_dds, 1)), 2),
        }
