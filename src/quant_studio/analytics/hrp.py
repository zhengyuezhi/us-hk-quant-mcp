import numpy as np
import pandas as pd
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService


def _single_linkage_order(corr: pd.DataFrame) -> list[int]:
    """纯 NumPy 实现单链接层次聚类与叶节点准对角化排序（免 scipy 依赖）。"""
    n = len(corr)
    if n <= 2:
        return list(range(n))

    dist = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy(dtype=float)), 0.0, 1.0))
    active: dict[int, list[int]] = {i: [i] for i in range(n)}
    cluster_dist: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            cluster_dist[(i, j)] = float(dist[i, j])

    next_id = n
    while len(active) > 1:
        keys = sorted(active.keys())
        best_pair = (keys[0], keys[1])
        best_d = float("inf")
        for idx_a in range(len(keys)):
            a = keys[idx_a]
            for idx_b in range(idx_a + 1, len(keys)):
                b = keys[idx_b]
                d = cluster_dist[(a, b)]
                if d < best_d:
                    best_d = d
                    best_pair = (a, b)

        a, b = best_pair
        merged = active.pop(a) + active.pop(b)
        for k in list(active.keys()):
            d_ak = cluster_dist.pop((min(a, k), max(a, k)))
            d_bk = cluster_dist.pop((min(b, k), max(b, k)))
            cluster_dist[(min(k, next_id), max(k, next_id))] = min(d_ak, d_bk)
        cluster_dist.pop((a, b), None)
        active[next_id] = merged
        next_id += 1

    return next(iter(active.values()))


def _cluster_variance(cov: pd.DataFrame, items: list[str]) -> float:
    sub_cov = cov.loc[items, items]
    diag = np.diag(sub_cov.to_numpy(dtype=float))
    ivp = 1.0 / np.where(diag > 1e-12, diag, 1e-12)
    ivp /= ivp.sum()
    return float(ivp @ sub_cov.to_numpy(dtype=float) @ ivp)


def compute_hrp_weights(returns: pd.DataFrame) -> pd.Series:
    """输入多标的日收益率 DataFrame，返回 HRP 权重 Series（和为 1.0）。"""
    clean = returns.dropna()
    if clean.shape[1] < 2:
        return pd.Series(1.0, index=clean.columns)

    corr = clean.corr().fillna(0.0)
    cov = clean.cov().fillna(0.0)
    order_idx = _single_linkage_order(corr)
    sorted_cols = [clean.columns[i] for i in order_idx]

    weights = pd.Series(1.0, index=sorted_cols, dtype=float)
    clusters: list[list[str]] = [sorted_cols]

    while clusters:
        next_clusters: list[list[str]] = []
        for c in clusters:
            if len(c) <= 1:
                continue
            split = len(c) // 2
            left, right = c[:split], c[split:]
            v_left = _cluster_variance(cov, left)
            v_right = _cluster_variance(cov, right)
            alpha = 1.0 - v_left / max(v_left + v_right, 1e-12)
            weights.loc[left] *= alpha
            weights.loc[right] *= (1.0 - alpha)
            next_clusters.extend([left, right])
        clusters = next_clusters

    return (weights / weights.sum()).reindex(clean.columns)


class HRPOptimizer:
    """HRP 分层风险平价与等权/波动率倒数对比引擎。"""

    def __init__(self, data_service: MarketDataService | None = None):
        self.data_service = data_service or MarketDataService()

    @staticmethod
    def _port_stats(port_ret: pd.Series) -> dict[str, float]:
        ann_ret = float((1.0 + port_ret).prod() ** (252.0 / max(len(port_ret), 1)) - 1.0) * 100.0
        ann_vol = float(port_ret.std() * np.sqrt(252.0)) * 100.0
        sharpe = (float(port_ret.mean()) / float(port_ret.std()) * np.sqrt(252.0)) if port_ret.std() > 0 else 0.0
        eq = (1.0 + port_ret).cumprod()
        max_dd = float((eq / eq.cummax() - 1.0).min()) * 100.0
        return {
            "cagr_pct": round(ann_ret, 2),
            "ann_vol_pct": round(ann_vol, 2),
            "sharpe": round(sharpe, 2),
            "max_dd_pct": round(max_dd, 2),
        }

    def optimize(self, tickers: list[str], period: str = "2y") -> dict:
        close_map: dict[str, pd.Series] = {}
        for raw_t in tickers:
            sym = normalize_ticker(raw_t)
            df = self.data_service.get_ohlcv(sym, period=period)
            if df is not None and len(df) >= 40:
                close_map[sym] = df["Close"]

        if len(close_map) < 3:
            raise ValueError("HRP 层次聚类优化至少需要 3 只有效标的。")

        prices = pd.DataFrame(close_map).dropna()
        rets = prices.pct_change().dropna()

        w_hrp = compute_hrp_weights(rets)
        ann_vol = (rets.std() * np.sqrt(252.0)).replace(0, np.nan)
        w_inv = (1.0 / ann_vol) / (1.0 / ann_vol).sum()
        w_eq = pd.Series(1.0 / len(rets.columns), index=rets.columns)

        r_hrp = (rets * w_hrp).sum(axis=1)
        r_inv = (rets * w_inv).sum(axis=1)
        r_eq = (rets * w_eq).sum(axis=1)

        return {
            "tickers": list(rets.columns),
            "date_range": f"{rets.index[0].strftime('%Y-%m-%d')} to {rets.index[-1].strftime('%Y-%m-%d')}",
            "hrp_weights_pct": (w_hrp * 100.0).round(2).to_dict(),
            "inv_vol_weights_pct": (w_inv * 100.0).round(2).to_dict(),
            "equal_weights_pct": (w_eq * 100.0).round(2).to_dict(),
            "comparison": {
                "HRP 分层风险平价": self._port_stats(r_hrp),
                "波动率倒数配权": self._port_stats(r_inv),
                "等权配置": self._port_stats(r_eq),
            },
            "equity_curves": pd.DataFrame(
                {
                    "HRP": (1.0 + r_hrp).cumprod(),
                    "InverseVol": (1.0 + r_inv).cumprod(),
                    "EqualWeight": (1.0 + r_eq).cumprod(),
                }
            ),
        }
