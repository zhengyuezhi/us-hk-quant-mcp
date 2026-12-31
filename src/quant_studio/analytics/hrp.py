import numpy as np
import pandas as pd
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService


def _build_single_linkage_tree(corr: pd.DataFrame) -> tuple[list[int], dict[int, tuple[int, int]], dict[int, list[int]], int]:
    """
    纯 NumPy 单链接层次聚类，返回：
    - leaf_order: 准对角化叶节点索引顺序
    - children:   {cluster_id: (left_child_id, right_child_id)} 真实聚类树结构
    - members:    {cluster_id: [leaf_indices]}
    - root_id:    根节点 ID
    """
    n = len(corr)
    if n <= 1:
        return list(range(n)), {}, {0: [0]} if n == 1 else {}, 0

    dist = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy(dtype=float)), 0.0, 1.0))
    active: dict[int, list[int]] = {i: [i] for i in range(n)}
    children: dict[int, tuple[int, int]] = {}
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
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
        children[next_id] = (a, b)
        members[next_id] = merged
        for k in list(active.keys()):
            d_ak = cluster_dist.pop((min(a, k), max(a, k)))
            d_bk = cluster_dist.pop((min(b, k), max(b, k)))
            cluster_dist[(min(k, next_id), max(k, next_id))] = min(d_ak, d_bk)
        cluster_dist.pop((a, b), None)
        active[next_id] = merged
        next_id += 1

    root_id = next(iter(active.keys()))
    return active[root_id], children, members, root_id


def _single_linkage_order(corr: pd.DataFrame) -> list[int]:
    """纯 NumPy 实现单链接层次聚类与叶节点准对角化排序（免 scipy 依赖）。"""
    order, _, _, _ = _build_single_linkage_tree(corr)
    return order


def _cluster_variance(cov: pd.DataFrame, items: list[str]) -> float:
    sub_cov = cov.loc[items, items]
    diag = np.diag(sub_cov.to_numpy(dtype=float))
    ivp = 1.0 / np.where(diag > 1e-12, diag, 1e-12)
    ivp /= ivp.sum()
    return float(ivp @ sub_cov.to_numpy(dtype=float) @ ivp)


def apply_sector_caps(
    weights: pd.Series,
    sector_map: dict[str, str],
    max_sector_weight: float = 0.35,
    max_iter: int = 20,
) -> pd.Series:
    """
    对组合权重施加行业敞口上限约束（迭代截断并按比例重分配至未触顶行业），
    防止半导体/中概互联等同板块过度集中。
    """
    if weights.empty or not sector_map or max_sector_weight >= 1.0:
        return weights

    w = weights.astype(float).clip(lower=0.0).copy()
    if w.sum() <= 0:
        return w
    w /= w.sum()

    sectors = pd.Series({tk: sector_map.get(tk, f"__SINGLE_{tk}") for tk in w.index})
    # 若行业数太少导致数学上无法满足上限，自动放宽至可行最小值
    n_sectors = sectors.nunique()
    eff_cap = max(float(max_sector_weight), 1.0 / max(n_sectors, 1) + 1e-6)

    for _ in range(max_iter):
        sec_totals = w.groupby(sectors).sum()
        over = sec_totals[sec_totals > eff_cap + 1e-9]
        if over.empty:
            break
        excess = 0.0
        for sec, tot in over.items():
            idx_sec = sectors[sectors == sec].index
            scale = eff_cap / tot
            excess += float(tot - eff_cap)
            w.loc[idx_sec] *= scale

        under_secs = sec_totals[sec_totals < eff_cap - 1e-9].index
        if len(under_secs) == 0 or excess <= 1e-12:
            break
        idx_under = sectors[sectors.isin(under_secs)].index
        under_sum = float(w.loc[idx_under].sum())
        if under_sum > 1e-12:
            w.loc[idx_under] += excess * (w.loc[idx_under] / under_sum)
        else:
            break

    return w / w.sum() if w.sum() > 0 else w


def compute_vol_target_leverage(
    portfolio_returns: pd.Series,
    *,
    target_ann_vol: float = 0.14,
    lookback_days: int = 20,
    min_leverage: float = 0.25,
    max_leverage: float = 1.0,
) -> float:
    """组合级动态波动率目标（Vol Targeting）：按近期实现波动率平滑缩放总仓位。"""
    clean = pd.to_numeric(portfolio_returns, errors="coerce").dropna()
    if len(clean) < 5:
        return max_leverage
    realized_vol = float(clean.tail(lookback_days).std(ddof=1) * np.sqrt(252.0))
    if not np.isfinite(realized_vol) or realized_vol <= 1e-6:
        return max_leverage
    raw_lev = float(target_ann_vol) / realized_vol
    return round(float(np.clip(raw_lev, min_leverage, max_leverage)), 3)


def apply_single_weight_cap(
    weights: pd.Series,
    max_single_weight: float = 0.25,
    max_iter: int = 20,
) -> pd.Series:
    """对组合施加单票权重硬上限（迭代截断并按比例重分配至未触顶标的），防止低波个股一家独大。"""
    if weights.empty or max_single_weight >= 1.0:
        return weights
    w = weights.astype(float).clip(lower=0.0).copy()
    if w.sum() <= 0:
        return w
    w /= w.sum()
    eff_cap = max(float(max_single_weight), 1.0 / max(len(w), 1) + 1e-6)
    for _ in range(max_iter):
        over = w > eff_cap + 1e-9
        if not over.any():
            break
        excess = float((w[over] - eff_cap).sum())
        w.loc[over] = eff_cap
        under = ~over & (w < eff_cap - 1e-9)
        if not under.any() or excess <= 1e-12:
            break
        u_sum = float(w[under].sum())
        if u_sum > 1e-12:
            w.loc[under] += excess * (w.loc[under] / u_sum)
        else:
            break
    return w / w.sum() if w.sum() > 0 else w


def compute_hrp_weights(
    returns: pd.DataFrame,
    *,
    split_mode: str = "dendrogram",
    sector_map: dict[str, str] | None = None,
    max_sector_weight: float | None = None,
    max_single_weight: float | None = None,
) -> pd.Series:
    """
    输入多标的日收益率 DataFrame，返回层次风险平价权重 Series（和为 1.0）。
    - split_mode="dendrogram"（默认，HERC 树状真实分叉）：沿聚类树真实左右子树分配风险，
      彻底消除机械 len//2 二分将抱团股错配到独立分支的权重扭曲；
    - split_mode="midpoint"：经典 Lopez de Prado 序列中点二分。
    - 可选 sector_map + max_sector_weight 施加单行业敞口上限。
    """
    clean = returns.dropna()
    if clean.shape[1] < 2:
        return pd.Series(1.0, index=clean.columns)

    corr = clean.corr().fillna(0.0)
    cov = clean.cov().fillna(0.0)
    order_idx, children, members, root_id = _build_single_linkage_tree(corr)
    sorted_cols = [clean.columns[i] for i in order_idx]

    weights = pd.Series(1.0, index=sorted_cols, dtype=float)

    if split_mode == "dendrogram" and root_id in children:
        queue: list[int] = [root_id]
        while queue:
            node = queue.pop(0)
            if node not in children:
                continue
            left_id, right_id = children[node]
            left_cols = [clean.columns[i] for i in members[left_id]]
            right_cols = [clean.columns[i] for i in members[right_id]]
            v_left = _cluster_variance(cov, left_cols)
            v_right = _cluster_variance(cov, right_cols)
            alpha = 1.0 - v_left / max(v_left + v_right, 1e-12)
            weights.loc[left_cols] *= alpha
            weights.loc[right_cols] *= (1.0 - alpha)
            queue.extend([left_id, right_id])
    else:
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

    out = (weights / weights.sum()).reindex(clean.columns)
    if max_single_weight is not None:
        out = apply_single_weight_cap(out, max_single_weight=max_single_weight)
    if sector_map and max_sector_weight is not None:
        out = apply_sector_caps(out, sector_map, max_sector_weight=max_sector_weight)
    return out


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
