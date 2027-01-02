from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class SubFactorAudit:
    factor_name: str
    forward_days: int
    sample_dates: int
    rank_ic_mean: float
    rank_ic_std: float
    icir: float
    top_minus_bottom_ann_pct: float
    is_monotonic: bool
    passed_gate: bool


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def compute_orthogonal_factor_panel(
    ohlcv_map: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    严格无前视（Point-in-Time）构建 4 个低共线性的机构级截面因子面板：
    1. mom_120_skip5: 跳过最近 5 日短期反转噪声的 120 日风险调整动量
    2. mom_60_skip5:  跳过最近 5 日短期反转噪声的 60 日风险调整动量
    3. low_vol_60:    60 日低波动率因子（-ann_vol，越稳健分越高）
    4. trend_smooth_60: 路径平滑度（Frog-in-the-Pan: 60日净涨跌幅 / 60日绝对日收益之和）

    返回:
        close_df: (Date x Ticker) 收盘价矩阵
        factors:  {factor_name: (Date x Ticker) 因子值矩阵}
    """
    cleaned: dict[str, pd.Series] = {}
    for tk, raw_df in ohlcv_map.items():
        if raw_df is None or raw_df.empty or "Close" not in raw_df.columns:
            continue
        df = _normalize_index(raw_df)
        close = pd.to_numeric(df["Close"], errors="coerce").dropna()
        if len(close) >= 70:
            cleaned[tk] = close

    if not cleaned:
        empty = pd.DataFrame()
        return empty, {}

    all_dates = sorted(set().union(*(s.index for s in cleaned.values())))
    idx = pd.DatetimeIndex(all_dates)
    close_df = pd.DataFrame({tk: s.reindex(idx).ffill() for tk, s in cleaned.items()})
    ret1 = close_df.pct_change()

    vol60 = ret1.rolling(60, min_periods=20).std() * np.sqrt(252.0)
    ret_60_skip5 = close_df.shift(5) / close_df.shift(65).replace(0, np.nan) - 1.0
    ret_120_skip5 = close_df.shift(5) / close_df.shift(125).replace(0, np.nan) - 1.0

    mom_60_skip5 = ret_60_skip5 / np.maximum(vol60 * np.sqrt(60.0 / 252.0), 0.05)
    mom_120_skip5 = ret_120_skip5 / np.maximum(vol60 * np.sqrt(120.0 / 252.0), 0.08)
    low_vol_60 = -vol60

    net_60 = close_df / close_df.shift(60).replace(0, np.nan) - 1.0
    path_len_60 = ret1.abs().rolling(60, min_periods=20).sum().replace(0, np.nan)
    trend_smooth_60 = net_60 / path_len_60

    factors = {
        "mom_120_skip5": mom_120_skip5,
        "mom_60_skip5": mom_60_skip5,
        "low_vol_60": low_vol_60,
        "trend_smooth_60": trend_smooth_60,
    }
    return close_df, factors


def _cross_sectional_rank_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """每日截面排序并标准化为均值为 0、标准差为 1 的 Z-Score（抗极端值干扰）。"""
    ranked = df.rank(axis=1, pct=True)
    mu = ranked.mean(axis=1)
    sd = ranked.std(axis=1).replace(0, np.nan)
    return ranked.sub(mu, axis=0).div(sd, axis=0)


def _daily_rank_ic(factor_df: pd.DataFrame, fwd_ret_df: pd.DataFrame, min_obs: int = 4) -> pd.Series:
    """逐日计算截面 Spearman Rank IC。"""
    f_rank = factor_df.rank(axis=1)
    r_rank = fwd_ret_df.rank(axis=1)

    mask = f_rank.notna() & r_rank.notna()
    valid_counts = mask.sum(axis=1)

    f_masked = f_rank.where(mask)
    r_masked = r_rank.where(mask)

    f_c = f_masked.sub(f_masked.mean(axis=1), axis=0)
    r_c = r_masked.sub(r_masked.mean(axis=1), axis=0)

    num = (f_c * r_c).sum(axis=1)
    den = np.sqrt((f_c ** 2).sum(axis=1) * (r_c ** 2).sum(axis=1)).replace(0, np.nan)
    ic = (num / den).where(valid_counts >= min_obs)
    return ic.dropna()


def audit_subfactors_monotonicity(
    ohlcv_map: dict[str, pd.DataFrame],
    *,
    forward_days: int = 20,
    n_quantiles: int = 5,
    min_icir: float = 0.15,
) -> dict[str, SubFactorAudit]:
    """对所有正交子因子独立跑截面 Rank IC / ICIR 与分层单调性体检，自动识别倒挂因子。"""
    close_df, factors = compute_orthogonal_factor_panel(ohlcv_map)
    if close_df.empty or close_df.shape[1] < max(4, n_quantiles):
        return {}

    fwd_ret = close_df.shift(-forward_days) / close_df - 1.0
    results: dict[str, SubFactorAudit] = {}

    for name, fdf in factors.items():
        ic_ser = _daily_rank_ic(fdf.iloc[:-forward_days], fwd_ret.iloc[:-forward_days])
        if len(ic_ser) < 10:
            continue
        ic_arr = ic_ser.to_numpy(dtype=float)
        n_ic = len(ic_arr)
        ic_mean = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr, ddof=1)) if n_ic > 1 else 0.0
        # P1: Newey-West HAC 自相关稳健标准误（滞后 L = forward_days - 1），消除 20 日重叠窗口导致的 ICIR 虚高
        lag = min(max(1, forward_days - 1), max(1, n_ic // 3))
        centered = ic_arr - ic_mean
        gamma0 = float(np.dot(centered, centered) / n_ic)
        lrv = gamma0
        for l_idx in range(1, lag + 1):
            w_bartlett = 1.0 - l_idx / (lag + 1.0)
            gamma_l = float(np.dot(centered[l_idx:], centered[:-l_idx]) / n_ic)
            lrv += 2.0 * w_bartlett * gamma_l
        nw_se = float(np.sqrt(max(lrv, 1e-12) / n_ic))
        nw_t = (ic_mean / nw_se) if nw_se > 1e-12 else 0.0
        n_indep = max(1.0, n_ic / max(forward_days, 1))
        icir = float(nw_t / np.sqrt(n_indep)) if n_indep > 0 else 0.0

        # 非重叠周期检查全 5 分位真实单调性（Spearman >= 0.8 且 Q5 > Q3 > Q1）
        q_buckets: list[list[float]] = [[] for _ in range(n_quantiles)]
        top_rets, bot_rets = [], []
        for i in range(65, len(close_df) - forward_days, forward_days):
            dt = close_df.index[i]
            row = pd.concat([fdf.loc[dt], fwd_ret.loc[dt]], axis=1).dropna()
            if len(row) < n_quantiles:
                continue
            row.columns = ["f", "r"]
            bins = pd.qcut(row["f"].rank(method="first"), q=n_quantiles, labels=False)
            for q_i in range(n_quantiles):
                q_vals = row.loc[bins == q_i, "r"]
                if not q_vals.empty:
                    q_buckets[q_i].append(float(q_vals.mean()))
            top_rets.append(float(row.loc[bins == n_quantiles - 1, "r"].mean()))
            bot_rets.append(float(row.loc[bins == 0, "r"].mean()))

        if top_rets:
            spread = np.asarray(top_rets) - np.asarray(bot_rets)
            ann_spread = float(np.mean(spread) * (252.0 / forward_days) * 100.0)
            q_means = [float(np.mean(b)) for b in q_buckets if b]
            if len(q_means) >= 3:
                q_rank_corr = float(pd.Series(q_means).rank().corr(pd.Series(range(len(q_means))).rank()))
                mid_idx = len(q_means) // 2
                is_mono = bool(q_rank_corr >= 0.8 and q_means[-1] > q_means[mid_idx] > q_means[0])
            else:
                is_mono = bool(np.mean(top_rets) > np.mean(bot_rets))
        else:
            ann_spread = 0.0
            is_mono = False

        passed = bool((icir >= min_icir or nw_t >= 2.0) and is_mono)
        results[name] = SubFactorAudit(
            factor_name=name,
            forward_days=forward_days,
            sample_dates=len(ic_ser),
            rank_ic_mean=round(ic_mean, 4),
            rank_ic_std=round(ic_std, 4),
            icir=round(icir, 3),
            top_minus_bottom_ann_pct=round(ann_spread, 2),
            is_monotonic=is_mono,
            passed_gate=passed,
        )

    return results


def build_causal_icir_composite(
    ohlcv_map: dict[str, pd.DataFrame],
    *,
    forward_days: int = 20,
    ic_window: int = 60,
    min_icir: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    严格无前视（Purged Gap = forward_days）的动态 ICIR 加权多因子合成得分：
    - 在 t 日，仅使用截至 (t - forward_days) 日已经完整兑现的未来收益来估计各因子滚动 ICIR；
    - 凡滚动 ICIR < min_icir 的倒挂/失效因子自动置零（防负 Alpha 污染）；
    - 返回: (composite_score_df, weight_history_df)
    """
    close_df, factors = compute_orthogonal_factor_panel(ohlcv_map)
    if close_df.empty or not factors:
        return pd.DataFrame(), pd.DataFrame()

    z_factors = {name: _cross_sectional_rank_zscore(fdf) for name, fdf in factors.items()}
    fwd_ret = close_df.shift(-forward_days) / close_df - 1.0

    # 预先计算每日截面 Rank IC，再向后平移 forward_days 天确保严格因果无泄漏
    realized_ic_df = pd.DataFrame(
        {name: _daily_rank_ic(fdf, fwd_ret).reindex(close_df.index) for name, fdf in factors.items()},
        index=close_df.index,
    )
    causal_ic_df = realized_ic_df.shift(forward_days)

    roll_mean = causal_ic_df.rolling(ic_window, min_periods=15).mean()
    roll_std = causal_ic_df.rolling(ic_window, min_periods=15).std().replace(0, np.nan)
    roll_icir = (roll_mean / roll_std).fillna(0.0)

    # 截断负向/弱效因子：ICIR < min_icir 直接置 0
    raw_w = roll_icir.where(roll_icir >= min_icir, 0.0)
    w_sum = raw_w.sum(axis=1)

    # 预热期或全因子未过门禁时退化为等权，避免空仓除零
    n_f = len(factors)
    norm_w = raw_w.div(w_sum.replace(0, np.nan), axis=0).fillna(1.0 / n_f)

    composite = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    for name, zdf in z_factors.items():
        composite = composite.add(zdf.fillna(0.0).mul(norm_w[name], axis=0), fill_value=0.0)

    # 保留原始有效掩码（任一因子有效则保留，否则 NaN）
    any_valid = pd.DataFrame(False, index=close_df.index, columns=close_df.columns)
    for zdf in z_factors.values():
        any_valid = any_valid | zdf.notna()
    composite = composite.where(any_valid)

    return composite, norm_w


def run_market_split_dual_factor_rotation(
    ohlcv_map: dict[str, pd.DataFrame],
    bench_ret: pd.Series,
    *,
    w_mom120: float = 0.70,
    w_lowvol60: float = 0.30,
    defensive_sleeve_weight: float = 0.0,
    top_k: int = 6,
    keep_k: int = 12,
    rebalance_days: int = 20,
    oos_days: int = 500,
    cost_us_roundtrip: float = 0.0010,
    cost_hk_roundtrip: float = 0.0040,
) -> dict:
    """
    经过大样本实证验证的机构级截面轮动核心引擎：
    - 核心双正交因子：mom_120_skip5 (70%) + low_vol_60 (30%)，按单一市场内截面排序标准化；
    - 可选 defensive_sleeve_weight (如 0.30)：混入低Beta/低波/高抗跌防御腿，对冲 2021-2023 类剧烈风格切换期；
    - 换手缓冲带（Rank Hysteresis）：进入 Top-K 买入，仅跌出 Keep-K 才换出，大幅压缩交易摩擦；
    - 组合配权：Dendrogram HERC 树状真实分叉风险平价，严格 T+1 生效并扣除真实往返费率。
    """
    from quant_studio.analytics.hrp import compute_hrp_weights
    from quant_studio.analytics.metrics import compute_performance_metrics

    close_df, factors = compute_orthogonal_factor_panel(ohlcv_map)
    if close_df.empty or close_df.shape[1] < 3:
        raise ValueError("有效标的不足（至少需要 3 只）以运行截面轮动回测。")

    ret_df = close_df.pct_change().fillna(0.0)
    z_mom = _cross_sectional_rank_zscore(factors["mom_120_skip5"])
    z_vol = _cross_sectional_rank_zscore(factors["low_vol_60"])
    base_score = w_mom120 * z_mom + w_lowvol60 * z_vol

    def_w = float(np.clip(defensive_sleeve_weight, 0.0, 0.60))
    if def_w > 0.0:
        b_aligned = bench_ret.reindex(close_df.index).fillna(0.0)
        var_b = b_aligned.rolling(120, min_periods=40).var().replace(0, np.nan)
        cov_b = ret_df.rolling(120, min_periods=40).cov(b_aligned)
        beta120 = cov_b.div(var_b, axis=0).clip(-0.5, 3.0)
        dd120 = close_df / close_df.rolling(120, min_periods=40).max().replace(0, np.nan) - 1.0
        def_score = 0.40 * _cross_sectional_rank_zscore(-beta120) + 0.35 * z_vol + 0.25 * _cross_sectional_rank_zscore(dd120)
        score_df = (1.0 - def_w) * base_score + def_w * def_score
    else:
        score_df = base_score

    n_eval = min(oos_days, max(len(close_df) - 130, 20))
    dates = close_df.index[-n_eval:]

    cur_w: dict[str, float] = {}
    port_rets: list[float] = []
    turnovers: list[float] = []

    for i, dt in enumerate(dates):
        day_r = sum(w * float(ret_df.loc[dt, tk]) for tk, w in cur_w.items())
        fee = 0.0
        if i % rebalance_days == 0:
            sc = score_df.loc[dt].dropna().sort_values(ascending=False)
            keep_set = set(sc.head(keep_k).index)
            selected = [tk for tk in cur_w if tk in keep_set]
            for tk in sc.index:
                if len(selected) >= top_k:
                    break
                if tk not in selected:
                    selected.append(tk)

            if len(selected) >= 3:
                pos = close_df.index.get_loc(dt)
                win = ret_df.iloc[max(0, pos - 120) : pos + 1][selected]
                new_w = compute_hrp_weights(
                    win, split_mode="dendrogram", max_single_weight=0.25
                ).to_dict()
            else:
                new_w = {tk: 1.0 / len(selected) for tk in selected} if selected else {}

            turn = 0.0
            for tk in set(cur_w) | set(new_w):
                dw = abs(new_w.get(tk, 0.0) - cur_w.get(tk, 0.0))
                turn += dw
                one_way = (cost_hk_roundtrip if tk.endswith(".HK") else cost_us_roundtrip) * 0.5
                fee += dw * one_way
            turnovers.append(turn * 0.5)
            cur_w = new_w

        port_rets.append(day_r - fee)

    strat_ret = pd.Series(port_rets, index=dates)
    strat_eq = 100_000.0 * (1.0 + strat_ret).cumprod()
    b_ret = bench_ret.reindex(dates).fillna(0.0)
    b_eq = 100_000.0 * (1.0 + b_ret).cumprod()

    return {
        "strategy_metrics": compute_performance_metrics(strat_eq, strat_ret, [], benchmark_ret=b_ret),
        "benchmark_metrics": compute_performance_metrics(b_eq, b_ret, []),
        "avg_oneway_turnover_pct": round(float(np.mean(turnovers) * 100.0), 2) if turnovers else 0.0,
        "latest_weights": {k: round(v * 100.0, 2) for k, v in cur_w.items()},
        "daily_returns": strat_ret,
    }
