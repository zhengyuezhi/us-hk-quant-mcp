from dataclasses import dataclass
import logging
import time
import numpy as np
import pandas as pd

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.indicators.technical import enrich_full_indicators

logger = logging.getLogger(__name__)


@dataclass
class FactorICReport:
    factor_name: str
    forward_days: int
    n_quantiles: int
    valid_tickers: int
    sample_dates: int
    ic_mean: float
    rank_ic_mean: float
    rank_ic_std: float
    icir: float
    rank_ic_win_rate_pct: float
    t_stat: float
    verdict: str
    ic_series: pd.Series
    quantile_cum_returns: pd.DataFrame   # columns: Q1..Qk, Long_Short
    quantile_ann_returns_pct: dict[str, float]


def _spearman_corr(x: pd.Series, y: pd.Series) -> float:
    """纯 pandas/numpy 实现 Spearman 秩相关，避免依赖 scipy。"""
    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 4:
        return np.nan
    rx = valid.iloc[:, 0].rank()
    ry = valid.iloc[:, 1].rank()
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(rx.corr(ry))


class FactorResearchEngine:
    """机构级截面因子检验引擎：IC / RankIC / ICIR 与分组单调性回测。"""

    def __init__(self, data_service: MarketDataService | None = None, request_delay: float = 0.12):
        self.data_service = data_service or MarketDataService()
        self.request_delay = request_delay

    def evaluate_factor(
        self,
        tickers: list[str],
        factor_field: str = "roc20",
        period: str = "2y",
        forward_days: int = 10,
        n_quantiles: int = 3,
    ) -> FactorICReport:
        close_map: dict[str, pd.Series] = {}
        factor_map: dict[str, pd.Series] = {}

        for raw_t in tickers:
            sym = normalize_ticker(raw_t)
            try:
                if self.request_delay > 0:
                    time.sleep(self.request_delay)
                df = self.data_service.get_ohlcv(sym, period=period)
                if df is not None and len(df) >= 65:
                    enriched = enrich_full_indicators(df)
                    if factor_field in enriched.columns:
                        close_map[sym] = enriched["Close"]
                        factor_map[sym] = enriched[factor_field]
            except Exception as exc:
                logger.warning("Factor lab skipped %s: %s", sym, exc)

        if len(factor_map) < max(4, n_quantiles + 1):
            raise ValueError(f"有效标的不足（当前仅 {len(factor_map)} 只），至少需要 {max(4, n_quantiles + 1)} 只才能做截面 IC 与分层检验。")

        all_dates = sorted(set().union(*(s.index for s in close_map.values())))
        idx = pd.DatetimeIndex(all_dates)

        close_df = pd.DataFrame({s: ser.reindex(idx).ffill() for s, ser in close_map.items()})
        factor_df = pd.DataFrame({s: ser.reindex(idx).ffill() for s, ser in factor_map.items()})
        fwd_ret_df = close_df.shift(-forward_days) / close_df - 1.0

        # 1. 逐日计算截面 IC 与 RankIC
        ic_list: list[float] = []
        rank_ic_list: list[float] = []
        ic_dates: list[pd.Timestamp] = []

        for dt in idx[:-forward_days]:
            fx = factor_df.loc[dt]
            fy = fwd_ret_df.loc[dt]
            valid = pd.concat([fx, fy], axis=1).dropna()
            if len(valid) < 4:
                continue
            p_corr = float(valid.iloc[:, 0].corr(valid.iloc[:, 1]))
            s_corr = _spearman_corr(valid.iloc[:, 0], valid.iloc[:, 1])
            if np.isfinite(p_corr) and np.isfinite(s_corr):
                ic_list.append(p_corr)
                rank_ic_list.append(s_corr)
                ic_dates.append(dt)

        if len(rank_ic_list) < 10:
            raise ValueError("有效截面日期过少，无法完成统计学显著性检验。")

        rank_ic_ser = pd.Series(rank_ic_list, index=pd.DatetimeIndex(ic_dates), name="RankIC")
        ic_mean = float(np.mean(ic_list))
        rank_ic_mean = float(rank_ic_ser.mean())
        rank_ic_std = float(rank_ic_ser.std())
        icir = (rank_ic_mean / rank_ic_std) if rank_ic_std > 0 else 0.0
        t_stat = (rank_ic_mean / (rank_ic_std / np.sqrt(len(rank_ic_ser)))) if rank_ic_std > 0 else 0.0
        win_rate = float((rank_ic_ser > 0).mean() * 100.0) if rank_ic_mean >= 0 else float((rank_ic_ser < 0).mean() * 100.0)

        # 2. 非重叠周期分层回测（每 forward_days 天调仓一次，检验分组单调性）
        q_labels = [f"Q{k}" for k in range(1, n_quantiles + 1)]
        period_rets: dict[str, list[float]] = {q: [] for q in q_labels}
        period_rets["Long_Short"] = []
        reb_dates: list[pd.Timestamp] = []

        rebalance_indices = list(range(60, len(idx) - forward_days, forward_days))
        for i in rebalance_indices:
            dt = idx[i]
            valid = pd.concat([factor_df.loc[dt], fwd_ret_df.loc[dt]], axis=1).dropna()
            valid.columns = ["factor", "ret"]
            if len(valid) < n_quantiles:
                continue
            # 按排名均分为 n_quantiles 组（Q1 因子值最低，Qk 因子值最高）
            ranks = valid["factor"].rank(method="first")
            bins = pd.qcut(ranks, q=n_quantiles, labels=q_labels)
            grouped = valid.groupby(bins, observed=False)["ret"].mean()
            for q in q_labels:
                period_rets[q].append(float(grouped.get(q, 0.0)))
            ls_ret = float(grouped.get(q_labels[-1], 0.0) - grouped.get(q_labels[0], 0.0))
            period_rets["Long_Short"].append(ls_ret)
            reb_dates.append(dt)

        q_ret_df = pd.DataFrame(period_rets, index=pd.DatetimeIndex(reb_dates))
        q_cum_df = (1.0 + q_ret_df).cumprod()

        periods_per_year = 252.0 / forward_days
        q_ann_pct: dict[str, float] = {}
        for col in q_cum_df.columns:
            n_p = len(q_cum_df)
            if n_p > 0 and q_cum_df[col].iloc[-1] > 0:
                ann = (q_cum_df[col].iloc[-1] ** (periods_per_year / n_p) - 1.0) * 100.0
                q_ann_pct[col] = round(float(ann), 2)
            else:
                q_ann_pct[col] = 0.0

        # 自动给出因子有效性诊断结论
        abs_ic = abs(rank_ic_mean)
        direction_hint = "正向有效（值越大收益越高）" if rank_ic_mean > 0 else "负向有效（值越小收益越高，适合反转/低波）"
        if abs_ic >= 0.04 and abs(icir) >= 0.25:
            verdict = f"✅ 显著有效因子：{direction_hint}，可直接纳入多因子核心权重。"
        elif abs_ic >= 0.02:
            verdict = f"⚠️ 弱有效因子：{direction_hint}，建议作为辅助过滤条件或降低权重。"
        else:
            verdict = "❌ 当前股票池下近乎无效（IC 接近 0），建议淘汰或更换持仓周期重新检验。"

        return FactorICReport(
            factor_name=factor_field,
            forward_days=forward_days,
            n_quantiles=n_quantiles,
            valid_tickers=len(factor_map),
            sample_dates=len(rank_ic_ser),
            ic_mean=round(ic_mean, 4),
            rank_ic_mean=round(rank_ic_mean, 4),
            rank_ic_std=round(rank_ic_std, 4),
            icir=round(icir, 3),
            rank_ic_win_rate_pct=round(win_rate, 1),
            t_stat=round(t_stat, 2),
            verdict=verdict,
            ic_series=rank_ic_ser,
            quantile_cum_returns=q_cum_df,
            quantile_ann_returns_pct=q_ann_pct,
        )
