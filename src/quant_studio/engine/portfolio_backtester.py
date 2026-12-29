from dataclasses import dataclass, field
import logging
import time
import numpy as np
import pandas as pd

from quant_studio.config.markets import get_market_rule, normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.indicators.technical import enrich_full_indicators

logger = logging.getLogger(__name__)


@dataclass
class RotationConfig:
    factor_field: str = "roc20"          # 排序核心因子（如 roc20, rsi14, hv20, adx）
    higher_is_better: bool = True        # True=动量追强，False=低波/超卖反转
    top_n: int = 5                       # 每期持有前 N 只标的
    rebalance_days: int = 20             # 调仓周期（交易日，20≈月度，5≈周度）
    weighting: str = "inv_vol"           # "equal" 等权 | "inv_vol" 波动率倒数配权
    initial_capital: float = 100000.0
    trend_filter_ma: int = 0             # >0 时仅买入收盘价在 MA_N 上方的标的（如 60）
    benchmark: str = "SPY"               # 对比基准（美股 SPY / 港股 ^HSI）


@dataclass
class PortfolioBacktestResult:
    config: RotationConfig
    valid_tickers: list[str]
    date_range: str
    metrics: dict[str, float]
    benchmark_metrics: dict[str, float]
    equity_curve: pd.DataFrame           # columns: equity, benchmark_equity, drawdown_pct, turnover
    rebalance_log: list[dict] = field(default_factory=list)


def _calc_metrics(equity: pd.Series, trading_days: int = 252) -> dict[str, float]:
    clean = equity.dropna()
    if len(clean) < 2:
        return {"total_return_pct": 0.0, "cagr_pct": 0.0, "ann_vol_pct": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0, "calmar": 0.0}
    rets = clean.pct_change().dropna()
    total_ret = (clean.iloc[-1] / clean.iloc[0] - 1.0) * 100.0
    years = max(len(rets) / trading_days, 1 / trading_days)
    cagr = ((clean.iloc[-1] / clean.iloc[0]) ** (1.0 / years) - 1.0) * 100.0
    ann_vol = float(rets.std() * np.sqrt(trading_days) * 100.0) if len(rets) > 1 else 0.0
    sharpe = (float(rets.mean()) / float(rets.std()) * np.sqrt(trading_days)) if rets.std() > 0 else 0.0
    dd = (clean / clean.cummax() - 1.0) * 100.0
    max_dd = float(dd.min())
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0
    return {
        "total_return_pct": round(float(total_ret), 2),
        "cagr_pct": round(float(cagr), 2),
        "ann_vol_pct": round(float(ann_vol), 2),
        "sharpe": round(float(sharpe), 2),
        "max_dd_pct": round(float(max_dd), 2),
        "calmar": round(float(calmar), 2),
    }


class PortfolioRotationBacktester:
    """多标的截面轮动组合回测引擎（T+1 开盘调仓，含换手费率与印花税）。"""

    def __init__(self, data_service: MarketDataService | None = None, request_delay: float = 0.12):
        self.data_service = data_service or MarketDataService()
        self.request_delay = request_delay

    def run(
        self,
        tickers: list[str],
        config: RotationConfig,
        period: str = "3y",
    ) -> PortfolioBacktestResult:
        panels: dict[str, pd.DataFrame] = {}
        for raw_t in tickers:
            sym = normalize_ticker(raw_t)
            try:
                if self.request_delay > 0:
                    time.sleep(self.request_delay)
                df = self.data_service.get_ohlcv(sym, period=period)
                if df is not None and len(df) >= 65:
                    panels[sym] = enrich_full_indicators(df)
            except Exception as exc:
                logger.warning("Rotation skipped %s: %s", sym, exc)

        if len(panels) < 2:
            raise ValueError("有效历史行情标的不足 2 只，无法运行多标的组合轮动回测。")

        # 构建对齐的收盘价、开盘价、因子矩阵与波动率矩阵
        all_dates = sorted(set().union(*(df.index for df in panels.values())))
        idx = pd.DatetimeIndex(all_dates)

        close_df = pd.DataFrame({s: df["Close"].reindex(idx).ffill() for s, df in panels.items()})
        open_df = pd.DataFrame({s: df["Open"].reindex(idx).ffill() for s, df in panels.items()})
        factor_df = pd.DataFrame(
            {s: df[config.factor_field].reindex(idx).ffill() for s, df in panels.items() if config.factor_field in df.columns}
        )
        hv_df = pd.DataFrame({s: df["hv20"].reindex(idx).ffill() for s, df in panels.items() if "hv20" in df.columns})
        ma_df = (
            pd.DataFrame({s: close_df[s].rolling(config.trend_filter_ma).mean() for s in close_df.columns})
            if config.trend_filter_ma > 0
            else None
        )

        # 跳过前 60 日指标预热期
        valid_start = min(60, len(idx) - 10)
        if valid_start >= len(idx) - 2:
            raise ValueError("样本长度不足，请选择 2y 或 3y 以上历史周期。")

        # 计算各标的费率（单边佣金 + 滑点 + 印花税）
        fee_rates = {}
        for s in close_df.columns:
            rule = get_market_rule(s)
            fee_rates[s] = rule.default_commission_rate + rule.default_slippage_rate + rule.stamp_duty_rate

        equity_vals: list[float] = []
        turnover_vals: list[float] = []
        dates_out: list[pd.Timestamp] = []
        rebalance_log: list[dict] = []

        current_weights: dict[str, float] = {}
        pending_weights: dict[str, float] | None = None
        equity = float(config.initial_capital)
        total_fees = 0.0
        total_turnover = 0.0

        for i in range(valid_start, len(idx)):
            dt = idx[i]
            prev_dt = idx[i - 1]
            day_turnover = 0.0

            # 1) 若前一日收盘生成了调仓指令，在今日开盘价执行换仓（零未来函数）
            if pending_weights is not None:
                # 先结算隔夜持仓收益（昨收 -> 今开）
                overnight_ret = 0.0
                for s, w in current_weights.items():
                    c_prev = close_df.at[prev_dt, s]
                    o_now = open_df.at[dt, s]
                    if pd.notna(c_prev) and pd.notna(o_now) and c_prev > 0:
                        overnight_ret += w * (o_now / c_prev - 1.0)
                equity *= (1.0 + overnight_ret)

                # 按权重差计算换手与交易成本
                all_syms = set(current_weights.keys()) | set(pending_weights.keys())
                cost_ratio = 0.0
                for s in all_syms:
                    delta_w = abs(pending_weights.get(s, 0.0) - current_weights.get(s, 0.0))
                    day_turnover += delta_w * 0.5
                    cost_ratio += delta_w * fee_rates.get(s, 0.001)

                fee_amount = equity * cost_ratio
                equity -= fee_amount
                total_fees += fee_amount
                total_turnover += day_turnover
                current_weights = pending_weights
                pending_weights = None

                # 再结算今日日内收益（今开 -> 今收）
                intraday_ret = 0.0
                for s, w in current_weights.items():
                    o_now = open_df.at[dt, s]
                    c_now = close_df.at[dt, s]
                    if pd.notna(o_now) and pd.notna(c_now) and o_now > 0:
                        intraday_ret += w * (c_now / o_now - 1.0)
                equity *= (1.0 + intraday_ret)
            else:
                # 正常持仓日：昨收 -> 今收
                daily_ret = 0.0
                for s, w in current_weights.items():
                    c_prev = close_df.at[prev_dt, s]
                    c_now = close_df.at[dt, s]
                    if pd.notna(c_prev) and pd.notna(c_now) and c_prev > 0:
                        daily_ret += w * (c_now / c_prev - 1.0)
                equity *= (1.0 + daily_ret)

            equity_vals.append(equity)
            turnover_vals.append(day_turnover)
            dates_out.append(dt)

            # 2) 收盘判断是否到达调仓日，生成明日开盘执行的目标权重
            if (i - valid_start) % config.rebalance_days == 0 and i < len(idx) - 1:
                row_f = factor_df.loc[dt].dropna()
                if ma_df is not None:
                    passed = [
                        s for s in row_f.index
                        if pd.notna(close_df.at[dt, s]) and pd.notna(ma_df.at[dt, s]) and close_df.at[dt, s] > ma_df.at[dt, s]
                    ]
                    row_f = row_f.loc[passed]

                if row_f.empty:
                    target_w = {}
                else:
                    ranked = row_f.sort_values(ascending=not config.higher_is_better)
                    selected = list(ranked.head(config.top_n).index)
                    if config.weighting == "inv_vol" and not hv_df.empty:
                        vols = hv_df.loc[dt, selected].replace(0, np.nan).dropna()
                        if len(vols) == len(selected):
                            inv = 1.0 / vols
                            target_w = {s: round(float(inv[s] / inv.sum()), 4) for s in selected}
                        else:
                            target_w = {s: round(1.0 / len(selected), 4) for s in selected}
                    else:
                        target_w = {s: round(1.0 / len(selected), 4) for s in selected}

                pending_weights = target_w
                rebalance_log.append(
                    {
                        "信号日期": dt.strftime("%Y-%m-%d"),
                        "次日执行持仓数": len(target_w),
                        "目标权重明细": ", ".join(f"{k}({int(v * 100)}%)" for k, v in target_w.items()) or "空仓避险",
                    }
                )

        eq_series = pd.Series(equity_vals, index=pd.DatetimeIndex(dates_out), name="equity")

        # 拉取基准曲线对齐
        bm_sym = normalize_ticker(config.benchmark)
        bm_series = pd.Series(float(config.initial_capital), index=eq_series.index, name="benchmark_equity")
        try:
            bm_df = self.data_service.get_ohlcv(bm_sym, period=period)
            if bm_df is not None and not bm_df.empty:
                bm_aligned = bm_df["Close"].reindex(eq_series.index).ffill().bfill()
                bm_series = (bm_aligned / bm_aligned.iloc[0]) * float(config.initial_capital)
        except Exception as exc:
            logger.warning("Benchmark %s unavailable: %s", bm_sym, exc)

        dd_pct = (eq_series / eq_series.cummax() - 1.0) * 100.0
        curve_df = pd.DataFrame(
            {
                "equity": eq_series,
                "benchmark_equity": bm_series,
                "drawdown_pct": dd_pct,
                "turnover": turnover_vals,
            }
        )

        metrics = _calc_metrics(eq_series)
        metrics["total_fees"] = round(total_fees, 2)
        metrics["total_turnover_x"] = round(total_turnover, 2)
        metrics["rebalance_count"] = len(rebalance_log)

        bm_metrics = _calc_metrics(bm_series)

        return PortfolioBacktestResult(
            config=config,
            valid_tickers=sorted(panels.keys()),
            date_range=f"{eq_series.index[0].strftime('%Y-%m-%d')} to {eq_series.index[-1].strftime('%Y-%m-%d')}",
            metrics=metrics,
            benchmark_metrics=bm_metrics,
            equity_curve=curve_df,
            rebalance_log=rebalance_log,
        )
