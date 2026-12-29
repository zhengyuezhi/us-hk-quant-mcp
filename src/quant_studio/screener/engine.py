import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

from quant_studio.data.cache import MarketDataService
from quant_studio.indicators.technical import enrich_full_indicators
from .models import (
    FactorWeight,
    FilterCondition,
    FilterOp,
    ScreenerConfig,
    ScreenerReport,
    ScreenResultItem,
)

logger = logging.getLogger(__name__)


def _safe_float(val, digits: int = 2) -> float | None:
    if val is None or pd.isna(val) or np.isinf(val):
        return None
    return round(float(val), digits)


def _classify_trend_row(row: pd.Series) -> str:
    c = row.get("Close")
    ma20, ma60, ma200 = row.get("ma20"), row.get("ma60"), row.get("ma200")
    if pd.notna(ma20) and pd.notna(ma60) and pd.notna(ma200):
        if c > ma20 > ma60 > ma200:
            return "强多头排列"
        if c < ma20 < ma60 < ma200:
            return "强空头排列"
        if c > ma60:
            return "中期偏多"
        return "中期偏弱"
    if pd.notna(ma20) and pd.notna(ma60):
        return "短期偏多" if c > ma20 > ma60 else "短期偏弱"
    return "数据不足"


# 内置 3 套机构常用量化选股预设
PRESET_SCREENER_CONFIGS: dict[str, ScreenerConfig] = {
    "trend_momentum": ScreenerConfig(
        name="强势趋势动量 (Trend & Momentum)",
        period="1y",
        filters=[
            FilterCondition(field="Close", op=FilterOp.GT, compare_field="ma60"),
            FilterCondition(field="ma20", op=FilterOp.GT, compare_field="ma60"),
            FilterCondition(field="rsi14", op=FilterOp.BETWEEN, value=45.0, value_high=75.0),
            FilterCondition(field="adx", op=FilterOp.GTE, value=20.0),
        ],
        factors=[
            FactorWeight(field="roc20", weight=0.40, higher_is_better=True),
            FactorWeight(field="adx", weight=0.25, higher_is_better=True),
            FactorWeight(field="vol_ratio20", weight=0.15, higher_is_better=True),
            FactorWeight(field="hv20", weight=0.20, higher_is_better=False),
        ],
    ),
    "oversold_rebound": ScreenerConfig(
        name="超卖均值回归 (Oversold Rebound)",
        period="1y",
        filters=[
            FilterCondition(field="rsi14", op=FilterOp.LTE, value=38.0),
            FilterCondition(field="bb_percent_b", op=FilterOp.LTE, value=0.25),
        ],
        factors=[
            FactorWeight(field="rsi14", weight=0.45, higher_is_better=False),
            FactorWeight(field="bb_percent_b", weight=0.35, higher_is_better=False),
            FactorWeight(field="vol_ratio20", weight=0.20, higher_is_better=True),
        ],
    ),
    "low_vol_steady": ScreenerConfig(
        name="低波稳健多头 (Low-Vol Steady Uptrend)",
        period="1y",
        filters=[
            FilterCondition(field="Close", op=FilterOp.GT, compare_field="ma200"),
            FilterCondition(field="supertrend_dir", op=FilterOp.EQ, value=1.0),
        ],
        factors=[
            FactorWeight(field="hv20", weight=0.45, higher_is_better=False),
            FactorWeight(field="roc20", weight=0.35, higher_is_better=True),
            FactorWeight(field="adx", weight=0.20, higher_is_better=True),
        ],
    ),
}


class ScreenerEngine:
    """并发多因子量化选股引擎（低并发防限流版）。"""

    def __init__(
        self,
        data_service: MarketDataService | None = None,
        max_workers: int = 2,
        request_delay: float = 0.2,
    ):
        self.data_service = data_service or MarketDataService()
        self.max_workers = max_workers
        self.request_delay = request_delay

    def _evaluate_condition(self, row: pd.Series, cond: FilterCondition) -> bool:
        if cond.field not in row.index or pd.isna(row[cond.field]):
            return False
        lhs = float(row[cond.field])

        if cond.op == FilterOp.BETWEEN:
            if cond.value is None or cond.value_high is None:
                return False
            return cond.value <= lhs <= cond.value_high

        if cond.compare_field:
            if cond.compare_field not in row.index or pd.isna(row[cond.compare_field]):
                return False
            rhs = float(row[cond.compare_field])
        elif cond.value is not None:
            rhs = float(cond.value)
        else:
            return False

        if cond.op == FilterOp.GT:
            return lhs > rhs
        if cond.op == FilterOp.GTE:
            return lhs >= rhs
        if cond.op == FilterOp.LT:
            return lhs < rhs
        if cond.op == FilterOp.LTE:
            return lhs <= rhs
        if cond.op == FilterOp.EQ:
            return abs(lhs - rhs) < 1e-9
        return False

    def _scan_single(self, ticker: str, period: str, min_bars: int) -> tuple[str, pd.Series | None, str | None]:
        try:
            if self.request_delay > 0:
                time.sleep(self.request_delay)
            df = self.data_service.get_ohlcv(ticker, period=period)
            if df.empty or len(df) < min_bars:
                return ticker, None, f"insufficient bars ({len(df)})"
            enriched = enrich_full_indicators(df)
            latest = enriched.iloc[-1].copy()
            latest["__as_of_date"] = enriched.index[-1].strftime("%Y-%m-%d")
            return ticker, latest, None
        except Exception as exc:
            logger.warning("Screener failed on %s: %s", ticker, exc)
            return ticker, None, str(exc)

    def run(self, tickers: list[str], config: ScreenerConfig) -> ScreenerReport:
        rows: dict[str, pd.Series] = {}
        failed: list[str] = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._scan_single, t, config.period, config.min_bars): t
                for t in tickers
            }
            for fut in as_completed(futures):
                t, latest, err = fut.result()
                if err or latest is None:
                    failed.append(t)
                else:
                    rows[t] = latest

        scanned_count = len(rows)
        if not rows:
            return ScreenerReport(
                strategy_name=config.name,
                universe_size=len(tickers),
                scanned_count=0,
                passed_count=0,
                failed_tickers=failed,
                results=[],
            )

        # 1. 硬性条件过滤
        passed_rows: dict[str, pd.Series] = {}
        for t, row in rows.items():
            if all(self._evaluate_condition(row, c) for c in config.filters):
                passed_rows[t] = row

        if not passed_rows:
            return ScreenerReport(
                strategy_name=config.name,
                universe_size=len(tickers),
                scanned_count=scanned_count,
                passed_count=0,
                failed_tickers=failed,
                results=[],
            )

        panel = pd.DataFrame.from_dict(passed_rows, orient="index")

        # 2. 截面多因子百分位打分 (0 - 100)
        factor_score_cols: dict[str, pd.Series] = {}
        total_weight = sum(f.weight for f in config.factors)

        if config.factors and total_weight > 0:
            composite = pd.Series(0.0, index=panel.index)
            for f in config.factors:
                if f.field not in panel.columns:
                    continue
                series = pd.to_numeric(panel[f.field], errors="coerce")
                # 若仅 1 只标的通过，默认给 50 分基准；多只标的按百分位排名
                if len(series.dropna()) <= 1:
                    pct_rank = pd.Series(50.0, index=panel.index)
                else:
                    pct_rank = series.rank(pct=True, ascending=f.higher_is_better).fillna(0.5) * 100.0
                factor_score_cols[f.field] = pct_rank
                composite += pct_rank * (f.weight / total_weight)
            panel["__composite_score"] = composite
        else:
            # 无因子权重时按 20 日动量排序
            roc_series = pd.to_numeric(panel.get("roc20", 0.0), errors="coerce").fillna(0.0)
            panel["__composite_score"] = roc_series.rank(pct=True) * 100.0 if len(panel) > 1 else 50.0

        panel = panel.sort_values("__composite_score", ascending=False)

        results: list[ScreenResultItem] = []
        for idx, (ticker, row) in enumerate(panel.head(config.top_n).iterrows(), start=1):
            f_scores = {
                fname: round(float(fser.loc[ticker]), 1)
                for fname, fser in factor_score_cols.items()
            }
            results.append(
                ScreenResultItem(
                    rank=idx,
                    ticker=str(ticker),
                    as_of_date=str(row["__as_of_date"]),
                    close=round(float(row["Close"]), 3),
                    composite_score=round(float(row["__composite_score"]), 1),
                    trend_regime=_classify_trend_row(row),
                    rsi14=_safe_float(row.get("rsi14"), 2),
                    adx=_safe_float(row.get("adx"), 2),
                    roc20=_safe_float(row.get("roc20"), 2),
                    hv20=_safe_float(row.get("hv20"), 2),
                    vol_ratio20=_safe_float(row.get("vol_ratio20"), 2),
                    bb_percent_b=_safe_float(row.get("bb_percent_b"), 2),
                    atr_pct=_safe_float(row.get("atr_pct"), 2),
                    factor_scores=f_scores,
                )
            )

        return ScreenerReport(
            strategy_name=config.name,
            universe_size=len(tickers),
            scanned_count=scanned_count,
            passed_count=len(passed_rows),
            failed_tickers=failed,
            results=results,
        )
