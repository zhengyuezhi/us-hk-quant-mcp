from dataclasses import dataclass, field
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


@dataclass
class ValidationReport:
    ticker: str
    raw_rows: int
    clean_rows: int
    dropped_rows: int
    zero_volume_days: int
    warnings: list[str] = field(default_factory=list)


class OHLCVValidator:
    """对行情数据执行严格清洗与异常检测，防止脏数据污染回测结果。"""

    @staticmethod
    def validate_and_clean(df: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, ValidationReport]:
        if df is None or df.empty:
            return pd.DataFrame(columns=REQUIRED_COLUMNS), ValidationReport(
                ticker=ticker, raw_rows=0, clean_rows=0, dropped_rows=0, zero_volume_days=0,
                warnings=["Empty dataframe received."]
            )

        out = df.copy()
        warnings: list[str] = []

        if isinstance(out.columns, pd.MultiIndex):
            out.columns = out.columns.get_level_values(0)
        out = out.loc[:, ~out.columns.duplicated()]

        missing_cols = [c for c in REQUIRED_COLUMNS if c not in out.columns]
        if missing_cols:
            raise ValueError(f"{ticker} 缺少必要行情字段: {missing_cols}")

        out = out[REQUIRED_COLUMNS].copy()
        raw_rows = len(out)

        # 标准化索引：去时区、排序、去重
        out.index = pd.to_datetime(out.index)
        if out.index.tz is not None:
            out.index = out.index.tz_localize(None)
        out = out[~out.index.duplicated(keep="last")].sort_index()

        # 强制数值化并剔除缺失/非正价格
        for col in REQUIRED_COLUMNS:
            out[col] = pd.to_numeric(out[col], errors="coerce")

        valid_price_mask = (
            (out["Open"] > 0)
            & (out["High"] > 0)
            & (out["Low"] > 0)
            & (out["Close"] > 0)
            & (out["Volume"] >= 0)
        )
        out = out[valid_price_mask].dropna()

        # 修复极少数数据源 High < Low 或 Open/Close 超出 [Low, High] 的毛刺
        bar_max = out[["Open", "High", "Low", "Close"]].max(axis=1)
        bar_min = out[["Open", "High", "Low", "Close"]].min(axis=1)
        bad_ohlc = (out["High"] < bar_max) | (out["Low"] > bar_min)
        if bad_ohlc.any():
            warnings.append(f"Detected {int(bad_ohlc.sum())} bars with inconsistent OHLC bounds; repaired.")
            out["High"] = bar_max
            out["Low"] = bar_min

        # 检测零成交量（停牌日）与极端单日涨跌幅（>100% 可能是未复权拆股）
        zero_vol_days = int((out["Volume"] == 0).sum())
        if zero_vol_days > 0:
            warnings.append(f"Contains {zero_vol_days} zero-volume bars (possible suspensions).")

        pct = out["Close"].pct_change().abs()
        extreme_jumps = int((pct > 1.0).sum())
        if extreme_jumps > 0:
            warnings.append(f"Detected {extreme_jumps} single-day price jumps > 100%.")

        clean_rows = len(out)
        report = ValidationReport(
            ticker=ticker,
            raw_rows=raw_rows,
            clean_rows=clean_rows,
            dropped_rows=raw_rows - clean_rows,
            zero_volume_days=zero_vol_days,
            warnings=warnings,
        )
        return out, report
