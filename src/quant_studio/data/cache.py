import logging
from datetime import date, datetime, timedelta
from pathlib import Path
import pandas as pd

from quant_studio.config.markets import normalize_ticker
from quant_studio.config.settings import get_settings
from .base import DataProvider, StockSnapshot
from .validator import OHLCVValidator
from .yfinance_source import YFinanceProvider

logger = logging.getLogger(__name__)

PERIOD_TO_DAYS: dict[str, int] = {
    "3mo": 95,
    "6mo": 185,
    "1y": 366,
    "2y": 732,
    "3y": 1098,
    "5y": 1830,
    "10y": 3660,
}


class MarketDataService:
    """
    统一行情数据服务：
    - Parquet 本地持久化缓存
    - 自动检测本地最后交易日并执行增量更新（仅补拉缺失日期）
    - 原子写入防并发损坏
    """

    def __init__(
        self,
        provider: DataProvider | None = None,
        cache_dir: Path | None = None,
        ttl_hours: int | None = None,
    ):
        settings = get_settings()
        self.provider = provider or YFinanceProvider()
        self.cache_dir = Path(cache_dir or settings.quant_cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_hours = ttl_hours if ttl_hours is not None else settings.quant_cache_ttl_hours

    def _cache_path(self, symbol: str) -> Path:
        safe_name = symbol.replace("^", "IDX_").replace("/", "_")
        return self.cache_dir / f"{safe_name}.parquet"

    def _is_cache_fresh(self, path: Path) -> bool:
        if not path.exists():
            return False
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        return (datetime.now() - mtime) < timedelta(hours=self.ttl_hours)

    def _write_atomic(self, df: pd.DataFrame, path: Path) -> None:
        tmp_path = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_path, engine="pyarrow")
        tmp_path.replace(path)

    def get_ohlcv(
        self,
        ticker: str,
        period: str = "3y",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        symbol = normalize_ticker(ticker)
        path = self._cache_path(symbol)
        target_days = PERIOD_TO_DAYS.get(period, 1098)
        target_start = date.today() - timedelta(days=target_days)

        cached_df: pd.DataFrame | None = None
        if path.exists() and not force_refresh:
            try:
                cached_df = pd.read_parquet(path, engine="pyarrow")
                cached_df.index = pd.to_datetime(cached_df.index)
            except Exception as exc:
                logger.warning("Corrupted cache for %s, rebuilding: %s", symbol, exc)
                cached_df = None

        # 情况 1：缓存存在且覆盖足够长历史
        if cached_df is not None and not cached_df.empty:
            earliest_cached = cached_df.index[0].date()
            latest_cached = cached_df.index[-1].date()

            # 如果请求的窗口比本地缓存更早，直接全量重拉更长历史
            if earliest_cached > target_start + timedelta(days=15):
                raw = self.provider.fetch_ohlcv(symbol, start=target_start)
                clean_df, _ = OHLCVValidator.validate_and_clean(raw, symbol)
                if not clean_df.empty:
                    self._write_atomic(clean_df, path)
                    cached_df = clean_df
            # 否则，如果缓存已过期，只增量拉取最近缺失的日期（多往前重叠 5 天以覆盖除权微调）
            elif not self._is_cache_fresh(path) and latest_cached < date.today():
                delta_start = latest_cached - timedelta(days=5)
                delta_raw = self.provider.fetch_ohlcv(symbol, start=delta_start)
                delta_clean, _ = OHLCVValidator.validate_and_clean(delta_raw, symbol)
                if not delta_clean.empty:
                    merged = pd.concat([cached_df, delta_clean])
                    merged, _ = OHLCVValidator.validate_and_clean(merged, symbol)
                    self._write_atomic(merged, path)
                    cached_df = merged
        else:
            # 情况 2：无缓存或强制刷新，全量拉取（默认多拉至 5 年方便后续复用到更长窗口）
            fetch_start = min(target_start, date.today() - timedelta(days=1830))
            raw = self.provider.fetch_ohlcv(symbol, start=fetch_start)
            clean_df, _ = OHLCVValidator.validate_and_clean(raw, symbol)
            if not clean_df.empty:
                self._write_atomic(clean_df, path)
            cached_df = clean_df

        if cached_df is None or cached_df.empty:
            return pd.DataFrame()

        return cached_df.loc[cached_df.index >= pd.Timestamp(target_start)].copy()

    def get_snapshot(self, ticker: str) -> StockSnapshot:
        return self.provider.fetch_snapshot(ticker)
