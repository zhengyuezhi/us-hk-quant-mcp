from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from quant_studio.config.markets import normalize_ticker

logger = logging.getLogger(__name__)

_COLD_TTL_SEC = 6 * 3600       # 历史底座缓存 6 小时
_HOT_INTRADAY_TTL_SEC = 45     # 盘中短周期尾部缓存 45 秒
_HOT_DAILY_TTL_SEC = 300       # 日线热缓存 5 分钟
_INTRADAY_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
_DISK_CACHE_DIR = Path(os.getenv("QS_DISK_CACHE_DIR", "/tmp/qs_ohlcv_cache"))
_DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class DataHealthReport:
    ticker: str
    interval: str
    ok: bool = True
    is_stale: bool = False
    has_price_anomaly: bool = False
    zero_volume_latest: bool = False
    last_bar_time: str = "N/A"
    rows: int = 0
    source: str = "live"
    flags: list[str] = field(default_factory=list)


class MarketDataService:
    """支持冷热增量拼接、429 退避、磁盘兜底与数据质量门禁的行情服务。"""

    _mem_cache: dict[tuple[str, str, str], tuple[float, pd.DataFrame]] = {}

    def __init__(self, max_retries: int = 3, base_backoff: float = 0.8) -> None:
        self.max_retries = max_retries
        self.base_backoff = base_backoff

    @staticmethod
    def _disk_path(ticker: str, period: str, interval: str) -> Path:
        safe_sym = ticker.replace("^", "IDX_").replace("/", "_").replace(".", "_")
        return _DISK_CACHE_DIR / f"{safe_sym}__{period}__{interval}.csv"

    @staticmethod
    def _normalize_yf_df(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        if isinstance(out.columns, pd.MultiIndex):
            out.columns = [c[0] for c in out.columns]
        req = ["Open", "High", "Low", "Close", "Volume"]
        keep = [c for c in req if c in out.columns]
        out = out[keep].dropna(subset=["Close"])
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out

    def _download_raw(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                raw = yf.download(
                    ticker,
                    period=period,
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                df = self._normalize_yf_df(raw)
                if not df.empty:
                    return df
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_rate_limit = "429" in msg or "too many requests" in msg or "timed out" in msg
                wait_s = self.base_backoff * (2 ** (attempt - 1)) + random.uniform(0.1, 0.4)
                logger.warning(
                    "yfinance拉取异常 (%s %s/%s) 第%d次: %s; 退避 %.2fs",
                    ticker,
                    period,
                    interval,
                    attempt,
                    exc,
                    wait_s,
                )
                if attempt < self.max_retries and is_rate_limit:
                    time.sleep(wait_s)
                elif attempt < self.max_retries:
                    time.sleep(0.4)
        if last_exc:
            raise last_exc
        return pd.DataFrame()

    def _save_disk(self, ticker: str, period: str, interval: str, df: pd.DataFrame) -> None:
        try:
            path = self._disk_path(ticker, period, interval)
            df.to_csv(path, index=True)
        except Exception as exc:
            logger.debug("写入磁盘快照失败 %s: %s", ticker, exc)

    def _load_disk(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        path = self._disk_path(ticker, period, interval)
        if not path.exists():
            return pd.DataFrame()
        try:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            return self._normalize_yf_df(df)
        except Exception:
            return pd.DataFrame()

    def _get_cached_or_fetch(
        self,
        ticker: str,
        period: str,
        interval: str,
        ttl_sec: int,
        force_refresh: bool = False,
    ) -> tuple[pd.DataFrame, str]:
        key = (ticker, period, interval)
        now = time.time()

        if not force_refresh and key in self._mem_cache:
            ts, cached_df = self._mem_cache[key]
            if (now - ts) <= ttl_sec and not cached_df.empty:
                return cached_df.copy(), "mem_cache"

        try:
            fresh_df = self._download_raw(ticker, period=period, interval=interval)
            if not fresh_df.empty:
                self._mem_cache[key] = (now, fresh_df)
                self._save_disk(ticker, period, interval, fresh_df)
                return fresh_df.copy(), "live"
        except Exception as exc:
            logger.warning("上游拉取失败，尝试降级快照 (%s %s/%s): %s", ticker, period, interval, exc)

        # 降级 1：过期内存缓存
        if key in self._mem_cache and not self._mem_cache[key][1].empty:
            return self._mem_cache[key][1].copy(), "stale_mem"

        # 降级 2：/tmp 磁盘快照
        disk_df = self._load_disk(ticker, period, interval)
        if not disk_df.empty:
            return disk_df, "stale_disk"

        return pd.DataFrame(), "empty"

    def get_ohlcv(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        df, _ = self.get_ohlcv_with_health(
            ticker=ticker,
            period=period,
            interval=interval,
            force_refresh=force_refresh,
        )
        return df

    def get_ohlcv_with_health(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> tuple[pd.DataFrame, DataHealthReport]:
        sym = normalize_ticker(ticker)
        iv = (interval or "1d").strip().lower()

        if iv in _INTRADAY_INTERVALS:
            # 冷底座（较长窗口，6 小时缓存） + 热尾部（近 5 天，45 秒缓存）
            cold_period = period if period in {"5d", "1mo", "60d"} else "60d"
            cold_df, cold_src = self._get_cached_or_fetch(
                sym, period=cold_period, interval=iv, ttl_sec=_COLD_TTL_SEC, force_refresh=False
            )
            hot_df, hot_src = self._get_cached_or_fetch(
                sym, period="5d", interval=iv, ttl_sec=_HOT_INTRADAY_TTL_SEC, force_refresh=force_refresh
            )
            if not cold_df.empty and not hot_df.empty:
                merged = pd.concat([cold_df, hot_df])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                src = f"incremental({hot_src})"
            elif not hot_df.empty:
                merged, src = hot_df, hot_src
            else:
                merged, src = cold_df, cold_src
        else:
            merged, src = self._get_cached_or_fetch(
                sym, period=period, interval=iv, ttl_sec=_HOT_DAILY_TTL_SEC, force_refresh=force_refresh
            )

        health = self.inspect_health(merged, sym, iv, source=src)
        return merged, health

    @staticmethod
    def inspect_health(
        df: pd.DataFrame,
        ticker: str,
        interval: str = "1d",
        source: str = "live",
    ) -> DataHealthReport:
        rep = DataHealthReport(ticker=ticker, interval=interval, source=source)
        if df is None or df.empty:
            rep.ok = False
            rep.is_stale = True
            rep.flags.append("data_empty: 无有效K线数据")
            return rep

        rep.rows = len(df)
        last_idx = pd.Timestamp(df.index[-1])
        rep.last_bar_time = last_idx.strftime("%Y-%m-%d %H:%M")

        now_utc = pd.Timestamp(datetime.now(timezone.utc))
        last_utc = last_idx.tz_localize("UTC") if last_idx.tzinfo is None else last_idx.tz_convert("UTC")
        gap_days = (now_utc - last_utc).total_seconds() / 86400.0

        if gap_days > 5.0:
            rep.is_stale = True
            rep.flags.append(f"data_stale: 最新K线滞后 {gap_days:.1f} 天（可能停牌或接口延迟）")

        if "Volume" in df.columns and float(df["Volume"].iloc[-1]) <= 0:
            rep.zero_volume_latest = True
            rep.flags.append("zero_volume: 最新一根K线成交量为 0")

        if len(df) >= 2 and "Close" in df.columns:
            prev_c = float(df["Close"].iloc[-2])
            curr_c = float(df["Close"].iloc[-1])
            if prev_c > 0 and abs(curr_c / prev_c - 1.0) > 0.35:
                rep.has_price_anomaly = True
                rep.flags.append("price_anomaly: 单根K线涨跌幅超过 35%（疑似未复权或拆合股跳空）")

        if "stale" in source:
            rep.flags.append(f"fallback_cache: 当前使用降级快照 ({source})")

        rep.ok = not (rep.is_stale or rep.has_price_anomaly)
        return rep
