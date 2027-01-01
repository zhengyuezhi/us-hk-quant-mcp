from __future__ import annotations

import io
import logging
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from quant_studio.config.markets import get_market_rule, normalize_ticker
from quant_studio.data.base import StockSnapshot
from quant_studio.ops.health_monitor import ProviderHealthMonitor

try:
    from quant_studio.data.cn_free_feeds import fetch_realtime_quote, fetch_tencent_daily_ohlcv
except Exception:
    fetch_realtime_quote = None  # type: ignore
    fetch_tencent_daily_ohlcv = None  # type: ignore

logger = logging.getLogger(__name__)

_COLD_TTL_SEC = 6 * 3600
_HOT_INTRADAY_TTL_SEC = 45
_HOT_DAILY_TTL_SEC = 300
_YF_COOLDOWN_SEC = 180  # Yahoo 触发 401/429 后熔断冷却 3 分钟，自动切热备
_INTRADAY_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
_DISK_CACHE_DIR = Path(os.getenv("QS_DISK_CACHE_DIR", "/tmp/qs_ohlcv_cache"))
_DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

try:
    import akshare as _ak  # type: ignore
except Exception:
    _ak = None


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
    """支持冷热增量拼接、Yahoo 401/429 冷却熔断、腾讯/新浪/AkShare/Stooq 多源热备与数据质量门禁。"""

    _mem_cache: dict[tuple[str, str, str], tuple[float, pd.DataFrame]] = {}
    _snap_cache: dict[str, tuple[float, StockSnapshot]] = {}
    _yf_cooldown_until: float = 0.0

    def __init__(self, max_retries: int = 2, base_backoff: float = 0.8) -> None:
        self.max_retries = max_retries
        self.base_backoff = base_backoff

    @staticmethod
    def _disk_path(ticker: str, period: str, interval: str) -> Path:
        safe_sym = ticker.replace("^", "IDX_").replace("/", "_").replace(".", "_")
        return _DISK_CACHE_DIR / f"{safe_sym}__{period}__{interval}.csv"

    @staticmethod
    def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        if isinstance(out.columns, pd.MultiIndex):
            out.columns = [c[0] for c in out.columns]
        req = ["Open", "High", "Low", "Close", "Volume"]
        keep = [c for c in req if c in out.columns]
        if "Close" not in keep:
            return pd.DataFrame()
        out = out[keep].dropna(subset=["Close"])
        if "Volume" not in out.columns:
            out["Volume"] = 0.0
        if "Open" not in out.columns:
            out["Open"] = out["Close"]
        if "High" not in out.columns:
            out["High"] = out["Close"]
        if "Low" not in out.columns:
            out["Low"] = out["Close"]
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out[["Open", "High", "Low", "Close", "Volume"]]

    @staticmethod
    def _to_stooq_symbol(ticker: str) -> str:
        sym = ticker.strip().upper()
        if sym.endswith(".HK"):
            num = sym[:-3].lstrip("0") or "0"
            return f"{num}.hk"
        if sym.startswith("^"):
            return sym.lower()
        return f"{sym.lower()}.us"

    @staticmethod
    def _period_to_days(period: str) -> int:
        p = (period or "1y").lower().strip()
        mapping = {
            "5d": 10,
            "1mo": 35,
            "3mo": 100,
            "60d": 65,
            "6mo": 190,
            "1y": 370,
            "2y": 740,
            "3y": 1105,
            "5y": 1850,
            "10y": 3660,
            "max": 5000,
        }
        return mapping.get(p, 370)

    @staticmethod
    def _patch_latest_realtime_quote(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """用腾讯/新浪免费实时报价修正日线最后一根 K 线的现价，降低盘中延迟。"""
        if df.empty or fetch_realtime_quote is None or ticker.startswith("^"):
            return df
        try:
            rt = fetch_realtime_quote(ticker)
            if rt and float(rt.get("price", 0.0)) > 0:
                rt_px = float(rt["price"])
                out = df.copy()
                out.iloc[-1, out.columns.get_loc("Close")] = rt_px
                out.iloc[-1, out.columns.get_loc("High")] = max(float(out.iloc[-1]["High"]), rt_px)
                out.iloc[-1, out.columns.get_loc("Low")] = min(float(out.iloc[-1]["Low"]), rt_px)
                return out
        except Exception as exc:
            logger.debug("Realtime quote patch skipped for %s: %s", ticker, exc)
        return df

    def _download_yfinance(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        if time.time() < self._yf_cooldown_until:
            raise RuntimeError("yfinance 处于 401/429 冷却期，已自动路由至热备源")

        t0 = time.perf_counter()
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
                df = self._normalize_df(raw)
                if not df.empty:
                    ProviderHealthMonitor.record("yfinance", ok=True, latency_ms=(time.perf_counter() - t0) * 1000)
                    return df
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("401", "invalid crumb", "429", "too many requests")):
                    MarketDataService._yf_cooldown_until = time.time() + _YF_COOLDOWN_SEC
                    ProviderHealthMonitor.record(
                        "yfinance",
                        ok=False,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        degraded=True,
                        error=str(exc),
                    )
                    raise
                if attempt < self.max_retries:
                    time.sleep(self.base_backoff * attempt + random.uniform(0.1, 0.3))

        ProviderHealthMonitor.record(
            "yfinance",
            ok=False,
            latency_ms=(time.perf_counter() - t0) * 1000,
            error=str(last_exc or "empty dataframe"),
        )
        if last_exc:
            raise last_exc
        return pd.DataFrame()

    def _download_tencent_daily(self, ticker: str, period: str) -> pd.DataFrame:
        """腾讯财经免费前复权日线热备（覆盖美股与港股，自动跳过 ^ 指数代码）。"""
        if fetch_tencent_daily_ohlcv is None or ticker.startswith("^"):
            return pd.DataFrame()
        try:
            days = self._period_to_days(period)
            count = min(1200, max(120, days))
            raw = fetch_tencent_daily_ohlcv(ticker, count=count)
            df = self._normalize_df(raw)
            if not df.empty:
                cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
                df = df[df.index >= cutoff]
                if not df.empty:
                    return self._patch_latest_realtime_quote(df, ticker)
        except Exception as exc:
            logger.debug("Tencent 日线热备失败 %s: %s", ticker, exc)
        return pd.DataFrame()

    def _download_eastmoney_daily(self, ticker: str, period: str) -> pd.DataFrame:
        """
        东方财富免 Key 直连前复权日线爬虫（fqt=1，纯 requests 零重依赖）：
        - 港股自动映射 secid = 116.{5位代码}（如 0700.HK -> 116.00700）
        - 美股自动探测 105(纳斯达克) / 106(纽交所) / 107(美股ETF)
        """
        sym = ticker.strip().upper()
        if sym.startswith("^"):
            return pd.DataFrame()

        if sym.endswith(".HK"):
            secids = [f"116.{sym[:-3].zfill(5)}"]
        else:
            secids = [f"105.{sym}", f"106.{sym}", f"107.{sym}"]

        days = self._period_to_days(period)
        lmt = min(1500, max(120, days))
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Referer": "https://quote.eastmoney.com/",
        }
        t0 = time.perf_counter()

        for secid in secids:
            try:
                url = (
                    "https://push2his.eastmoney.com/api/qt/stock/kline/get"
                    f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
                    "&fields2=f51,f52,f53,f54,f55,f56,f57,f58"
                    f"&klt=101&fqt=1&end=20500101&lmt={lmt}"
                )
                resp = requests.get(url, timeout=6.0, headers=headers)
                resp.raise_for_status()
                data = resp.json().get("data") or {}
                klines = data.get("klines") or []
                if len(klines) < 5:
                    continue
                rows = []
                for line in klines:
                    parts = str(line).split(",")
                    if len(parts) < 6:
                        continue
                    rows.append(
                        {
                            "Date": parts[0],
                            "Open": float(parts[1]),
                            "Close": float(parts[2]),
                            "High": float(parts[3]),
                            "Low": float(parts[4]),
                            "Volume": float(parts[5]),
                        }
                    )
                if not rows:
                    continue
                raw = pd.DataFrame(rows)
                raw["Date"] = pd.to_datetime(raw["Date"])
                df = self._normalize_df(raw.set_index("Date"))
                if not df.empty:
                    cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
                    df = df[df.index >= cutoff]
                    if not df.empty:
                        ProviderHealthMonitor.record("eastmoney", ok=True, latency_ms=(time.perf_counter() - t0) * 1000)
                        return self._patch_latest_realtime_quote(df, ticker)
            except Exception as exc:
                logger.debug("Eastmoney secid=%s 失败: %s", secid, exc)
                continue

        ProviderHealthMonitor.record("eastmoney", ok=False, latency_ms=(time.perf_counter() - t0) * 1000, error="no klines")
        return pd.DataFrame()

    def _download_stooq_daily(self, ticker: str, period: str) -> pd.DataFrame:
        t0 = time.perf_counter()
        stooq_sym = self._to_stooq_symbol(ticker)
        url = f"https://stooq.com/q/d/l/?s={stooq_sym}&i=d"
        try:
            resp = requests.get(url, timeout=6.0, headers={"User-Agent": "QuantStudioPro/2.0"})
            resp.raise_for_status()
            if "No data" in resp.text or len(resp.text) < 40:
                raise ValueError(f"Stooq 无数据: {stooq_sym}")
            raw = pd.read_csv(io.StringIO(resp.text), parse_dates=["Date"]).set_index("Date")
            df = self._normalize_df(raw)
            if not df.empty:
                cutoff = pd.Timestamp.now() - pd.Timedelta(days=self._period_to_days(period))
                df = df[df.index >= cutoff]
                if not df.empty:
                    ProviderHealthMonitor.record("stooq", ok=True, latency_ms=(time.perf_counter() - t0) * 1000)
                    return self._patch_latest_realtime_quote(df, ticker)
        except Exception as exc:
            ProviderHealthMonitor.record("stooq", ok=False, latency_ms=(time.perf_counter() - t0) * 1000, error=str(exc))
            logger.debug("Stooq 热备失败 %s: %s", ticker, exc)
        return pd.DataFrame()

    def _download_akshare_hk(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        """可选港股热备源（需安装 akshare）；未安装时静默跳过。"""
        if _ak is None or not ticker.upper().endswith(".HK"):
            return pd.DataFrame()
        t0 = time.perf_counter()
        code5 = ticker.upper().replace(".HK", "").zfill(5)
        try:
            if interval in _INTRADAY_INTERVALS:
                iv_map = {"1m": "1", "5m": "5", "15m": "15", "30m": "30", "1h": "60", "60m": "60"}
                ak_iv = iv_map.get(interval, "60")
                raw = _ak.stock_hk_hist_min_em(symbol=code5, period=ak_iv, adjust="qfq")
                time_col = "时间"
            else:
                raw = _ak.stock_hk_hist(symbol=code5, period="daily", adjust="qfq")
                time_col = "日期"
            if raw is None or raw.empty:
                raise ValueError("AkShare 返回空表")
            rename_map = {"开盘": "Open", "最高": "High", "最低": "Low", "收盘": "Close", "成交量": "Volume"}
            raw = raw.rename(columns=rename_map)
            raw[time_col] = pd.to_datetime(raw[time_col])
            raw = raw.set_index(time_col)
            df = self._normalize_df(raw)
            if not df.empty:
                cutoff = pd.Timestamp.now() - pd.Timedelta(days=self._period_to_days(period))
                df = df[df.index >= cutoff]
                ProviderHealthMonitor.record("akshare", ok=True, latency_ms=(time.perf_counter() - t0) * 1000)
                return df
        except Exception as exc:
            ProviderHealthMonitor.record("akshare", ok=False, latency_ms=(time.perf_counter() - t0) * 1000, error=str(exc))
            logger.debug("AkShare 港股热备失败 %s: %s", ticker, exc)
        return pd.DataFrame()

    def _save_disk(self, ticker: str, period: str, interval: str, df: pd.DataFrame) -> None:
        try:
            df.to_csv(self._disk_path(ticker, period, interval), index=True)
        except Exception:
            pass

    def _load_disk(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        path = self._disk_path(ticker, period, interval)
        if not path.exists():
            return pd.DataFrame()
        try:
            return self._normalize_df(pd.read_csv(path, index_col=0, parse_dates=True))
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

        # 主源 0（可选机构付费源）：若环境配置了 POLYGON_API_KEY 或 TIINGO_API_KEY 则优先使用
        if interval not in _INTRADAY_INTERVALS and (
            os.getenv("POLYGON_API_KEY", "").strip() or os.getenv("TIINGO_API_KEY", "").strip()
        ):
            try:
                from quant_studio.data.provider_registry import MarketDataProviderRouter

                inst_df = self._normalize_df(MarketDataProviderRouter().fetch_ohlcv(ticker, period=period))
                if not inst_df.empty:
                    self._mem_cache[key] = (now, inst_df)
                    self._save_disk(ticker, period, interval, inst_df)
                    return inst_df.copy(), "live_institutional"
            except Exception as exc:
                logger.debug("机构主源跳过 (%s): %s", ticker, exc)

        # 主源 1：Yahoo Finance
        try:
            fresh_df = self._download_yfinance(ticker, period=period, interval=interval)
            if not fresh_df.empty:
                self._mem_cache[key] = (now, fresh_df)
                self._save_disk(ticker, period, interval, fresh_df)
                return fresh_df.copy(), "live_yf"
        except Exception as exc:
            logger.warning("主源 yfinance 失败 (%s %s/%s): %s", ticker, period, interval, exc)

        # 热备 1：腾讯财经免费前复权日线 + 实时价补丁（覆盖美港股）
        if interval not in _INTRADAY_INTERVALS:
            tx_df = self._download_tencent_daily(ticker, period=period)
            if not tx_df.empty:
                self._mem_cache[key] = (now, tx_df)
                self._save_disk(ticker, period, interval, tx_df)
                return tx_df.copy(), "fallback_tencent"

        # 热备 2：东方财富免 Key 直连前复权日线爬虫（覆盖港股与美股）
        if interval not in _INTRADAY_INTERVALS:
            em_df = self._download_eastmoney_daily(ticker, period=period)
            if not em_df.empty:
                self._mem_cache[key] = (now, em_df)
                self._save_disk(ticker, period, interval, em_df)
                return em_df.copy(), "fallback_eastmoney"

        # 热备 3：港股 AkShare（支持盘中与日线）
        if ticker.upper().endswith(".HK"):
            ak_df = self._download_akshare_hk(ticker, period=period, interval=interval)
            if not ak_df.empty:
                self._mem_cache[key] = (now, ak_df)
                self._save_disk(ticker, period, interval, ak_df)
                return ak_df.copy(), "fallback_akshare"

        # 热备 3：Stooq（免费无密钥，覆盖美港股与指数日线）
        if interval not in _INTRADAY_INTERVALS:
            sq_df = self._download_stooq_daily(ticker, period=period)
            if not sq_df.empty:
                self._mem_cache[key] = (now, sq_df)
                self._save_disk(ticker, period, interval, sq_df)
                return sq_df.copy(), "fallback_stooq"

        # 降级 4：过期内存缓存 / 磁盘快照
        if key in self._mem_cache and not self._mem_cache[key][1].empty:
            return self._mem_cache[key][1].copy(), "stale_mem"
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
        df, _ = self.get_ohlcv_with_health(ticker, period=period, interval=interval, force_refresh=force_refresh)
        return df

    def get_daily(self, ticker: str, period: str = "1y", force_refresh: bool = False) -> pd.DataFrame:
        """兼容日线快捷调用别名。"""
        return self.get_ohlcv(ticker, period=period, interval="1d", force_refresh=force_refresh)

    def get_history(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """兼容历史行情快捷调用别名。"""
        return self.get_ohlcv(ticker, period=period, interval=interval, force_refresh=force_refresh)

    def get_snapshot(self, ticker: str, force_refresh: bool = False) -> StockSnapshot:
        """获取美股/港股最新行情快照（带 60s 内存缓存 + 腾讯/新浪实时源 + OHLCV 收盘价兜底）。"""
        sym = normalize_ticker(ticker)
        now = time.time()
        cached = self._snap_cache.get(sym)
        if not force_refresh and cached is not None and (now - cached[0]) < 60.0:
            return cached[1]

        rule = get_market_rule(sym)
        name = sym
        try:
            from quant_studio.screener.universe import get_ticker_name
            cn_name = get_ticker_name(sym)
            if cn_name and cn_name != sym:
                name = cn_name
        except Exception:
            pass

        price: float | None = None
        change_pct: float | None = None
        market_cap: float | None = None
        trailing_pe: float | None = None
        pb_ratio: float | None = None
        dividend_yield: float | None = None
        week52_high: float | None = None
        week52_low: float | None = None

        # 1) 优先尝试免 Key 腾讯/新浪实时行情（毫秒级）
        if fetch_realtime_quote is not None:
            try:
                q = fetch_realtime_quote(sym)
                if q and q.get("price"):
                    price = float(q["price"])
                    if q.get("change_pct") is not None:
                        change_pct = round(float(q["change_pct"]), 2)
                    if q.get("name") and name == sym:
                        name = str(q["name"])
                    if q.get("week52_high"):
                        week52_high = float(q["week52_high"])
                    if q.get("week52_low"):
                        week52_low = float(q["week52_low"])
            except Exception:
                pass

        # 1.5) 80ms 腾讯免费估值补全（避免 get_stock_snapshot 估值字段全 null）
        try:
            from quant_studio.data.alt_fundamentals import fetch_tencent_valuation

            val = fetch_tencent_valuation(sym)
            if val:
                if val.get("market_cap_b") is not None:
                    market_cap = round(float(val["market_cap_b"]) * 1e9, 2)
                if val.get("pe_ttm") is not None:
                    trailing_pe = float(val["pe_ttm"])
                if val.get("pb") is not None:
                    pb_ratio = float(val["pb"])
                if val.get("dividend_yield_pct") is not None:
                    dividend_yield = round(float(val["dividend_yield_pct"]) / 100.0, 6)
        except Exception:
            pass

        # 2) 若实时源缺失，回退到多源 OHLCV 最新收盘价
        if price is None or price <= 0:
            try:
                df = self.get_ohlcv(sym, period="1y")
                if df is not None and not df.empty:
                    price = float(df["Close"].iloc[-1])
                    week52_high = float(df["High"].max())
                    week52_low = float(df["Low"].min())
            except Exception:
                pass
        elif week52_high is None or week52_low is None:
            # 若本地已有 1y 日线缓存，零网络开销顺手补齐 52 周高低
            try:
                cached_1y = self._mem_cache.get((sym, "1y", "1d"))
                if cached_1y is not None and not cached_1y[1].empty:
                    df_1y = cached_1y[1]
                    week52_high = round(float(df_1y["High"].max()), 4)
                    week52_low = round(float(df_1y["Low"].min()), 4)
            except Exception:
                pass

        snap = StockSnapshot(
            ticker=sym,
            name=name,
            currency=rule.currency,
            current_price=price,
            change_pct=change_pct,
            market_cap=market_cap,
            trailing_pe=trailing_pe,
            pb_ratio=pb_ratio,
            dividend_yield=dividend_yield,
            week52_high=week52_high,
            week52_low=week52_low,
        )
        self._snap_cache[sym] = (now, snap)
        return snap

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
            cold_period = period if period in {"5d", "1mo", "60d"} else "60d"
            cold_df, cold_src = self._get_cached_or_fetch(sym, cold_period, iv, _COLD_TTL_SEC, force_refresh=False)
            hot_df, hot_src = self._get_cached_or_fetch(sym, "5d", iv, _HOT_INTRADAY_TTL_SEC, force_refresh=force_refresh)
            if not cold_df.empty and not hot_df.empty:
                merged = pd.concat([cold_df, hot_df])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                src = f"incremental({hot_src})"
            elif not hot_df.empty:
                merged, src = hot_df, hot_src
            else:
                merged, src = cold_df, cold_src
        else:
            merged, src = self._get_cached_or_fetch(sym, period, iv, _HOT_DAILY_TTL_SEC, force_refresh=force_refresh)

        return merged, self.inspect_health(merged, sym, iv, source=src)

    @staticmethod
    def inspect_health(df: pd.DataFrame, ticker: str, interval: str = "1d", source: str = "live") -> DataHealthReport:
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
            rep.flags.append(f"data_stale: 最新K线滞后 {gap_days:.1f} 天")

        if "Volume" in df.columns and float(df["Volume"].iloc[-1]) <= 0:
            rep.zero_volume_latest = True
            rep.flags.append("zero_volume: 最新K线成交量为 0")

        if len(df) >= 2 and "Close" in df.columns:
            prev_c, curr_c = float(df["Close"].iloc[-2]), float(df["Close"].iloc[-1])
            if prev_c > 0 and abs(curr_c / prev_c - 1.0) > 0.35:
                rep.has_price_anomaly = True
                rep.flags.append("price_anomaly: 单根K线涨跌幅超过 35%")

        if "stale" in source or "fallback" in source:
            rep.flags.append(f"source_notice: {source}")

        rep.ok = not (rep.is_stale or rep.has_price_anomaly)
        return rep
