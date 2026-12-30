from dataclasses import dataclass
import logging
import time
import numpy as np
import pandas as pd
import yfinance as yf

from quant_studio.config.markets import normalize_ticker
from quant_studio.config.leveraged_etfs import get_leveraged_spec, reconcile_etf_with_underlying
from quant_studio.data.cn_free_feeds import fetch_realtime_quote, fetch_tencent_daily_ohlcv

try:
    from quant_studio.data.cache import MarketDataService
except Exception:
    MarketDataService = None  # type: ignore

try:
    from quant_studio.ops.health_monitor import ProviderHealthMonitor
except Exception:
    ProviderHealthMonitor = None  # type: ignore

logger = logging.getLogger(__name__)

INTERVAL_PERIOD_MAP = {
    "5m": "5d",
    "15m": "5d",
    "30m": "1mo",
    "1h": "1mo",
    "1d": "2y",
}

_YF_COOLDOWN_SEC = 300.0
_YF_COOLDOWN_UNTIL = 0.0


@dataclass
class DirectionalReport:
    ticker: str
    interval: str
    as_of_time: str
    last_price: float
    direction_score: float       # -100 (极强空头) ~ +100 (极强多头)
    action: str                  # 建议做多 / 偏多试仓 / 观望震荡 / 偏空对冲 / 建议做空
    flip_status: str             # 空转多确认 / 空转多预警 / 多转空确认 / 多转空预警 / 多头延续 / 空头延续
    flip_trigger_price: float    # 含缓冲带的精确翻转临界价
    dist_to_flip_pct: float      # 当前价距翻转临界价的百分比
    vwap: float | None
    rsi14: float
    adx14: float
    stop_loss: float
    take_profit_2r: float
    strategy_adjustment: str
    reasons: list[str]
    df: pd.DataFrame


def _record_health(provider: str, *, ok: bool, latency_ms: float = 0.0, degraded: bool = False, error: str = "") -> None:
    if ProviderHealthMonitor is None:
        return
    try:
        ProviderHealthMonitor.record(
            provider,
            ok=ok,
            latency_ms=latency_ms,
            degraded=degraded,
            error=error,
        )
    except Exception:
        pass


def _clean_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    needed = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    cleaned = df[needed].dropna(subset=["Close"]).copy()
    if "Volume" not in cleaned.columns:
        cleaned["Volume"] = 0.0
    if "Open" not in cleaned.columns:
        cleaned["Open"] = cleaned["Close"]
    if "High" not in cleaned.columns:
        cleaned["High"] = cleaned["Close"]
    if "Low" not in cleaned.columns:
        cleaned["Low"] = cleaned["Close"]
    return cleaned


def _compute_supertrend(
    df: pd.DataFrame,
    period: int = 10,
    mult: float = 3.0,
    buffer_atr: float = 0.25,
) -> tuple[pd.Series, pd.Series]:
    """带 ATR 死区缓冲与 2 棒确认的 Supertrend，显著降低横盘贴轨假翻转。"""
    high, low, close = df["High"].astype(float), df["Low"].astype(float), df["Close"].astype(float)
    prev_c = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=1).mean().to_numpy()

    hl2 = ((high + low) / 2.0).to_numpy()
    upper_basic = hl2 + mult * atr
    lower_basic = hl2 - mult * atr
    c_arr = close.to_numpy()

    n = len(df)
    upper = upper_basic.copy()
    lower = lower_basic.copy()
    direction = np.ones(n, dtype=int)
    st_line = np.zeros(n, dtype=float)

    for i in range(1, n):
        upper[i] = upper_basic[i] if (upper_basic[i] < upper[i - 1] or c_arr[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = lower_basic[i] if (lower_basic[i] > lower[i - 1] or c_arr[i - 1] < lower[i - 1]) else lower[i - 1]
        buf = buffer_atr * atr[i]

        if direction[i - 1] == 1:
            strong_break = c_arr[i] < (lower[i] - buf)
            two_bar_confirm = (c_arr[i] < lower[i]) and (c_arr[i - 1] < lower[i - 1])
            if strong_break or two_bar_confirm:
                direction[i] = -1
                st_line[i] = upper[i]
            else:
                direction[i] = 1
                st_line[i] = lower[i]
        else:
            strong_break = c_arr[i] > (upper[i] + buf)
            two_bar_confirm = (c_arr[i] > upper[i]) and (c_arr[i - 1] > upper[i - 1])
            if strong_break or two_bar_confirm:
                direction[i] = 1
                st_line[i] = lower[i]
            else:
                direction[i] = -1
                st_line[i] = upper[i]

    st_line[0] = lower[0]
    return pd.Series(direction, index=df.index), pd.Series(st_line, index=df.index)


def _compute_intraday_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].fillna(0.0).clip(lower=0.0)
    dates = df.index.date
    pv_cum = (tp * vol).groupby(dates).cumsum()
    v_cum = vol.groupby(dates).cumsum().replace(0, np.nan)
    return pv_cum / v_cum


def _compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"].astype(float), df["Low"].astype(float), df["Close"].astype(float)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=1).mean().replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).rolling(period, min_periods=1).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).rolling(period, min_periods=1).mean() / atr
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    return dx.rolling(period, min_periods=1).mean()


def _detect_divergence(close: pd.Series, rsi: pd.Series, lookback: int = 20) -> str | None:
    if len(close) < lookback + 5:
        return None
    recent_c = close.iloc[-lookback:]
    recent_r = rsi.iloc[-lookback:]
    mid = lookback // 2

    if (
        recent_c.iloc[mid:].min() < recent_c.iloc[:mid].min() * 0.995
        and recent_r.iloc[mid:].min() > recent_r.iloc[:mid].min() + 3.0
        and recent_r.iloc[-1] < 45
    ):
        return "BULL_DIV"

    if (
        recent_c.iloc[mid:].max() > recent_c.iloc[:mid].max() * 1.005
        and recent_r.iloc[mid:].max() < recent_r.iloc[:mid].max() - 3.0
        and recent_r.iloc[-1] > 55
    ):
        return "BEAR_DIV"

    return None


class DirectionalSignalEngine:
    """准实时多空方向判定、防打脸翻转状态机与动态调策引擎。"""

    def fetch_intraday(self, ticker: str, interval: str = "15m") -> pd.DataFrame:
        global _YF_COOLDOWN_UNTIL
        sym = normalize_ticker(ticker)
        period = INTERVAL_PERIOD_MAP.get(interval, "5d")
        now = time.time()

        if now >= _YF_COOLDOWN_UNTIL:
            t0 = time.perf_counter()
            try:
                raw = yf.download(
                    sym,
                    period=period,
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                cleaned = _clean_yf_df(raw)
                if not cleaned.empty:
                    _record_health("yfinance", ok=True, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    return cleaned
            except Exception as exc:
                err_s = str(exc)
                if "401" in err_s or "429" in err_s or "Invalid Crumb" in err_s:
                    _YF_COOLDOWN_UNTIL = time.time() + _YF_COOLDOWN_SEC
                _record_health(
                    "yfinance",
                    ok=False,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    degraded=True,
                    error=err_s,
                )
                logger.warning("yfinance %s (%s) failed: %s", sym, interval, exc)

        # 第一备源：腾讯财经前复权日线 + 腾讯/新浪实时最新价补丁
        if interval == "1d":
            try:
                tx_df = fetch_tencent_daily_ohlcv(sym, count=320)
                cleaned_tx = _clean_yf_df(tx_df)
                if not cleaned_tx.empty:
                    rt = fetch_realtime_quote(sym)
                    if rt and float(rt.get("price", 0.0)) > 0:
                        rt_px = float(rt["price"])
                        cleaned_tx.iloc[-1, cleaned_tx.columns.get_loc("Close")] = rt_px
                        cleaned_tx.iloc[-1, cleaned_tx.columns.get_loc("High")] = max(
                            float(cleaned_tx.iloc[-1]["High"]), rt_px
                        )
                        cleaned_tx.iloc[-1, cleaned_tx.columns.get_loc("Low")] = min(
                            float(cleaned_tx.iloc[-1]["Low"]), rt_px
                        )
                    return cleaned_tx
            except Exception as tx_exc:
                logger.warning("Tencent daily fallback failed for %s: %s", sym, tx_exc)

        # 第二备源：走 MarketDataService（含 Stooq / 本地缓存）
        if MarketDataService is not None:
            t0 = time.perf_counter()
            try:
                svc = MarketDataService()
                if interval == "1d" and hasattr(svc, "get_daily"):
                    fb = svc.get_daily(sym, period=period)
                elif hasattr(svc, "get_history"):
                    fb = svc.get_history(sym, period=period, interval=interval)
                else:
                    fb = pd.DataFrame()
                cleaned_fb = _clean_yf_df(fb)
                if not cleaned_fb.empty:
                    _record_health(
                        "stooq",
                        ok=True,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        degraded=True,
                    )
                    return cleaned_fb
            except Exception as fb_exc:
                logger.warning("MarketDataService fallback failed for %s (%s): %s", sym, interval, fb_exc)

        return pd.DataFrame()

    def analyze(self, ticker: str, interval: str = "15m", _skip_proxy: bool = False) -> DirectionalReport:
        sym = normalize_ticker(ticker)
        used_interval = interval
        df = self.fetch_intraday(sym, interval=used_interval)
        fallback_note: str | None = None

        if (df.empty or len(df) < 35) and used_interval == "1d":
            for fb_iv in ("1h", "30m"):
                fb_df = self.fetch_intraday(sym, interval=fb_iv)
                if not fb_df.empty and len(fb_df) >= 35:
                    df = fb_df
                    fallback_note = f"1d 有效 K 线不足，已自动降级至 {fb_iv} 评估"
                    used_interval = fb_iv
                    break

        if df.empty or len(df) < 35:
            cur_len = 0 if df.empty else len(df)
            raise ValueError(
                f"{sym} 在 {used_interval} 周期下有效 K 线不足（当前 {cur_len} 根），请切换至 30m / 1h。"
            )

        df = df.copy()
        close = df["Close"].astype(float)
        df["ema20"] = close.ewm(span=20, adjust=False).mean()
        df["ema60"] = close.ewm(span=60, adjust=False).mean()

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        macd_sig = macd.ewm(span=9, adjust=False).mean()
        df["macd_hist"] = macd - macd_sig

        delta = close.diff()
        gain = delta.clip(lower=0.0).rolling(14, min_periods=1).mean()
        loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=1).mean().replace(0, np.nan)
        df["rsi14"] = (100.0 - 100.0 / (1.0 + gain / loss)).fillna(50.0)

        df["st_dir"], df["st_line"] = _compute_supertrend(df, period=10, mult=3.0, buffer_atr=0.25)
        df["adx14"] = _compute_adx(df, period=14)
        df["vwap"] = _compute_intraday_vwap(df) if used_interval != "1d" else np.nan

        tr = pd.concat(
            [(df["High"] - df["Low"]), (df["High"] - close.shift(1)).abs(), (df["Low"] - close.shift(1)).abs()],
            axis=1,
        ).max(axis=1)
        atr14 = float(tr.rolling(14, min_periods=1).mean().iloc[-1])

        last = df.iloc[-1]
        prev = df.iloc[-2]
        last_px = float(last["Close"])
        st_dir_now = int(last["st_dir"])
        st_line_now = float(last["st_line"])
        rsi_now = float(last["rsi14"])
        adx_now = float(last["adx14"])
        vwap_now = float(last["vwap"]) if pd.notna(last["vwap"]) else None

        score = 0.0
        reasons: list[str] = []
        if fallback_note:
            reasons.append(fallback_note)

        score += 20.0 if st_dir_now == 1 else -20.0
        score += 15.0 if last_px > last["ema20"] else -15.0
        score += 10.0 if last["ema20"] > last["ema60"] else -10.0

        if last["macd_hist"] > 0 and last["macd_hist"] > prev["macd_hist"]:
            score += 15.0
            reasons.append("MACD 红柱放大（多头动量增强）")
        elif last["macd_hist"] < 0 and last["macd_hist"] < prev["macd_hist"]:
            score -= 15.0
            reasons.append("MACD 绿柱放大（空头动量增强）")
        elif last["macd_hist"] > 0:
            score += 6.0
        else:
            score -= 6.0

        if vwap_now is not None:
            if last_px > vwap_now:
                score += 10.0
                reasons.append(f"站上日内 VWAP({vwap_now:.2f})")
            else:
                score -= 10.0
                reasons.append(f"受压于日内 VWAP({vwap_now:.2f}) 下方")

        if 52 <= rsi_now <= 70:
            score += 10.0
        elif 30 <= rsi_now <= 48:
            score -= 10.0
        elif rsi_now > 78:
            score -= 5.0
            reasons.append(f"RSI({rsi_now:.1f}) 超买，防回踩")
        elif rsi_now < 22:
            score += 5.0
            reasons.append(f"RSI({rsi_now:.1f}) 超卖，防空头回补")

        vol_ma20 = float(df["Volume"].rolling(20, min_periods=1).mean().iloc[-1])
        vol_ratio = (float(last["Volume"]) / vol_ma20) if vol_ma20 > 0 else 1.0
        if vol_ratio >= 1.3:
            if last_px >= float(last["Open"]):
                score += 15.0
                reasons.append(f"放量阳线（量比 {vol_ratio:.2f}x）")
            else:
                score -= 15.0
                reasons.append(f"放量阴线（量比 {vol_ratio:.2f}x）")

        if adx_now < 18:
            score *= 0.72
            reasons.append(f"ADX={adx_now:.1f}<18 处于无趋势震荡，方向分已衰减")

        score = round(float(np.clip(score, -100.0, 100.0)), 1)

        if score >= 45:
            action = "🟢 建议做多 (Long)"
        elif score >= 20:
            action = "🟩 偏多试仓 (Mild Long)"
        elif score <= -45:
            action = "🔴 建议做空/对冲 (Short)"
        elif score <= -20:
            action = "🟧 偏空减仓 (Mild Short)"
        else:
            action = "⚪ 震荡观望 (Neutral)"

        recent_dirs = df["st_dir"].iloc[-3:].tolist()
        macd_flip_up = prev["macd_hist"] <= 0 < last["macd_hist"]
        macd_flip_down = prev["macd_hist"] >= 0 > last["macd_hist"]
        ema_cross_up = prev["Close"] <= prev["ema20"] and last_px > last["ema20"]
        ema_cross_down = prev["Close"] >= prev["ema20"] and last_px < last["ema20"]
        div = _detect_divergence(close, df["rsi14"])

        if recent_dirs[-1] == 1 and (-1 in recent_dirs[:-1]):
            flip_status = "🔥 空转多确认（穿透缓冲轨）"
            reasons.insert(0, "右侧空转多确认：有效突破 Supertrend+0.25ATR 缓冲轨")
        elif recent_dirs[-1] == -1 and (1 in recent_dirs[:-1]):
            flip_status = "⚠️ 多转空确认（跌破缓冲轨）"
            reasons.insert(0, "右侧多转空确认：有效跌破 Supertrend-0.25ATR 缓冲轨")
        elif st_dir_now == -1 and (div == "BULL_DIV" or (ema_cross_up and macd_flip_up)):
            flip_status = "🌱 空转多预警（底背离/站回EMA20）"
            reasons.insert(0, "左侧空转多预警：关注是否突破翻多临界价")
        elif st_dir_now == 1 and (div == "BEAR_DIV" or (ema_cross_down and macd_flip_down)):
            flip_status = "🌩️ 多转空预警（顶背离/跌破EMA20）"
            reasons.insert(0, "左侧多转空预警：建议收紧移动止盈")
        elif st_dir_now == 1:
            flip_status = "📈 多头趋势延续"
        else:
            flip_status = "📉 空头趋势延续"

        trigger_px = (st_line_now - 0.25 * atr14) if st_dir_now == 1 else (st_line_now + 0.25 * atr14)
        trigger_px = max(0.01, trigger_px)
        dist_to_flip = round((trigger_px / last_px - 1.0) * 100.0, 2)

        if score >= 0:
            stop_loss = round(min(st_line_now, last_px - 2.0 * atr14), 2)
            risk = max(last_px - stop_loss, last_px * 0.01)
            take_profit = round(last_px + 2.0 * risk, 2)
        else:
            stop_loss = round(max(st_line_now, last_px + 2.0 * atr14), 2)
            risk = max(stop_loss - last_px, last_px * 0.01)
            take_profit = round(max(0.01, last_px - 2.0 * risk), 2)

        if "空转多确认" in flip_status:
            adj = "切入【右侧趋势做多】：回踩 EMA20 分批建仓，止损设于 Supertrend 下轨。"
        elif "多转空确认" in flip_status:
            adj = "切入【防御/对冲模式】：多头止盈减仓；美股可买 Put/反向 ETF，港股可用 07552.HK 对冲。"
        elif adx_now < 18:
            adj = "ADX < 18 无趋势震荡：暂停突破追单，切换为【布林带/RSI(2) 区间高抛低吸】。"
        elif score >= 45:
            adj = "维持【顺势趋势多头】：沿 EMA20/Supertrend 移动止盈。"
        elif score <= -45:
            adj = "维持【空头压制模式】：禁止左侧盲目抄底，仅反弹遇阻轻仓对冲或持币。"
        else:
            adj = "维持【轻仓观察】：等待有效突破临界翻转价后再切换主策略。"

        report = DirectionalReport(
            ticker=sym,
            interval=used_interval,
            as_of_time=df.index[-1].strftime("%Y-%m-%d %H:%M"),
            last_price=round(last_px, 2),
            direction_score=score,
            action=action,
            flip_status=flip_status,
            flip_trigger_price=round(trigger_px, 2),
            dist_to_flip_pct=dist_to_flip,
            vwap=round(vwap_now, 2) if vwap_now is not None else None,
            rsi14=round(rsi_now, 1),
            adx14=round(adx_now, 1),
            stop_loss=stop_loss,
            take_profit_2r=take_profit,
            strategy_adjustment=adj,
            reasons=reasons[:5],
            df=df,
        )

        # 杠杆/反向 ETF 底层标的校准（如 SOXL/SOXS -> SOXX），消除多空逻辑打架
        if not _skip_proxy:
            spec = get_leveraged_spec(sym)
            if spec is not None:
                try:
                    proxy_rep = self.analyze(spec.underlying, interval=used_interval, _skip_proxy=True)
                    report = reconcile_etf_with_underlying(report, proxy_rep, spec)
                except Exception as exc:
                    logger.warning("Underlying proxy %s calibration skipped: %s", spec.underlying, exc)

        return report
