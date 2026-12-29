import numpy as np
import pandas as pd


# ==================== 1. 趋势类指标 (Trend) ====================

def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def wma(series: pd.Series, window: int) -> pd.Series:
    weights = np.arange(1, window + 1, dtype=float)
    return series.rolling(window=window).apply(
        lambda x: float(np.dot(x, weights) / weights.sum()), raw=True
    )


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = (dif - dea) * 2
    return pd.DataFrame({"macd_dif": dif, "macd_dea": dea, "macd_hist": hist}, index=close.index)


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """平均趋向指数 (ADX, +DI, -DI)，用于判断标的处于强趋势 (>25) 还是震荡 (<20)。"""
    high, low, close = df["High"], df["Low"], df["Close"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    atr_val = atr(df, period).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_val
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_val

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return pd.DataFrame({"adx": adx_val, "plus_di": plus_di, "minus_di": minus_di}, index=df.index)


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """超级趋势指标，输出趋势线及多空方向 (+1 多头, -1 空头)。"""
    hl2 = (df["High"] + df["Low"]) / 2.0
    atr_val = atr(df, period)
    upper_basic = hl2 + multiplier * atr_val
    lower_basic = hl2 - multiplier * atr_val

    n = len(df)
    final_upper = upper_basic.to_numpy(copy=True)
    final_lower = lower_basic.to_numpy(copy=True)
    close_arr = df["Close"].to_numpy()
    st_line = np.full(n, np.nan)
    direction = np.ones(n, dtype=int)

    for i in range(1, n):
        if np.isnan(final_upper[i - 1]):
            continue
        if final_upper[i] < final_upper[i - 1] or close_arr[i - 1] > final_upper[i - 1]:
            final_upper[i] = final_upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if final_lower[i] > final_lower[i - 1] or close_arr[i - 1] < final_lower[i - 1]:
            final_lower[i] = final_lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            if close_arr[i] < final_lower[i]:
                direction[i] = -1
                st_line[i] = final_upper[i]
            else:
                direction[i] = 1
                st_line[i] = final_lower[i]
        else:
            if close_arr[i] > final_upper[i]:
                direction[i] = 1
                st_line[i] = final_lower[i]
            else:
                direction[i] = -1
                st_line[i] = final_upper[i]

    return pd.DataFrame(
        {"supertrend": st_line, "supertrend_dir": direction},
        index=df.index,
    )


# ==================== 2. 动量类指标 (Momentum) ====================

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def kdj(df: pd.DataFrame, n: int = 9, m1: int = 3, m2: int = 3) -> pd.DataFrame:
    low_n = df["Low"].rolling(window=n, min_periods=n).min()
    high_n = df["High"].rolling(window=n, min_periods=n).max()
    rsv = (df["Close"] - low_n) / (high_n - low_n).replace(0, np.nan) * 100
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return pd.DataFrame({"kdj_k": k, "kdj_d": d, "kdj_j": j}, index=df.index)


def cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    ma = tp.rolling(window=period, min_periods=period).mean()
    md = tp.rolling(window=period, min_periods=period).apply(
        lambda x: float(np.mean(np.abs(x - np.mean(x)))), raw=True
    )
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def roc(close: pd.Series, period: int = 12) -> pd.Series:
    return close.pct_change(periods=period) * 100


def williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_n = df["High"].rolling(window=period, min_periods=period).max()
    low_n = df["Low"].rolling(window=period, min_periods=period).min()
    return -100 * (high_n - df["Close"]) / (high_n - low_n).replace(0, np.nan)


# ==================== 3. 波动率类指标 (Volatility) ====================

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def bollinger_bands(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    mid = close.rolling(window=window, min_periods=window).mean()
    std = close.rolling(window=window, min_periods=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower) / mid.replace(0, np.nan)
    percent_b = (close - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {
            "bb_upper": upper,
            "bb_mid": mid,
            "bb_lower": lower,
            "bb_width": width,
            "bb_percent_b": percent_b,
        },
        index=close.index,
    )


def keltner_channel(df: pd.DataFrame, ema_period: int = 20, atr_period: int = 10, mult: float = 2.0) -> pd.DataFrame:
    mid = ema(df["Close"], ema_period)
    atr_val = atr(df, atr_period)
    return pd.DataFrame(
        {"kc_upper": mid + mult * atr_val, "kc_mid": mid, "kc_lower": mid - mult * atr_val},
        index=df.index,
    )


def historical_volatility(close: pd.Series, window: int = 20, trading_days: int = 252) -> pd.Series:
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window=window, min_periods=window).std() * np.sqrt(trading_days) * 100


# ==================== 4. 量价类指标 (Volume) ====================

def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def vwap(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """滚动成交量加权平均价 (Rolling VWAP)。"""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    pv = tp * df["Volume"]
    return pv.rolling(window=window, min_periods=window).sum() / df["Volume"].rolling(
        window=window, min_periods=window
    ).sum().replace(0, np.nan)


def volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """量比：当日成交量 / 过去 N 日均量。"""
    return volume / volume.rolling(window=window, min_periods=window).mean().replace(0, np.nan)


def enrich_full_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """一次性为 OHLCV DataFrame 附加全套常用技术指标（供选股器与分析器直接调用）。"""
    out = df.copy()
    close = out["Close"]

    for w in (5, 10, 20, 60, 120, 200):
        out[f"ma{w}"] = sma(close, w)
    out["ema20"] = ema(close, 20)

    out = pd.concat(
        [
            out,
            macd(close),
            adx(out),
            supertrend(out),
            kdj(out),
            bollinger_bands(close),
        ],
        axis=1,
    )
    out["rsi14"] = rsi(close, 14)
    out["cci20"] = cci(out, 20)
    out["roc20"] = roc(close, 20)
    out["atr14"] = atr(out, 14)
    out["atr_pct"] = out["atr14"] / close * 100
    out["hv20"] = historical_volatility(close, 20)
    out["obv"] = obv(out)
    out["vwap20"] = vwap(out, 20)
    out["vol_ratio20"] = volume_ratio(out["Volume"], 20)
    return out
