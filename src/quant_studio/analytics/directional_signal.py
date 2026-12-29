from dataclasses import dataclass
import logging
import numpy as np
import pandas as pd
import yfinance as yf

from quant_studio.config.markets import normalize_ticker

logger = logging.getLogger(__name__)

# 不同 K 线周期对应的合理拉取窗口（兼容 Yahoo Finance 分钟线限制）
INTERVAL_PERIOD_MAP = {
    "5m": "5d",
    "15m": "5d",
    "30m": "1mo",
    "1h": "1mo",
    "1d": "1y",
}


@dataclass
class DirectionalReport:
    ticker: str
    interval: str
    as_of_time: str
    last_price: float
    direction_score: float       # -100 (极强空头) ~ +100 (极强多头)
    action: str                  # 建议做多 / 偏多试仓 / 观望震荡 / 偏空对冲 / 建议做空
    flip_status: str             # 空转多确认 / 空转多预警 / 多转空确认 / 多转空预警 / 多头延续 / 空头延续 / 震荡无方向
    flip_trigger_price: float    # 触发空转多或多转空的精确临界价（Supertrend 轨道）
    dist_to_flip_pct: float      # 当前价距翻转临界价的百分比
    vwap: float | None
    rsi14: float
    adx14: float
    stop_loss: float
    take_profit_2r: float
    strategy_adjustment: str     # 准实时策略切换建议
    reasons: list[str]
    df: pd.DataFrame             # 附带计算好指标的 K 线，供前端画图


def _clean_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    needed = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    out = df[needed].dropna(subset=["Close"]).copy()
    return out


def _compute_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> tuple[pd.Series, pd.Series]:
    high, low, close = df["High"].astype(float), df["Low"].astype(float), df["Close"].astype(float)
    prev_c = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=1).mean()

    hl2 = (high + low) / 2.0
    upper_basic = (hl2 + mult * atr).to_numpy()
    lower_basic = (hl2 - mult * atr).to_numpy()
    c_arr = close.to_numpy()

    n = len(df)
    upper = upper_basic.copy()
    lower = lower_basic.copy()
    direction = np.ones(n, dtype=int)
    st_line = np.zeros(n, dtype=float)

    for i in range(1, n):
        upper[i] = upper_basic[i] if (upper_basic[i] < upper[i - 1] or c_arr[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = lower_basic[i] if (lower_basic[i] > lower[i - 1] or c_arr[i - 1] < lower[i - 1]) else lower[i - 1]

        if direction[i - 1] == 1:
            if c_arr[i] < lower[i]:
                direction[i] = -1
                st_line[i] = upper[i]
            else:
                direction[i] = 1
                st_line[i] = lower[i]
        else:
            if c_arr[i] > upper[i]:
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
    """检测近期价格与 RSI(14) 的顶/底背离（左侧空转多/多转空预警）。"""
    if len(close) < lookback + 5:
        return None
    recent_c = close.iloc[-lookback:]
    recent_r = rsi.iloc[-lookback:]
    mid = lookback // 2

    first_low_px, second_low_px = recent_c.iloc[:mid].min(), recent_c.iloc[mid:].min()
    first_low_rsi, second_low_rsi = recent_r.iloc[:mid].min(), recent_r.iloc[mid:].min()
    if second_low_px < first_low_px * 0.995 and second_low_rsi > first_low_rsi + 3.0 and recent_r.iloc[-1] < 45:
        return "BULL_DIV"

    first_high_px, second_high_px = recent_c.iloc[:mid].max(), recent_c.iloc[mid:].max()
    first_high_rsi, second_high_rsi = recent_r.iloc[:mid].max(), recent_r.iloc[mid:].max()
    if second_high_px > first_high_px * 1.005 and second_high_rsi < first_high_rsi - 3.0 and recent_r.iloc[-1] > 55:
        return "BEAR_DIV"

    return None


class DirectionalSignalEngine:
    """准实时多空方向判定、空转多/多转空状态机与动态调策引擎。"""

    def fetch_intraday(self, ticker: str, interval: str = "15m") -> pd.DataFrame:
        sym = normalize_ticker(ticker)
        period = INTERVAL_PERIOD_MAP.get(interval, "5d")
        raw = yf.download(
            sym,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        return _clean_yf_df(raw)

    def analyze(self, ticker: str, interval: str = "15m") -> DirectionalReport:
        sym = normalize_ticker(ticker)
        df = self.fetch_intraday(sym, interval=interval)
        if df.empty or len(df) < 35:
            raise ValueError(f"{sym} 在 {interval} 周期下有效 K 线不足（当前 {len(df)} 根），请切换至 30m / 1h / 1d。")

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

        df["st_dir"], df["st_line"] = _compute_supertrend(df, period=10, mult=3.0)
        df["adx14"] = _compute_adx(df, period=14)
        df["vwap"] = _compute_intraday_vwap(df) if interval != "1d" else np.nan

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

        # ---------------- 1. 多空方向综合打分 (-100 ~ +100) ----------------
        score = 0.0
        reasons: list[str] = []

        # 趋势结构 (±45)
        score += 20.0 if st_dir_now == 1 else -20.0
        score += 15.0 if last_px > last["ema20"] else -15.0
        score += 10.0 if last["ema20"] > last["ema60"] else -10.0

        # 动量与日内成本线 VWAP (±35)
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
                reasons.append(f"现价站上日内均价线 VWAP({vwap_now:.2f})")
            else:
                score -= 10.0
                reasons.append(f"现价受压于日内均价线 VWAP({vwap_now:.2f}) 下方")

        if 52 <= rsi_now <= 70:
            score += 10.0
        elif 30 <= rsi_now <= 48:
            score -= 10.0
        elif rsi_now > 78:
            score -= 5.0
            reasons.append(f"RSI({rsi_now:.1f}) 严重超买，防短线回踩")
        elif rsi_now < 22:
            score += 5.0
            reasons.append(f"RSI({rsi_now:.1f}) 严重超卖，防空头回补反弹")

        # 量能确认 (±20)
        vol_ma20 = float(df["Volume"].rolling(20, min_periods=1).mean().iloc[-1])
        vol_ratio = (float(last["Volume"]) / vol_ma20) if vol_ma20 > 0 else 1.0
        bar_up = last_px >= float(last["Open"])
        if vol_ratio >= 1.3:
            if bar_up:
                score += 15.0
                reasons.append(f"放量阳线（量比 {vol_ratio:.2f}x），买盘主动承接")
            else:
                score -= 15.0
                reasons.append(f"放量阴线（量比 {vol_ratio:.2f}x），抛压集中释放")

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

        # ---------------- 2. 空转多 / 多转空状态机 ----------------
        recent_dirs = df["st_dir"].iloc[-3:].tolist()
        macd_flip_up = prev["macd_hist"] <= 0 < last["macd_hist"]
        macd_flip_down = prev["macd_hist"] >= 0 > last["macd_hist"]
        ema_cross_up = prev["Close"] <= prev["ema20"] and last_px > last["ema20"]
        ema_cross_down = prev["Close"] >= prev["ema20"] and last_px < last["ema20"]
        div = _detect_divergence(close, df["rsi14"])

        if recent_dirs[-1] == 1 and (-1 in recent_dirs[:-1]):
            flip_status = "🔥 空转多确认（Supertrend 翻多）"
            reasons.insert(0, "右侧空转多触发：价格有效突破 Supertrend 上轨，空头趋势终结")
        elif recent_dirs[-1] == -1 and (1 in recent_dirs[:-1]):
            flip_status = "⚠️ 多转空确认（Supertrend 翻空）"
            reasons.insert(0, "右侧多转空触发：价格有效跌破 Supertrend 下轨，多头保护失效")
        elif st_dir_now == -1 and (div == "BULL_DIV" or (ema_cross_up and macd_flip_up)):
            flip_status = "🌱 空转多预警（底背离/站回EMA20）"
            reasons.insert(0, "左侧空转多预警：出现 RSI 底背离或放量收回 EMA20，若突破翻多临界价即确认反转")
        elif st_dir_now == 1 and (div == "BEAR_DIV" or (ema_cross_down and macd_flip_down)):
            flip_status = "🌩️ 多转空预警（顶背离/跌破EMA20）"
            reasons.insert(0, "左侧多转空预警：出现 RSI 顶背离或跌破 EMA20，建议收紧追踪止盈")
        elif st_dir_now == 1:
            flip_status = "📈 多头趋势延续"
        else:
            flip_status = "📉 空头趋势延续"

        dist_to_flip = round((st_line_now / last_px - 1.0) * 100.0, 2)

        # ---------------- 3. 止损目标与动态调策建议 ----------------
        if score >= 0:
            stop_loss = round(min(st_line_now, last_px - 2.0 * atr14), 2)
            risk = max(last_px - stop_loss, last_px * 0.01)
            take_profit = round(last_px + 2.0 * risk, 2)
        else:
            stop_loss = round(max(st_line_now, last_px + 2.0 * atr14), 2)
            risk = max(stop_loss - last_px, last_px * 0.01)
            take_profit = round(max(0.01, last_px - 2.0 * risk), 2)

        if "空转多确认" in flip_status:
            adj = "切入【右侧趋势做多】：回踩 EMA20 分批建仓，止损设于 Supertrend 下轨，关闭反手做空策略。"
        elif "多转空确认" in flip_status:
            adj = "切入【防御/做空对冲】：多头仓位立即止盈或减半；美股可融券/买 Put/反向 ETF，港股可买入南方两倍做空恒科(07552.HK)对冲。"
        elif adx_now < 18:
            adj = "当前 ADX < 18（无趋势震荡）：暂停海龟/均线突破策略，切换为【布林带/RSI(2) 区间高抛低吸】，严禁追涨杀跌。"
        elif score >= 45:
            adj = "维持【顺势趋势多头】：沿 EMA20/Supertrend 移动止盈，不轻易猜顶做空。"
        elif score <= -45:
            adj = "维持【空头压制模式】：禁止左侧盲目抄底，仅在反弹至 EMA20/VWAP 遇阻时轻仓顺势做空或保持现金。"
        else:
            adj = "维持【轻仓观察】：等待价格突破/跌破临界翻转价后再切换主策略。"

        return DirectionalReport(
            ticker=sym,
            interval=interval,
            as_of_time=df.index[-1].strftime("%Y-%m-%d %H:%M"),
            last_price=round(last_px, 2),
            direction_score=score,
            action=action,
            flip_status=flip_status,
            flip_trigger_price=round(st_line_now, 2),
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
