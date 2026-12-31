from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
from typing import Any
import zlib

import numpy as np
import pandas as pd

from quant_studio.config.markets import normalize_ticker

logger = logging.getLogger(__name__)

# 双边真实交易摩擦（佣金 + 印花税 + 滑点）
COST_US_ROUNDTRIP = 0.0010   # 美股往返 0.10%
COST_HK_ROUNDTRIP = 0.0040   # 港股往返 0.40%


@dataclass(frozen=True)
class StrategyParamSet:
    horizon: str                       # "short_term" | "mid_long_term"
    entry_score_min: float             # 入场融合/方向分下限
    stop_atr_mult: float               # 初始止损 ATR 倍数
    tp1_r_mult: float                  # 第一止盈 R 倍数
    max_hold_days: int                 # 时间止损（最长持仓交易日）
    use_market_gate: bool = True       # 大盘弱势空仓门禁
    use_tiered_exit: bool = True       # True=含费保本+阶梯退出；False=静态2R退出
    require_adx_min: float = 15.0
    use_pullback_filter: bool = False  # True=禁止脉冲追高（要求回踩均线区间）
    max_ema20_dist_pct: float = 3.0    # 允许偏离 EMA20 的上限(%)
    max_entry_rsi: float = 64.0        # 允许入场 RSI 上限
    entry_score_max: float = 100.0     # 入场分数上限（如设为 45.0 过滤强多追高区）


@dataclass
class TradeRecord:
    ticker: str
    market: str
    signal_date: str
    entry_date: str
    exit_date: str
    entry_px: float
    exit_px: float
    hold_days: int
    gross_ret_pct: float
    net_ret_pct: float
    exit_reason: str


@dataclass
class BacktestMetrics:
    label: str
    total_trades: int
    signal_days: int
    trade_win_rate_pct: float
    signal_day_win_rate_pct: float
    avg_net_ret_pct: float
    profit_factor: float
    ann_return_pct: float
    max_drawdown_pct: float
    calmar_ratio: float
    avg_hold_days: float
    avg_exposure_pct: float
    h1_return_pct: float
    h2_return_pct: float


@dataclass
class HorizonValidationResult:
    horizon: str
    horizon_cn: str
    train_period: str
    oos_period: str
    selected_params: dict[str, Any]
    train_metrics: dict[str, Any]
    oos_metrics: dict[str, Any]
    ablation_gate_off: dict[str, Any]
    ablation_static_2r: dict[str, Any]
    ablation_pullback_only: dict[str, Any]
    ablation_no_pullback: dict[str, Any]
    ablation_score_capped_45: dict[str, Any]
    oos_by_market: dict[str, dict[str, Any]]
    governance_passed: bool
    governance_reasons: list[str] = field(default_factory=list)


def _strip_tz_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def _compute_point_in_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    纯历史逐日无前视特征计算（严格只用 <= t 日数据）。
    加强偏离 EMA20 的分级追高扣分并收紧 RSI 超买区间。
    """
    out = _strip_tz_index(df).copy()
    if "Close" not in out.columns:
        raise ValueError("行情数据缺少 Close 列")
    out = out.dropna(subset=["Close"])
    for col in ("Open", "High", "Low"):
        if col not in out.columns:
            out[col] = out["Close"]
        else:
            out[col] = out[col].fillna(out["Close"])
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    out = out[["Open", "High", "Low", "Close", "Volume"]].astype(float)

    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    open_ = out["Open"]
    vol = out["Volume"].fillna(0.0).clip(lower=0.0)

    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    out["ema60"] = close.ewm(span=60, adjust=False).mean()
    out["ma20"] = close.rolling(20, min_periods=5).mean()
    out["ma50"] = close.rolling(50, min_periods=10).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = macd - macd_sig

    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=1).mean().replace(0, np.nan)
    out["rsi14"] = (100.0 - 100.0 / (1.0 + gain / loss)).fillna(50.0)

    prev_c = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    out["atr14"] = tr.rolling(14, min_periods=1).mean().replace(0, np.nan).ffill().fillna(close * 0.02)

    # ADX(14)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).rolling(14, min_periods=1).mean() / out["atr14"]
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).rolling(14, min_periods=1).mean() / out["atr14"]
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    out["adx14"] = dx.rolling(14, min_periods=1).mean()

    # 带 0.25 ATR 缓冲的 Supertrend
    atr10 = tr.rolling(10, min_periods=1).mean().to_numpy()
    hl2 = ((high + low) / 2.0).to_numpy()
    u_basic = hl2 + 3.0 * atr10
    l_basic = hl2 - 3.0 * atr10
    c_arr = close.to_numpy()
    n = len(out)
    upper = u_basic.copy()
    lower = l_basic.copy()
    st_dir = np.ones(n, dtype=int)
    st_line = np.zeros(n, dtype=float)
    for i in range(1, n):
        upper[i] = u_basic[i] if (u_basic[i] < upper[i - 1] or c_arr[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = l_basic[i] if (l_basic[i] > lower[i - 1] or c_arr[i - 1] < lower[i - 1]) else lower[i - 1]
        buf = 0.25 * atr10[i]
        if st_dir[i - 1] == 1:
            if c_arr[i] < (lower[i] - buf) or (c_arr[i] < lower[i] and c_arr[i - 1] < lower[i - 1]):
                st_dir[i] = -1
                st_line[i] = upper[i]
            else:
                st_dir[i] = 1
                st_line[i] = lower[i]
        else:
            if c_arr[i] > (upper[i] + buf) or (c_arr[i] > upper[i] and c_arr[i - 1] > upper[i - 1]):
                st_dir[i] = 1
                st_line[i] = lower[i]
            else:
                st_dir[i] = -1
                st_line[i] = upper[i]
    st_line[0] = lower[0]
    out["st_dir"] = st_dir
    out["st_line"] = st_line

    # 量比、均线偏离与逐日综合方向分 (-100 ~ +100)
    vol_ma20 = vol.rolling(20, min_periods=1).mean().replace(0, np.nan)
    vol_ratio = (vol / vol_ma20).fillna(1.0)
    out["vol_ratio"] = vol_ratio
    dist_ema20 = (close / out["ema20"].replace(0, np.nan) - 1.0).fillna(0.0)
    out["dist_ema20_pct"] = (dist_ema20 * 100.0).round(2)

    score = pd.Series(0.0, index=out.index)
    score += np.where(out["st_dir"] == 1, 20.0, -20.0)
    score += np.where(close > out["ema20"], 15.0, -15.0)
    score += np.where(out["ema20"] > out["ema60"], 10.0, -10.0)

    macd_prev = out["macd_hist"].shift(1).fillna(0.0)
    score += np.where(
        (out["macd_hist"] > 0) & (out["macd_hist"] > macd_prev), 15.0,
        np.where(
            (out["macd_hist"] < 0) & (out["macd_hist"] < macd_prev), -15.0,
            np.where(out["macd_hist"] > 0, 6.0, -6.0),
        ),
    )

    rsi = out["rsi14"]
    score += np.where(
        (rsi >= 50) & (rsi <= 65), 10.0,
        np.where(
            (rsi >= 30) & (rsi <= 48), -10.0,
            np.where(
                rsi > 75, -15.0,
                np.where(rsi > 68, -6.0, np.where(rsi < 25, 6.0, 0.0)),
            ),
        ),
    )

    # 温和放量确认（仅在未明显偏离均线时加分，避免短周期放量脉冲追高/恐慌杀跌陷阱）
    not_extended = dist_ema20.abs() <= 0.04
    score += np.where(
        not_extended & (vol_ratio >= 1.3) & (close >= open_), 6.0,
        np.where(not_extended & (vol_ratio >= 1.3) & (close < open_), -6.0, 0.0),
    )

    # 对称分级均线偏离缓冲：
    # - 正向偏离 EMA20 > 3% / 5% / 8% 逐级扣分（防短期过热追高回撤）
    # - 负向偏离 EMA20 < -3% / -5% / -8% 逐级回补（防恐慌超卖打入极空后遭遇暴力反弹）
    score -= np.where(
        dist_ema20 > 0.08, 25.0,
        np.where(dist_ema20 > 0.05, 16.0, np.where(dist_ema20 > 0.03, 8.0, 0.0)),
    )
    score += np.where(
        dist_ema20 < -0.08, 22.0,
        np.where(dist_ema20 < -0.05, 14.0, np.where(dist_ema20 < -0.03, 7.0, 0.0)),
    )

    # 无趋势震荡衰减
    score = np.where(out["adx14"] < 18.0, score * 0.72, score)
    out["signal_score"] = np.clip(score, -100.0, 100.0).round(1)

    # 中长期动量分：引入 Jegadeesh-Titman Skip-5d 思想，剔除最近 5 日短期反转噪声，
    # 改由 60日/120日跳过近5日动量 + MA50/MA200 趋势结构驱动，降低与短周期噪声的共线性
    out["ma200"] = close.rolling(200, min_periods=50).mean()
    ret_60_skip5 = (close.shift(5) / close.shift(65).replace(0, np.nan) - 1.0).fillna(0.0)
    ret_120_skip5 = (close.shift(5) / close.shift(125).replace(0, np.nan) - 1.0).fillna(0.0)
    vol20_ann = (close.pct_change().rolling(20, min_periods=5).std() * np.sqrt(252.0)).replace(0, np.nan).fillna(0.30)
    # 风险调整中期动量（约 -1 ~ +1）
    mom_60_z = np.clip(ret_60_skip5 / np.maximum(vol20_ann * np.sqrt(60.0 / 252.0), 0.05), -2.5, 2.5) / 2.5
    mom_120_z = np.clip(ret_120_skip5 / np.maximum(vol20_ann * np.sqrt(120.0 / 252.0), 0.08), -2.5, 2.5) / 2.5

    ml_struct = np.where(
        (close > out["ma50"]) & (out["ma50"] > out["ma200"]), 18.0,
        np.where((close < out["ma50"]) & (out["ma50"] < out["ma200"]), -18.0, 0.0),
    )
    ml_core = 0.45 * out["signal_score"] + 25.0 * mom_60_z + 20.0 * mom_120_z + ml_struct
    out["mid_long_score"] = np.clip(ml_core, -100.0, 100.0).round(1)

    return out


def _build_market_gates(
    feature_map: dict[str, pd.DataFrame],
    bench_map: dict[str, pd.DataFrame],
) -> dict[str, pd.Series]:
    """
    构建美股与港股大盘强弱开关（无前视，严格基于 T 日收盘判定，用于 T+1 开仓过滤）：
    - 短期门禁：基准 > MA20 且 池内上涨家数 5 日均值 >= 50%
    - 中长期门禁：基准 > MA50 且 池内上涨家数 5 日均值 >= 45%
    """
    gates: dict[str, pd.Series] = {}

    for mkt, bm_sym in [("US", "SPY"), ("HK", "^HSI")]:
        mkt_dfs = [df for tk, df in feature_map.items() if (tk.endswith(".HK") == (mkt == "HK"))]
        if mkt_dfs:
            up_df = pd.concat([(d["Close"].pct_change() > 0).astype(float) for d in mkt_dfs], axis=1)
            adv_ratio_5d = up_df.mean(axis=1).rolling(5, min_periods=1).mean()
        else:
            adv_ratio_5d = pd.Series(dtype=float)

        bm_df = bench_map.get(bm_sym)
        if bm_df is not None and not bm_df.empty:
            bm = _strip_tz_index(bm_df)["Close"].astype(float)
            bm_above_20 = bm > bm.rolling(20, min_periods=5).mean()
            bm_above_50 = bm > bm.rolling(50, min_periods=10).mean()
            if not adv_ratio_5d.empty:
                adv_aligned = adv_ratio_5d.reindex(bm.index).ffill().fillna(0.5)
                gates[f"{mkt}_short_term"] = bm_above_20 & (adv_aligned >= 0.50)
                gates[f"{mkt}_mid_long_term"] = bm_above_50 & (adv_aligned >= 0.45)
            else:
                gates[f"{mkt}_short_term"] = bm_above_20
                gates[f"{mkt}_mid_long_term"] = bm_above_50
        elif not adv_ratio_5d.empty:
            gates[f"{mkt}_short_term"] = adv_ratio_5d >= 0.50
            gates[f"{mkt}_mid_long_term"] = adv_ratio_5d >= 0.45
        else:
            gates[f"{mkt}_short_term"] = pd.Series(dtype=bool)
            gates[f"{mkt}_mid_long_term"] = pd.Series(dtype=bool)

    return gates


def simulate_portfolio_trades(
    feature_map: dict[str, pd.DataFrame],
    gates: dict[str, pd.Series],
    params: StrategyParamSet,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    *,
    max_concurrent_positions: int = 6,
) -> tuple[list[TradeRecord], BacktestMetrics]:
    """
    严格 T+1 开盘成交模拟：
    1. 支持入场分数区间 [entry_score_min, entry_score_max]（过滤强多过热追高区）；
    2. 含费保本位：entry_px * (1 + cost_rt + 0.001)，覆盖美股 0.10% / 港股 0.40% 往返摩擦；
    3. 同根 K 线优先判定止损（悲观撮合），收盘达 +1R 后才上移保本位供次日生效；
    4. 中长期轨道 EMA20 退出增加 8 个交易日冷却期，避免入场初期正常回踩被洗出；
    5. 组合层采用原子抢槽 + 逐日真实收盘盯市，返回实际入槽成交的交易列表与组合指标。
    """
    score_col = "signal_score" if params.horizon == "short_term" else "mid_long_score"
    min_bars_before_trend_exit = 2 if params.horizon == "short_term" else 8
    raw_trades: list[TradeRecord] = []

    all_dates = sorted(
        {
            d
            for df in feature_map.values()
            for d in df.index
            if start_date <= d <= end_date
        }
    )
    if len(all_dates) < 20:
        empty_m = BacktestMetrics(
            label=params.horizon, total_trades=0, signal_days=0,
            trade_win_rate_pct=0.0, signal_day_win_rate_pct=0.0,
            avg_net_ret_pct=0.0, profit_factor=0.0, ann_return_pct=0.0,
            max_drawdown_pct=0.0, calmar_ratio=0.0, avg_hold_days=0.0,
            avg_exposure_pct=0.0, h1_return_pct=0.0, h2_return_pct=0.0,
        )
        return [], empty_m

    for tk, df in feature_map.items():
        mkt = "HK" if tk.endswith(".HK") else "US"
        cost_rt = COST_HK_ROUNDTRIP if mkt == "HK" else COST_US_ROUNDTRIP
        be_level_mult = 1.0 + cost_rt + 0.001
        gate_s = gates.get(f"{mkt}_{params.horizon}", pd.Series(dtype=bool))

        sub = df[(df.index >= start_date - pd.Timedelta(days=10)) & (df.index <= end_date)]
        if len(sub) < 15:
            continue

        idx_list = sub.index.tolist()
        i = 0
        while i < len(idx_list) - 2:
            dt = idx_list[i]
            if dt < start_date:
                i += 1
                continue

            row = sub.iloc[i]
            sc = float(row[score_col])
            adx = float(row["adx14"])

            gate_ok = True
            if params.use_market_gate and not gate_s.empty:
                g_val = gate_s.asof(dt) if dt >= gate_s.index[0] else False
                gate_ok = bool(g_val) if pd.notna(g_val) else False

            pullback_ok = True
            if params.use_pullback_filter:
                dist_pct = float(row.get("dist_ema20_pct", 0.0))
                rsi_val = float(row["rsi14"])
                pullback_ok = (-2.5 <= dist_pct <= params.max_ema20_dist_pct) and (rsi_val <= params.max_entry_rsi)

            if (
                gate_ok
                and pullback_ok
                and (params.entry_score_min <= sc <= params.entry_score_max)
                and adx >= params.require_adx_min
            ):
                entry_idx = i + 1
                entry_dt = idx_list[entry_idx]
                entry_px = float(sub.iloc[entry_idx]["Open"])
                if not np.isfinite(entry_px) or entry_px <= 0:
                    i += 1
                    continue

                atr = max(float(row["atr14"]), entry_px * 0.01)
                init_sl = max(0.01, entry_px - params.stop_atr_mult * atr)
                risk_r = max(entry_px - init_sl, entry_px * 0.015)
                be_trigger = entry_px + 1.0 * risk_r
                tp1_px = entry_px + params.tp1_r_mult * risk_r
                tp_static_2r = entry_px + 2.0 * risk_r

                cur_sl = init_sl
                be_level = entry_px * be_level_mult
                half_taken = False
                realized_half_ret = 0.0
                exit_idx = min(len(idx_list) - 1, entry_idx + params.max_hold_days)
                exit_px = float(sub.iloc[exit_idx]["Close"])
                exit_reason = "time_stop"

                for j in range(entry_idx, min(len(idx_list), entry_idx + params.max_hold_days + 1)):
                    bar = sub.iloc[j]
                    b_open = float(bar["Open"])
                    b_high = float(bar["High"])
                    b_low = float(bar["Low"])
                    b_close = float(bar["Close"])
                    if not np.isfinite(b_open + b_high + b_low + b_close):
                        continue

                    # 1. 同根 K 线优先判定止损（跳空低开按 Open 成交）
                    if b_low <= cur_sl:
                        exit_idx = j
                        exit_px = min(b_open, cur_sl)
                        exit_reason = "breakeven_stop" if (cur_sl >= entry_px) else "stop_loss"
                        break

                    # 2. 静态 2R 退出模式
                    if not params.use_tiered_exit:
                        if b_high >= tp_static_2r:
                            exit_idx = j
                            exit_px = max(b_open, tp_static_2r)
                            exit_reason = "static_2r_tp"
                            break
                    else:
                        # 阶梯退出：先检查 TP1，再检查趋势破位，最后收盘后上移次日生效的含费保本位
                        if (not half_taken) and b_high >= tp1_px:
                            half_taken = True
                            tp1_fill = max(b_open, tp1_px)
                            realized_half_ret = tp1_fill / entry_px - 1.0
                            cur_sl = max(cur_sl, entry_px * (be_level_mult + 0.002))

                        held = j - entry_idx
                        if held >= min_bars_before_trend_exit and b_close < float(bar["ema20"]) and float(bar[score_col]) < 10.0:
                            if j + 1 < len(idx_list):
                                exit_idx = j + 1
                                exit_px = float(sub.iloc[exit_idx]["Open"])
                            else:
                                exit_idx = j
                                exit_px = b_close
                            exit_reason = "ema20_trend_exit"
                            break

                        # 当根最高价达 +1R 时，收盘后上移含费保本位供次日生效
                        if b_high >= be_trigger and cur_sl < be_level:
                            cur_sl = be_level

                    # 3. 时间止损到期
                    if j == entry_idx + params.max_hold_days:
                        exit_idx = j
                        exit_px = b_close
                        exit_reason = "time_stop"
                        break

                rem_ret = exit_px / entry_px - 1.0
                gross_ret = (0.5 * realized_half_ret + 0.5 * rem_ret) if half_taken else rem_ret
                net_ret = gross_ret - cost_rt

                raw_trades.append(
                    TradeRecord(
                        ticker=tk,
                        market=mkt,
                        signal_date=dt.strftime("%Y-%m-%d"),
                        entry_date=entry_dt.strftime("%Y-%m-%d"),
                        exit_date=idx_list[exit_idx].strftime("%Y-%m-%d"),
                        entry_px=round(entry_px, 4),
                        exit_px=round(exit_px, 4),
                        hold_days=max(1, exit_idx - entry_idx),
                        gross_ret_pct=round(gross_ret * 100.0, 3),
                        net_ret_pct=round(net_ret * 100.0, 3),
                        exit_reason=exit_reason,
                    )
                )
                i = exit_idx + 1
            else:
                i += 1

    exec_trades, metrics = _aggregate_trade_metrics(
        raw_trades,
        all_dates=all_dates,
        label=params.horizon,
        max_slots=max_concurrent_positions,
        feature_map=feature_map,
    )
    return exec_trades, metrics


def _aggregate_trade_metrics(
    trades: list[TradeRecord],
    *,
    all_dates: list[pd.Timestamp],
    label: str,
    max_slots: int = 6,
    feature_map: dict[str, pd.DataFrame] | None = None,
) -> tuple[list[TradeRecord], BacktestMetrics]:
    """
    真实组合净值合成（修复旧版槽位偏误与收益均摊失真）：
    1. 原子抢槽：在 entry_date 判定可用槽位，未满则整笔成交、满槽则整笔跳过；
    2. 公平确定性排队：同一开仓日用 zlib.crc32 散列排队（消除 0xxx.HK 字母序霸占槽位）；
    3. 逐日真实盯市：按每日真实 Close 计算组合日收益与最大回撤，离场日精准对齐真实净收益。
    """
    empty_m = BacktestMetrics(
        label=label, total_trades=0, signal_days=0,
        trade_win_rate_pct=0.0, signal_day_win_rate_pct=0.0,
        avg_net_ret_pct=0.0, profit_factor=0.0, ann_return_pct=0.0,
        max_drawdown_pct=0.0, calmar_ratio=0.0, avg_hold_days=0.0,
        avg_exposure_pct=0.0, h1_return_pct=0.0, h2_return_pct=0.0,
    )
    if not trades or not all_dates:
        return [], empty_m

    date_index = pd.DatetimeIndex(all_dates)
    date_strs = [d.strftime("%Y-%m-%d") for d in all_dates]
    n_days = len(date_strs)
    slots = max(int(max_slots), 1)

    # 按 (entry_date, 确定性散列) 排序，彻底消除 0xxx.HK 按字母序长期霸占槽位
    ordered = sorted(
        trades,
        key=lambda x: (x.entry_date, zlib.crc32(f"{x.entry_date}:{x.ticker}".encode("utf-8"))),
    )

    # 1. 原子槽位分配（按 entry_date 递增处理，确保整个持仓期 active_counts 均 <= slots）
    active_counts = np.zeros(n_days, dtype=int)
    accepted: list[tuple[TradeRecord, int, int]] = []
    for t in ordered:
        s_idx = bisect_left(date_strs, t.entry_date)
        e_idx = bisect_right(date_strs, t.exit_date)
        if s_idx >= e_idx or s_idx >= n_days:
            continue
        if active_counts[s_idx] < slots:
            active_counts[s_idx:e_idx] += 1
            accepted.append((t, s_idx, e_idx))

    if not accepted:
        return [], empty_m

    # 2. 基于实际入槽成交的交易计算单笔统计，保证与组合净值 100% 同口径
    exec_trades = [x[0] for x in accepted]
    rets = np.array([t.net_ret_pct / 100.0 for t in exec_trades], dtype=float)
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    trade_wr = float(len(wins) / len(rets) * 100.0)
    avg_net = float(rets.mean() * 100.0)
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 1e-9 else (3.0 if len(wins) > 0 else 0.0)

    day_groups: dict[str, list[float]] = {}
    for t in exec_trades:
        day_groups.setdefault(t.signal_date, []).append(t.net_ret_pct)
    sig_days = len(day_groups)
    sig_day_wins = sum(1 for vals in day_groups.values() if float(np.mean(vals)) > 0)
    sig_day_wr = float(sig_day_wins / max(sig_days, 1) * 100.0)

    # 预对齐入槽标的的收盘价数组（加速逐日盯市计算）
    aligned_closes: dict[str, np.ndarray] = {}
    if feature_map:
        needed_tickers = {t.ticker for t in exec_trades}
        for tk in needed_tickers:
            df_tk = feature_map.get(tk)
            if df_tk is not None and not df_tk.empty:
                aligned_closes[tk] = df_tk["Close"].reindex(date_index).ffill().to_numpy(dtype=float)

    # 3. 逐日真实盯市合成组合日收益（含 TP1 锁利与摩擦成本的精确离场对齐）
    pnl_arr = np.zeros(n_days, dtype=float)
    for t, s_idx, e_idx in accepted:
        true_factor = max(1e-6, 1.0 + t.net_ret_pct / 100.0)
        close_arr = aligned_closes.get(t.ticker)
        if close_arr is not None and (e_idx - s_idx) >= 2:
            prev_px = t.entry_px
            cum_factor = 1.0
            for k in range(s_idx, e_idx - 1):
                cur_px = float(close_arr[k])
                if not np.isfinite(cur_px) or cur_px <= 0:
                    cur_px = prev_px
                day_r = cur_px / max(prev_px, 1e-6) - 1.0
                pnl_arr[k] += day_r / slots
                cum_factor *= (1.0 + day_r)
                prev_px = cur_px
            # 离场日精确对齐整笔真实净收益（包含 TP1 半仓锁利与双边扣费）
            last_day_r = true_factor / max(cum_factor, 1e-6) - 1.0
            pnl_arr[e_idx - 1] += last_day_r / slots
        else:
            # 1 日短单或无明细行情时，在离场日直接确认真实净损益
            pnl_arr[e_idx - 1] += (t.net_ret_pct / 100.0) / slots

    nav = pd.Series(np.cumprod(np.maximum(1.0 + pnl_arr, 1e-6)), index=date_strs)
    tot_ret = float(nav.iloc[-1] - 1.0)
    years = max(n_days / 252.0, 0.25)
    ann_ret = float(((1.0 + tot_ret) ** (1.0 / years) - 1.0) * 100.0) if (1.0 + tot_ret) > 0 else -100.0

    max_dd = float(((nav / nav.cummax() - 1.0) * 100.0).min())
    calmar = float(ann_ret / max(abs(max_dd), 0.5))

    mid = len(nav) // 2
    h1_ret = float((nav.iloc[mid] / nav.iloc[0] - 1.0) * 100.0) if mid > 0 else 0.0
    h2_ret = float((nav.iloc[-1] / nav.iloc[mid] - 1.0) * 100.0) if mid > 0 and nav.iloc[mid] > 0 else 0.0

    avg_hold = float(np.mean([t.hold_days for t in exec_trades]))
    avg_exp = float((np.minimum(active_counts, slots) / slots).mean() * 100.0)

    metrics = BacktestMetrics(
        label=label,
        total_trades=len(exec_trades),
        signal_days=sig_days,
        trade_win_rate_pct=round(trade_wr, 2),
        signal_day_win_rate_pct=round(sig_day_wr, 2),
        avg_net_ret_pct=round(avg_net, 3),
        profit_factor=round(pf, 2),
        ann_return_pct=round(ann_ret, 2),
        max_drawdown_pct=round(max_dd, 2),
        calmar_ratio=round(calmar, 2),
        avg_hold_days=round(avg_hold, 2),
        avg_exposure_pct=round(avg_exp, 1),
        h1_return_pct=round(h1_ret, 2),
        h2_return_pct=round(h2_ret, 2),
    )
    return exec_trades, metrics


def _split_trades_by_market(trades: list[TradeRecord]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mkt in ("US", "HK"):
        sub = [t for t in trades if t.market == mkt]
        if not sub:
            out[mkt] = {"total_trades": 0, "win_rate_pct": 0.0, "avg_net_ret_pct": 0.0, "profit_factor": 0.0}
            continue
        arr = np.array([t.net_ret_pct for t in sub], dtype=float)
        wins, losses = arr[arr > 0], arr[arr < 0]
        pf = float(wins.sum() / abs(losses.sum())) if len(losses) and abs(losses.sum()) > 1e-9 else (3.0 if len(wins) else 0.0)
        out[mkt] = {
            "total_trades": int(len(arr)),
            "win_rate_pct": round(float(len(wins) / len(arr) * 100.0), 2),
            "avg_net_ret_pct": round(float(arr.mean()), 3),
            "profit_factor": round(pf, 2),
        }
    return out


def _compute_oos_benchmarks(
    feature_map: dict[str, pd.DataFrame],
    bench_map: dict[str, pd.DataFrame],
    oos_start: pd.Timestamp,
    oos_end: pd.Timestamp,
) -> dict[str, Any]:
    """计算样本外基准买入持有收益，作为防御力与超额收益参照。"""
    def _bh_ret(df: pd.DataFrame | None) -> float | None:
        if df is None or df.empty:
            return None
        s = _strip_tz_index(df)["Close"].astype(float)
        sub = s[(s.index >= oos_start) & (s.index <= oos_end)].dropna()
        if len(sub) < 10 or float(sub.iloc[0]) <= 0:
            return None
        return round(float((sub.iloc[-1] / sub.iloc[0] - 1.0) * 100.0), 2)

    eq_rets = [r for df in feature_map.values() if (r := _bh_ret(df)) is not None]
    us_rets = [r for tk, df in feature_map.items() if not tk.endswith(".HK") and (r := _bh_ret(df)) is not None]
    hk_rets = [r for tk, df in feature_map.items() if tk.endswith(".HK") and (r := _bh_ret(df)) is not None]

    return {
        "SPY_buy_hold_pct": _bh_ret(bench_map.get("SPY")),
        "HSI_buy_hold_pct": _bh_ret(bench_map.get("^HSI")),
        "universe_equal_weight_pct": round(float(np.mean(eq_rets)), 2) if eq_rets else None,
        "us_equal_weight_pct": round(float(np.mean(us_rets)), 2) if us_rets else None,
        "hk_equal_weight_pct": round(float(np.mean(hk_rets)), 2) if hk_rets else None,
    }


def evaluate_score_bucket_monotonicity(
    feature_map: dict[str, pd.DataFrame],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> list[dict[str, Any]]:
    """第 2 层验证：按融合/方向分 5 档分桶，检验 T+3 / T+5 / T+10 / T+20 收益是否严格递增。"""
    bins = [-101.0, -40.0, -20.0, 20.0, 42.0, 101.0]
    labels = ["1_强空[-100,-40]", "2_偏空(-40,-20]", "3_震荡(-20,+20]", "4_偏多(+20,+42]", "5_强多(+42,+100]"]
    rows_all = []

    for tk, df in feature_map.items():
        cost_rt = COST_HK_ROUNDTRIP if tk.endswith(".HK") else COST_US_ROUNDTRIP
        sub = df[(df.index >= start_date) & (df.index <= end_date)].copy()
        if len(sub) < 30:
            continue
        # 严格 T+1 开盘买入，T+N 收盘卖出
        entry_open = sub["Open"].shift(-1).replace(0, np.nan)
        rec = pd.DataFrame(
            {
                "score": sub["signal_score"],
                "ret_3d": (sub["Close"].shift(-3) / entry_open - 1.0 - cost_rt) * 100.0,
                "ret_5d": (sub["Close"].shift(-5) / entry_open - 1.0 - cost_rt) * 100.0,
                "ret_10d": (sub["Close"].shift(-10) / entry_open - 1.0 - cost_rt) * 100.0,
                "ret_20d": (sub["Close"].shift(-20) / entry_open - 1.0 - cost_rt) * 100.0,
            }
        )
        rows_all.append(rec)

    if not rows_all:
        return []

    full = pd.concat(rows_all, ignore_index=True)
    full["bucket"] = pd.cut(full["score"], bins=bins, labels=labels)

    out = []
    for lb in labels:
        g = full[full["bucket"] == lb]
        out.append(
            {
                "分桶": lb,
                "样本数": int(len(g)),
                "T+3均净收益%": round(float(g["ret_3d"].mean()), 3) if g["ret_3d"].notna().any() else None,
                "T+5均净收益%": round(float(g["ret_5d"].mean()), 3) if g["ret_5d"].notna().any() else None,
                "T+5胜率%": round(float((g["ret_5d"] > 0).mean() * 100.0), 1) if g["ret_5d"].notna().any() else None,
                "T+10均净收益%": round(float(g["ret_10d"].mean()), 3) if g["ret_10d"].notna().any() else None,
                "T+20均净收益%": round(float(g["ret_20d"].mean()), 3) if g["ret_20d"].notna().any() else None,
                "T+20胜率%": round(float((g["ret_20d"] > 0).mean() * 100.0), 1) if g["ret_20d"].notna().any() else None,
            }
        )
    return out


def _select_plateau_winner(
    candidates: list[tuple[StrategyParamSet, BacktestMetrics]],
    min_signal_days: int,
) -> tuple[StrategyParamSet, BacktestMetrics]:
    """
    参数高原选择器：
    1. 先过滤掉交易/信号日不足或均收益<=0 的样本；
    2. 给每组参数计算综合稳健分（Calmar + 胜率 + 单笔期望 + 盈亏比）；
    3. 按同入场模式（同 pullback 与同分数上限模式）相邻参数平滑均值打分，压制孤立过拟合尖峰。
    """
    valid = [c for c in candidates if c[1].signal_days >= min_signal_days and c[1].avg_net_ret_pct > 0]
    pool = valid if valid else candidates

    def _raw_obj(m: BacktestMetrics) -> float:
        return (
            0.40 * np.clip(m.calmar_ratio, -2.0, 5.0)
            + 0.30 * np.clip(m.avg_net_ret_pct, -2.0, 3.0)
            + 0.20 * np.clip((m.signal_day_win_rate_pct - 50.0) / 10.0, -3.0, 3.0)
            + 0.10 * np.clip(m.profit_factor - 1.0, -1.0, 3.0)
        )

    raw_scores = [_raw_obj(m) for _, m in pool]
    plateau_scores: list[float] = []

    for idx, (p, _) in enumerate(pool):
        nbrs = [raw_scores[idx]]
        for jdx, (q, _) in enumerate(pool):
            if idx == jdx:
                continue
            same_pb = p.use_pullback_filter == q.use_pullback_filter
            same_cap = p.entry_score_max == q.entry_score_max
            close_entry = abs(p.entry_score_min - q.entry_score_min) <= 15.0
            close_hold = abs(p.max_hold_days - q.max_hold_days) <= (3 if p.horizon == "short_term" else 20)
            close_sl = abs(p.stop_atr_mult - q.stop_atr_mult) <= 0.6
            if same_pb and same_cap and close_entry and close_hold and close_sl:
                nbrs.append(raw_scores[jdx])
        plateau_scores.append(0.60 * float(np.mean(nbrs)) + 0.40 * raw_scores[idx])

    return pool[int(np.argmax(plateau_scores))]


def _check_governance_gate(horizon: str, m: BacktestMetrics) -> tuple[bool, list[str]]:
    """上线治理门禁：不达标则拒绝覆盖生产参数。"""
    reasons: list[str] = []
    min_days = 15 if horizon == "short_term" else 10
    max_dd_limit = -18.0 if horizon == "short_term" else -25.0

    if m.signal_days < min_days:
        reasons.append(f"样本外信号日仅 {m.signal_days} 天（门槛 >= {min_days} 天）")
    if m.avg_net_ret_pct <= 0.25:
        reasons.append(f"扣费后每笔均净收益 {m.avg_net_ret_pct:+.3f}% 未达 > +0.25% 底线")
    if m.profit_factor < 1.25:
        reasons.append(f"盈亏比 {m.profit_factor:.2f} 低于 1.25 门槛")
    if m.max_drawdown_pct < max_dd_limit:
        reasons.append(f"样本外最大回撤 {m.max_drawdown_pct:.2f}% 超过 {max_dd_limit:.1f}% 红线")
    if m.h1_return_pct <= 0 or m.h2_return_pct <= 0:
        reasons.append(f"上下半年未全部为正（H1: {m.h1_return_pct:+.2f}% / H2: {m.h2_return_pct:+.2f}%）")

    return (len(reasons) == 0), reasons


def run_dual_horizon_validation(
    ohlcv_map: dict[str, pd.DataFrame],
    bench_map: dict[str, pd.DataFrame],
    *,
    oos_days: int = 252,
) -> dict[str, Any]:
    """
    一键运行双轨（短期 2-8 天 + 中长期 15-50 天）全量样本外验证与校准。
    """
    feature_map: dict[str, pd.DataFrame] = {}
    for raw_tk, raw_df in ohlcv_map.items():
        if raw_df is None or len(raw_df) < 320:
            continue
        tk = normalize_ticker(raw_tk)
        try:
            feature_map[tk] = _compute_point_in_time_features(raw_df)
        except Exception as exc:
            logger.warning("Feature build skipped for %s: %s", tk, exc)

    if not feature_map:
        raise RuntimeError("有效历史行情标的为空（每只标的需至少 320 根日线）。")

    all_dates = sorted({d for df in feature_map.values() for d in df.index})
    if len(all_dates) < oos_days + 180:
        raise RuntimeError(f"共同历史交易日不足（当前 {len(all_dates)} 天，至少需 {oos_days + 180} 天）。")

    oos_end = all_dates[-1]
    oos_start = all_dates[-oos_days]
    # 留 5 个交易日 Purged Gap 防止跨窗口标签泄漏
    train_end = all_dates[max(0, len(all_dates) - oos_days - 6)]
    train_start = all_dates[60]  # 跳过前 60 天指标预热期

    gates = _build_market_gates(feature_map, bench_map)
    buckets = evaluate_score_bucket_monotonicity(feature_map, oos_start, oos_end)
    benchmarks_oos = _compute_oos_benchmarks(feature_map, bench_map, oos_start, oos_end)

    grids: dict[str, list[StrategyParamSet]] = {
        "short_term": [
            StrategyParamSet(
                horizon="short_term",
                entry_score_min=es,
                entry_score_max=cap,
                stop_atr_mult=sl,
                tp1_r_mult=tp1,
                max_hold_days=mh,
                use_market_gate=True,
                use_tiered_exit=True,
                use_pullback_filter=pb,
            )
            for es in (20.0, 30.0)
            for cap in (45.0, 100.0)
            for sl in (1.5, 2.0)
            for tp1 in (1.5, 2.0)
            for mh in (3, 5, 8)
            for pb in (False, True)
        ],
        "mid_long_term": [
            StrategyParamSet(
                horizon="mid_long_term",
                entry_score_min=es,
                entry_score_max=cap,
                stop_atr_mult=sl,
                tp1_r_mult=tp1,
                max_hold_days=mh,
                use_market_gate=True,
                use_tiered_exit=True,
                use_pullback_filter=pb,
            )
            for es in (20.0, 30.0)
            for cap in (45.0, 100.0)
            for sl in (2.5, 3.0)
            for tp1 in (1.5, 2.5)
            for mh in (15, 30, 50)
            for pb in (False, True)
        ],
    }

    horizon_names = {"short_term": "短期快进快出 (2–8天)", "mid_long_term": "中长期波段主升 (15–50天)"}
    results_out: dict[str, Any] = {}

    for h_key, param_grid in grids.items():
        train_candidates: list[tuple[StrategyParamSet, BacktestMetrics]] = []
        for p in param_grid:
            _, tr_m = simulate_portfolio_trades(feature_map, gates, p, train_start, train_end)
            train_candidates.append((p, tr_m))

        min_tr_days = 15 if h_key == "short_term" else 10
        best_p, best_tr_m = _select_plateau_winner(train_candidates, min_signal_days=min_tr_days)

        # 严格锁死参数在样本外盲测（oos_trades 为实际入槽成交的交易）
        oos_trades, oos_m = simulate_portfolio_trades(feature_map, gates, best_p, oos_start, oos_end)

        # A/B 消融实验 1：关闭大盘弱势门禁
        p_no_gate = StrategyParamSet(**{**asdict(best_p), "use_market_gate": False})
        _, ab_no_gate = simulate_portfolio_trades(feature_map, gates, p_no_gate, oos_start, oos_end)

        # A/B 消融实验 2：改为静态 2R 退出
        p_static = StrategyParamSet(**{**asdict(best_p), "use_tiered_exit": False})
        _, ab_static = simulate_portfolio_trades(feature_map, gates, p_static, oos_start, oos_end)

        # A/B 消融实验 3：强制回踩低吸 vs 放开脉冲追高
        p_pullback = StrategyParamSet(**{**asdict(best_p), "use_pullback_filter": True})
        _, ab_pullback = simulate_portfolio_trades(feature_map, gates, p_pullback, oos_start, oos_end)

        p_no_pullback = StrategyParamSet(**{**asdict(best_p), "use_pullback_filter": False})
        _, ab_no_pullback = simulate_portfolio_trades(feature_map, gates, p_no_pullback, oos_start, oos_end)

        # A/B 消融实验 4：强制过滤 >45 分强多追高区（黄金区间 [entry_score_min, 45]）
        p_cap_45 = StrategyParamSet(**{**asdict(best_p), "entry_score_max": 45.0})
        _, ab_cap_45 = simulate_portfolio_trades(feature_map, gates, p_cap_45, oos_start, oos_end)

        passed, reasons = _check_governance_gate(h_key, oos_m)
        h_res = HorizonValidationResult(
            horizon=h_key,
            horizon_cn=horizon_names[h_key],
            train_period=f"{train_start.strftime('%Y-%m-%d')} ~ {train_end.strftime('%Y-%m-%d')}",
            oos_period=f"{oos_start.strftime('%Y-%m-%d')} ~ {oos_end.strftime('%Y-%m-%d')}",
            selected_params=asdict(best_p),
            train_metrics=asdict(best_tr_m),
            oos_metrics=asdict(oos_m),
            ablation_gate_off=asdict(ab_no_gate),
            ablation_static_2r=asdict(ab_static),
            ablation_pullback_only=asdict(ab_pullback),
            ablation_no_pullback=asdict(ab_no_pullback),
            ablation_score_capped_45=asdict(ab_cap_45),
            oos_by_market=_split_trades_by_market(oos_trades),
            governance_passed=passed,
            governance_reasons=reasons,
        )
        results_out[h_key] = asdict(h_res)

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "universe_count": len(feature_map),
        "universe_tickers": sorted(feature_map.keys()),
        "cost_model": {"us_roundtrip_pct": COST_US_ROUNDTRIP * 100, "hk_roundtrip_pct": COST_HK_ROUNDTRIP * 100},
        "benchmarks_oos": benchmarks_oos,
        "score_bucket_monotonicity_oos": buckets,
        "horizons": results_out,
    }
