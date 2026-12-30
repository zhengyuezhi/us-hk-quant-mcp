from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_research_dataset import (
    CACHE_DIR,
    LARGE_UNIVERSE_HK,
    LARGE_UNIVERSE_US,
    safe_filename,
)
from quant_studio.analytics.action_ticket import evaluate_market_gate
from quant_studio.analytics.hrp import compute_hrp_weights
from quant_studio.analytics.oos_validator import (
    COST_HK_ROUNDTRIP,
    COST_US_ROUNDTRIP,
    _compute_point_in_time_features,
    _strip_tz_index,
)
from quant_studio.config.leveraged_etfs import LEVERAGED_ETF_MAP
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.notify.feishu import send_feishu_card

try:
    from quant_studio.data.news_events import fetch_news_event_report
except Exception:
    fetch_news_event_report = None  # type: ignore

OUT_JSON = ROOT / "data" / "weekly_top10_rotation.json"
OUT_MD = ROOT / "data" / "weekly_top10_rotation.md"


def _load_previous_holdings() -> set[str]:
    """读取上周已入选的 Top-10 名单，用于 V2 缓冲带滞回换仓（减少无效换手）。"""
    if not OUT_JSON.exists():
        return set()
    try:
        raw = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        return {str(item.get("ticker", "")) for item in (raw.get("top_list") or []) if item.get("ticker")}
    except Exception:
        return set()


def _load_or_fetch_ohlcv(
    mds: MarketDataService,
    ticker: str,
    *,
    period: str = "1y",
    force_refresh: bool = False,
    max_cache_age_hours: float = 18.0,
) -> pd.DataFrame | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / safe_filename(ticker)
    now = time.time()

    if (not force_refresh) and p.exists() and p.stat().st_size > 1000:
        if (now - p.stat().st_mtime) / 3600.0 <= max_cache_age_hours:
            try:
                df = pd.read_csv(p, index_col=0, parse_dates=True)
                if df is not None and len(df) >= 100:
                    return df
            except Exception:
                pass

    try:
        df = mds.get_ohlcv(ticker, period=period, interval="1d", force_refresh=force_refresh)
        if df is not None and len(df) >= 100:
            df.to_csv(p, index=True)
            return df
    except Exception as exc:
        print(f"[Data] 拉取 {ticker} 失败: {exc}")

    if p.exists():
        try:
            df = pd.read_csv(p, index_col=0, parse_dates=True)
            if df is not None and len(df) >= 100:
                return df
        except Exception:
            pass
    return None


def _calc_trend_r2(close_window: np.ndarray) -> float:
    """
    计算 60 日对数价格线性回归 R²（趋势平滑度 0~1）：
    - 稳步沿着斜线推升的机构慢牛 R² 接近 0.8~0.95；
    - 靠单日脉冲暴涨暴跌的妖股 R² 偏低，自动压低评分。
    """
    if len(close_window) < 20 or np.any(close_window <= 0):
        return 0.0
    y = np.log(close_window)
    x = np.arange(len(y), dtype=float)
    x_c = x - x.mean()
    y_c = y - y.mean()
    denom = float(np.sqrt(np.sum(x_c * x_c) * np.sum(y_c * y_c)))
    if denom <= 1e-12:
        return 0.0
    r = float(np.sum(x_c * y_c) / denom)
    return max(0.0, r * r) if r > 0 else 0.0


def _compute_leader_candidate_v2(
    ticker: str,
    feat: pd.DataFrame,
    bench_ret60: float,
    *,
    is_prev_holding: bool = False,
) -> dict[str, Any] | None:
    """
    V2 龙头综合打分引擎（纯历史无前视）：
    1. 趋势硬门槛：Supertrend 多头 + Close > MA50 + 中长期分 >= 30 + ADX >= 15；
    2. 质量加权动量：夏普动量 × (0.5 + 0.5 × R²平滑度) + 相对基准超额 RS；
    3. 白名单三策略共振 + VCP 波动收缩加分；
    4. 输出 Chandelier 吊灯追踪止盈与 3ATR/1.5R 阶梯执行点位。
    """
    if len(feat) < 70:
        return None

    close = feat["Close"].astype(float)
    high = feat["High"].astype(float)
    last = feat.iloc[-1]
    px = float(last["Close"])
    if not np.isfinite(px) or px <= 0:
        return None

    st_dir = int(last["st_dir"])
    ma50 = float(last["ma50"])
    ema20 = float(last["ema20"])
    adx14 = float(last["adx14"])
    rsi14 = float(last["rsi14"])
    atr14 = max(float(last["atr14"]), px * 0.015)
    ml_score = float(last["mid_long_score"])
    dist_ema20_pct = float(last["dist_ema20_pct"])

    # 硬门槛：只留中长期主升浪（已有持仓在缓冲期内放宽至 ml_score >= 20）
    min_score_req = 20.0 if is_prev_holding else 30.0
    if st_dir != 1 or px <= ma50 or ml_score < min_score_req or adx14 < 15.0:
        return None

    ret_20d = float(close.iloc[-1] / close.iloc[-21] - 1.0)
    ret_60d = float(close.iloc[-1] / close.iloc[-61] - 1.0)
    ann_vol = float(close.pct_change().tail(20).std() * np.sqrt(252.0))
    ann_vol = max(ann_vol, 0.15) if np.isfinite(ann_vol) else 0.30

    blend_mom = 0.60 * ret_60d + 0.40 * ret_20d
    if blend_mom <= 0:
        return None

    # 引擎 1 升级：趋势平滑度 R² × 风险调整动量 + 相对基准超额 RS
    r2_60d = _calc_trend_r2(close.tail(60).to_numpy(dtype=float))
    rs_excess_60d = ret_60d - bench_ret60
    quality_mom = (blend_mom / ann_vol) * (0.50 + 0.50 * r2_60d)
    rs_boost = float(np.clip(rs_excess_60d * 0.80, -0.25, 0.60))

    # 引擎 2 升级：三白名单共振 + VCP 波动收缩（近 10 日波动 < 近 20 日波动 0.90x）
    ma10 = float(close.rolling(10).mean().iloc[-1])
    ma30 = float(close.rolling(30).mean().iloc[-1])
    dc20_hi = float(high.tail(21).iloc[:-1].max())
    vol_10 = float(close.pct_change().tail(10).std() or 0.0)
    vol_20 = float(close.pct_change().tail(20).std() or 1e-6)
    vcp_squeeze = (vol_10 < vol_20 * 0.90) and (-1.5 <= dist_ema20_pct <= 4.5)

    resonance_tags = ["Supertrend"]
    bonus = 0.0
    if ma10 > ma30:
        resonance_tags.append("MA10>30")
        bonus += 0.12
    if px >= dc20_hi * 0.97:
        resonance_tags.append("Donchian20")
        bonus += 0.10
    if vcp_squeeze:
        resonance_tags.append("VCP缩量蓄势")
        bonus += 0.14

    leader_score = quality_mom + rs_boost + 0.004 * ml_score + bonus

    # 引擎 5 升级：3ATR 初始止损 + 1.5R 锁利 + Chandelier 22日最高价 - 3ATR 吊灯追踪线
    is_hk = ticker.endswith(".HK")
    cost_rt = COST_HK_ROUNDTRIP if is_hk else COST_US_ROUNDTRIP
    stop_loss = round(max(0.01, px - 3.0 * atr14), 2)
    risk_r = max(px - stop_loss, px * 0.03)
    tp1_price = round(px + 1.5 * risk_r, 2)
    net_be_price = round(px * (1.0 + cost_rt + 0.001), 2)
    hh22 = float(high.tail(22).max())
    chandelier_stop = round(max(stop_loss, hh22 - 3.0 * atr14), 2)
    ideal_low = round(max(stop_loss * 1.01, min(ema20, px) * 0.992), 2)
    ideal_high = round(max(ideal_low, min(px, ema20 * 1.025)), 2)

    return {
        "ticker": ticker,
        "market": "HK" if is_hk else "US",
        "as_of_date": feat.index[-1].strftime("%Y-%m-%d"),
        "last_price": round(px, 2),
        "leader_score": round(leader_score, 4),
        "mid_long_score": round(ml_score, 1),
        "ret_20d_pct": round(ret_20d * 100.0, 2),
        "ret_60d_pct": round(ret_60d * 100.0, 2),
        "rs_excess_60d_pct": round(rs_excess_60d * 100.0, 2),
        "trend_r2": round(r2_60d, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 1),
        "adx14": round(adx14, 1),
        "rsi14": round(rsi14, 1),
        "dist_ema20_pct": round(dist_ema20_pct, 2),
        "resonance": "+".join(resonance_tags),
        "ideal_buy_zone": f"{ideal_low}~{ideal_high}",
        "stop_loss_3atr": stop_loss,
        "chandelier_trail": chandelier_stop,
        "net_be_price": net_be_price,
        "tp1_1_5r": tp1_price,
        "ema20_trail": round(ema20, 2),
        "is_prev_holding": is_prev_holding,
    }


def _check_news_veto(ticker: str) -> tuple[bool, str]:
    if fetch_news_event_report is None:
        return False, ""
    try:
        rep = fetch_news_event_report(ticker)
        reasons = list(getattr(rep, "veto_reasons", []) or [])
        hard_veto = bool(getattr(rep, "hard_veto", False) or reasons)
        return hard_veto, (reasons[0] if reasons else "触发重大负面事件熔断")
    except Exception:
        return False, ""


def _select_with_buffer_and_corr_cap(
    ranked: list[dict[str, Any]],
    close_map: dict[str, pd.Series],
    *,
    top_n: int = 10,
    hold_buffer_rank: int = 18,
    max_hk_slots: int = 3,
    us_gate_open: bool = True,
    hk_gate_open: bool = True,
    corr_threshold: float = 0.82,
    max_corr_peers: int = 2,
    run_news_veto: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
    """
    引擎 2 & 4 联合筛选：
    1. 缓冲带优先续持：上周持仓且本周仍在前 18 名内，优先保留减少换手；
    2. 相关性硬拦截：与已入选标的近 60 日收益相关性 > 0.82 的同板块票最多留 2 只；
    3. 港股席位硬上限 + P1 新闻避雷过滤。
    """
    both_closed = (not us_gate_open) and (not hk_gate_open)
    effective_hk_cap = top_n if (not us_gate_open and hk_gate_open) else max_hk_slots

    # 预构建近 60 日日收益相关矩阵
    top_pool_tks = [c["ticker"] for c in ranked[:30] if c["ticker"] in close_map]
    corr_df = pd.DataFrame()
    if len(top_pool_tks) >= 3:
        px_df = pd.DataFrame({tk: close_map[tk] for tk in top_pool_tks}).sort_index().ffill().tail(65)
        corr_df = px_df.pct_change().dropna(how="all").corr()

    # 优先顺序：先看“上周持仓且排名前 hold_buffer_rank”的标的，再按综合分从高到低补齐新龙头
    buffered = [c for idx, c in enumerate(ranked, 1) if c.get("is_prev_holding") and idx <= hold_buffer_rank]
    others = [c for c in ranked if c not in buffered]
    ordered_pool = buffered + others

    selected: list[dict[str, Any]] = []
    vetoed_list: list[dict[str, str]] = []
    corr_skipped: list[str] = []
    hk_picked = 0

    for cand in ordered_pool:
        if len(selected) >= top_n:
            break
        tk = cand["ticker"]
        mkt = cand["market"]

        if not both_closed:
            if mkt == "US" and not us_gate_open:
                continue
            if mkt == "HK" and not hk_gate_open:
                continue
        if mkt == "HK" and hk_picked >= effective_hk_cap:
            continue

        # 相关性去重防同板块团灭（如 6 只半导体同时入选）
        if (not corr_df.empty) and (tk in corr_df.columns) and selected:
            high_corr_cnt = sum(
                1
                for s in selected
                if s["ticker"] in corr_df.index and float(corr_df.loc[s["ticker"], tk]) >= corr_threshold
            )
            if high_corr_cnt >= max_corr_peers:
                corr_skipped.append(tk)
                continue

        if run_news_veto:
            is_veto, reason = _check_news_veto(tk)
            if is_veto:
                vetoed_list.append({"ticker": tk, "reason": reason})
                continue

        cand_copy = dict(cand)
        cand_copy["action_tag"] = "🔄 续持(缓冲带)" if cand.get("is_prev_holding") else "🆕 新晋龙头"
        selected.append(cand_copy)
        if mkt == "HK":
            hk_picked += 1

    # 最终展示仍按综合龙头分降序排列
    selected.sort(key=lambda x: x["leader_score"], reverse=True)
    return selected, vetoed_list, corr_skipped


def _allocate_tilted_hrp(
    selected: list[dict[str, Any]],
    close_map: dict[str, pd.Series],
    *,
    target_total_exposure_pct: float = 90.0,
    hk_max_total_pct: float = 25.0,
    min_single_pct: float = 5.0,
    max_single_pct: float = 18.0,
    target_port_vol: float = 0.18,
) -> tuple[dict[str, float], float]:
    """
    引擎 3 & 4 升级：Tilted HRP（65% HRP + 35% 龙头分倾斜）+ 组合目标波动率缩放。
    返回: (各标的最终权重%, 实际生效总仓位%)
    """
    tks = [c["ticker"] for c in selected]
    if not tks or target_total_exposure_pct <= 0:
        return {tk: 0.0 for tk in tks}, 0.0

    rets = pd.DataFrame()
    try:
        df_px = pd.DataFrame({tk: close_map[tk] for tk in tks if tk in close_map}).sort_index().ffill().dropna()
        rets = df_px.pct_change().tail(60).dropna()
        if len(rets) >= 25 and len(rets.columns) == len(tks):
            hrp_w = compute_hrp_weights(rets).reindex(tks).fillna(1.0 / len(tks))
        else:
            raise ValueError("insufficient aligned returns")
    except Exception:
        inv_v = pd.Series({c["ticker"]: 1.0 / max(float(c["ann_vol_pct"]), 15.0) for c in selected})
        hrp_w = inv_v / inv_v.sum()

    # 龙头动量分倾斜权重（让前 3 强龙获得更高权重上限）
    raw_sc = pd.Series({c["ticker"]: max(float(c["leader_score"]), 0.05) for c in selected})
    sc_w = raw_sc / raw_sc.sum()

    blend_w = 0.65 * hrp_w + 0.35 * sc_w
    blend_w = blend_w / max(float(blend_w.sum()), 1e-9)

    # 组合目标波动率缩放（防止市场极端高波时过度暴露）
    effective_exp = target_total_exposure_pct
    if not rets.empty and len(rets.columns) == len(tks):
        port_daily = (rets[tks] * blend_w).sum(axis=1)
        est_ann_vol = float(port_daily.std() * np.sqrt(252.0))
        if np.isfinite(est_ann_vol) and est_ann_vol > target_port_vol * 1.15:
            vol_scale = max(0.65, min(1.0, (target_port_vol * 1.15) / est_ann_vol))
            effective_exp = round(target_total_exposure_pct * vol_scale, 1)

    w = blend_w * effective_exp
    hk_tks = [tk for tk in tks if tk.endswith(".HK")]
    us_tks = [tk for tk in tks if not tk.endswith(".HK")]

    for _ in range(5):
        if hk_tks and us_tks:
            hk_sum = float(w.loc[hk_tks].sum())
            if hk_sum > hk_max_total_pct:
                excess = hk_sum - hk_max_total_pct
                w.loc[hk_tks] *= hk_max_total_pct / hk_sum
                us_sum = float(w.loc[us_tks].sum())
                if us_sum > 0:
                    w.loc[us_tks] += excess * (w.loc[us_tks] / us_sum)

        w = w.clip(lower=min(min_single_pct, effective_exp / len(tks)), upper=max_single_pct)
        cur_sum = float(w.sum())
        if cur_sum > 0:
            w = w * (effective_exp / cur_sum)

    return {tk: round(float(w.loc[tk]), 1) for tk in tks}, round(float(w.sum()), 1)


def _compute_dynamic_target_exposure(
    us_open: bool,
    hk_open: bool,
    us_breadth_pct: float,
) -> tuple[float, str]:
    """引擎 3 升级：结合大盘趋势门禁 + 池内宽度（站上 MA50 占比）动态决定总仓位上限。"""
    if not us_open and not hk_open:
        return 0.0, "双市场均在 MA50 下方，总仓位归 0%（纯现金防御）"
    if us_open:
        if us_breadth_pct >= 60.0:
            return 95.0, f"强牛广度模式（美股池 {us_breadth_pct:.0f}% 站上 MA50），满载进攻 95%"
        if us_breadth_pct >= 45.0:
            return 85.0, f"健康趋势模式（美股池 {us_breadth_pct:.0f}% 站上 MA50），标准进攻 85%"
        return 65.0, f"分化结构模式（美股池仅 {us_breadth_pct:.0f}% 站上 MA50），控仓精选 65%"
    return 40.0, "仅港股门禁开启，保守控制总仓位上限 40%"


# ==================== 引擎 5 升级：Top-10 轮动专属 500 天 OOS 验真回测 ====================
def backtest_weekly_top10_oos(
    ohlcv_map: dict[str, pd.DataFrame],
    bench_map: dict[str, pd.DataFrame],
    *,
    oos_days: int = 500,
    top_n: int = 10,
    rebal_every_days: int = 5,
) -> dict[str, Any]:
    """
    严格无前视周度轮动 OOS 回测：
    - 每 5 个交易日盘后运行与实盘完全一致的 V2 选股 + 缓冲带换仓 + Tilted HRP + 门禁仓位；
    - 权重严格 shift(1) 于次日生效，按真实换手扣美股 0.05% 单边 / 港股 0.20% 单边摩擦成本。
    """
    feat_map: dict[str, pd.DataFrame] = {}
    close_cols: dict[str, pd.Series] = {}
    for tk, df in ohlcv_map.items():
        if df is None or len(df) < oos_days + 80 or tk.startswith("^") or tk in LEVERAGED_ETF_MAP:
            continue
        try:
            f = _compute_point_in_time_features(df)
            feat_map[tk] = f
            close_cols[tk] = f["Close"]
        except Exception:
            continue

    if len(feat_map) < 15:
        return {"ok": False, "reason": "本地缓存历史长度不足 580 根日线，请先运行 build_research_dataset.py"}

    prices = pd.DataFrame(close_cols).sort_index().ffill()
    if len(prices) < oos_days + 70:
        return {"ok": False, "reason": f"公共历史交易日不足（当前 {len(prices)} 天）"}

    test_dates = prices.index[-oos_days:]
    rets_all = prices.pct_change().fillna(0.0)

    # 预计算基准 MA50 门禁与 60 日收益
    spy_s = _strip_tz_index(bench_map["SPY"])["Close"].astype(float).reindex(prices.index).ffill() if "SPY" in bench_map else None
    hsi_s = _strip_tz_index(bench_map["^HSI"])["Close"].astype(float).reindex(prices.index).ffill() if "^HSI" in bench_map else None
    spy_ma50 = spy_s.rolling(50).mean() if spy_s is not None else None
    hsi_ma50 = hsi_s.rolling(50).mean() if hsi_s is not None else None

    one_way_fee = pd.Series(
        {tk: (COST_HK_ROUNDTRIP / 2.0 if tk.endswith(".HK") else COST_US_ROUNDTRIP / 2.0) for tk in prices.columns}
    )

    curr_w = pd.Series(0.0, index=prices.columns)
    prev_holdings: set[str] = set()
    daily_port_rets: list[float] = []
    total_turnover = 0.0
    exp_hist: list[float] = []

    for step, dt in enumerate(test_dates):
        # 1. 今日先吃昨日决定的持仓收益（严格 T+1 无前视）
        r_today = float((curr_w * rets_all.loc[dt]).sum())
        exp_hist.append(float(curr_w.sum()) * 100.0)

        # 2. 每 5 个交易日收盘后做一次 V2 轮动调仓，成本记在调仓日，新权重次日生效
        fee_today = 0.0
        if step % rebal_every_days == 0 and step < len(test_dates) - 1:
            us_open = bool(spy_s.loc[dt] >= spy_ma50.loc[dt]) if (spy_s is not None and pd.notna(spy_ma50.loc[dt])) else True
            hk_open = bool(hsi_s.loc[dt] >= hsi_ma50.loc[dt]) if (hsi_s is not None and pd.notna(hsi_ma50.loc[dt])) else True

            spy_r60 = float(spy_s.loc[dt] / spy_s.shift(60).loc[dt] - 1.0) if (spy_s is not None and pd.notna(spy_s.shift(60).loc[dt])) else 0.0
            hsi_r60 = float(hsi_s.loc[dt] / hsi_s.shift(60).loc[dt] - 1.0) if (hsi_s is not None and pd.notna(hsi_s.shift(60).loc[dt])) else 0.0

            cands: list[dict[str, Any]] = []
            us_above_50, us_tot = 0, 0
            hist_close_slice: dict[str, pd.Series] = {}

            for tk, f in feat_map.items():
                sub = f.loc[:dt]
                if len(sub) < 70:
                    continue
                if not tk.endswith(".HK"):
                    us_tot += 1
                    if float(sub["Close"].iloc[-1]) > float(sub["ma50"].iloc[-1]):
                        us_above_50 += 1
                bm_r = hsi_r60 if tk.endswith(".HK") else spy_r60
                c = _compute_leader_candidate_v2(tk, sub, bm_r, is_prev_holding=(tk in prev_holdings))
                if c is not None:
                    cands.append(c)
                    hist_close_slice[tk] = sub["Close"].tail(70)

            cands.sort(key=lambda x: x["leader_score"], reverse=True)
            us_breadth = (us_above_50 / max(us_tot, 1)) * 100.0
            target_exp, _ = _compute_dynamic_target_exposure(us_open, hk_open, us_breadth)

            picked, _, _ = _select_with_buffer_and_corr_cap(
                cands,
                hist_close_slice,
                top_n=top_n,
                hold_buffer_rank=18,
                max_hk_slots=3,
                us_gate_open=us_open,
                hk_gate_open=hk_open,
                run_news_veto=False,  # 历史回测严禁调用实时新闻防未来函数
            )
            w_pct_map, _ = _allocate_tilted_hrp(
                picked,
                hist_close_slice,
                target_total_exposure_pct=target_exp,
                hk_max_total_pct=25.0 if us_open else target_exp,
            )

            target_w = pd.Series(0.0, index=prices.columns)
            for tk, wp in w_pct_map.items():
                if tk in target_w.index:
                    target_w.loc[tk] = wp / 100.0

            diff_w = (target_w - curr_w).abs()
            fee_today = float((diff_w * one_way_fee).sum())
            total_turnover += float(diff_w.sum()) / 2.0
            curr_w = target_w
            prev_holdings = {tk for tk, wp in w_pct_map.items() if wp > 0}

        daily_port_rets.append(r_today - fee_today)

    r_s = pd.Series(daily_port_rets, index=test_dates)
    nav = (1.0 + r_s).cumprod()
    years = max(len(r_s) / 252.0, 0.25)
    cagr = float((nav.iloc[-1] ** (1.0 / years) - 1.0) * 100.0)
    tot_ret = float((nav.iloc[-1] - 1.0) * 100.0)
    ann_vol = float(r_s.std() * np.sqrt(252.0) * 100.0)
    sharpe = float((r_s.mean() / r_s.std()) * np.sqrt(252.0)) if r_s.std() > 1e-9 else 0.0
    max_dd = float(((nav / nav.cummax() - 1.0) * 100.0).min())
    calmar = float(cagr / max(abs(max_dd), 0.5))

    spy_bh = None
    if spy_s is not None:
        s_sub = spy_s.loc[test_dates].dropna()
        if len(s_sub) > 10 and s_sub.iloc[0] > 0:
            spy_bh = round(float((s_sub.iloc[-1] / s_sub.iloc[0] - 1.0) * 100.0), 2)

    return {
        "ok": True,
        "oos_period": f"{test_dates[0].strftime('%Y-%m-%d')} ~ {test_dates[-1].strftime('%Y-%m-%d')}",
        "oos_days": len(test_dates),
        "total_return_pct": round(tot_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 2),
        "calmar_ratio": round(calmar, 2),
        "ann_vol_pct": round(ann_vol, 2),
        "avg_exposure_pct": round(float(np.mean(exp_hist)), 1),
        "ann_one_way_turnover_x": round(total_turnover / years, 2),
        "SPY_total_return_pct": spy_bh,
    }


def build_weekly_top10_v2(
    *,
    top_n: int = 10,
    max_hk_slots: int = 3,
    force_download: bool = False,
    run_backtest: bool = False,
    oos_days: int = 500,
    sleep_sec: float = 0.15,
) -> dict[str, Any]:
    mds = MarketDataService()
    prev_holdings = _load_previous_holdings()

    us_gate_open, us_gate_note = evaluate_market_gate("SPY", horizon="mid_long_term", mds=mds)
    hk_gate_open, hk_gate_note = evaluate_market_gate("0700.HK", horizon="mid_long_term", mds=mds)

    # 拉取基准 60 日收益用于计算相对强弱 RS
    fetch_period = "5y" if run_backtest else "1y"
    bench_map: dict[str, pd.DataFrame] = {}
    for bm in ("SPY", "^HSI"):
        bdf = _load_or_fetch_ohlcv(mds, bm, period=fetch_period, force_refresh=force_download)
        if bdf is not None and not bdf.empty:
            bench_map[bm] = bdf

    def _bm_ret60(sym: str) -> float:
        bdf = bench_map.get(sym)
        if bdf is None or len(bdf) < 62:
            return 0.0
        c = _strip_tz_index(bdf)["Close"].astype(float)
        return float(c.iloc[-1] / c.iloc[-61] - 1.0)

    spy_r60 = _bm_ret60("SPY")
    hsi_r60 = _bm_ret60("^HSI")

    universe = list(
        dict.fromkeys(
            [
                normalize_ticker(t)
                for t in (LARGE_UNIVERSE_US + LARGE_UNIVERSE_HK)
                if normalize_ticker(t) not in LEVERAGED_ETF_MAP
            ]
        )
    )

    ohlcv_map: dict[str, pd.DataFrame] = {}
    close_map: dict[str, pd.Series] = {}
    candidates: list[dict[str, Any]] = []
    us_above_50, us_tot = 0, 0

    for tk in universe:
        df = _load_or_fetch_ohlcv(mds, tk, period=fetch_period, force_refresh=force_download)
        if df is None or len(df) < 100:
            continue
        ohlcv_map[tk] = df
        try:
            feat = _compute_point_in_time_features(df)
            if not tk.endswith(".HK"):
                us_tot += 1
                if float(feat["Close"].iloc[-1]) > float(feat["ma50"].iloc[-1]):
                    us_above_50 += 1

            bm_r = hsi_r60 if tk.endswith(".HK") else spy_r60
            cand = _compute_leader_candidate_v2(tk, feat, bm_r, is_prev_holding=(tk in prev_holdings))
            if cand is not None:
                candidates.append(cand)
                close_map[tk] = feat["Close"].astype(float)
        except Exception as exc:
            print(f"[Score] 跳过 {tk}: {exc}")
        if force_download:
            time.sleep(sleep_sec)

    candidates.sort(key=lambda x: x["leader_score"], reverse=True)
    us_breadth_pct = round((us_above_50 / max(us_tot, 1)) * 100.0, 1)
    base_target_exp, exp_note = _compute_dynamic_target_exposure(us_gate_open, hk_gate_open, us_breadth_pct)

    selected, vetoed_list, corr_skipped = _select_with_buffer_and_corr_cap(
        candidates,
        close_map,
        top_n=top_n,
        hold_buffer_rank=18,
        max_hk_slots=max_hk_slots,
        us_gate_open=us_gate_open,
        hk_gate_open=hk_gate_open,
        run_news_veto=True,
    )

    weights, actual_exp = _allocate_tilted_hrp(
        selected,
        close_map,
        target_total_exposure_pct=base_target_exp,
        hk_max_total_pct=25.0 if us_gate_open else base_target_exp,
    )

    for rank, item in enumerate(selected, 1):
        item["rank"] = rank
        item["suggested_weight_pct"] = weights.get(item["ticker"], 0.0)

    bt_res = (
        backtest_weekly_top10_oos(ohlcv_map, bench_map, oos_days=oos_days, top_n=top_n)
        if run_backtest
        else None
    )

    return {
        "version": "V2_Alpha_Efficiency",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "scanned_universe": len(ohlcv_map),
        "qualified_candidates": len(candidates),
        "us_breadth_above_ma50_pct": us_breadth_pct,
        "market_gates": {
            "US_open": us_gate_open,
            "US_note": us_gate_note,
            "HK_open": hk_gate_open,
            "HK_note": hk_gate_note,
        },
        "target_total_exposure_pct": actual_exp,
        "exposure_regime_note": exp_note,
        "corr_dedup_skipped": corr_skipped,
        "vetoed_high_rank": vetoed_list,
        "top_list": selected,
        "oos_backtest": bt_res,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    mg = payload["market_gates"]
    top_list = payload["top_list"]
    exp_pct = payload["target_total_exposure_pct"]
    bt = payload.get("oos_backtest")

    lines = [
        "# 🏆 每周全池 Top-10 强势龙头轮动清单（V2 提效升级版）",
        f"- **生成时间**：`{payload['generated_at_utc']}` ｜ **扫描标的**：`{payload['scanned_universe']} 只` ｜ **过门槛候选**：`{payload['qualified_candidates']} 只`",
        f"- **美股门禁 (SPY vs MA50)**：{mg['US_note']}",
        f"- **港股门禁 (^HSI vs MA50)**：{mg['HK_note']}",
        f"- **动态总仓位**：**`{exp_pct:.1f}%`**（{payload['exposure_regime_note']}；Tilted HRP + 目标波动率缩放，港股上限 ≤ 25%）",
        "",
    ]

    if bt and bt.get("ok"):
        lines.extend(
            [
                f"> 📊 **V2 引擎 {bt['oos_days']} 日严格样本外实测**（`{bt['oos_period']}`，含真实换手税费）："
                f"年化 **`{bt['cagr_pct']:+.2f}%`**（累计 `{bt['total_return_pct']:+.2f}%` vs SPY `{bt['SPY_total_return_pct']}%`）｜ "
                f"最大回撤 **`{bt['max_drawdown_pct']:.2f}%`** ｜ 夏普 `{bt['sharpe_ratio']}` ｜ Calmar `{bt['calmar_ratio']}` ｜ 年化换手 `{bt['ann_one_way_turnover_x']}x`",
                "",
            ]
        )

    if not top_list:
        lines.append("⚪ **本周全池无符合 V2 中长期多头共振门槛的标的，建议保持空仓观望。**")
    else:
        if exp_pct <= 0:
            lines.append("🛑 **美港股大盘门禁双双关闭：以下仅为观察名单，本周暂停新开多仓！**\n")
        lines.append("| 排名 | 代码 | 状态 | 建议仓位 | 现价 | 60日涨幅 / 超额RS | 平滑R² | 白名单共振 | 3ATR止损 | 吊灯跟踪 | +1.5R锁利 |")
        lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---|:---:|:---:|:---:|")
        for r in top_list:
            flag = "🇭🇰" if r["market"] == "HK" else "🇺🇸"
            lines.append(
                f"| #{r['rank']} | {flag} **{r['ticker']}** | {r['action_tag']} | **{r['suggested_weight_pct']:.1f}%** | `{r['last_price']}` | "
                f"`{r['ret_60d_pct']:+.1f}%` / `{r['rs_excess_60d_pct']:+.1f}%` | `{r['trend_r2']:.2f}` | {r['resonance']} | "
                f"`{r['stop_loss_3atr']}` | `{r['chandelier_trail']}` | `{r['tp1_1_5r']}` |"
            )

        lines.extend(
            [
                "",
                "### 📌 V2 高盈利执行纪律",
                "- **缓冲带降换手**：标有 `🔄 续持(缓冲带)` 的老仓位直接拿住不动，仅用现金或被淘汰仓位买入 `🆕 新晋龙头`。",
                "- **头部重仓吃主升**：前 3 强龙由 Tilted HRP 倾斜至 `12%~18%` 仓位；偏离 EMA20 超过 `+6%` 时先建 50% 首仓，余仓在回踩均线区低吸。",
                "- **吊灯追踪锁大肉**：涨到 **+1.5R** 先落袋 35% 并把止损上移至含费保本位；剩余 65% 沿 **吊灯跟踪线 (`HH22 - 3ATR`)** 或 **EMA20** 持有，绝不小赚就跑。",
            ]
        )

    if payload.get("corr_dedup_skipped"):
        lines.append(f"\n- 🧩 **相关性防扎堆过滤**：跳过与已入选龙头高度同涨同跌（相关系数 ≥ 0.82）的标的：`{', '.join(payload['corr_dedup_skipped'][:6])}`")

    if payload.get("vetoed_high_rank"):
        lines.append("\n### 🚨 本周高分但被避雷熔断剔除的标的")
        for v in payload["vetoed_high_rank"]:
            lines.append(f"- `{v['ticker']}`：{v['reason']}")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="全池每周 Top-10 强势龙头轮动 V2 引擎与样本外验真")
    parser.add_argument("--top-n", type=int, default=10, help="入选龙头只数，默认 10")
    parser.add_argument("--max-hk", type=int, default=3, help="港股最多入选席位，默认 3")
    parser.add_argument("--force-download", action="store_true", help="忽略缓存强制拉取最新行情")
    parser.add_argument("--backtest", action="store_true", help="同时运行 500 交易日 V2 轮动样本外回测验真")
    parser.add_argument("--oos-days", type=int, default=500, help="回测盲测天数，默认 500")
    args = parser.parse_args()

    payload = build_weekly_top10_v2(
        top_n=args.top_n,
        max_hk_slots=args.max_hk,
        force_download=args.force_download,
        run_backtest=args.backtest,
        oos_days=args.oos_days,
    )
    md = _render_markdown(payload)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(md + "\n", encoding="utf-8")
    print("\n" + md + "\n")

    wh_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    if wh_url:
        try:
            exp_pct = payload["target_total_exposure_pct"]
            send_feishu_card(
                title=f"🏆 每周 Top-{args.top_n} 强势龙头轮动 V2（总仓 {exp_pct:.0f}%）",
                markdown_body=md,
                template="green" if exp_pct >= 50 else "orange",
                webhook_url=wh_url,
                secret=os.getenv("FEISHU_WEBHOOK_SECRET", "").strip() or None,
            )
            print("[Notify] 飞书每周 Top-10 V2 清单已推送。")
        except Exception as exc:
            print(f"[Notify] 飞书推送失败（不影响本地落盘）: {exc}")


if __name__ == "__main__":
    main()
