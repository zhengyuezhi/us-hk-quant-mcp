from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from quant_studio.analytics.oos_validator import (
    COST_HK_ROUNDTRIP,
    COST_US_ROUNDTRIP,
    _compute_point_in_time_features,
    _strip_tz_index,
    run_dual_horizon_validation,
)
from quant_studio.config.leveraged_etfs import LEVERAGED_ETF_MAP
from quant_studio.config.markets import normalize_ticker


# ==================== 套件 3：5 日概率预测模型 OOS 校准体检 ====================
def audit_five_day_forecaster_oos(
    ohlcv_map: dict[str, pd.DataFrame],
    *,
    oos_days: int = 252,
    max_tickers: int = 25,
) -> dict[str, Any]:
    """
    在大样本上以无前视滚动 Ridge + 残差 Bootstrap 评估 5 日概率预测准确率：
    - 样本外方向胜率 (OOS Directional Accuracy)
    - Brier Score (概率校准度，<0.25 才优于抛硬币)
    - P10 ~ P90 真实价格覆盖率 (理论目标 80%，用于自动标定 sigma_scale)
    """
    rng = np.random.default_rng(42)
    dir_hits: list[int] = []
    brier_vals: list[float] = []
    in_cone_hits: list[int] = []
    per_ticker_stats: list[dict[str, Any]] = []

    eligible = [
        (tk, df)
        for tk, df in ohlcv_map.items()
        if (not tk.startswith("^")) and (tk not in LEVERAGED_ETF_MAP) and df is not None and len(df) >= oos_days + 220
    ]

    for tk, raw_df in eligible[:max_tickers]:
        df = _strip_tz_index(raw_df)
        close = df["Close"].astype(float)
        vol = df["Volume"].astype(float).replace(0, np.nan)

        # 构建无前视特征矩阵（纯历史收益、波动率、均线偏离、量比）
        feats = pd.DataFrame(index=df.index)
        feats["r1"] = close.pct_change(1)
        feats["r5"] = close.pct_change(5)
        feats["r20"] = close.pct_change(20)
        feats["vol10"] = feats["r1"].rolling(10).std()
        feats["vol20"] = feats["r1"].rolling(20).std()
        feats["ma20_dist"] = close / close.rolling(20).mean() - 1.0
        feats["vol_ratio"] = (vol / vol.rolling(20).mean()).fillna(1.0).clip(0.2, 5.0)
        target_5d = close.shift(-5) / close - 1.0

        data = feats.copy()
        data["y"] = target_5d
        data = data.dropna()
        if len(data) < oos_days + 120:
            continue

        x_cols = ["r1", "r5", "r20", "vol10", "vol20", "ma20_dist", "vol_ratio"]
        X_all = data[x_cols].to_numpy(dtype=float)
        y_all = data["y"].to_numpy(dtype=float)

        t_hits, t_briers, t_cones = [], [], []
        start_i = len(data) - oos_days
        # 每隔 5 个交易日滚动一次（严格非重叠独立块，杜绝自相关虚高）
        for i in range(start_i, len(data), 5):
            # Purged Gap: 训练集截至 i - 5，杜绝未来 5 日标签泄漏
            tr_end = i - 5
            if tr_end < 100:
                continue
            X_tr, y_tr = X_all[:tr_end], y_all[:tr_end]
            mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0) + 1e-8
            X_tr_n = (X_tr - mu) / sd
            x_now_n = (X_all[i] - mu) / sd

            # 加截距项求解 Ridge (alpha=10.0)
            Xa = np.c_[np.ones(len(X_tr_n)), X_tr_n]
            reg = np.eye(Xa.shape[1]) * 10.0
            reg[0, 0] = 0.0
            beta = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y_tr)

            pred_mu = float(np.r_[1.0, x_now_n] @ beta)
            residuals = y_tr - (Xa @ beta)
            # 残差 Bootstrap 500 次构建厚尾概率分布
            sim_rets = pred_mu + rng.choice(residuals, size=500, replace=True)
            prob_up = float(np.mean(sim_rets > 0.0))
            p10, p90 = float(np.percentile(sim_rets, 10)), float(np.percentile(sim_rets, 90))

            real_y = float(y_all[i])
            real_up = 1.0 if real_y > 0.0 else 0.0

            hit = 1 if ((prob_up >= 0.5 and real_up == 1.0) or (prob_up < 0.5 and real_up == 0.0)) else 0
            brier = (prob_up - real_up) ** 2
            in_cone = 1 if (p10 <= real_y <= p90) else 0

            t_hits.append(hit)
            t_briers.append(brier)
            t_cones.append(in_cone)

        if t_hits:
            dir_hits.extend(t_hits)
            brier_vals.extend(t_briers)
            in_cone_hits.extend(t_cones)
            per_ticker_stats.append(
                {
                    "ticker": tk,
                    "blocks": len(t_hits),
                    "dir_acc_pct": round(float(np.mean(t_hits) * 100.0), 1),
                    "brier": round(float(np.mean(t_briers)), 4),
                    "p10_p90_cov_pct": round(float(np.mean(t_cones) * 100.0), 1),
                }
            )

    if not dir_hits:
        return {"ok": False, "reason": "样本不足，未完成 5 日预测校准审计"}

    avg_acc = round(float(np.mean(dir_hits) * 100.0), 2)
    avg_brier = round(float(np.mean(brier_vals)), 4)
    avg_cov = round(float(np.mean(in_cone_hits) * 100.0), 2)

    # 根据实际覆盖率自动建议尾部缩放系数（目标 80%）
    if avg_cov < 70.0:
        rec_sigma_scale = round(min(1.45, 80.0 / max(avg_cov, 40.0)), 2)
        cov_verdict = f"实际覆盖率 {avg_cov}% 偏窄（低估厚尾风险），建议放大波动缩放系数至 {rec_sigma_scale}x"
    elif avg_cov > 88.0:
        rec_sigma_scale = round(max(0.80, 80.0 / avg_cov), 2)
        cov_verdict = f"实际覆盖率 {avg_cov}% 偏宽，可适度收紧波动缩放系数至 {rec_sigma_scale}x"
    else:
        rec_sigma_scale = 1.0
        cov_verdict = f"实际覆盖率 {avg_cov}% 落在理想校准带 [70%, 88%] 内"

    return {
        "ok": True,
        "tickers_tested": len(per_ticker_stats),
        "total_independent_blocks": len(dir_hits),
        "oos_directional_accuracy_pct": avg_acc,
        "avg_brier_score": avg_brier,
        "p10_p90_empirical_coverage_pct": avg_cov,
        "recommended_calibration": {
            "sigma_scale": rec_sigma_scale,
            "brier_zero_weight_cutoff": 0.245 if avg_brier < 0.245 else 0.235,
            "enable_in_fusion": bool(avg_brier < 0.25 and avg_acc >= 51.0),
        },
        "verdict": cov_verdict,
        "top_calibrated_tickers": sorted(per_ticker_stats, key=lambda x: x["brier"])[:5],
        "worst_calibrated_tickers": sorted(per_ticker_stats, key=lambda x: x["brier"], reverse=True)[:5],
    }


# ==================== 套件 4：杠杆 / 反向 ETF 底层映射消融验证 ====================
def audit_leveraged_etf_mapping_oos(
    ohlcv_map: dict[str, pd.DataFrame],
    *,
    oos_days: int = 252,
) -> dict[str, Any]:
    """
    A/B 对照验证杠杆与反向 ETF（SOXL/SOXS, TQQQ/SQQQ, 07226.HK/07552.HK）：
    - Baseline A：直接拿杠杆 ETF 自身 K 线打分 >= 35 开多（5 日退出）
    - Upgraded B：按底层标的镜像打分 >= 35 且底层 ADX >= 18（横盘震荡损耗期强制空仓）
    """
    rows = []
    for etf_tk, spec in LEVERAGED_ETF_MAP.items():
        if etf_tk not in ohlcv_map or spec.underlying not in ohlcv_map:
            continue
        etf_df = ohlcv_map[etf_tk]
        und_df = ohlcv_map[spec.underlying]
        if len(etf_df) < oos_days + 80 or len(und_df) < oos_days + 80:
            continue

        ef = _compute_point_in_time_features(etf_df).tail(oos_days + 10)
        uf = _compute_point_in_time_features(und_df)
        cost_rt = COST_HK_ROUNDTRIP if etf_tk.endswith(".HK") else COST_US_ROUNDTRIP
        sign = 1.0 if spec.leverage > 0 else -1.0

        # T+1 开盘买入，持有 5 天收盘卖出的净收益
        fwd5 = (ef["Close"].shift(-5) / ef["Open"].shift(-1) - 1.0 - cost_rt) * 100.0
        u_score = uf["signal_score"].reindex(ef.index).ffill()
        u_adx = uf["adx14"].reindex(ef.index).ffill()

        mask_a = ef["signal_score"] >= 35.0
        mask_b = ((u_score * sign) >= 35.0) & (u_adx >= 18.0)

        ret_a = fwd5[mask_a].dropna()
        ret_b = fwd5[mask_b].dropna()

        rows.append(
            {
                "ticker": etf_tk,
                "underlying": spec.underlying,
                "leverage": spec.leverage,
                "naive_trades": int(len(ret_a)),
                "naive_avg_ret_pct": round(float(ret_a.mean()), 3) if len(ret_a) else 0.0,
                "naive_win_rate_pct": round(float((ret_a > 0).mean() * 100.0), 1) if len(ret_a) else 0.0,
                "mapped_trades": int(len(ret_b)),
                "mapped_avg_ret_pct": round(float(ret_b.mean()), 3) if len(ret_b) else 0.0,
                "mapped_win_rate_pct": round(float((ret_b > 0).mean() * 100.0), 1) if len(ret_b) else 0.0,
                "filtered_decay_signals": int(max(0, len(ret_a) - len(ret_b))),
            }
        )

    if not rows:
        return {"ok": False, "reason": "数据仓中缺少杠杆 ETF 及其底层标的配对数据"}

    avg_naive = round(float(np.mean([r["naive_avg_ret_pct"] for r in rows])), 3)
    avg_mapped = round(float(np.mean([r["mapped_avg_ret_pct"] for r in rows])), 3)
    return {
        "ok": True,
        "pairs_tested": len(rows),
        "naive_mean_5d_net_ret_pct": avg_naive,
        "mapped_mean_5d_net_ret_pct": avg_mapped,
        "improvement_pct": round(avg_mapped - avg_naive, 3),
        "details": rows,
    }


# ==================== 套件 5：6 大经典策略全池 OOS 淘汰赛 ====================
def _run_vectorized_strategy_trades(
    df: pd.DataFrame,
    entry_sig: pd.Series,
    exit_sig: pd.Series,
    cost_rt: float,
    max_hold: int = 15,
) -> list[float]:
    """严格 T+1 开盘买入、触发退出信号或超期后次日开盘卖出，扣双边成本。"""
    opens = df["Open"].to_numpy(dtype=float)
    ent = entry_sig.fillna(False).to_numpy(dtype=bool)
    ext = exit_sig.fillna(False).to_numpy(dtype=bool)
    n = len(df)
    rets: list[float] = []
    i = 0
    while i < n - 2:
        if ent[i]:
            e_idx = i + 1
            e_px = opens[e_idx]
            if e_px <= 0:
                i += 1
                continue
            x_idx = min(n - 1, e_idx + max_hold)
            for j in range(e_idx, min(n - 1, e_idx + max_hold)):
                if ext[j]:
                    x_idx = j + 1
                    break
            x_px = opens[x_idx]
            rets.append((x_px / e_px - 1.0 - cost_rt) * 100.0)
            i = x_idx + 1
        else:
            i += 1
    return rets


def audit_classic_strategies_tournament(
    ohlcv_map: dict[str, pd.DataFrame],
    *,
    oos_days: int = 252,
) -> dict[str, Any]:
    """
    对 Strategy Lab 中的 6 大经典策略进行全池大样本 OOS 淘汰赛：
    - 统计总笔数、真实胜率、扣费后单笔净期望、盈亏比
    - 拆解「趋势市 (ADX>=20)」vs「震荡市 (ADX<20)」适配度
    - 自动输出白名单（淘汰负期望策略）
    """
    strategy_names = [
        "MA_Cross(10/30)",
        "Supertrend(10,3)",
        "RSI2_MeanRev(<10)",
        "Bollinger_Reversion",
        "Donchian_Breakout(20)",
        "MA_RSI_Combo",
    ]
    buckets: dict[str, dict[str, list[float]]] = {
        name: {"all": [], "trend": [], "chop": []} for name in strategy_names
    }

    for tk, raw_df in ohlcv_map.items():
        if tk.startswith("^") or tk in LEVERAGED_ETF_MAP or raw_df is None or len(raw_df) < oos_days + 80:
            continue
        feat = _compute_point_in_time_features(raw_df)
        sub = feat.tail(oos_days).copy()
        if len(sub) < 60:
            continue

        c = sub["Close"]
        h = sub["High"]
        l = sub["Low"]
        cost_rt = COST_HK_ROUNDTRIP if tk.endswith(".HK") else COST_US_ROUNDTRIP
        is_trend = sub["adx14"] >= 20.0

        # 1. MA Cross 10/30
        ma10, ma30 = c.rolling(10).mean(), c.rolling(30).mean()
        s1_ent = (ma10 > ma30) & (ma10.shift(1) <= ma30.shift(1))
        s1_ext = ma10 < ma30

        # 2. Supertrend
        s2_ent = (sub["st_dir"] == 1) & (sub["st_dir"].shift(1) == -1)
        s2_ext = sub["st_dir"] == -1

        # 3. RSI(2) 均值回归（需站上年线/MA50防接飞刀）
        d = c.diff()
        g2 = d.clip(lower=0.0).rolling(2).mean()
        l2 = (-d.clip(upper=0.0)).rolling(2).mean().replace(0, np.nan)
        rsi2 = (100.0 - 100.0 / (1.0 + g2 / l2)).fillna(50.0)
        s3_ent = (rsi2 < 10.0) & (c > sub["ma50"])
        s3_ext = (rsi2 > 75.0) | (c > c.rolling(5).mean())

        # 4. Bollinger 下轨回归
        bb_mid = c.rolling(20).mean()
        bb_std = c.rolling(20).std()
        s4_ent = (c < (bb_mid - 2.0 * bb_std)) & (c > sub["ma50"] * 0.95)
        s4_ext = c >= bb_mid

        # 5. Donchian 20 日通道突破
        dc_high = h.rolling(20).max().shift(1)
        dc_low = l.rolling(10).min().shift(1)
        s5_ent = c > dc_high
        s5_ext = c < dc_low

        # 6. MA + RSI 组合顺势
        s6_ent = (c > sub["ema20"]) & (sub["ema20"] > sub["ema60"]) & (sub["rsi14"] >= 50) & (sub["rsi14"] <= 68)
        s6_ext = (c < sub["ema20"]) | (sub["rsi14"] > 78)

        specs = [
            ("MA_Cross(10/30)", s1_ent, s1_ext, 20),
            ("Supertrend(10,3)", s2_ent, s2_ext, 25),
            ("RSI2_MeanRev(<10)", s3_ent, s3_ext, 6),
            ("Bollinger_Reversion", s4_ent, s4_ext, 10),
            ("Donchian_Breakout(20)", s5_ent, s5_ext, 25),
            ("MA_RSI_Combo", s6_ent, s6_ext, 15),
        ]

        for name, ent, ext, mh in specs:
            r_all = _run_vectorized_strategy_trades(sub, ent, ext, cost_rt, max_hold=mh)
            r_tr = _run_vectorized_strategy_trades(sub, ent & is_trend, ext, cost_rt, max_hold=mh)
            r_ch = _run_vectorized_strategy_trades(sub, ent & (~is_trend), ext, cost_rt, max_hold=mh)
            buckets[name]["all"].extend(r_all)
            buckets[name]["trend"].extend(r_tr)
            buckets[name]["chop"].extend(r_ch)

    leaderboard = []
    whitelist = []
    for name, d in buckets.items():
        arr = np.array(d["all"], dtype=float)
        if len(arr) == 0:
            continue
        wins = arr[arr > 0]
        losses = arr[arr < 0]
        pf = float(wins.sum() / abs(losses.sum())) if len(losses) and abs(losses.sum()) > 1e-9 else 0.0
        avg_r = float(arr.mean())
        wr = float(len(wins) / len(arr) * 100.0)
        tr_avg = round(float(np.mean(d["trend"])), 3) if d["trend"] else None
        ch_avg = round(float(np.mean(d["chop"])), 3) if d["chop"] else None

        passed = bool(len(arr) >= 30 and avg_r > 0.15 and pf >= 1.15)
        if passed:
            whitelist.append(name)

        best_regime = "趋势市" if (tr_avg is not None and (ch_avg is None or tr_avg >= ch_avg)) else "震荡市"
        leaderboard.append(
            {
                "strategy": name,
                "oos_trades": int(len(arr)),
                "win_rate_pct": round(wr, 1),
                "avg_net_ret_pct": round(avg_r, 3),
                "profit_factor": round(pf, 2),
                "trend_regime_avg_pct": tr_avg,
                "chop_regime_avg_pct": ch_avg,
                "best_regime": best_regime,
                "status": "🟢 保留(白名单)" if passed else "🔴 淘汰/观察",
            }
        )

    leaderboard.sort(key=lambda x: x["avg_net_ret_pct"], reverse=True)
    return {
        "leaderboard": leaderboard,
        "whitelist": whitelist,
    }


# ==================== 总控入口：全系统联合审计 ====================
def run_full_system_audit(
    ohlcv_map: dict[str, pd.DataFrame],
    bench_map: dict[str, pd.DataFrame],
    *,
    oos_days: int = 252,
) -> dict[str, Any]:
    # 过滤出非杠杆、非基准的常规股票池用于融合双轨验证
    core_stock_map = {
        tk: df
        for tk, df in ohlcv_map.items()
        if (not tk.startswith("^")) and (tk not in LEVERAGED_ETF_MAP)
    }

    dual_horizon = run_dual_horizon_validation(core_stock_map, bench_map, oos_days=oos_days)
    forecaster_audit = audit_five_day_forecaster_oos(core_stock_map, oos_days=oos_days, max_tickers=25)
    leveraged_audit = audit_leveraged_etf_mapping_oos(ohlcv_map, oos_days=oos_days)
    strategy_tournament = audit_classic_strategies_tournament(core_stock_map, oos_days=oos_days)

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "dataset_summary": {
            "total_loaded_tickers": len(ohlcv_map),
            "core_stocks_for_fusion": len(core_stock_map),
            "benchmarks_loaded": sorted(bench_map.keys()),
            "oos_days": oos_days,
        },
        "suite_1_dual_horizon_fusion": dual_horizon,
        "suite_2_forecaster_calibration": forecaster_audit,
        "suite_3_leveraged_etf_ablation": leveraged_audit,
        "suite_4_classic_strategy_tournament": strategy_tournament,
    }
