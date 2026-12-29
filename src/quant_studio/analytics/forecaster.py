from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService


@dataclass
class FiveDayForecastReport:
    ticker: str
    as_of_date: str
    last_price: float
    expected_5d_return_pct: float
    expected_5d_price: float
    p10_5d_price: float
    p50_5d_price: float
    p90_5d_price: float
    prob_up_5d_pct: float
    daily_ewma_vol_pct: float
    oos_directional_accuracy_pct: float
    oos_sample_count: int
    signal_summary: str
    forecast_table: pd.DataFrame
    feature_contributions: dict[str, float]
    # 新增校准字段（默认值兼容旧页面）
    brier_score: float = 0.25
    reliability_weight: float = 0.0    # 0~1：样本外表现优于随机时才赋予更高融合权重
    effective_oos_blocks: int = 0      # 折算非重叠 5 日独立样本块数
    selected_alpha: float = 80.0


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _build_features(df: pd.DataFrame, bench_close: pd.Series | None = None) -> pd.DataFrame:
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float).replace(0, np.nan)

    ret1 = close.pct_change()
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean().replace(0, np.nan)
    rsi14 = 100.0 - (100.0 / (1.0 + gain / loss))

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std().replace(0, np.nan)
    bb_z = (close - ma20) / (2.0 * std20)

    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr_pct = tr.rolling(14).mean() / close

    rel_5d = pd.Series(0.0, index=df.index)
    rel_20d = pd.Series(0.0, index=df.index)
    if bench_close is not None and not bench_close.empty:
        b_aligned = bench_close.reindex(df.index).ffill()
        rel_5d = (close.pct_change(5) - b_aligned.pct_change(5)).fillna(0.0)
        rel_20d = (close.pct_change(20) - b_aligned.pct_change(20)).fillna(0.0)

    feats = pd.DataFrame(
        {
            "ret_1d": ret1,
            "roc_5d": close.pct_change(5),
            "roc_20d": close.pct_change(20),
            "rel_bench_5d": rel_5d,
            "rel_bench_20d": rel_20d,
            "dist_ma20": close / ma20 - 1.0,
            "rsi14_centered": (rsi14 - 50.0) / 50.0,
            "bb_z": bb_z,
            "vol_ratio20": (vol / vol.rolling(20).mean()).clip(0.2, 5.0) - 1.0,
            "atr_pct": atr_pct,
        },
        index=df.index,
    )
    return feats.replace([np.inf, -np.inf], np.nan)


def _fit_ridge(X_train: np.ndarray, y_train: np.ndarray, alpha: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
    mu = X_train.mean(axis=0)
    sd = np.maximum(X_train.std(axis=0), 1e-8)
    Xs = np.clip((X_train - mu) / sd, -3.5, 3.5)
    y_mean = float(y_train.mean())
    yc = y_train - y_mean
    A = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
    w = np.linalg.solve(A, Xs.T @ yc)
    resid_std = max(float(np.std(yc - Xs @ w)), 0.5)
    return w, y_mean, mu, sd, resid_std


def _select_alpha_purged_cv(X: np.ndarray, y: np.ndarray, horizon: int) -> float:
    """时间序列 Purged 扩展窗口交叉验证，自动挑选最稳健的 L2 正则强度。"""
    candidates = [20.0, 60.0, 150.0, 400.0, 1000.0]
    n = len(X)
    if n < 120:
        return 150.0

    splits = [int(n * 0.5), int(n * 0.67), int(n * 0.83)]
    scores: dict[float, list[float]] = {a: [] for a in candidates}

    for i, val_start in enumerate(splits):
        val_end = splits[i + 1] if i + 1 < len(splits) else n
        train_end = val_start - horizon
        if train_end < 50 or val_end - val_start < 10:
            continue
        X_tr, y_tr = X[:train_end], y[:train_end]
        X_va, y_va = X[val_start:val_end], y[val_start:val_end]
        for a in candidates:
            w, ym, mu, sd, _ = _fit_ridge(X_tr, y_tr, alpha=a)
            Xvs = np.clip((X_va - mu) / sd, -3.5, 3.5)
            pred = ym + Xvs @ w
            scores[a].append(float(np.mean((y_va - pred) ** 2)))

    avg_mse = {a: float(np.mean(v)) for a, v in scores.items() if v}
    if not avg_mse:
        return 150.0
    best_mse = min(avg_mse.values())
    # 在误差接近最优（<= +0.5%）的候选中偏爱更强正则（防过拟合）
    for a in sorted(avg_mse.keys(), reverse=True):
        if avg_mse[a] <= best_mse * 1.005:
            return a
    return min(avg_mse, key=avg_mse.get)


class FiveDayForecaster:
    """波动率标准化 Ridge + Purged CV + Brier 校准 + 残差 Bootstrap 厚尾锥预测引擎。"""

    def __init__(self, data_service: MarketDataService | None = None):
        self.data_service = data_service or MarketDataService()

    def forecast(self, ticker: str, period: str = "2y", n_sims: int = 1500, seed: int = 42) -> FiveDayForecastReport:
        sym = normalize_ticker(ticker)
        df = self.data_service.get_ohlcv(sym, period=period)
        if df is None or len(df) < 160:
            raise ValueError(f"{sym} 历史行情不足（建议至少 160 根 K 线），无法执行样本外校准预测。")

        bench_sym = "^HSI" if sym.endswith(".HK") else "SPY"
        bench_close = None
        try:
            bdf = self.data_service.get_ohlcv(bench_sym, period=period)
            if bdf is not None and not bdf.empty:
                bench_close = bdf["Close"].astype(float)
        except Exception:
            pass

        feats = _build_features(df, bench_close=bench_close).dropna()
        close = df["Close"].loc[feats.index].astype(float)
        log_ret1 = np.log(close / close.shift(1))
        ewma_vol_s = log_ret1.ewm(span=20, min_periods=10).std().clip(lower=0.004)

        valid_mask = ewma_vol_s.notna()
        feats = feats.loc[valid_mask]
        close = close.loc[valid_mask]
        log_ret1 = log_ret1.loc[valid_mask]
        ewma_vol_s = ewma_vol_s.loc[valid_mask]

        ewma_vol = float(ewma_vol_s.iloc[-1])
        X_all = feats.to_numpy(dtype=float)
        x_latest = X_all[-1]
        last_price = float(close.iloc[-1])
        as_of_date = feats.index[-1].strftime("%Y-%m-%d")

        # 1. 目标标准化：z_{t,5} = ln(P_{t+5}/P_t) / (ewma_vol_t * sqrt(5))，截断至 [-4, 4]
        raw_y5 = np.log(close.shift(-5) / close).to_numpy(dtype=float)
        vol_arr = ewma_vol_s.to_numpy(dtype=float)
        z5_all = np.clip(raw_y5 / (vol_arr * np.sqrt(5.0)), -4.0, 4.0)

        # 用历史样本前 70% 做 Purged CV 挑选 5 日正则强度
        valid5_init = np.isfinite(z5_all)
        alpha_5 = _select_alpha_purged_cv(X_all[valid5_init], z5_all[valid5_init], horizon=5)

        # 2. Purged 滚动样本外检验（最近约 125 交易日，严格留出 5 日隔离带）
        start_eval = max(90, len(feats) - 130)
        oos_hits = 0
        oos_total = 0
        brier_terms: list[float] = []

        for t in range(start_eval, len(feats) - 5):
            train_end = t - 5
            X_tr, y_tr = X_all[:train_end], z5_all[:train_end]
            v = np.isfinite(y_tr)
            if v.sum() < 60 or not np.isfinite(z5_all[t]):
                continue
            w, ym, mu, sd, r_std = _fit_ridge(X_tr[v], y_tr[v], alpha=alpha_5)
            x_t = np.clip((X_all[t] - mu) / sd, -3.5, 3.5)
            pred_z = ym + float(x_t @ w)
            actual_z = float(z5_all[t])

            p_up_t = _norm_cdf(pred_z / r_std)
            outcome = 1.0 if actual_z > 0 else 0.0
            brier_terms.append((p_up_t - outcome) ** 2)
            oos_total += 1
            if (pred_z >= 0 and actual_z >= 0) or (pred_z < 0 and actual_z < 0):
                oos_hits += 1

        oos_acc = round(oos_hits / oos_total * 100.0, 1) if oos_total > 0 else 50.0
        brier = round(float(np.mean(brier_terms)), 4) if brier_terms else 0.25
        eff_blocks = max(1, oos_total // 5) if oos_total > 0 else 0

        # 可靠性权重：相对随机猜测（胜率50%，Brier=0.25）有显著优势时才放大权重
        if eff_blocks < 10 or brier >= 0.255 or oos_acc <= 49.0:
            reliability = 0.0
        else:
            acc_skill = min(1.0, max(0.0, (oos_acc - 50.0) / 12.0))
            brier_skill = min(1.0, max(0.0, (0.25 - brier) / 0.03))
            sample_shrink = min(1.0, eff_blocks / 20.0)
            reliability = round((0.5 * acc_skill + 0.5 * brier_skill) * sample_shrink, 2)

        # 3. 逐视界 h = 1..5 拟合标准化收益预测，并按可靠性向 0 收缩防过度自信
        pred_cum_log_rets: list[float] = []
        feat_contrib: dict[str, float] = {}
        shrink_mult = 0.35 + 0.65 * reliability

        for h in range(1, 6):
            raw_yh = np.log(close.shift(-h) / close).to_numpy(dtype=float)
            zh = np.clip(raw_yh / (vol_arr * np.sqrt(h)), -4.0, 4.0)
            vh = np.isfinite(zh)
            ah = alpha_5 if h == 5 else _select_alpha_purged_cv(X_all[vh], zh[vh], horizon=h)
            w, ym, mu, sd, _ = _fit_ridge(X_all[vh], zh[vh], alpha=ah)
            x_norm = np.clip((x_latest - mu) / sd, -3.5, 3.5)
            pred_z = float(np.clip(ym + float(x_norm @ w), -1.8, 1.8)) * shrink_mult
            pred_log_ret = pred_z * ewma_vol * np.sqrt(h)
            pred_cum_log_rets.append(float(pred_log_ret))
            if h == 5:
                scale_pct = ewma_vol * np.sqrt(5.0) * shrink_mult * 100.0
                feat_contrib = {
                    col: round(float(x_norm[i] * w[i] * scale_pct), 2)
                    for i, col in enumerate(feats.columns)
                }

        # 4. 历史标准化残差 Bootstrap 厚尾模拟（保留真实偏度与极端跳空风险）
        std_resids = (log_ret1 / ewma_vol_s).replace([np.inf, -np.inf], np.nan).dropna().clip(-5.0, 5.0).to_numpy()
        std_resids = std_resids - float(std_resids.mean())
        daily_drifts = np.diff([0.0] + pred_cum_log_rets)

        rng = np.random.default_rng(seed)
        sampled_z = rng.choice(std_resids, size=(n_sims, 5), replace=True)
        sim_log_paths = np.cumsum(daily_drifts[None, :] + sampled_z * ewma_vol, axis=1)
        sim_prices = last_price * np.exp(sim_log_paths)

        future_dates = pd.bdate_range(start=feats.index[-1] + pd.Timedelta(days=1), periods=5)
        rows = []
        for idx_h in range(5):
            day_px = sim_prices[:, idx_h]
            rows.append(
                {
                    "预测交易日": future_dates[idx_h].strftime("%Y-%m-%d"),
                    "Ridge期望价": round(float(last_price * np.exp(pred_cum_log_rets[idx_h])), 2),
                    "P10悲观下沿": round(float(np.percentile(day_px, 10)), 2),
                    "P50中性中枢": round(float(np.percentile(day_px, 50)), 2),
                    "P90乐观上沿": round(float(np.percentile(day_px, 90)), 2),
                }
            )
        f_table = pd.DataFrame(rows)

        day5_prices = sim_prices[:, -1]
        prob_up = round(float((day5_prices > last_price).mean() * 100.0), 1)
        exp_5d_px = float(f_table["Ridge期望价"].iloc[-1])
        exp_5d_ret = round((exp_5d_px / last_price - 1.0) * 100.0, 2)

        if reliability <= 0.05:
            summary = (
                f"样本外校准偏弱（方向胜率 {oos_acc}%，Brier={brier}，独立样本块≈{eff_blocks}），"
                f"已自动将预测漂移大幅向 0 收缩，当前区间主要反映历史厚尾波动范围。"
            )
        elif prob_up >= 58.0:
            summary = f"模型偏向看多（上涨概率 {prob_up}%，预期 {exp_5d_ret:+.2f}%），样本外胜率 {oos_acc}%（Brier={brier}，可靠性 {reliability}）。"
        elif prob_up <= 42.0:
            summary = f"模型偏向谨慎（上涨概率 {prob_up}%，预期 {exp_5d_ret:+.2f}%），样本外胜率 {oos_acc}%（Brier={brier}，可靠性 {reliability}）。"
        else:
            summary = f"多空概率均衡（上涨概率 {prob_up}%），参考波动区间 [{f_table['P10悲观下沿'].iloc[-1]}, {f_table['P90乐观上沿'].iloc[-1]}]。"

        return FiveDayForecastReport(
            ticker=sym,
            as_of_date=as_of_date,
            last_price=round(last_price, 2),
            expected_5d_return_pct=exp_5d_ret,
            expected_5d_price=exp_5d_px,
            p10_5d_price=float(f_table["P10悲观下沿"].iloc[-1]),
            p50_5d_price=float(f_table["P50中性中枢"].iloc[-1]),
            p90_5d_price=float(f_table["P90乐观上沿"].iloc[-1]),
            prob_up_5d_pct=prob_up,
            daily_ewma_vol_pct=round(ewma_vol * 100.0, 2),
            oos_directional_accuracy_pct=oos_acc,
            oos_sample_count=oos_total,
            signal_summary=summary,
            forecast_table=f_table,
            feature_contributions=feat_contrib,
            brier_score=brier,
            reliability_weight=reliability,
            effective_oos_blocks=eff_blocks,
            selected_alpha=alpha_5,
        )
