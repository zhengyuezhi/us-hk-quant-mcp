from dataclasses import dataclass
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
    forecast_table: pd.DataFrame       # date, ridge_price, p10, p50, p90
    feature_contributions: dict[str, float]


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float).replace(0, np.nan)

    ret1 = close.pct_change()
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean().replace(0, np.nan)
    rs = gain / loss
    rsi14 = 100.0 - (100.0 / (1.0 + rs))

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std().replace(0, np.nan)
    bb_z = (close - ma20) / (2.0 * std20)

    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr_pct = tr.rolling(14).mean() / close

    feats = pd.DataFrame(
        {
            "ret_1d": ret1,
            "roc_5d": close.pct_change(5),
            "roc_20d": close.pct_change(20),
            "dist_ma20": close / ma20 - 1.0,
            "rsi14_centered": (rsi14 - 50.0) / 50.0,
            "bb_z": bb_z,
            "vol_ratio20": (vol / vol.rolling(20).mean()).clip(0.2, 5.0) - 1.0,
            "atr_pct": atr_pct,
        },
        index=df.index,
    )
    return feats.replace([np.inf, -np.inf], np.nan)


def _fit_ridge(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 25.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = X_train.mean(axis=0)
    sd = np.maximum(X_train.std(axis=0), 1e-8)
    Xs = (X_train - mu) / sd
    y_mean = float(y_train.mean())
    yc = y_train - y_mean
    A = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
    w = np.linalg.solve(A, Xs.T @ yc)
    return w, y_mean, mu, sd


class FiveDayForecaster:
    """基于 L2 Ridge 回归 + EWMA 波动率蒙特卡洛锥的未来 5 个交易日概率预测引擎。"""

    def __init__(self, data_service: MarketDataService | None = None, ridge_alpha: float = 25.0):
        self.data_service = data_service or MarketDataService()
        self.ridge_alpha = ridge_alpha

    def forecast(self, ticker: str, period: str = "2y", n_sims: int = 1000, seed: int = 42) -> FiveDayForecastReport:
        sym = normalize_ticker(ticker)
        df = self.data_service.get_ohlcv(sym, period=period)
        if df is None or len(df) < 150:
            raise ValueError(f"{sym} 历史行情不足（需至少 150 根 K 线），无法训练 5 日概率预测模型。")

        feats = _build_features(df).dropna()
        close = df["Close"].loc[feats.index].astype(float)
        log_ret1 = np.log(close / close.shift(1)).dropna()
        ewma_vol = float(log_ret1.ewm(span=20).std().iloc[-1])
        ewma_vol = max(ewma_vol, 0.005)

        X_all = feats.to_numpy(dtype=float)
        x_latest = X_all[-1]
        last_price = float(close.iloc[-1])
        as_of_date = feats.index[-1].strftime("%Y-%m-%d")

        # 1. 样本外滚动回验（最近 60 交易日，每 5 天非重叠测试一次 5 日方向准确率）
        y5_all = np.log(close.shift(-5) / close).to_numpy(dtype=float)
        oos_hits = 0
        oos_total = 0
        start_eval = max(80, len(feats) - 65)
        for t in range(start_eval, len(feats) - 5, 5):
            X_tr = X_all[: t - 5]
            y_tr = y5_all[: t - 5]
            valid = np.isfinite(y_tr)
            if valid.sum() < 40:
                continue
            w, ym, mu, sd = _fit_ridge(X_tr[valid], y_tr[valid], alpha=self.ridge_alpha)
            pred_t = ym + float(((X_all[t] - mu) / sd) @ w)
            actual_t = float(y5_all[t])
            if np.isfinite(actual_t):
                oos_total += 1
                if (pred_t >= 0 and actual_t >= 0) or (pred_t < 0 and actual_t < 0):
                    oos_hits += 1

        oos_acc = round((oos_hits / oos_total * 100.0), 1) if oos_total > 0 else 50.0

        # 2. 分别拟合未来 h = 1, 2, 3, 4, 5 日的对数收益预测
        pred_cum_log_rets: list[float] = []
        feat_contrib: dict[str, float] = {}

        for h in range(1, 6):
            yh = np.log(close.shift(-h) / close).to_numpy(dtype=float)
            valid = np.isfinite(yh)
            w, ym, mu, sd = _fit_ridge(X_all[valid], yh[valid], alpha=self.ridge_alpha)
            x_norm = (x_latest - mu) / sd
            raw_pred = ym + float(x_norm @ w)
            # 风控截断：防止极端特征导致预测偏离超过 2.5 倍区间波动率
            cap = 2.5 * ewma_vol * np.sqrt(h)
            clipped_pred = float(np.clip(raw_pred, -cap, cap))
            pred_cum_log_rets.append(clipped_pred)
            if h == 5:
                feat_contrib = {
                    col: round(float(x_norm[i] * w[i] * 100.0), 2)
                    for i, col in enumerate(feats.columns)
                }

        # 3. 构造未来 5 日逐日漂移 + 1000 次蒙特卡洛概率锥
        daily_drifts = np.diff([0.0] + pred_cum_log_rets)
        rng = np.random.default_rng(seed)
        shocks = rng.normal(loc=0.0, scale=ewma_vol, size=(n_sims, 5))
        sim_log_paths = np.cumsum(daily_drifts[None, :] + shocks, axis=1)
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

        if oos_acc < 50.0:
            summary = f"样本外历史方向胜率偏低（{oos_acc}%），该标的短期随机性较强，预测区间仅作波动率参考，不宜据此重仓博弈。"
        elif prob_up >= 58.0:
            summary = f"未来 5 日模型偏向看多（上涨概率 {prob_up}%，预期 {exp_5d_ret:+.2f}%），样本外胜率 {oos_acc}%，可结合止损位逢低关注。"
        elif prob_up <= 42.0:
            summary = f"未来 5 日模型偏向谨慎（上涨概率仅 {prob_up}%，预期 {exp_5d_ret:+.2f}%），样本外胜率 {oos_acc}%，注意防范短期回调。"
        else:
            summary = f"未来 5 日多空信号均衡（上涨概率 {prob_up}%），大概率在 [{f_table['P10悲观下沿'].iloc[-1]}, {f_table['P90乐观上沿'].iloc[-1]}] 区间内震荡。"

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
        )
