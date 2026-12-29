from dataclasses import dataclass
import numpy as np
import pandas as pd

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService


@dataclass
class HMMRegimeResult:
    symbol: str
    as_of_date: str
    current_state: str
    probs: dict[str, float]            # {"低波多头": %, "震荡分化": %, "高波防御": %}
    position_multiplier: float         # 连续平滑仓位系数 (0.35 ~ 1.00)
    history_df: pd.DataFrame           # Close, state_label, p_bull, p_neutral, p_bear


def _logsumexp(arr: np.ndarray, axis: int | None = None) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True) + 1e-300)
    return np.squeeze(res, axis=axis) if axis is not None else float(res)


class GaussianHMMRegime:
    """纯 NumPy 3 状态对角高斯隐马尔可夫模型（Baum-Welch EM 估计）。"""

    def __init__(self, data_service: MarketDataService | None = None, n_states: int = 3, n_iter: int = 25):
        self.data_service = data_service or MarketDataService()
        self.n_states = n_states
        self.n_iter = n_iter

    @staticmethod
    def _log_gaussian_diag(X: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
        # X: (T, D), means: (K, D), variances: (K, D) -> (T, K)
        T, D = X.shape
        K = means.shape[0]
        log_prob = np.zeros((T, K), dtype=float)
        for k in range(K):
            diff = X - means[k]
            v = np.maximum(variances[k], 1e-3)
            log_prob[:, k] = -0.5 * (D * np.log(2.0 * np.pi) + np.sum(np.log(v)) + np.sum((diff ** 2) / v, axis=1))
        return log_prob

    def _fit_em(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T, D = X.shape
        K = self.n_states

        # 用特征分位数确定性初始化，保证收敛稳定可复现
        score = X[:, 0] - 0.8 * X[:, 1]
        q_edges = np.quantile(score, np.linspace(0, 1, K + 1))
        means = np.zeros((K, D), dtype=float)
        variances = np.ones((K, D), dtype=float)
        for k in range(K):
            mask = (score >= q_edges[k]) & (score <= q_edges[k + 1] + 1e-9)
            sub = X[mask] if mask.sum() >= 5 else X
            means[k] = sub.mean(axis=0)
            variances[k] = np.maximum(sub.var(axis=0), 0.1)

        log_pi = np.log(np.full(K, 1.0 / K))
        A = np.full((K, K), 0.1 / max(K - 1, 1))
        np.fill_diagonal(A, 0.9)
        log_A = np.log(A)

        gamma = np.full((T, K), 1.0 / K)

        for _ in range(self.n_iter):
            log_B = self._log_gaussian_diag(X, means, variances)

            # Forward
            log_alpha = np.zeros((T, K), dtype=float)
            log_alpha[0] = log_pi + log_B[0]
            for t in range(1, T):
                log_alpha[t] = log_B[t] + _logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)

            # Backward
            log_beta = np.zeros((T, K), dtype=float)
            for t in range(T - 2, -1, -1):
                log_beta[t] = _logsumexp(log_A + log_B[t + 1][None, :] + log_beta[t + 1][None, :], axis=1)

            # Posteriors
            log_gamma = log_alpha + log_beta
            log_gamma -= _logsumexp(log_gamma, axis=1)[:, None]
            gamma = np.exp(log_gamma)

            # Transition posteriors
            log_xi_sum = np.full((K, K), -np.inf)
            for t in range(T - 1):
                log_xi_t = log_alpha[t][:, None] + log_A + log_B[t + 1][None, :] + log_beta[t + 1][None, :]
                log_xi_t -= _logsumexp(log_xi_t)
                log_xi_sum = np.logaddexp(log_xi_sum, log_xi_t)

            # M-step
            log_pi = np.log(np.maximum(gamma[0], 1e-8))
            log_pi -= _logsumexp(log_pi)

            xi_sum = np.exp(log_xi_sum) + 1e-6
            A_new = xi_sum / xi_sum.sum(axis=1, keepdims=True)
            log_A = np.log(np.maximum(A_new, 1e-8))

            nk = gamma.sum(axis=0) + 1e-6
            for k in range(K):
                means[k] = (gamma[:, k][:, None] * X).sum(axis=0) / nk[k]
                diff = X - means[k]
                variances[k] = np.maximum((gamma[:, k][:, None] * (diff ** 2)).sum(axis=0) / nk[k], 0.05)

        return gamma, means, variances

    def fit_predict(self, symbol: str = "SPY", period: str = "3y") -> HMMRegimeResult:
        sym = normalize_ticker(symbol)
        df = self.data_service.get_ohlcv(sym, period=period)
        if df is None or len(df) < 120:
            raise ValueError(f"{sym} 历史数据不足（至少需要 120 根 K 线）以拟合 HMM 状态模型。")

        close = df["Close"].astype(float)
        ret = close.pct_change()
        vol10 = ret.rolling(10).std() * np.sqrt(252.0)

        feat = pd.DataFrame({"ret": ret, "vol": vol10}).dropna()
        X_raw = feat.to_numpy(dtype=float)
        X_std = (X_raw - X_raw.mean(axis=0)) / np.maximum(X_raw.std(axis=0), 1e-8)

        gamma, means, _ = self._fit_em(X_std)

        # 按“高收益 - 波动率惩罚”从高到低映射为：低波多头 > 震荡分化 > 高波防御
        rank_score = means[:, 0] - 0.8 * means[:, 1]
        order = np.argsort(rank_score)[::-1]
        p_bull = gamma[:, order[0]]
        p_neutral = gamma[:, order[1]]
        p_bear = gamma[:, order[2]]

        labels = np.array(["低波多头", "震荡分化", "高波防御"])
        dom_idx = np.argmax(np.column_stack([p_bull, p_neutral, p_bear]), axis=1)

        hist_df = pd.DataFrame(
            {
                "Close": close.loc[feat.index],
                "state_label": labels[dom_idx],
                "p_bull": np.round(p_bull * 100.0, 1),
                "p_neutral": np.round(p_neutral * 100.0, 1),
                "p_bear": np.round(p_bear * 100.0, 1),
            },
            index=feat.index,
        )

        last_b, last_n, last_r = float(p_bull[-1]), float(p_neutral[-1]), float(p_bear[-1])
        mult = round(1.0 * last_b + 0.70 * last_n + 0.35 * last_r, 2)

        return HMMRegimeResult(
            symbol=sym,
            as_of_date=hist_df.index[-1].strftime("%Y-%m-%d"),
            current_state=str(hist_df["state_label"].iloc[-1]),
            probs={
                "低波多头": round(last_b * 100.0, 1),
                "震荡分化": round(last_n * 100.0, 1),
                "高波防御": round(last_r * 100.0, 1),
            },
            position_multiplier=mult,
            history_df=hist_df,
        )
