from dataclasses import dataclass
import numpy as np
import pandas as pd

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService


@dataclass
class HMMParams:
    means: np.ndarray          # (K, D)
    variances: np.ndarray      # (K, D)
    log_pi: np.ndarray         # (K,)
    log_A: np.ndarray          # (K, K)
    order: np.ndarray          # 状态索引排序：低波多头 -> 震荡分化 -> 高波防御
    scaler_mean: np.ndarray    # (D,)
    scaler_std: np.ndarray     # (D,)


@dataclass
class HMMRegimeResult:
    symbol: str
    as_of_date: str
    current_state: str
    probs: dict[str, float]            # {"低波多头": %, "震荡分化": %, "高波防御": %}
    position_multiplier: float         # 连续平滑仓位系数 (0.35 ~ 1.00)
    history_df: pd.DataFrame           # Date索引: Close, state_label, p_bull, p_neutral, p_bear, position_multiplier
    causal_mode: str = "expanding"     # expanding / forward_filter / smoothed
    warmup_days: int = 0               # expanding 模式下留作初始拟合的预热交易日数
    last_refit_date: str = ""          # 最新一次参数拟合截止日期


def _logsumexp(arr: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    m = np.max(arr, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    res = m_safe + np.log(np.sum(np.exp(arr - m_safe), axis=axis, keepdims=True) + 1e-300)
    if axis is None:
        return float(res.item())
    return np.squeeze(res, axis=axis)


def _lse_1d(vec: np.ndarray) -> float:
    m = float(np.max(vec))
    return m + float(np.log(np.sum(np.exp(vec - m)) + 1e-300))


def _lse_axis0(mat: np.ndarray) -> np.ndarray:
    m = np.max(mat, axis=0)
    return m + np.log(np.sum(np.exp(mat - m[None, :]), axis=0) + 1e-300)


def _lse_axis1(mat: np.ndarray) -> np.ndarray:
    m = np.max(mat, axis=1)
    return m + np.log(np.sum(np.exp(mat - m[:, None]), axis=1) + 1e-300)


class GaussianHMMRegime:
    """纯 NumPy 3 状态对角高斯隐马尔可夫模型（支持严格扩展窗口无前视过滤）。"""

    STATE_LABELS = np.array(["低波多头", "震荡分化", "高波防御"])
    MULT_WEIGHTS = np.array([1.00, 0.70, 0.35], dtype=float)

    def __init__(
        self,
        data_service: MarketDataService | None = None,
        n_states: int = 3,
        n_iter: int = 25,
        min_train_days: int = 252,
        refit_every: int = 21,
        tol: float = 1e-4,
    ):
        if n_states != 3:
            raise ValueError("当前语义状态映射仅支持 n_states=3（低波多头 / 震荡分化 / 高波防御）。")
        self.data_service = data_service or MarketDataService()
        self.n_states = n_states
        self.n_iter = n_iter
        self.min_train_days = min_train_days
        self.refit_every = max(1, refit_every)
        self.tol = tol

    @staticmethod
    def _build_features(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
        close = df["Close"].astype(float)
        ret = close.pct_change()
        vol10 = ret.rolling(10).std() * np.sqrt(252.0)
        feat = pd.DataFrame({"ret": ret, "vol": vol10}).replace([np.inf, -np.inf], np.nan).dropna()
        return close.loc[feat.index], feat

    @staticmethod
    def _log_gaussian_diag(X: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
        T, D = X.shape
        K = means.shape[0]
        log_prob = np.zeros((T, K), dtype=float)
        const_term = D * np.log(2.0 * np.pi)
        for k in range(K):
            diff = X - means[k]
            v = np.maximum(variances[k], 1e-3)
            log_prob[:, k] = -0.5 * (const_term + np.sum(np.log(v)) + np.sum((diff ** 2) / v, axis=1))
        return log_prob

    @staticmethod
    def forward_filter(
        X: np.ndarray,
        means: np.ndarray,
        variances: np.ndarray,
        log_pi: np.ndarray,
        log_A: np.ndarray,
    ) -> np.ndarray:
        """仅依赖 t 及以前观测值的前向滤波后验 P(S_t | X_{1:t})，避免后向平滑引入未来信息。"""
        log_B = GaussianHMMRegime._log_gaussian_diag(X, means, variances)
        T, K = log_B.shape
        log_alpha = np.zeros((T, K), dtype=float)

        la0 = log_pi + log_B[0]
        log_alpha[0] = la0 - _lse_1d(la0)
        for t in range(1, T):
            lat = log_B[t] + _lse_axis0(log_alpha[t - 1][:, None] + log_A)
            log_alpha[t] = lat - _lse_1d(lat)
        return np.exp(log_alpha)

    def _fit_em(self, X_std: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        T, D = X_std.shape
        K = self.n_states

        # 用“收益 - 波动率惩罚”分位数做确定性初始化，保证重训时收敛稳定
        score = X_std[:, 0] - 0.8 * X_std[:, 1]
        q_edges = np.quantile(score, np.linspace(0.0, 1.0, K + 1))
        means = np.zeros((K, D), dtype=float)
        variances = np.ones((K, D), dtype=float)
        for k in range(K):
            mask = (score >= q_edges[k]) & (score <= q_edges[k + 1] + 1e-9)
            sub = X_std[mask] if int(mask.sum()) >= 5 else X_std
            means[k] = sub.mean(axis=0)
            variances[k] = np.maximum(sub.var(axis=0), 0.1)

        log_pi = np.log(np.full(K, 1.0 / K))
        A = np.full((K, K), 0.1 / max(K - 1, 1))
        np.fill_diagonal(A, 0.9)
        log_A = np.log(A)

        gamma = np.full((T, K), 1.0 / K)
        prev_ll = -np.inf

        for _ in range(self.n_iter):
            log_B = self._log_gaussian_diag(X_std, means, variances)

            # Forward（非归一化对数似然用于 EM 收敛判定与后验计算）
            log_alpha = np.zeros((T, K), dtype=float)
            log_alpha[0] = log_pi + log_B[0]
            for t in range(1, T):
                log_alpha[t] = log_B[t] + _lse_axis0(log_alpha[t - 1][:, None] + log_A)
            log_lik = _lse_1d(log_alpha[-1])

            # Backward
            log_beta = np.zeros((T, K), dtype=float)
            for t in range(T - 2, -1, -1):
                log_beta[t] = _lse_axis1(log_A + (log_B[t + 1] + log_beta[t + 1])[None, :])

            # E-step: 节点后验 gamma
            log_gamma = log_alpha + log_beta
            log_gamma -= _lse_axis1(log_gamma)[:, None]
            gamma = np.exp(log_gamma)

            # E-step: 向量化转移后验期望 xi_sum（K=3 时内存占用极小）
            log_xi = (
                log_alpha[:-1, :, None]
                + log_A[None, :, :]
                + (log_B[1:] + log_beta[1:])[:, None, :]
            )
            log_xi_norm = _logsumexp(log_xi.reshape(T - 1, K * K), axis=1)
            xi_sum = np.exp(log_xi - log_xi_norm[:, None, None]).sum(axis=0)

            # M-step
            pi_new = np.maximum(gamma[0], 1e-6)
            log_pi = np.log(pi_new / pi_new.sum())

            A_new = xi_sum + 1e-6
            A_new /= A_new.sum(axis=1, keepdims=True)
            log_A = np.log(A_new)

            nk = gamma.sum(axis=0) + 1e-6
            for k in range(K):
                w_k = gamma[:, k : k + 1]
                means[k] = (w_k * X_std).sum(axis=0) / nk[k]
                diff = X_std - means[k]
                variances[k] = np.maximum((w_k * (diff ** 2)).sum(axis=0) / nk[k], 0.05)

            if abs(log_lik - prev_ll) < self.tol:
                break
            prev_ll = log_lik

        # 按“高收益 - 波动率惩罚”映射语义状态：低波多头(0) > 震荡分化(1) > 高波防御(2)
        rank_score = means[:, 0] - 0.8 * means[:, 1]
        order = np.argsort(rank_score)[::-1]
        return gamma, means, variances, log_pi, log_A, order

    def _fit_window(self, X_raw_window: np.ndarray) -> tuple[np.ndarray, HMMParams]:
        mu = X_raw_window.mean(axis=0)
        sd = np.maximum(X_raw_window.std(axis=0), 1e-8)
        X_std = np.clip((X_raw_window - mu) / sd, -5.0, 5.0)
        gamma, means, variances, log_pi, log_A, order = self._fit_em(X_std)
        params = HMMParams(
            means=means,
            variances=variances,
            log_pi=log_pi,
            log_A=log_A,
            order=order,
            scaler_mean=mu,
            scaler_std=sd,
        )
        return gamma, params

    def fit_predict_from_df(
        self,
        df: pd.DataFrame,
        symbol: str = "INDEX",
        causal_mode: str = "expanding",
    ) -> HMMRegimeResult:
        """基于给定 OHLCV DataFrame 执行 HMM 市场状态识别。

        causal_mode:
          - "expanding": 严格扩展窗口无前视（默认，推荐用于回测与历史验证）。
            标准化、EM 参数与状态编号仅使用历史窗口 [:fit_end]，再执行前向滤波。
          - "forward_filter": 单次全样本拟合参数，但用前向滤波消除后向平滑泄露（速度快）。
          - "smoothed": 经典前向-后向平滑后验（含未来信息，仅用于事后复盘对比，勿用于回测）。
        """
        if causal_mode not in ("expanding", "forward_filter", "smoothed"):
            raise ValueError(f"不支持的 causal_mode={causal_mode}，可选: expanding / forward_filter / smoothed")

        if df is None or len(df) < 120:
            raise ValueError(f"{symbol} 历史数据不足（至少需要 120 根 K 线）以拟合 HMM 状态模型。")

        close, feat = self._build_features(df)
        X_raw = feat.to_numpy(dtype=float)
        T = len(X_raw)
        if T < 100:
            raise ValueError(f"{symbol} 有效特征样本不足（仅 {T} 行），无法拟合 HMM。")

        warmup_days = 0
        last_refit_date = feat.index[-1].strftime("%Y-%m-%d")

        if causal_mode == "expanding":
            # 样本充足时固定使用 min_train_days，保证截断与扰动测试均保持严格一致
            if T >= self.min_train_days + 10:
                start = self.min_train_days
            else:
                start = max(60, T // 2)

            warmup_days = start
            ordered_probs = np.zeros((T - start, self.n_states), dtype=float)

            for fit_end in range(start, T, self.refit_every):
                seg_end = min(fit_end + self.refit_every, T)
                _, params = self._fit_window(X_raw[:fit_end])
                X_eval = np.clip((X_raw[:seg_end] - params.scaler_mean) / params.scaler_std, -5.0, 5.0)
                filt = self.forward_filter(
                    X_eval,
                    params.means,
                    params.variances,
                    params.log_pi,
                    params.log_A,
                )
                ordered_probs[fit_end - start : seg_end - start] = filt[fit_end:seg_end][:, params.order]
                last_refit_date = feat.index[fit_end - 1].strftime("%Y-%m-%d")

            out_index = feat.index[start:]
        else:
            gamma, params = self._fit_window(X_raw)
            if causal_mode == "forward_filter":
                X_std = np.clip((X_raw - params.scaler_mean) / params.scaler_std, -5.0, 5.0)
                raw_probs = self.forward_filter(
                    X_std,
                    params.means,
                    params.variances,
                    params.log_pi,
                    params.log_A,
                )
            else:
                raw_probs = gamma
            ordered_probs = raw_probs[:, params.order]
            out_index = feat.index

        p_bull = ordered_probs[:, 0]
        p_neutral = ordered_probs[:, 1]
        p_bear = ordered_probs[:, 2]
        dom_idx = np.argmax(ordered_probs, axis=1)
        pos_mult_arr = np.round(ordered_probs @ self.MULT_WEIGHTS, 2)

        hist_df = pd.DataFrame(
            {
                "Close": close.loc[out_index].to_numpy(dtype=float),
                "state_label": self.STATE_LABELS[dom_idx],
                "p_bull": np.round(p_bull * 100.0, 1),
                "p_neutral": np.round(p_neutral * 100.0, 1),
                "p_bear": np.round(p_bear * 100.0, 1),
                "position_multiplier": pos_mult_arr,
            },
            index=out_index,
        )
        hist_df.index.name = "Date"

        last_b, last_n, last_r = float(p_bull[-1]), float(p_neutral[-1]), float(p_bear[-1])
        mult = float(pos_mult_arr[-1])

        return HMMRegimeResult(
            symbol=symbol,
            as_of_date=hist_df.index[-1].strftime("%Y-%m-%d"),
            current_state=str(hist_df["state_label"].iloc[-1]),
            probs={
                "低波多头": round(last_b * 100.0, 1),
                "震荡分化": round(last_n * 100.0, 1),
                "高波防御": round(last_r * 100.0, 1),
            },
            position_multiplier=mult,
            history_df=hist_df,
            causal_mode=causal_mode,
            warmup_days=warmup_days,
            last_refit_date=last_refit_date,
        )

    def fit_predict(
        self,
        symbol: str = "SPY",
        period: str = "3y",
        causal_mode: str = "expanding",
    ) -> HMMRegimeResult:
        sym = normalize_ticker(symbol)
        df = self.data_service.get_ohlcv(sym, period=period)
        return self.fit_predict_from_df(df, symbol=sym, causal_mode=causal_mode)
