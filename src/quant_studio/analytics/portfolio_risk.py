from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class PortfolioRiskReport:
    as_of_date: str
    sample_days: int
    ann_vol_pct: float                   # 组合年化波动率
    var_95_1d_pct: float                 # 95% 置信度单日 VaR（负值表示亏损）
    cvar_95_1d_pct: float                # 95% 条件在险价值 CVaR / Expected Shortfall
    var_99_1d_pct: float                 # 99% 极端单日 VaR
    effective_n_bets: float              # 有效独立下注数 (1 / sum(w^2))，衡量真实分散度
    diversification_ratio: float         # 分散化比率 (>1 越高越分散，接近 1 说明持仓高度同源)
    high_corr_pairs: list[str] = field(default_factory=list)
    liquidity_warnings: list[str] = field(default_factory=list)
    data_health_warnings: list[str] = field(default_factory=list)
    stress_scenarios: list[dict] = field(default_factory=list)
    corr_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)


def _norm_date_index(s: pd.Series) -> pd.Series:
    """剥离美股/港股不同时区并按交易日零点对齐，避免跨市场合并错位或 TypeError。"""
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = s.copy()
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def evaluate_portfolio_risk(
    ohlcv_map: dict[str, pd.DataFrame],
    weights_map: dict[str, float],
    total_mv_usd: float,
    hkd_per_usd: float = 7.78,
    min_adv_usd: float = 2_000_000.0,
) -> PortfolioRiskReport | None:
    """计算组合级 VaR/CVaR、相关性聚类、流动性红线与极端情景压力测试。"""
    valid_syms = [s for s, w in weights_map.items() if w > 0 and s in ohlcv_map and len(ohlcv_map[s]) >= 30]
    if not valid_syms:
        return None

    close_raw = pd.DataFrame(
        {s: _norm_date_index(ohlcv_map[s]["Close"].astype(float)) for s in valid_syms}
    ).sort_index()
    close_df = close_raw.ffill().dropna()
    if len(close_df) < 30:
        return None

    rets = close_df.pct_change().dropna()
    if len(rets) < 20:
        return None

    cols = list(close_df.columns)
    w_raw = np.array([weights_map[s] for s in cols], dtype=float)
    w = w_raw / max(float(w_raw.sum()), 1e-9)
    w_norm_map = {s: float(w[i]) for i, s in enumerate(cols)}

    port_ret = rets.to_numpy(dtype=float) @ w
    ann_vol = float(np.std(port_ret, ddof=1) * np.sqrt(252.0)) * 100.0

    # 1. 历史模拟法 VaR 与 CVaR（剔除双市场全休市的人工 0 收益行，防止 5% 分位向 0 稀释）
    active_port_ret = port_ret[np.abs(port_ret) > 1e-12]
    var_sample = active_port_ret if len(active_port_ret) >= 20 else port_ret
    q05 = float(np.percentile(var_sample, 5))
    q01 = float(np.percentile(var_sample, 1))
    tail_05 = var_sample[var_sample <= q05]
    cvar_05 = float(tail_05.mean()) if len(tail_05) > 0 else q05

    # 2. 有效分散度与高相关性聚类预警（相关性严格用共同交易日 raw_rets，不被休市日 ffill 稀释向 0）
    eff_n = float(1.0 / max(float(np.sum(w ** 2)), 1e-9))
    indiv_vols = rets.std(ddof=1).to_numpy(dtype=float)
    weighted_vol_sum = float(np.dot(w, indiv_vols))
    port_daily_vol = float(np.std(port_ret, ddof=1))
    div_ratio = (weighted_vol_sum / port_daily_vol) if port_daily_vol > 1e-9 else 1.0

    common_rets = close_raw.dropna(how="any").pct_change().dropna()
    corr_mat = (common_rets.corr() if len(common_rets) >= 15 else rets.corr()).round(2)
    high_corr_pairs: list[str] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c_val = float(corr_mat.iloc[i, j])
            if np.isfinite(c_val) and c_val >= 0.75:
                high_corr_pairs.append(f"`{cols[i]}` 与 `{cols[j]}` 相关性达 **{c_val:.2f}**（存在同涨同跌共振风险）")

    # 3. 流动性 (20日日均成交额 ADV) 与数据新鲜度门禁
    liquidity_warnings: list[str] = []
    data_health_warnings: list[str] = []
    latest_global_dt = pd.Timestamp(close_df.index[-1]).normalize()

    for s in cols:
        df_s = ohlcv_map[s]
        last_dt = pd.Timestamp(df_s.index[-1])
        if last_dt.tzinfo is not None:
            last_dt = last_dt.tz_localize(None)
        last_dt_norm = last_dt.normalize()
        lag_days = int((latest_global_dt - last_dt_norm).days)
        if lag_days >= 5:
            data_health_warnings.append(
                f"`{s}` 最新行情停留在 {last_dt_norm.strftime('%Y-%m-%d')}（滞后 {lag_days} 天，可能停牌或数据源异常）"
            )

        if "Volume" in df_s.columns:
            tail20 = df_s.tail(20)
            dv_native = float((tail20["Close"].astype(float) * tail20["Volume"].astype(float)).mean())
            dv_usd = (dv_native / hkd_per_usd) if s.endswith(".HK") else dv_native
            pos_usd = total_mv_usd * w_norm_map[s]
            if dv_usd < min_adv_usd:
                liquidity_warnings.append(
                    f"`{s}` 近 20 日日均成交额仅约 `${dv_usd / 1e6:.2f}M`（低于 $2M 机构流动性红线），谨防滑点与流动性枯竭"
                )
            elif dv_usd > 0 and (pos_usd / dv_usd) > 0.05:
                liquidity_warnings.append(f"`{s}` 持仓金额超过日均成交额 5%，单日清仓存在明显冲击成本")

        # 异常单日跳空检测（提示可能存在未复权拆合股或重大突发事件）
        pct_s = df_s["Close"].astype(float).pct_change().dropna()
        last_jump = float(pct_s.iloc[-1]) if not pct_s.empty else 0.0
        if abs(last_jump) >= 0.35:
            data_health_warnings.append(
                f"`{s}` 最近交易日涨跌幅达 {last_jump * 100:+.1f}%，请核对是否存在拆合股未复权或突发暴雷"
            )

    # 4. 极端情景压力测试（按美股/港股敞口差异化施压）
    us_w = sum(w[i] for i, s in enumerate(cols) if not s.endswith(".HK"))
    hk_w = sum(w[i] for i, s in enumerate(cols) if s.endswith(".HK"))
    scenarios_def = [
        ("美股科技成长回调（美 -15% / 港 -8%）", -0.15, -0.08),
        ("港股流动性冲击（美 -5% / 港 -20%）", -0.05, -0.20),
        ("全球滞胀/加息重演（美 -20% / 港 -25%）", -0.20, -0.25),
        ("黑天鹅极端崩盘（美 -30% / 港 -30%）", -0.30, -0.30),
    ]
    stress_rows = []
    for name, us_shock, hk_shock in scenarios_def:
        est_pct = (us_w * us_shock + hk_w * hk_shock) * 100.0
        est_usd = total_mv_usd * (est_pct / 100.0)
        stress_rows.append(
            {
                "极端压力情景": name,
                "预计组合跌幅%": round(est_pct, 2),
                "预计亏损(USD)": round(est_usd, 0),
                "触发后剩余净值(USD)": round(total_mv_usd + est_usd, 0),
            }
        )

    return PortfolioRiskReport(
        as_of_date=latest_global_dt.strftime("%Y-%m-%d"),
        sample_days=len(rets),
        ann_vol_pct=round(ann_vol, 2),
        var_95_1d_pct=round(q05 * 100.0, 2),
        cvar_95_1d_pct=round(cvar_05 * 100.0, 2),
        var_99_1d_pct=round(q01 * 100.0, 2),
        effective_n_bets=round(eff_n, 2),
        diversification_ratio=round(div_ratio, 2),
        high_corr_pairs=high_corr_pairs,
        liquidity_warnings=liquidity_warnings,
        data_health_warnings=data_health_warnings,
        stress_scenarios=stress_rows,
        corr_matrix=corr_mat,
    )
