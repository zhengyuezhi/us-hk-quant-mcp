from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import numpy as np
import pandas as pd
import yfinance as yf


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """高进度标准正态逆 CDF（基于 math.erf 二分法，无外部依赖）。"""
    p_clamped = max(1e-12, min(1.0 - 1e-12, float(p)))
    lo, hi = -10.0, 10.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p_clamped:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _norm_date_index(s: pd.Series) -> pd.Series:
    """剥离美港股不同时区并按交易日对齐。"""
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = s.copy()
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


# ==================== 1. 回测统计验真：PSR / DSR / MinTRL ====================

@dataclass
class SharpeAuditReport:
    sample_days: int
    ann_sharpe: float
    skewness: float
    kurtosis_raw: float                  # 原始峰度（正态分布 = 3.0）
    psr_pct: float                       # 击败基准夏普的概率 (%)
    dsr_pct: float                       # 扣除多重检验偏差后的真实夏普概率 (%)
    min_trl_years: float | None          # 在给定置信度下证实显著所需的最小历史年限
    n_trials: int
    used_null_trial_var: bool
    verdict: str


def compute_psr_dsr(
    daily_returns: pd.Series,
    n_trials: int = 1,
    benchmark_ann_sharpe: float = 0.0,
    trial_sharpes_ann: list[float] | None = None,
    periods_per_year: float = 252.0,
    confidence: float = 0.95,
) -> SharpeAuditReport:
    """计算 Probabilistic / Deflated Sharpe Ratio 与最小显著历史年限 (MinTRL)。

    假设：日度收益近似平稳；若未传入全部试验的夏普列表 trial_sharpes_ann，
    多重检验方差按零假设下 1 / (T - 1) 估算。
    """
    r = pd.to_numeric(daily_returns, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(r)
    n_trials = max(1, int(n_trials))
    if n < 30:
        return SharpeAuditReport(
            sample_days=n,
            ann_sharpe=0.0,
            skewness=0.0,
            kurtosis_raw=3.0,
            psr_pct=50.0,
            dsr_pct=50.0,
            min_trl_years=None,
            n_trials=n_trials,
            used_null_trial_var=True,
            verdict="样本少于 30 交易日，统计上无法判定策略有效性。",
        )

    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=1))
    if sigma <= 1e-12:
        return SharpeAuditReport(
            sample_days=n,
            ann_sharpe=0.0,
            skewness=0.0,
            kurtosis_raw=3.0,
            psr_pct=0.0,
            dsr_pct=0.0,
            min_trl_years=None,
            n_trials=n_trials,
            used_null_trial_var=True,
            verdict="收益序列零波动，无法计算夏普显著性。",
        )

    sr = mu / sigma
    ann_sr = sr * math.sqrt(periods_per_year)
    sr_star = benchmark_ann_sharpe / math.sqrt(periods_per_year)

    centered = r - mu
    m2 = float(np.mean(centered ** 2))
    skew = float(np.mean(centered ** 3) / (m2 ** 1.5)) if m2 > 0 else 0.0
    kurt_raw = float(np.mean(centered ** 4) / (m2 ** 2)) if m2 > 0 else 3.0

    sr_var_factor = max(1.0 - skew * sr + ((kurt_raw - 1.0) / 4.0) * (sr ** 2), 1e-6)
    sr_se = math.sqrt(sr_var_factor / max(n - 1, 1))
    psr = _norm_cdf((sr - sr_star) / sr_se) * 100.0

    used_null_var = True
    if n_trials >= 2:
        euler_gamma = 0.5772156649
        z_max = (
            (1.0 - euler_gamma) * _norm_ppf(1.0 - 1.0 / n_trials)
            + euler_gamma * _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
        )
        if trial_sharpes_ann and len(trial_sharpes_ann) >= 2:
            arr_sr = np.asarray(trial_sharpes_ann, dtype=float) / math.sqrt(periods_per_year)
            trial_sr_std = float(np.std(arr_sr, ddof=1))
            used_null_var = False
        else:
            trial_sr_std = math.sqrt(1.0 / max(n - 1, 1))
        sr_0 = sr_star + trial_sr_std * z_max
        dsr = _norm_cdf((sr - sr_0) / sr_se) * 100.0
    else:
        dsr = psr

    min_trl_years = None
    if sr > sr_star:
        z_conf = _norm_ppf(confidence)
        min_trl_days = 1.0 + sr_var_factor * ((z_conf / (sr - sr_star)) ** 2)
        min_trl_years = round(min_trl_days / periods_per_year, 2)

    if dsr >= 90.0:
        verdict = f"🟢 通过多重检验（DSR={dsr:.1f}%），在 {n_trials} 次试参下仍具备较高统计显著性。"
    elif dsr >= 65.0:
        verdict = f"🟡 边缘显著（DSR={dsr:.1f}%），建议结合样本外追踪进一步验证，谨防参数敏感。"
    else:
        verdict = f"🔴 显著性偏弱（DSR={dsr:.1f}%），在 {n_trials} 次寻优与当前样本长度下可能包含较高运气成分。"

    return SharpeAuditReport(
        sample_days=n,
        ann_sharpe=round(ann_sr, 2),
        skewness=round(skew, 2),
        kurtosis_raw=round(kurt_raw, 2),
        psr_pct=round(psr, 1),
        dsr_pct=round(dsr, 1),
        min_trl_years=min_trl_years,
        n_trials=n_trials,
        used_null_trial_var=used_null_var,
        verdict=verdict,
    )


# ==================== 2. 事前二元事件门禁：财报日历 ====================

def fetch_upcoming_earnings_days(ticker: str) -> tuple[int | None, str | None]:
    """获取距离下次财报的天数（非交易日计自然日）与日期字符串。

    说明：受全局 Yahoo Crumb 401 熔断保护；云端共享 IP 触发 401 时立即降级，避免反复刷屏拖慢响应。
    """
    from quant_studio.data.alt_fundamentals import fetch_nasdaq_earnings_date
    from quant_studio.data.yf_guard import is_crumb_error, is_yf_crumb_blocked, trip_yf_crumb_breaker

    if is_yf_crumb_blocked():
        return fetch_nasdaq_earnings_date(ticker)

    today = datetime.now(tz=timezone.utc).date()
    try:
        tk = yf.Ticker(ticker)
        cal = None
        try:
            cal = getattr(tk, "calendar", None)
        except Exception as exc:
            if is_crumb_error(exc):
                trip_yf_crumb_breaker(900.0)
                return fetch_nasdaq_earnings_date(ticker)
        candidates: list = []

        if isinstance(cal, dict):
            raw_ed = cal.get("Earnings Date")
            if isinstance(raw_ed, (list, tuple)):
                candidates.extend(raw_ed)
            elif raw_ed is not None:
                candidates.append(raw_ed)
        elif isinstance(cal, pd.DataFrame) and not cal.empty and "Earnings Date" in cal.index:
            candidates.extend(cal.loc["Earnings Date"].tolist())

        future_dates = []
        for item in candidates:
            try:
                dt = pd.Timestamp(item).date()
                if dt >= today:
                    future_dates.append(dt)
            except Exception:
                continue

        if not future_dates:
            from quant_studio.data.yf_guard import is_crumb_error, is_yf_crumb_blocked, trip_yf_crumb_breaker

            if not is_yf_crumb_blocked():
                try:
                    ed_df = tk.get_earnings_dates(limit=4)
                except Exception as exc:
                    if is_crumb_error(exc):
                        trip_yf_crumb_breaker(900.0)
                    ed_df = None
            else:
                ed_df = None
            if ed_df is not None and not ed_df.empty:
                for ts in ed_df.index:
                    try:
                        t_clean = pd.Timestamp(ts)
                        if t_clean.tzinfo is not None:
                            t_clean = t_clean.tz_localize(None)
                        dt = t_clean.date()
                        if dt >= today:
                            future_dates.append(dt)
                    except Exception:
                        continue

        if future_dates:
            nxt = min(future_dates)
            return int((nxt - today).days), nxt.strftime("%Y-%m-%d")
    except Exception:
        pass
    return fetch_nasdaq_earnings_date(ticker)


# ==================== 3. 欧拉风险贡献 + Beta 压力测试 + 对冲名义额 ====================

@dataclass
class PortfolioEulerRiskReport:
    sample_days: int
    port_ann_vol_pct: float
    risk_contribution_table: pd.DataFrame    # 代码 / 资本占比% / 年化波动% / 个股Beta / MCTR% / 风险贡献%
    beta_stress_scenarios: list[dict]
    us_mv_usd: float
    us_book_beta_spy: float
    hk_mv_hkd: float
    hk_book_beta_hsi: float
    hedge_notes: list[str] = field(default_factory=list)


def _calc_beta(asset_ret: pd.Series, bench_ret: pd.Series, min_days: int = 30) -> tuple[float, bool]:
    common = asset_ret.index.intersection(bench_ret.index)
    if len(common) < min_days:
        return 1.0, False
    a = asset_ret.loc[common].to_numpy(dtype=float)
    b = bench_ret.loc[common].to_numpy(dtype=float)
    var_b = float(np.var(b, ddof=1))
    if var_b <= 1e-10:
        return 1.0, False
    cov_ab = float(np.cov(a, b, ddof=1)[0, 1])
    return round(max(-1.0, min(3.5, cov_ab / var_b)), 2), True


def decompose_risk_and_hedges(
    ohlcv_map: dict[str, pd.DataFrame],
    mv_usd_map: dict[str, float],
    spy_df: pd.DataFrame | None = None,
    hsi_df: pd.DataFrame | None = None,
    hkd_per_usd: float = 7.78,
    target_us_beta: float = 0.6,
    target_hk_beta: float = 0.6,
) -> PortfolioEulerRiskReport | None:
    """执行欧拉波动率分解 (MCTR / PRC)、个股 Beta 差异化压力测试与 Dollar Beta 对冲测算。"""
    valid_syms = [s for s, mv in mv_usd_map.items() if mv > 0 and s in ohlcv_map and len(ohlcv_map[s]) >= 30]
    if not valid_syms:
        return None

    close_df = pd.DataFrame(
        {s: _norm_date_index(ohlcv_map[s]["Close"].astype(float)) for s in valid_syms}
    ).ffill().dropna()
    rets = close_df.pct_change().dropna()
    if len(rets) < 25:
        return None

    cols = list(close_df.columns)
    mvs = np.array([mv_usd_map[s] for s in cols], dtype=float)
    tot_mv_usd = float(mvs.sum())
    if tot_mv_usd <= 1e-6:
        return None
    w = mvs / tot_mv_usd

    cov = np.atleast_2d(rets.cov().to_numpy(dtype=float) * 252.0)
    port_var = float(w @ cov @ w)
    if port_var <= 1e-12:
        return None
    port_vol = math.sqrt(port_var)
    mctr = (cov @ w) / port_vol          # 边际年化波动贡献 (decimal)
    comp_vol = w * mctr                  # 成分年化波动贡献
    prc_pct = (comp_vol / port_vol) * 100.0
    indiv_ann_vols = np.sqrt(np.maximum(np.diag(cov), 0.0))

    spy_ret = (
        _norm_date_index(spy_df["Close"].astype(float)).pct_change().dropna()
        if spy_df is not None and len(spy_df) >= 30
        else pd.Series(dtype=float)
    )
    hsi_ret = (
        _norm_date_index(hsi_df["Close"].astype(float)).pct_change().dropna()
        if hsi_df is not None and len(hsi_df) >= 30
        else pd.Series(dtype=float)
    )

    rows = []
    betas: dict[str, float] = {}
    us_mv_usd = 0.0
    us_dollar_beta = 0.0
    hk_mv_hkd = 0.0
    hk_hkd_beta = 0.0

    for i, s in enumerate(cols):
        is_hk = s.endswith(".HK")
        bench_r = hsi_ret if is_hk else spy_ret
        beta_i, ok_b = _calc_beta(rets[s], bench_r)
        betas[s] = beta_i

        if is_hk:
            pos_hkd = mvs[i] * hkd_per_usd
            hk_mv_hkd += pos_hkd
            hk_hkd_beta += pos_hkd * beta_i
        else:
            us_mv_usd += mvs[i]
            us_dollar_beta += mvs[i] * beta_i

        rows.append(
            {
                "代码": s,
                "基准": "^HSI" if is_hk else "SPY",
                "资本占比%": round(float(w[i] * 100.0), 1),
                "个股年化波动%": round(float(indiv_ann_vols[i] * 100.0), 1),
                "Beta": f"{beta_i:.2f}" + ("" if ok_b else "*"),
                "边际风险 MCTR%": round(float(mctr[i] * 100.0), 2),
                "风险贡献占比%": round(float(prc_pct[i]), 1),
                "风险/资本比": round(float(prc_pct[i] / max(w[i] * 100.0, 0.1)), 2),
            }
        )

    rc_df = pd.DataFrame(rows).sort_values("风险贡献占比%", ascending=False)
    us_book_beta = round(us_dollar_beta / us_mv_usd, 2) if us_mv_usd > 0 else 0.0
    hk_book_beta = round(hk_hkd_beta / hk_mv_hkd, 2) if hk_mv_hkd > 0 else 0.0

    # 个股 Beta 差异化压力测试（区别于扁平冲击）
    stress_rows = []
    macro_shocks = [
        ("美股成长股回撤（SPY -15% / 恒指 -8%）", -0.15, -0.08),
        ("港股外资流动性冲击（SPY -4% / 恒指 -20%）", -0.04, -0.20),
        ("全球滞胀/高利率杀估值（SPY -20% / 恒指 -25%）", -0.20, -0.25),
    ]
    for label, s_us, s_hk in macro_shocks:
        pnl_pct = 0.0
        for i, s in enumerate(cols):
            base_s = s_hk if s.endswith(".HK") else s_us
            shock_i = max(-0.65, min(0.40, betas[s] * base_s))
            pnl_pct += float(w[i]) * shock_i
        est_usd = tot_mv_usd * pnl_pct
        stress_rows.append(
            {
                "Beta加权压力情景": label,
                "预计组合涨跌%": round(pnl_pct * 100.0, 2),
                "预计盈亏(USD)": round(est_usd, 0),
                "冲击后净值(USD)": round(tot_mv_usd + est_usd, 0),
            }
        )

    # 极端相关性归 1 情景：所有持仓同时跌去 2.5 倍各自日波动率
    sync_pnl_pct = -sum(float(w[i]) * 2.5 * (float(indiv_ann_vols[i]) / math.sqrt(252.0)) for i in range(len(cols)))
    sync_usd = tot_mv_usd * sync_pnl_pct
    stress_rows.append(
        {
            "Beta加权压力情景": "相关性归1极端日（各标的同步 -2.5σ 单日波动）",
            "预计组合涨跌%": round(sync_pnl_pct * 100.0, 2),
            "预计盈亏(USD)": round(sync_usd, 0),
            "冲击后净值(USD)": round(tot_mv_usd + sync_usd, 0),
        }
    )

    # Actionable Dollar-Beta 对冲参考单
    hedge_notes: list[str] = []
    if us_mv_usd > 0:
        excess_us = us_mv_usd * (us_book_beta - target_us_beta)
        if excess_us > 100.0:
            hedge_notes.append(
                f"美股仓位 Beta≈`{us_book_beta:.2f}`（净美元敞口 `${us_mv_usd:,.0f}`）：若想把美股组合 Beta 压降至 `{target_us_beta:.2f}`，"
                f"需配置约 **`${excess_us:,.0f}`** 等效 1× 做空 `SPY` 对冲（若用 2× 反向工具，名义金额减半并注意每日再平衡损耗）。"
            )
        else:
            hedge_notes.append(f"美股仓位 Beta≈`{us_book_beta:.2f}`，已低于目标 `{target_us_beta:.2f}`，暂无需额外指数空头对冲。")

    if hk_mv_hkd > 0:
        excess_hk = hk_mv_hkd * (hk_book_beta - target_hk_beta)
        if excess_hk > 1000.0:
            hedge_notes.append(
                f"港股仓位 Beta≈`{hk_book_beta:.2f}`（净港元敞口 `HK${hk_mv_hkd:,.0f}`）：若想把港股组合 Beta 压降至 `{target_hk_beta:.2f}`，"
                f"需配置约 **`HK${excess_hk:,.0f}`** 等效 1× 恒指空头/反向工具对冲。"
            )
        else:
            hedge_notes.append(f"港股仓位 Beta≈`{hk_book_beta:.2f}`，已低于目标 `{target_hk_beta:.2f}`，暂无需额外指数空头对冲。")

    return PortfolioEulerRiskReport(
        sample_days=len(rets),
        port_ann_vol_pct=round(port_vol * 100.0, 2),
        risk_contribution_table=rc_df,
        beta_stress_scenarios=stress_rows,
        us_mv_usd=round(us_mv_usd, 0),
        us_book_beta_spy=us_book_beta,
        hk_mv_hkd=round(hk_mv_hkd, 0),
        hk_book_beta_hsi=hk_book_beta,
        hedge_notes=hedge_notes,
    )


# ==================== 4. 买方级风险预算定仓（1R / 波动率目标 / 财报门禁 / 回撤降杠杆） ====================

@dataclass
class PositionSizeTicket:
    ticker: str
    is_hk: bool
    recommended_shares: int
    actual_notional_usd: float
    actual_weight_pct: float
    max_stop_loss_usd: float
    stop_loss_pct_of_equity: float
    binding_constraint: str
    drawdown_throttle: float
    earnings_haircut: float
    quarter_kelly_cap_pct: float | None
    notes: list[str] = field(default_factory=list)


def compute_institutional_position_size(
    ticker: str,
    entry_price: float,
    stop_loss_price: float,
    account_equity_usd: float,
    stock_ann_vol: float,
    hkd_per_usd: float = 7.78,
    risk_per_trade_pct: float = 0.01,        # 单笔交易最大止损风险 (默认 1R = 1% 总净值)
    max_vol_contrib_pct: float = 0.025,      # 单票对组合年化波动贡献上限 (默认 2.5%)
    hard_cap_pct: float = 0.15,              # 单票绝对仓位上限 (默认 15%)
    drawdown_from_hwm_pct: float = 0.0,      # 账户距历史高点回撤百分比（如 -6.5 表示回撤 6.5%）
    earnings_days: int | None = None,        # 距下次财报日历天数
    hk_lot_size: int = 100,                  # 港股每手股数（不同港股常见 100/200/500/1000）
    win_rate: float | None = None,           # 可选：策略历史胜率 (0~1)
    payoff_ratio: float | None = None,       # 可选：盈亏比 (平均盈利 / 平均亏损)
) -> PositionSizeTicket:
    """生成买方机构级下单参考股数（严格执行等风险定仓与极端事件折算）。"""
    sym = ticker.upper().strip()
    is_hk = sym.endswith(".HK")
    notes: list[str] = []

    if entry_price <= 0 or account_equity_usd <= 0:
        return PositionSizeTicket(
            ticker=sym,
            is_hk=is_hk,
            recommended_shares=0,
            actual_notional_usd=0.0,
            actual_weight_pct=0.0,
            max_stop_loss_usd=0.0,
            stop_loss_pct_of_equity=0.0,
            binding_constraint="输入参数无效",
            drawdown_throttle=1.0,
            earnings_haircut=1.0,
            quarter_kelly_cap_pct=None,
            notes=["入场价与账户净值必须为正数。"],
        )

    fx_to_usd = (1.0 / hkd_per_usd) if is_hk else 1.0
    entry_usd = entry_price * fx_to_usd
    stop_dist_native = max(abs(entry_price - stop_loss_price), entry_price * 0.01)
    stop_dist_usd = stop_dist_native * fx_to_usd

    # 1) 1R 止损距离上限
    w_1r = (risk_per_trade_pct * entry_usd) / stop_dist_usd
    # 2) 波动率目标上限（高波动票自动缩仓，低波动票允许更高资本占比）
    w_vol = max_vol_contrib_pct / max(float(stock_ann_vol), 0.08)
    # 3) 集中度硬上限
    w_cap = float(hard_cap_pct)

    caps = {
        "1R 止损距离预算": w_1r,
        "波动率贡献预算": w_vol,
        "单票集中度硬上限": w_cap,
    }

    # 4) 可选：1/4 凯利上限校验
    q_kelly_pct = None
    if win_rate is not None and payoff_ratio is not None and payoff_ratio > 0:
        p = max(0.0, min(1.0, float(win_rate)))
        full_kelly = p - (1.0 - p) / float(payoff_ratio)
        q_kelly = max(0.0, 0.25 * full_kelly)
        q_kelly_pct = round(q_kelly * 100.0, 2)
        caps["1/4 凯利上限"] = q_kelly
        if full_kelly <= 0:
            notes.append("历史胜率与盈亏比计算为负期望，1/4 凯利门禁建议不开新仓。")

    binding = min(caps, key=caps.get)
    base_w = max(0.0, caps[binding])

    # 5) 组合高水位回撤降杠杆断路器 (CPPI 风格风控)
    dd = -abs(float(drawdown_from_hwm_pct))
    if dd < -10.0:
        dd_mult = 0.25
        notes.append(f"账户回撤 {dd:.1f}%（深于 -10%），触发强力风控降至 0.25× 仓位并建议复盘。")
    elif dd < -6.0:
        dd_mult = 0.50
        notes.append(f"账户回撤 {dd:.1f}%（处于 -6%~-10%），仓位折算至 0.50×。")
    elif dd < -3.0:
        dd_mult = 0.75
        notes.append(f"账户回撤 {dd:.1f}%（处于 -3%~-6%），仓位温和收缩至 0.75×。")
    else:
        dd_mult = 1.0

    # 6) 财报前二元跳空静默门禁
    earn_mult = 1.0
    if earnings_days is not None and earnings_days >= 0:
        if earnings_days <= 3:
            earn_mult = 0.35
            notes.append(f"预计距财报仅 {earnings_days} 天（高跳空期，常规止损单易失效），上限自动砍至 0.35×。")
        elif earnings_days <= 7:
            earn_mult = 0.65
            notes.append(f"预计距财报 {earnings_days} 天，仓位折算至 0.65× 以防隐含波动率骤降与跳空。")

    final_w = base_w * dd_mult * earn_mult
    raw_shares = (account_equity_usd * final_w) / entry_usd

    lot = max(1, int(hk_lot_size)) if is_hk else 1
    shares = int(raw_shares // lot) * lot
    if is_hk and shares == 0 and raw_shares >= 0.5 * lot:
        notes.append(f"按风险预算算得 {raw_shares:.0f} 股，不足港股 1 手（{lot} 股），保守建议放弃或换低单价标的。")

    actual_usd = shares * entry_usd
    actual_w_pct = (actual_usd / account_equity_usd) * 100.0
    max_loss_usd = shares * stop_dist_usd
    loss_pct_eq = (max_loss_usd / account_equity_usd) * 100.0

    return PositionSizeTicket(
        ticker=sym,
        is_hk=is_hk,
        recommended_shares=shares,
        actual_notional_usd=round(actual_usd, 2),
        actual_weight_pct=round(actual_w_pct, 2),
        max_stop_loss_usd=round(max_loss_usd, 2),
        stop_loss_pct_of_equity=round(loss_pct_eq, 2),
        binding_constraint=binding,
        drawdown_throttle=dd_mult,
        earnings_haircut=earn_mult,
        quarter_kelly_cap_pct=q_kelly_pct,
        notes=notes,
    )
