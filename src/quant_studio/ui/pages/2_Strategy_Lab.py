import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analytics.directional_signal import _compute_supertrend
from quant_studio.analytics.hrp import compute_hrp_weights
from quant_studio.analytics.institutional_sizing import compute_psr_dsr
from quant_studio.config.market_calendar import MarketCalendar
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.ui.shared_cache import render_admin_gate, render_glossary_and_disclaimer
from quant_studio.ui.theme import inject_terminal_theme, render_page_header, style_terminal_chart

st.set_page_config(page_title="Strategy & Model Lab · 策略与模型室", page_icon="🧪", layout="wide")
inject_terminal_theme()

# 强门禁校验：未输入正确密码直接拦截，防止绕过 Home 页直达子页
render_admin_gate(sidebar_key="lab_admin_pwd", require_login=True)

render_page_header(
    title="Strategy & Model Lab · 策略回测与模型验证室",
    subtitle="美港股真实摩擦税费回测 · PSR/DSR 防过拟合审计 · HRP 分层风险平价轮动 · 截面因子 RankIC",
    badge_text="含港股 0.1% 印花税 + DSR 验真",
    badge_level="green",
)
st.caption(f"🕒 **市场时段**：{MarketCalendar.format_dual_session_banner()}")


def _one_way_friction(symbol: str, slippage_bps: float = 5.0) -> float:
    """估算单边真实交易摩擦：港股含 0.10% 印花税 + 征费/佣金(~0.03%) + 滑点；美股含佣金(~0.03%) + 滑点。"""
    slip = slippage_bps / 10000.0
    if symbol.endswith(".HK"):
        return 0.0010 + 0.0003 + slip
    return 0.0003 + slip


def _normalize_close_series(df: pd.DataFrame) -> pd.Series:
    """将美/港股 K 线索引统一去时区并按交易日对齐，避免跨市场拼接产生全 NaN 或时区冲突。"""
    idx = pd.to_datetime(df.index).tz_localize(None).normalize()
    s = pd.Series(df["Close"].astype(float).values, index=idx)
    return s[~s.index.duplicated(keep="last")].sort_index()


def _calc_perf_metrics(ret: pd.Series, equity: pd.Series) -> dict[str, float]:
    n = max(len(ret), 1)
    cagr = float(equity.iloc[-1] ** (252.0 / n) - 1.0) * 100.0
    ann_vol = float(ret.std() * np.sqrt(252.0)) * 100.0
    sharpe = (float(ret.mean()) / float(ret.std()) * np.sqrt(252.0)) if ret.std() > 0 else 0.0
    max_dd = float((equity / equity.cummax() - 1.0).min()) * 100.0
    calmar = (cagr / abs(max_dd)) if max_dd < -1e-6 else 0.0
    return {
        "年化收益%": round(cagr, 2),
        "年化波动%": round(ann_vol, 2),
        "夏普比率": round(sharpe, 2),
        "最大回撤%": round(max_dd, 2),
        "卡玛比率": round(calmar, 2),
    }


def _generate_single_signal(df: pd.DataFrame, strategy: str, p1: int, p2: int) -> pd.Series:
    close = df["Close"].astype(float)
    if strategy == "双均线趋势 (MA Cross)":
        fast = close.rolling(p1).mean()
        slow = close.rolling(p2).mean()
        return (fast > slow).astype(float)
    if strategy == "Supertrend 趋势跟踪":
        st_dir, _ = _compute_supertrend(df, period=p1, mult=float(p2) / 10.0)
        return (st_dir == 1).astype(float)
    if strategy == "海龟唐奇安突破 (Donchian)":
        hi = df["High"].rolling(p1).max().shift(1)
        lo = df["Low"].rolling(p2).min().shift(1)
        pos = np.zeros(len(df), dtype=float)
        for i in range(1, len(df)):
            if close.iloc[i] > hi.iloc[i]:
                pos[i] = 1.0
            elif close.iloc[i] < lo.iloc[i]:
                pos[i] = 0.0
            else:
                pos[i] = pos[i - 1]
        return pd.Series(pos, index=df.index)
    # 布林带均值回归
    ma = close.rolling(p1).mean()
    sd = close.rolling(p1).std()
    lower = ma - (p2 / 10.0) * sd
    pos = np.zeros(len(df), dtype=float)
    for i in range(1, len(df)):
        if close.iloc[i] < lower.iloc[i]:
            pos[i] = 1.0
        elif close.iloc[i] >= ma.iloc[i]:
            pos[i] = 0.0
        else:
            pos[i] = pos[i - 1]
    return pd.Series(pos, index=df.index)


data_svc = MarketDataService()
tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 单票事件回测（含真实税费）", "🛡️ Walk-Forward 寻优与蒙特卡洛", "🧩 多标的 HRP 轮动回测", "🔬 截面因子 RankIC 检验"]
)

# ==================== Tab 1: 单票真实摩擦回测 + PSR 统计验真 ====================
with tab1:
    c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
    bt_ticker = c1.text_input("回测标的（美股/港股）", value="0700.HK")
    bt_strat = c2.selectbox(
        "策略模型",
        ["双均线趋势 (MA Cross)", "Supertrend 趋势跟踪", "海龟唐奇安突破 (Donchian)", "布林带均值回归"],
    )
    bt_period = c3.selectbox("回测区间", ["1y", "2y", "3y", "5y"], index=2)
    slip_bps = c4.number_input("单边滑点 (bps)", min_value=0.0, max_value=30.0, value=5.0, step=1.0)

    p_col1, p_col2, _ = st.columns([1, 1, 2])
    if bt_strat == "双均线趋势 (MA Cross)":
        p1 = p_col1.slider("快线周期", 5, 40, 10)
        p2 = p_col2.slider("慢线周期", 20, 120, 40)
    elif bt_strat == "Supertrend 趋势跟踪":
        p1 = p_col1.slider("ATR 周期", 7, 21, 10)
        p2 = p_col2.slider("ATR 倍数 (×10)", 15, 45, 30)
    elif bt_strat == "海龟唐奇安突破 (Donchian)":
        p1 = p_col1.slider("突破上轨周期", 10, 55, 20)
        p2 = p_col2.slider("离场下轨周期", 5, 30, 10)
    else:
        p1 = p_col1.slider("布林均线周期", 10, 40, 20)
        p2 = p_col2.slider("标准差倍数 (×10)", 15, 30, 20)

    if st.button("🚀 运行真实税费回测", type="primary"):
        if bt_strat == "双均线趋势 (MA Cross)" and p1 >= p2:
            st.warning("快线周期必须小于慢线周期，请调大慢线或调小快线。")
        else:
            sym = normalize_ticker(bt_ticker)
            df, health = data_svc.get_ohlcv_with_health(sym, period=bt_period, interval="1d")
            if not health.ok or health.flags:
                st.warning(
                    f"⚠️ **数据质量哨兵提示**（来源 `{health.source}` · 尾K `{health.last_bar_time}`）："
                    f"{'；'.join(health.flags)}"
                )
            if df is None or len(df) < 80:
                st.error(f"{sym} 历史数据不足（当前仅 {0 if df is None else len(df)} 根 K 线）。")
            else:
                raw_pos = _generate_single_signal(df, bt_strat, p1, p2)
                # 严格 T+1：昨日收盘信号决定今日持仓，彻底杜绝同棒未来函数
                pos = raw_pos.shift(1).fillna(0.0)
                turnover = pos.diff().abs().fillna(0.0)
                fee_rate = _one_way_friction(sym, slippage_bps=slip_bps)

                asset_ret = df["Close"].pct_change().fillna(0.0)
                strat_ret_gross = pos * asset_ret
                strat_ret_net = strat_ret_gross - turnover * fee_rate

                eq_net = (1.0 + strat_ret_net).cumprod()
                eq_gross = (1.0 + strat_ret_gross).cumprod()
                eq_bh = (1.0 + asset_ret).cumprod()

                m_net = _calc_perf_metrics(strat_ret_net, eq_net)
                m_bh = _calc_perf_metrics(asset_ret, eq_bh)
                fee_drag_pct = round((float(eq_gross.iloc[-1]) - float(eq_net.iloc[-1])) * 100.0, 2)
                trade_count = int((turnover > 0).sum())

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("扣费后年化收益", f"{m_net['年化收益%']}%", f"基准 {m_bh['年化收益%']}%")
                k2.metric("扣费后夏普比率", f"{m_net['夏普比率']}", f"基准 {m_bh['夏普比率']}")
                k3.metric("最大回撤", f"{m_net['最大回撤%']}%", f"基准 {m_bh['最大回撤%']}%", delta_color="inverse")
                k4.metric("调仓次数", f"{trade_count} 次", f"单边摩擦 {fee_rate * 100:.2f}%")
                k5.metric("税费+滑点拖累", f"-{fee_drag_pct}%", "港股含 0.1% 印花税" if sym.endswith(".HK") else "美股低佣口径")

                audit = compute_psr_dsr(strat_ret_net, n_trials=1)
                min_trl_str = f"{audit.min_trl_years} 年" if audit.min_trl_years is not None else "不可证实"
                st.info(
                    f"📊 **统计验真（PSR）**：{audit.verdict}  "
                    f"｜ 偏度 `{audit.skewness}` ｜ 峰度 `{audit.kurtosis_raw}` ｜ PSR `{audit.psr_pct}%` ｜ 最小显著年限 `{min_trl_str}`"
                )

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=eq_net.index, y=eq_net, name="策略净值（扣真实税费）", line=dict(color="#00E676", width=2.2)))
                fig.add_trace(go.Scatter(x=eq_gross.index, y=eq_gross, name="策略毛净值（未扣费）", line=dict(color="#2962FF", dash="dot")))
                fig.add_trace(go.Scatter(x=eq_bh.index, y=eq_bh, name=f"{sym} 买入持有", line=dict(color="#848E9C", width=1.5)))
                fig.update_layout(title=f"{sym} · {bt_strat} 净值对比（T+1 严格无前视 · 来源 {health.source}）")
                st.plotly_chart(style_terminal_chart(fig, height=400), width="stretch")

# ==================== Tab 2: Walk-Forward 防过拟合 + DSR 多重检验审计 + 蒙特卡洛 ====================
with tab2:
    st.caption("通过滚动训练/样本外测试 + DSR 多重检验惩罚揭穿参数过拟合，并用 1,000 次 Bootstrap 模拟 95%/99% 极端回撤风险")
    w1, w2 = st.columns([2, 1])
    wf_ticker = w1.text_input("检验标的", value="NVDA", key="wf_tk")
    wf_period = w2.selectbox("历史窗口", ["2y", "3y", "5y"], index=1, key="wf_p")

    if st.button("🛡️ 运行 Walk-Forward 校验与蒙特卡洛模拟", type="primary"):
        sym = normalize_ticker(wf_ticker)
        df, health = data_svc.get_ohlcv_with_health(sym, period=wf_period, interval="1d")
        if not health.ok or health.flags:
            st.warning(f"⚠️ **数据哨兵提示**（来源 `{health.source}`）：{'；'.join(health.flags)}")
        if df is None or len(df) < 260:
            st.error(f"{sym} 历史数据不足（需至少 260 根 K 线）。")
        else:
            fee_rate = _one_way_friction(sym)
            ret = df["Close"].pct_change().fillna(0.0)
            fast_grid = [5, 10, 15, 20]
            slow_grid = [30, 50, 80, 100]
            valid_pairs = [(f_p, s_p) for f_p in fast_grid for s_p in slow_grid if f_p < s_p]

            train_len, test_len = 180, 60
            oos_rets = []
            fold_rows = []
            all_trial_sharpes: list[float] = []

            for start in range(0, len(df) - train_len - 20, test_len):
                tr_end = start + train_len
                te_end = min(tr_end + test_len, len(df))
                best_sh, best_pair = -99.0, (10, 50)

                for f_p, s_p in valid_pairs:
                    sig = _generate_single_signal(df.iloc[start:tr_end], "双均线趋势 (MA Cross)", f_p, s_p).shift(1).fillna(0.0)
                    r_tr = sig * ret.iloc[start:tr_end] - sig.diff().abs().fillna(0.0) * fee_rate
                    sh = (float(r_tr.mean()) / float(r_tr.std()) * np.sqrt(252.0)) if r_tr.std() > 0 else -10.0
                    all_trial_sharpes.append(sh)
                    if sh > best_sh:
                        best_sh, best_pair = sh, (f_p, s_p)

                sig_full = _generate_single_signal(df.iloc[start:te_end], "双均线趋势 (MA Cross)", best_pair[0], best_pair[1]).shift(1).fillna(0.0)
                sig_te = sig_full.iloc[train_len:]
                r_te = sig_te * ret.iloc[tr_end:te_end] - sig_te.diff().abs().fillna(0.0) * fee_rate
                oos_rets.append(r_te)
                te_sh = (float(r_te.mean()) / float(r_te.std()) * np.sqrt(252.0)) if r_te.std() > 0 else 0.0
                fold_rows.append(
                    {
                        "测试区间": f"{df.index[tr_end].strftime('%Y-%m-%d')} ~ {df.index[te_end - 1].strftime('%Y-%m-%d')}",
                        "入选参数": f"MA({best_pair[0]}, {best_pair[1]})",
                        "样本内夏普": round(best_sh, 2),
                        "样本外夏普": round(te_sh, 2),
                    }
                )

            if not oos_rets:
                st.error("滚动切分后无有效样本外区间，请拉长历史窗口。")
            else:
                oos_series = pd.concat(oos_rets)
                oos_eq = (1.0 + oos_series).cumprod()
                m_oos = _calc_perf_metrics(oos_series, oos_eq)

                audit_wf = compute_psr_dsr(
                    oos_series,
                    n_trials=len(valid_pairs),
                    trial_sharpes_ann=all_trial_sharpes,
                )

                rng = np.random.default_rng(42)
                r_arr = oos_series.to_numpy()
                sim_dds = []
                for _ in range(1000):
                    samp = rng.choice(r_arr, size=min(252, len(r_arr)), replace=True)
                    eq_s = np.cumprod(1.0 + samp)
                    dd_s = float(np.min(eq_s / np.maximum.accumulate(eq_s) - 1.0)) * 100.0
                    sim_dds.append(dd_s)
                dd_p95 = round(float(np.percentile(sim_dds, 5)), 2)
                dd_p99 = round(float(np.percentile(sim_dds, 1)), 2)

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("样本外拼接年化", f"{m_oos['年化收益%']}%")
                k2.metric("样本外夏普比率", f"{m_oos['夏普比率']}")
                k3.metric("去膨化夏普 DSR", f"{audit_wf.dsr_pct}%", f"原始 PSR {audit_wf.psr_pct}%")
                k4.metric("蒙特卡洛 95% 极端回撤", f"{dd_p95}%", delta_color="inverse")
                k5.metric("蒙特卡洛 99% 极端回撤", f"{dd_p99}%", delta_color="inverse")

                wf_trl = f"{audit_wf.min_trl_years} 年" if audit_wf.min_trl_years is not None else "∞"
                if audit_wf.dsr_pct >= 90.0:
                    st.success(f"📊 **多重检验审计（DSR）**：{audit_wf.verdict}（偏度 `{audit_wf.skewness}`，峰度 `{audit_wf.kurtosis_raw}`，MinTRL `{wf_trl}`）")
                elif audit_wf.dsr_pct >= 65.0:
                    st.warning(f"📊 **多重检验审计（DSR）**：{audit_wf.verdict}（偏度 `{audit_wf.skewness}`，峰度 `{audit_wf.kurtosis_raw}`，MinTRL `{wf_trl}`）")
                else:
                    st.error(f"📊 **多重检验审计（DSR）**：{audit_wf.verdict}（偏度 `{audit_wf.skewness}`，峰度 `{audit_wf.kurtosis_raw}`，MinTRL `{wf_trl}`）")

                c_l, c_r = st.columns([1.2, 1])
                with c_l:
                    st.markdown("#### 滚动样本内外夏普衰减表")
                    st.dataframe(pd.DataFrame(fold_rows), width="stretch", hide_index=True)
                with c_r:
                    fig_mc = px.histogram(x=sim_dds, nbins=35, title="未来 1 年蒙特卡洛最大回撤分布 (%)", labels={"x": "最大回撤 (%)"})
                    fig_mc.update_traces(marker_color="#FF5252")
                    st.plotly_chart(style_terminal_chart(fig_mc, height=320), width="stretch")

# ==================== Tab 3: 多标的 HRP 轮动回测 + DSR 验真 ====================
with tab3:
    st.caption("多标的共享资金池定期动量选股 + HRP 分层风险平价 / 波动率倒数 / 等权配权对比（扣除真实换手与港股印花税）")
    r1, r2, r3, r4 = st.columns([3, 1, 1, 1])
    rot_raw = r1.text_input(
        "轮动股票池（逗号分隔，建议 5~12 只）",
        value="NVDA, AAPL, MSFT, META, AVGO, 0700.HK, 9988.HK, 01810.HK, 00941.HK",
    )
    rot_period = r2.selectbox("回测周期", ["1y", "2y", "3y"], index=1, key="rot_p")
    rebal_days = r3.selectbox("调仓周期", [20, 40, 60], index=0, format_func=lambda x: f"每 {x} 交易日")
    top_k = r4.slider("每期入选只数", 3, 6, 4)

    weight_mode = st.radio("组合配权算法", ["HRP 分层风险平价", "波动率倒数配权", "等权配置"], horizontal=True)

    if st.button("🧩 运行多标的轮动回测", type="primary"):
        raw_list = [x.strip() for x in rot_raw.split(",") if x.strip()]
        close_map = {}
        for t in raw_list:
            s = normalize_ticker(t)
            d = data_svc.get_ohlcv(s, period=rot_period, interval="1d")
            if d is not None and len(d) >= 90:
                close_map[s] = _normalize_close_series(d)

        if len(close_map) < max(3, top_k):
            st.error(f"有效标的不足（当前仅 {len(close_map)} 只），无法执行 Top-{top_k} 轮动。")
        else:
            # 统一去时区对齐并用 ffill 兼容美港股各自休市日
            prices = pd.DataFrame(close_map).sort_index().ffill().dropna()
            if len(prices) < 90:
                st.error(f"对齐后公共交易日不足 90 天（当前 {len(prices)} 天），请检查标的历史长度。")
            else:
                rets = prices.pct_change().fillna(0.0)
                mom60 = prices.pct_change(60)
                fee_vec = pd.Series({c: _one_way_friction(c) for c in prices.columns})

                weights_hist = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
                curr_w = pd.Series(0.0, index=prices.columns)
                fee_series = pd.Series(0.0, index=prices.index)
                lookback = 60

                for i in range(lookback, len(prices)):
                    if (i - lookback) % rebal_days == 0:
                        scores = mom60.iloc[i - 1].dropna()
                        selected = scores.sort_values(ascending=False).head(top_k).index.tolist()
                        sub_rets = rets[selected].iloc[max(0, i - lookback) : i]

                        if weight_mode == "HRP 分层风险平价":
                            w_sel = compute_hrp_weights(sub_rets)
                        elif weight_mode == "波动率倒数配权":
                            vol = sub_rets.std().replace(0, np.nan).fillna(sub_rets.std().mean() or 0.02)
                            inv = 1.0 / vol
                            w_sel = inv / inv.sum()
                        else:
                            w_sel = pd.Series(1.0 / len(selected), index=selected)

                        target_w = pd.Series(0.0, index=prices.columns)
                        target_w.loc[selected] = w_sel
                        fee_series.iloc[i] = float(((target_w - curr_w).abs() * fee_vec).sum())
                        curr_w = target_w

                    weights_hist.iloc[i] = curr_w

                port_ret = (weights_hist.iloc[lookback:] * rets.iloc[lookback:]).sum(axis=1) - fee_series.iloc[lookback:]
                port_eq = (1.0 + port_ret).cumprod()
                ew_ret = rets.iloc[lookback:].mean(axis=1)
                ew_eq = (1.0 + ew_ret).cumprod()

                m_port = _calc_perf_metrics(port_ret, port_eq)
                m_ew = _calc_perf_metrics(ew_ret, ew_eq)
                audit_rot = compute_psr_dsr(port_ret, n_trials=3)

                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric(f"{weight_mode} 年化", f"{m_port['年化收益%']}%", f"等权基准 {m_ew['年化收益%']}%")
                k2.metric("组合夏普比率", f"{m_port['夏普比率']}", f"等权基准 {m_ew['夏普比率']}")
                k3.metric("最大回撤", f"{m_port['最大回撤%']}%", f"等权基准 {m_ew['最大回撤%']}%", delta_color="inverse")
                k4.metric("累计换手税费", f"-{round(float(fee_series.sum()) * 100.0, 2)}%", f"每 {rebal_days} 日再平衡")
                k5.metric("去膨化夏普 DSR", f"{audit_rot.dsr_pct}%", f"PSR {audit_rot.psr_pct}%")

                rot_trl = f"{audit_rot.min_trl_years} 年" if audit_rot.min_trl_years is not None else "不可证实"
                st.info(f"📊 **轮动策略统计验真**：{audit_rot.verdict}（偏度 `{audit_rot.skewness}`，峰度 `{audit_rot.kurtosis_raw}`，MinTRL `{rot_trl}`）")

                fig_r = go.Figure()
                fig_r.add_trace(go.Scatter(x=port_eq.index, y=port_eq, name=f"动量轮动 ({weight_mode})", line=dict(color="#00E676", width=2.2)))
                fig_r.add_trace(go.Scatter(x=ew_eq.index, y=ew_eq, name="股票池等权持有", line=dict(color="#848E9C", dash="dash")))
                fig_r.update_layout(title="多标的动量轮动净值对比（扣真实美港股换手税费）")
                st.plotly_chart(style_terminal_chart(fig_r, height=390), width="stretch")

                latest_w = curr_w[curr_w > 0.001].sort_values(ascending=False) * 100.0
                st.markdown("#### 当前最新一期目标权重（%）")
                st.dataframe(
                    pd.DataFrame({"标的": latest_w.index, "建议权重%": latest_w.round(2).values}),
                    width="stretch",
                    hide_index=True,
                )

# ==================== Tab 4: 截面因子 RankIC 实验室 ====================
with tab4:
    st.caption("纯 Pandas 截面 Spearman RankIC / ICIR 检验，帮助淘汰在美港股池中已经失效的因子")
    f1, f2 = st.columns([3, 1])
    ic_raw = f1.text_input(
        "检验标的池（建议 ≥ 8 只以保证截面统计意义）",
        value="NVDA, AAPL, MSFT, META, AMZN, GOOGL, AVGO, TSLA, 0700.HK, 9988.HK, 01810.HK, 01211.HK",
    )
    fwd_days = f2.selectbox("预测前瞻周期", [5, 10, 20], index=2, format_func=lambda x: f"未来 {x} 交易日")

    if st.button("🔬 计算因子 RankIC 与 ICIR", type="primary"):
        t_list = [normalize_ticker(x.strip()) for x in ic_raw.split(",") if x.strip()]
        close_map = {}
        for s in t_list:
            d = data_svc.get_ohlcv(s, period="2y", interval="1d")
            if d is not None and len(d) >= 120:
                close_map[s] = _normalize_close_series(d)

        if len(close_map) < 6:
            st.error("有效标的不足 6 只，无法进行截面 RankIC 检验。")
        else:
            prices = pd.DataFrame(close_map).sort_index().ffill().dropna()
            if len(prices) < 90 + fwd_days:
                st.error(f"对齐后公共交易日不足（当前 {len(prices)} 天），无法计算有效 RankIC。")
            else:
                fwd_ret = prices.pct_change(fwd_days).shift(-fwd_days)
                daily_ret = prices.pct_change()

                factors = {
                    "20日动量": prices.pct_change(20),
                    "60日动量": prices.pct_change(60),
                    "20日低波（负波动率）": -daily_ret.rolling(20).std(),
                    "5日短期反转": -prices.pct_change(5),
                }

                summary_rows = []
                cum_ic_df = pd.DataFrame(index=prices.index)

                for fname, fdf in factors.items():
                    ic_vals = []
                    ic_dates = []
                    for dt in prices.index[65:-fwd_days]:
                        x = fdf.loc[dt].dropna()
                        y = fwd_ret.loc[dt].dropna()
                        common = x.index.intersection(y.index)
                        if len(common) >= 6:
                            ic = float(x.loc[common].rank().corr(y.loc[common].rank()))
                            if np.isfinite(ic):
                                ic_vals.append(ic)
                                ic_dates.append(dt)

                    ic_s = pd.Series(ic_vals, index=ic_dates)
                    mean_ic = float(ic_s.mean()) if not ic_s.empty else 0.0
                    std_ic = float(ic_s.std()) if len(ic_s) > 1 else 0.0
                    icir = (mean_ic / std_ic * np.sqrt(252.0 / fwd_days)) if std_ic > 1e-8 else 0.0
                    win_rate = float((ic_s > 0).mean() * 100.0) if not ic_s.empty else 50.0
                    summary_rows.append(
                        {
                            "因子名称": fname,
                            "RankIC 均值": round(mean_ic, 4),
                            "年化 ICIR": round(icir, 2),
                            "IC > 0 占比%": round(win_rate, 1),
                            "结论": "✅ 有效正向" if mean_ic > 0.02 else ("🔄 可反向使用" if mean_ic < -0.02 else "⚪ 区分度偏弱"),
                        }
                    )
                    cum_ic_df[fname] = ic_s.cumsum().reindex(prices.index).ffill()

                st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
                fig_ic = go.Figure()
                for col in cum_ic_df.columns:
                    fig_ic.add_trace(go.Scatter(x=cum_ic_df.index, y=cum_ic_df[col], name=col))
                fig_ic.update_layout(title=f"各因子累计 RankIC 走势（前瞻 {fwd_days} 交易日）")
                st.plotly_chart(style_terminal_chart(fig_ic, height=380), width="stretch")

st.markdown("---")
render_glossary_and_disclaimer()
