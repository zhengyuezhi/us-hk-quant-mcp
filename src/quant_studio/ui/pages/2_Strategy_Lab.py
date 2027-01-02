import json
from pathlib import Path
from typing import Any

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
    subtitle="美港股真实摩擦税费回测 · OOS 策略白名单 · PSR/DSR 防过拟合审计 · HRP 轮动 · 全系统样本外展板",
    badge_text="含港股 0.1% 印花税 + OOS 审计闭环",
    badge_level="green",
)
st.caption(f"🕒 **市场时段**：{MarketCalendar.format_dual_session_banner()}")

CALIBRATED_PATH = Path("data/calibrated_weights.json")
FULL_AUDIT_PATH = Path("data/full_audit_report.json")

_STRAT_TO_AUDIT_KEY = {
    "Supertrend 趋势跟踪": "Supertrend(10,3)",
    "双均线趋势 (MA Cross)": "MA_Cross(10/30)",
    "布林带均值回归": "Bollinger_Reversion",
    "海龟唐奇安突破 (Donchian)": "Donchian_Breakout(20)",
}


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _fmt_pct(val: Any) -> str:
    return f"{float(val):+.2f}%" if isinstance(val, (int, float)) else "N/A"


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


cal_cfg = _load_json_safe(CALIBRATED_PATH)
strategy_whitelist: set[str] = set(cal_cfg.get("strategy_whitelist") or [])
full_audit = _load_json_safe(FULL_AUDIT_PATH)

data_svc = MarketDataService()
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📈 单票事件回测（含真实税费）",
        "🛡️ Walk-Forward 寻优与蒙特卡洛",
        "🧩 多标的 HRP 轮动回测",
        "🔬 截面因子 RankIC 检验",
        "🧪 全系统样本外审计展板",
    ]
)

# ==================== Tab 1: 单票真实摩擦回测 + PSR 统计验真 ====================
with tab1:
    if strategy_whitelist:
        wl_str = " / ".join(sorted(strategy_whitelist))
        st.success(f"🏆 **大样本 OOS 策略白名单**（来自 `calibrated_weights.json`）：`{wl_str}`（未入白名单策略历史扣费期望偏弱，慎用）。")

    strat_options = [
        "Supertrend 趋势跟踪",
        "双均线趋势 (MA Cross)",
        "布林带均值回归",
        "海龟唐奇安突破 (Donchian)",
    ]

    def _fmt_strat(name: str) -> str:
        if not strategy_whitelist:
            return name
        key = _STRAT_TO_AUDIT_KEY.get(name, "")
        return f"🟢 [白名单] {name}" if key in strategy_whitelist else f"⚪ [观察] {name}"

    c1, c2, c3, c4 = st.columns([2, 2.2, 1, 1])
    bt_ticker = c1.text_input("回测标的（美股/港股）", value="0700.HK")
    bt_strat = c2.selectbox("策略模型", strat_options, index=0, format_func=_fmt_strat)
    bt_period = c3.selectbox("回测区间", ["1y", "2y", "3y", "5y"], index=2)
    slip_bps = c4.number_input("单边滑点 (bps)", min_value=0.0, max_value=30.0, value=5.0, step=1.0)

    if strategy_whitelist and _STRAT_TO_AUDIT_KEY.get(bt_strat) not in strategy_whitelist:
        st.warning(f"⚠️ 当前所选 `{bt_strat}` 未进入最近一期全池大样本 OOS 白名单，建议优先对照白名单策略使用。")

    p_col1, p_col2, _ = st.columns([1, 1, 2])
    if bt_strat == "双均线趋势 (MA Cross)":
        p1 = p_col1.slider("快线周期", 5, 40, 10)
        p2 = p_col2.slider("慢线周期", 20, 120, 30)
    elif bt_strat == "Supertrend 趋势跟踪":
        p1 = p_col1.slider("ATR 周期", 7, 21, 10)
        p2 = p_col2.slider("ATR 倍数 (×10)", 15, 45, 30)
    elif bt_strat == "海龟唐奇安突破 (Donchian)":
        p1 = p_col1.slider("突破上轨周期", 10, 55, 20)
        p2 = p_col2.slider("离场下轨周期", 5, 30, 10)
    else:
        p1 = p_col1.slider("布林均线周期", 10, 40, 20)
        p2 = p_col2.slider("标准差倍数 (×10)", 15, 30, 20)

    run_bt_btn = st.button("🚀 运行真实税费回测", type="primary")
    if run_bt_btn or True:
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
                # P0 严格 T+1 次日开盘成交（杜绝收盘出信号按同日收盘成交的 1 日前视错位）：
                # 建仓日赚 Open[t]->Close[t]，持有日赚 Close[t-1]->Close[t]，平仓日赚 Close[t-1]->Open[t]
                pos = raw_pos.shift(1).fillna(0.0)
                pos_prev = pos.shift(1).fillna(0.0)
                turnover = (pos - pos_prev).abs().fillna(0.0)
                fee_rate = _one_way_friction(sym, slippage_bps=slip_bps)

                close_s = df["Close"].astype(float)
                open_s = df["Open"].astype(float).where(df["Open"].astype(float) > 0, close_s)
                asset_ret = close_s.pct_change().fillna(0.0)
                ret_o2c = (close_s / open_s - 1.0).replace([np.inf, -np.inf], 0.0).fillna(0.0)
                ret_c2o = (open_s / close_s.shift(1) - 1.0).replace([np.inf, -np.inf], 0.0).fillna(0.0)
                strat_ret_gross = pd.Series(
                    np.where(
                        (pos > 0.5) & (pos_prev <= 0.5),
                        ret_o2c,
                        np.where((pos <= 0.5) & (pos_prev > 0.5), ret_c2o, pos * asset_ret),
                    ),
                    index=df.index,
                )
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
                fig.update_layout(title=f"{sym} · {bt_strat} 净值对比（T+1 次日开盘价成交 · 严格无前视 · 来源 {health.source}）")
                st.plotly_chart(style_terminal_chart(fig, height=400), width="stretch")

# ==================== Tab 2: Walk-Forward 防过拟合 + DSR 多重检验审计 + 蒙特卡洛 ====================
with tab2:
    st.caption("通过滚动训练/样本外测试 + DSR 多重检验惩罚揭穿参数过拟合，并用 1,000 次 Bootstrap 模拟 95%/99% 极端回撤风险")
    w1, w2 = st.columns([2, 1])
    wf_ticker = w1.text_input("检验标的", value="NVDA", key="wf_tk")
    wf_period = w2.selectbox("历史窗口", ["2y", "3y", "5y"], index=1, key="wf_p")

    run_wf_btn = st.button("🛡️ 运行 Walk-Forward 校验与蒙特卡洛模拟", type="primary")
    if run_wf_btn or True:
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
                bh_oos_ret = ret.reindex(oos_series.index).fillna(0.0)
                bh_oos_eq = (1.0 + bh_oos_ret).cumprod()
                m_oos = _calc_perf_metrics(oos_series, oos_eq)
                m_bh_oos = _calc_perf_metrics(bh_oos_ret, bh_oos_eq)

                mean_is_sh = float(np.mean([r["样本内夏普"] for r in fold_rows])) if fold_rows else 0.0
                mean_oos_sh = float(np.mean([r["样本外夏普"] for r in fold_rows])) if fold_rows else 0.0
                sharpe_abs_diff = round(mean_oos_sh - mean_is_sh, 2)
                oos_decay_pct = round(((mean_is_sh - mean_oos_sh) / mean_is_sh) * 100.0, 1) if mean_is_sh > 0.05 else None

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
                k1.metric("样本外拼接年化", f"{m_oos['年化收益%']}%", f"B&H {m_bh_oos['年化收益%']}%")
                k2.metric("样本外夏普比率", f"{m_oos['夏普比率']}", f"B&H {m_bh_oos['夏普比率']}")
                decay_str = f"{oos_decay_pct:+.1f}%" if oos_decay_pct is not None else "N/A (IS≤0)"
                k3.metric("IS→OOS 衰减 / 绝对差", decay_str, f"IS {mean_is_sh:.2f} → OOS {mean_oos_sh:.2f} ({sharpe_abs_diff:+.2f})", delta_color="inverse")
                k4.metric("去膨化夏普 DSR", f"{audit_wf.dsr_pct}%", f"原始 PSR {audit_wf.psr_pct}%")
                k5.metric("蒙特卡洛 95%/99% 回撤", f"{dd_p95}% / {dd_p99}%", delta_color="inverse")

                if oos_decay_pct is not None and oos_decay_pct > 50.0:
                    st.warning(f"⚠️ **过拟合衰减预警**：样本内平均夏普 `{mean_is_sh:.2f}` 跌至样本外 `{mean_oos_sh:.2f}`（衰减 `{oos_decay_pct:+.1f}%` > 50%，绝对差 `{sharpe_abs_diff:+.2f}`），警惕参数过拟合！")

                fig_wfa_eq = go.Figure()
                fig_wfa_eq.add_trace(go.Scatter(x=oos_eq.index, y=oos_eq, name="WFA 样本外策略净值（扣税费）", line=dict(color="#10B981", width=2.2)))
                fig_wfa_eq.add_trace(go.Scatter(x=bh_oos_eq.index, y=bh_oos_eq, name=f"{sym} 同期买入持有 (Buy & Hold)", line=dict(color="#94A3B8", width=1.6, dash="dash")))
                fig_wfa_eq.update_layout(title=f"{sym} · Walk-Forward 样本外拼接净值 vs Buy & Hold 基准（IS→OOS 衰减 {decay_str}）")
                st.plotly_chart(style_terminal_chart(fig_wfa_eq, height=340), width="stretch")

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

# ==================== Tab 5: 全系统大样本样本外审计展板 ====================
with tab5:
    if not full_audit:
        st.info("暂无全系统样本外审计报告（`data/full_audit_report.json`）。请前往 GitHub Actions 运行一次 **Full System OOS Audit & Auto-Calibration**。")
    else:
        ds = full_audit.get("dataset_summary") or {}
        dual = full_audit.get("suite_1_dual_horizon_fusion") or {}
        fc = full_audit.get("suite_2_forecaster_calibration") or {}
        lev = full_audit.get("suite_3_leveraged_etf_ablation") or {}
        st_tour = full_audit.get("suite_4_classic_strategy_tournament") or {}
        bm = dual.get("benchmarks_oos") or {}

        st.caption(
            f"🕒 最近全量审计：`{full_audit.get('generated_at_utc', 'N/A')}` ｜ "
            f"标的规模：`{ds.get('total_loaded_tickers', 'N/A')} 只`（核心融合池 `{ds.get('core_stocks_for_fusion', 'N/A')} 只`）｜ "
            f"盲测窗口：最近 `{ds.get('oos_days', 'N/A')}` 交易日"
        )

        # 1. 同期买入持有基准对照
        if bm:
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("SPY 买入持有", _fmt_pct(bm.get("SPY_buy_hold_pct")))
            b2.metric("恒指 ^HSI 买入持有", _fmt_pct(bm.get("HSI_buy_hold_pct")))
            b3.metric("全池等权基准", _fmt_pct(bm.get("universe_equal_weight_pct")))
            b4.metric("美股池等权", _fmt_pct(bm.get("us_equal_weight_pct")))
            b5.metric("港股池等权", _fmt_pct(bm.get("hk_equal_weight_pct")))

        # 2. 双轨样本外核心成绩 + A/B 消融表
        st.markdown("#### 1️⃣ 双轨融合与执行单（样本外真实盯市 + A/B 消融对照）")
        horizons = dual.get("horizons") or {}
        ab_rows = []
        mkt_rows = []

        for h_key in ("short_term", "mid_long_term"):
            h = horizons.get(h_key)
            if not h:
                continue
            h_cn = h.get("horizon_cn", h_key)
            passed = "🟢 过门禁" if h.get("governance_passed") else "🟡 观察"
            variants = [
                ("默认参数高原", h.get("oos_metrics")),
                ("关闭大盘门禁", h.get("ablation_gate_off")),
                ("改静态 2R 退出", h.get("ablation_static_2r")),
                ("截断 >45 追高区", h.get("ablation_score_capped_45")),
                ("强制回踩过滤", h.get("ablation_pullback_only")),
            ]
            for v_name, m in variants:
                if not m:
                    continue
                ab_rows.append(
                    {
                        "轨道": f"{h_cn} ({passed})" if v_name == "默认参数高原" else h_cn,
                        "实验组": v_name,
                        "年化%": m.get("ann_return_pct"),
                        "最大回撤%": m.get("max_drawdown_pct"),
                        "Calmar": m.get("calmar_ratio"),
                        "交易笔数": m.get("total_trades"),
                        "信号日胜率%": m.get("signal_day_win_rate_pct"),
                        "均笔净收益%": m.get("avg_net_ret_pct"),
                        "盈亏比": m.get("profit_factor"),
                        "H1 / H2": f"{m.get('h1_return_pct', 0):+.1f}% / {m.get('h2_return_pct', 0):+.1f}%",
                    }
                )

            by_mkt = h.get("oos_by_market") or {}
            for mkt_k in ("US", "HK"):
                mm = by_mkt.get(mkt_k)
                if mm:
                    mkt_rows.append(
                        {
                            "轨道": h_cn,
                            "市场": "🇺🇸 美股 (0.10%摩擦)" if mkt_k == "US" else "🇭🇰 港股 (0.40%摩擦)",
                            "成交笔数": mm.get("total_trades"),
                            "胜率%": mm.get("win_rate_pct"),
                            "均笔净收益%": mm.get("avg_net_ret_pct"),
                            "盈亏比": mm.get("profit_factor"),
                        }
                    )

        if ab_rows:
            st.dataframe(pd.DataFrame(ab_rows), width="stretch", hide_index=True)
        if mkt_rows:
            st.markdown("##### 美股 vs 港股分拆表现")
            st.dataframe(pd.DataFrame(mkt_rows), width="stretch", hide_index=True)

        # 3. 5 档分桶单调性可视化
        buckets = dual.get("score_bucket_monotonicity_oos") or []
        if buckets:
            st.markdown("#### 2️⃣ 融合总分 5 档分桶单调性（检验黄金区间与追高陷阱）")
            bdf = pd.DataFrame(buckets)
            bc1, bc2 = st.columns([1.2, 1.0])
            with bc1:
                fig_b = go.Figure()
                fig_b.add_trace(go.Bar(x=bdf["分桶"], y=bdf["T+5均净收益%"], name="T+5 均净收益%", marker_color="#29B6F6"))
                fig_b.add_trace(go.Bar(x=bdf["分桶"], y=bdf["T+20均净收益%"], name="T+20 均净收益%", marker_color="#00E676"))
                fig_b.update_layout(barmode="group", title="各分桶样本外 T+5 / T+20 平均净收益 (%)", yaxis_title="均净收益 (%)")
                st.plotly_chart(style_terminal_chart(fig_b, height=340), width="stretch")
            with bc2:
                st.dataframe(bdf, width="stretch", hide_index=True)

        # 4. 5 日预测校准 + 杠杆 ETF 映射消融
        st.markdown("#### 3️⃣ 5 日概率预测校准 & 杠杆 ETF 底层映射验证")
        m_left, m_right = st.columns(2)
        with m_left:
            if fc.get("ok"):
                fc_rec = fc.get("recommended_calibration") or {}
                fc_status = "✅ 已启用融入" if fc_rec.get("enable_in_fusion") else "⏸️ 已自动降权至 0（仅画波动锥）"
                st.info(
                    f"**5日预测 OOS 体检**（{fc.get('tickers_tested')} 只 / {fc.get('total_independent_blocks')} 独立块）：\n\n"
                    f"- 方向胜率：**`{fc.get('oos_directional_accuracy_pct')}%`** ｜ Brier 分数：**`{fc.get('avg_brier_score')}`**（<0.25 有效）\n"
                    f"- P10~P90 真实覆盖率：**`{fc.get('p10_p90_empirical_coverage_pct')}%`**（目标 70%~88%）\n"
                    f"- 治理结论：{fc_status} ｜ {fc.get('verdict', '')}"
                )
            else:
                st.caption(f"5日预测审计：{fc.get('reason', '暂无数据')}")
        with m_right:
            if lev.get("ok"):
                st.info(
                    f"**杠杆 / 反向 ETF 映射消融**（测试 `{lev.get('pairs_tested')}` 对）：\n\n"
                    f"- 独立打分 5 日均净收益：`{lev.get('naive_mean_5d_net_ret_pct'):+.3f}%`\n"
                    f"- 底层映射 + 损耗空仓：**`{lev.get('mapped_mean_5d_net_ret_pct'):+.3f}%`**（净提升 **`{lev.get('improvement_pct'):+.3f}%`**）"
                )
            else:
                st.caption(f"杠杆 ETF 审计：{lev.get('reason', '暂无数据')}")

        # 5. 6 大经典策略全池 OOS 淘汰赛
        lb = st_tour.get("leaderboard") or []
        if lb:
            st.markdown("#### 4️⃣ 6 大经典策略全池 OOS 淘汰赛榜单")
            st.dataframe(pd.DataFrame(lb), width="stretch", hide_index=True)

st.markdown("---")
render_glossary_and_disclaimer()
