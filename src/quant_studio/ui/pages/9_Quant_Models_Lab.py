import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analytics.forecaster import FiveDayForecaster
from quant_studio.analytics.hmm_regime import GaussianHMMRegime
from quant_studio.analytics.hrp import HRPOptimizer
from quant_studio.data.cache import MarketDataService
from quant_studio.screener.universe import UniverseManager

st.set_page_config(page_title="高阶量化模型实验室", page_icon="🧠", layout="wide")
st.title("🧠 高阶量化模型实验室（5日概率预测 · HRP · HMM）")

tab1, tab2, tab3 = st.tabs(["🔮 未来 5 日概率预测", "🧩 HRP 分层风险平价", "🌊 HMM 隐马尔可夫择时"])

# ==================== Tab 1: 未来 5 日概率预测 ====================
with tab1:
    st.caption("基于 L2 Ridge 岭回归 + EWMA 波动率 1000 次蒙特卡洛路径模拟（附最近 60 交易日样本外方向胜率检验）")
    c1, c2 = st.columns([3, 1])
    fc_ticker = c1.text_input("输入股票代码（如 NVDA、0700、06166）", value="NVDA")
    fc_period = c2.selectbox("训练历史窗口", ["1y", "2y", "3y"], index=1)

    if st.button("🔮 生成未来 5 个交易日概率锥", type="primary"):
        try:
            with st.spinner(f"正在拟合 {fc_ticker} 岭回归模型并执行样本外回验..."):
                rep = FiveDayForecaster().forecast(fc_ticker, period=fc_period)
                hist_df = MarketDataService().get_ohlcv(rep.ticker, period="3mo").tail(35)
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        st.info(rep.signal_summary)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("当前收盘价", f"{rep.last_price}", f"截至 {rep.as_of_date}")
        k2.metric("5日上涨概率", f"{rep.prob_up_5d_pct}%", f"期望收益 {rep.expected_5d_return_pct:+.2f}%")
        k3.metric("5日中性中枢 (P50)", f"{rep.p50_5d_price}", f"Ridge期望 {rep.expected_5d_price}")
        k4.metric("80% 置信区间", f"{rep.p10_5d_price} ~ {rep.p90_5d_price}", f"日EWMA波动 {rep.daily_ewma_vol_pct}%")
        k5.metric("样本外方向胜率", f"{rep.oos_directional_accuracy_pct}%", f"检验 {rep.oos_sample_count} 组")

        # 绘制历史 35 日走势 + 未来 5 日 P10/P50/P90 概率扇形锥
        ft = rep.forecast_table
        x_hist = [d.strftime("%Y-%m-%d") for d in hist_df.index]
        y_hist = hist_df["Close"].tolist()
        x_fut = [x_hist[-1]] + ft["预测交易日"].tolist()
        y_p90 = [y_hist[-1]] + ft["P90乐观上沿"].tolist()
        y_p10 = [y_hist[-1]] + ft["P10悲观下沿"].tolist()
        y_p50 = [y_hist[-1]] + ft["P50中性中枢"].tolist()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x_hist, y=y_hist, name="历史收盘价", line=dict(color="#2962ff", width=2)))
        fig.add_trace(go.Scatter(x=x_fut, y=y_p90, name="P90 乐观上沿", line=dict(color="#00c853", dash="dot")))
        fig.add_trace(
            go.Scatter(
                x=x_fut,
                y=y_p10,
                name="P10 悲观下沿",
                fill="tonexty",
                fillcolor="rgba(41, 98, 255, 0.12)",
                line=dict(color="#ff1744", dash="dot"),
            )
        )
        fig.add_trace(go.Scatter(x=x_fut, y=y_p50, name="P50 预测中枢", line=dict(color="#ff6d00", width=2.5, dash="dash")))
        fig.update_layout(title=f"{rep.ticker} 未来 5 个交易日价格概率锥", height=440, hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

        left, right = st.columns([3, 2])
        with left:
            st.markdown("#### 逐日预测区间明细")
            st.dataframe(ft, width="stretch", hide_index=True)
        with right:
            st.markdown("#### 5日预测因子贡献度（%）")
            contrib_df = pd.DataFrame(
                {"因子": list(rep.feature_contributions.keys()), "贡献%": list(rep.feature_contributions.values())}
            ).sort_values("贡献%")
            fig_c = px.bar(contrib_df, x="贡献%", y="因子", orientation="h")
            fig_c.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_c, width="stretch")

        st.caption("⚠️ 风险提示：短期价格预测受突发新闻与情绪冲击影响极大，仅作波动率区间与仓位管理参考，不构成买卖依据。")

# ==================== Tab 2: HRP 分层风险平价 ====================
with tab2:
    st.caption("通过层次聚类把高相关同板块股票归簇后再分配风险预算，解决传统配权扎堆暴跌问题")
    h1, h2 = st.columns([3, 1])
    hrp_input = h1.text_input("组合标的（逗号分隔，至少 3 只）", value="NVDA, AMD, AVGO, MSFT, 0700.HK, 0941.HK")
    hrp_period = h2.selectbox("回测对比周期", ["1y", "2y", "3y"], index=1, key="hrp_p")

    if st.button("🧩 计算 HRP 最优权重并对比回测", type="primary"):
        t_list = [x.strip() for x in hrp_input.split(",") if x.strip()]
        try:
            with st.spinner("正在执行层次聚类与递归二分风控配权..."):
                res = HRPOptimizer().optimize(t_list, period=hrp_period)
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        st.caption(f"对齐区间：{res['date_range']} | 有效标的：{', '.join(res['tickers'])}")
        comp_df = pd.DataFrame(res["comparison"]).T
        comp_df.index.name = "配权方案"
        st.dataframe(comp_df, width="stretch")

        c_l, c_r = st.columns(2)
        with c_l:
            w_df = pd.DataFrame(
                {
                    "标的": res["tickers"],
                    "HRP权重%": [res["hrp_weights_pct"][t] for t in res["tickers"]],
                    "波动率倒数%": [res["inv_vol_weights_pct"][t] for t in res["tickers"]],
                    "等权%": [res["equal_weights_pct"][t] for t in res["tickers"]],
                }
            )
            fig_w = px.bar(w_df.melt(id_vars="标的", var_name="方法", value_name="权重%"), x="标的", y="权重%", color="方法", barmode="group", title="三种配权方案仓位对比")
            st.plotly_chart(fig_w, width="stretch")
        with c_r:
            eq = res["equity_curves"]
            fig_eq = go.Figure()
            for col in eq.columns:
                fig_eq.add_trace(go.Scatter(x=eq.index, y=eq[col], name=col))
            fig_eq.update_layout(title="历史样本组合净值对比", hovermode="x unified")
            st.plotly_chart(fig_eq, width="stretch")

# ==================== Tab 3: HMM 隐马尔可夫择时 ====================
with tab3:
    st.caption("纯 NumPy Baum-Welch EM 算法，无监督识别指数处于低波多头 / 震荡分化 / 高波防御的后验概率")
    m1, m2 = st.columns([2, 1])
    hmm_sym = m1.selectbox("选择宽基指数", ["SPY", "QQQ", "^HSI", "0700.HK"])
    hmm_period = m2.selectbox("拟合周期", ["2y", "3y", "5y"], index=1, key="hmm_p")

    if st.button("🌊 运行 3 状态 HMM 市场状态识别", type="primary"):
        try:
            with st.spinner(f"正在拟合 {hmm_sym} 的 3 状态高斯隐马尔可夫模型..."):
                h_res = GaussianHMMRegime().fit_predict(hmm_sym, period=hmm_period)
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("当前主导状态", h_res.current_state, f"截至 {h_res.as_of_date}")
        k2.metric("HMM 建议仓位系数", f"{int(h_res.position_multiplier * 100)}%")
        k3.metric("低波多头概率", f"{h_res.probs['低波多头']}%")
        k4.metric("高波防御概率", f"{h_res.probs['高波防御']}%")

        hdf = h_res.history_df
        fig_s = px.scatter(
            hdf.reset_index(),
            x=hdf.index.name or "Date",
            y="Close",
            color="state_label",
            color_discrete_map={"低波多头": "#00c853", "震荡分化": "#ff9100", "高波防御": "#ff1744"},
            title=f"{h_res.symbol} 历史走势与 HMM 隐藏状态着色",
        )
        fig_s.update_traces(marker=dict(size=4))
        st.plotly_chart(fig_s, width="stretch")

        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=hdf.index, y=hdf["p_bull"], stackgroup="one", name="低波多头%", line=dict(color="#00c853")))
        fig_p.add_trace(go.Scatter(x=hdf.index, y=hdf["p_neutral"], stackgroup="one", name="震荡分化%", line=dict(color="#ff9100")))
        fig_p.add_trace(go.Scatter(x=hdf.index, y=hdf["p_bear"], stackgroup="one", name="高波防御%", line=dict(color="#ff1744")))
        fig_p.update_layout(title="状态后验概率演化（%）", height=320, hovermode="x unified")
        st.plotly_chart(fig_p, width="stretch")
