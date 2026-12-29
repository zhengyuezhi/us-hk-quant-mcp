import plotly.graph_objects as go
import streamlit as st
from quant_studio.analyzer.profiler import StockAnalyzer

st.set_page_config(page_title="个股多维体检", page_icon="🩺", layout="wide")
st.title("🩺 个股多维度量化体检")

c_in1, c_in2 = st.columns([3, 1])
ticker = c_in1.text_input("输入股票代码（美股/港股）", value="0700.HK")
period = c_in2.selectbox("分析窗口", ["6mo", "1y", "2y", "3y"], index=1)

if st.button("🔍 生成诊断报告", type="primary"):
    with st.spinner(f"正在计算 {ticker} 全套技术指标与风险画像..."):
        report = StockAnalyzer().analyze(ticker, period=period)

    st.subheader(f"{report.snapshot.name} ({report.ticker}) · 现价 {report.last_price} {report.snapshot.currency or ''}")
    st.info(f"**策略适配建议**：{report.strategy_suitability}  |  **诊断标签**：{' · '.join(report.diagnostic_tags) or '无特殊警示'}")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("综合量化评分", f"{report.scores.composite_score} / 100")
    k2.metric("趋势状态", report.trend.regime, f"ADX: {report.trend.adx}")
    k3.metric("RSI(14) / MACD", f"{report.momentum.rsi14}", report.momentum.macd_state)
    k4.metric("年化波动 / Beta", f"{report.risk.annualized_volatility_pct}%", f"Beta: {report.risk.beta}")
    k5.metric("2xATR 止损参考", f"{report.sizing.stop_loss_2_0_atr}", f"1%风险上限仓位: {report.sizing.max_position_weight_for_1pct_risk}%")

    left, right = st.columns([1, 1])
    with left:
        categories = ["趋势强度", "动量状态", "风险可控度", "位置与赔率"]
        vals = [
            report.scores.trend_score,
            report.scores.momentum_score,
            report.scores.risk_score,
            report.scores.structure_score,
        ]
        fig_radar = go.Figure(
            data=go.Scatterpolar(r=vals + [vals[0]], theta=categories + [categories[0]], fill="toself", name=report.ticker)
        )
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), height=380, title="4 维量化评分雷达图")
        st.plotly_chart(fig_radar, use_container_width=True)

    with right:
        st.markdown("#### 关键支撑与阻力位")
        st.json(report.levels.model_dump())
        st.markdown("#### 风险收益明细")
        st.json(report.risk.model_dump())
