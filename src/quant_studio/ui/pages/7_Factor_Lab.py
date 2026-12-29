import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analytics.factor_research import FactorResearchEngine
from quant_studio.screener.universe import UniverseManager

st.set_page_config(page_title="因子 IC 与分层实验室", page_icon="🧬", layout="wide")
st.title("🧬 因子有效性检验实验室（IC / RankIC / 分层单调性）")
st.caption("用统计学验证因子是否真有 Alpha，而不是靠感觉拍脑袋定选股权重")

FACTORS = {
    "roc20": "20日动量 (roc20)",
    "rsi14": "14日 RSI (rsi14)",
    "adx": "趋势强度 (adx)",
    "hv20": "20日历史波动率 (hv20)",
    "vol_ratio20": "20日量比 (vol_ratio20)",
    "bb_percent_b": "布林带位置 (bb_percent_b)",
    "atr_pct": "ATR 波动占比 (atr_pct)",
}

c1, c2, c3, c4 = st.columns(4)
universe = c1.selectbox("测试股票池（建议标的数 ≥ 10）", ["ALL_US", "ALL_HK", "US_TECH_CORE", "HK_HSTECH_CORE"])
factor = c2.selectbox("待检验因子", list(FACTORS.keys()), format_func=lambda k: FACTORS[k])
forward_days = c3.selectbox("预测未来收益周期（交易日）", [5, 10, 20], index=1)
n_quantiles = c4.selectbox("分层组数", [3, 5], index=0)

if st.button("🧪 运行因子统计检验与分层回测", type="primary"):
    tickers = UniverseManager.resolve(universe_name=universe)
    try:
        with st.spinner(f"正在对 {len(tickers)} 只标的执行 {factor} 的截面 RankIC 与分层回测..."):
            rep = FactorResearchEngine().evaluate_factor(
                tickers,
                factor_field=factor,
                period="2y",
                forward_days=int(forward_days),
                n_quantiles=int(n_quantiles),
            )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    st.info(f"**统计学诊断**：{rep.verdict}")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("RankIC 均值", f"{rep.rank_ic_mean:+.4f}", f"Pearson IC: {rep.ic_mean:+.4f}")
    k2.metric("ICIR（稳定性）", f"{rep.icir:+.3f}")
    k3.metric("同向胜率", f"{rep.rank_ic_win_rate_pct}%")
    k4.metric("t 统计量", f"{rep.t_stat:+.2f}", "绝对值>2 显著")
    k5.metric("有效样本日", f"{rep.sample_dates} 天", f"{rep.valid_tickers} 只标的")

    left, right = st.columns(2)
    with left:
        q_df = rep.quantile_cum_returns
        fig_q = go.Figure()
        for col in q_df.columns:
            dash = "dash" if col == "Long_Short" else "solid"
            fig_q.add_trace(go.Scatter(x=q_df.index, y=q_df[col], name=col, line=dict(dash=dash, width=2)))
        fig_q.update_layout(title=f"分层累积净值（Q1=因子最低 → Q{n_quantiles}=因子最高）", height=420, hovermode="x unified")
        st.plotly_chart(fig_q, width="stretch")

    with right:
        bar_df = pd.DataFrame(
            {"分组": list(rep.quantile_ann_returns_pct.keys()), "年化收益%": list(rep.quantile_ann_returns_pct.values())}
        )
        fig_bar = px.bar(bar_df, x="分组", y="年化收益%", text_auto=True, title="各分组年化收益单调性对比")
        fig_bar.update_layout(height=420)
        st.plotly_chart(fig_bar, width="stretch")

    roll_ic = rep.ic_series.rolling(20).mean()
    fig_ic = go.Figure()
    fig_ic.add_trace(go.Bar(x=rep.ic_series.index, y=rep.ic_series, name="日度 RankIC", opacity=0.4))
    fig_ic.add_trace(go.Scatter(x=roll_ic.index, y=roll_ic, name="20日滚动均值", line=dict(color="#ff6d00", width=2)))
    fig_ic.update_layout(title="RankIC 时序稳定性与衰减观察", height=320, hovermode="x unified")
    st.plotly_chart(fig_ic, width="stretch")
