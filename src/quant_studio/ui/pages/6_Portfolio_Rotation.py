import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from quant_studio.engine.portfolio_backtester import PortfolioRotationBacktester, RotationConfig
from quant_studio.screener.universe import UniverseManager

st.set_page_config(page_title="多标的轮动组合回测", page_icon="🔄", layout="wide")
st.title("🔄 多标的截面轮动组合回测引擎")
st.caption("共享资金池 · 定期调仓换股 · T+1 开盘撮合 · 含真实换手费与港股印花税")

FACTOR_LABELS = {
    "roc20": "20日动量 (ROC20)",
    "adx": "趋势强度 (ADX)",
    "hv20": "20日波动率 (HV20)",
    "rsi14": "相对强弱 (RSI14)",
    "vol_ratio20": "20日量比 (Vol Ratio)",
    "bb_percent_b": "布林带位置 (%B)",
}

c1, c2, c3, c4 = st.columns(4)
universe = c1.selectbox(
    "轮动股票池",
    ["US_TECH_CORE", "US_SEMICONDUCTORS", "HK_HSTECH_CORE", "HK_HIGH_DIVIDEND", "ALL_US", "ALL_HK"],
)
factor_field = c2.selectbox("排序因子", list(FACTOR_LABELS.keys()), format_func=lambda k: FACTOR_LABELS[k])
direction = c3.selectbox("选股方向", ["由高到低（追强/动量）", "由低到高（低波/反转）"])
period = c4.selectbox("历史窗口", ["2y", "3y", "5y"], index=1)

p1, p2, p3, p4 = st.columns(4)
top_n = p1.slider("每期持股数量 (Top N)", 2, 10, 4)
rebalance_days = p2.slider("调仓周期（交易日）", 5, 60, 20, 5)
weighting = p3.selectbox("配权方式", ["inv_vol", "equal"], format_func=lambda x: "波动率倒数配权" if x == "inv_vol" else "等权分配")
trend_filter_ma = p4.selectbox("趋势过滤（避险空仓）", [0, 60, 120, 200], format_func=lambda x: "关闭" if x == 0 else f"仅买 Close > MA{x}")

default_bm = "^HSI" if "HK" in universe else "SPY"
benchmark = st.text_input("对比基准代码", value=default_bm)

if st.button("🚀 运行多标的组合轮动回测", type="primary"):
    tickers = UniverseManager.resolve(universe_name=universe)
    cfg = RotationConfig(
        factor_field=factor_field,
        higher_is_better=(direction.startswith("由高到低")),
        top_n=int(top_n),
        rebalance_days=int(rebalance_days),
        weighting=weighting,
        trend_filter_ma=int(trend_filter_ma),
        benchmark=benchmark,
    )
    try:
        with st.spinner(f"正在对齐 {len(tickers)} 只标的历史行情并执行 T+1 轮动撮合..."):
            res = PortfolioRotationBacktester().run(tickers, cfg, period=period)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    m, bm = res.metrics, res.benchmark_metrics
    st.caption(f"回测区间：{res.date_range} | 有效标的：{len(res.valid_tickers)} 只 | 累计调仓：{m['rebalance_count']} 次")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("组合年化收益", f"{m['cagr_pct']}%", f"vs 基准 {m['cagr_pct'] - bm['cagr_pct']:+.2f}%")
    k2.metric("组合夏普比率", f"{m['sharpe']}", f"基准 {bm['sharpe']}")
    k3.metric("组合最大回撤", f"{m['max_dd_pct']}%", f"基准 {bm['max_dd_pct']}%")
    k4.metric("卡玛比率", f"{m['calmar']}")
    k5.metric("累计双边换手", f"{m['total_turnover_x']}x")
    k6.metric("累计交易费用", f"{m['total_fees']:,.0f}")

    eq = res.equity_curve
    bm_dd = (eq["benchmark_equity"] / eq["benchmark_equity"].cummax() - 1.0) * 100.0
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35])
    fig.add_trace(go.Scatter(x=eq.index, y=eq["equity"], name="轮动组合净值", line=dict(color="#2962ff", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=eq.index, y=eq["benchmark_equity"], name=f"基准 ({benchmark})", line=dict(color="#9e9e9e", dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=eq.index, y=eq["drawdown_pct"], name="组合回撤%", fill="tozeroy", line=dict(color="#ff1744")), row=2, col=1)
    fig.add_trace(go.Scatter(x=eq.index, y=bm_dd, name="基准回撤%", line=dict(color="#bdbdbd", dash="dot")), row=2, col=1)
    fig.update_layout(height=560, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.subheader("历次调仓与持仓轮动记录")
    log_df = pd.DataFrame(res.rebalance_log)
    st.dataframe(log_df, width="stretch", hide_index=True)
    st.download_button(
        "⬇️ 导出调仓明细 (CSV)",
        data=log_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"rotation_{universe}_{factor_field}.csv",
        mime="text/csv",
    )
