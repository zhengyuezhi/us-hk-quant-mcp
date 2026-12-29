from dataclasses import asdict
import pandas as pd
import plotly.express as px
import streamlit as st

from quant_studio.analytics.optimizer import StrategyOptimizer
from quant_studio.analytics.risk import PortfolioRiskAnalyzer
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService

st.set_page_config(page_title="寻优与组合风控", page_icon="🔬", layout="wide")
st.title("🔬 参数平原寻优 · Walk-Forward 验证 · 组合相关性风控")

tab_wfa, tab_port = st.tabs(["🔥 网格热力图与 Walk-Forward 验证", "🛡️ 多标的组合风控与蒙特卡洛"])

with tab_wfa:
    c1, c2 = st.columns([2, 1])
    raw_ticker = c1.text_input("标的（美股或港股代码）", value="0700.HK", help="支持 NVDA、0700.HK、06166 等格式")
    period = c2.selectbox("周期（建议 3y 及以上）", ["2y", "3y", "5y"], index=1)

    if st.button("🚀 运行网格寻优 + 3 折 Walk-Forward 验证", type="primary"):
        ticker = normalize_ticker(raw_ticker)
        df = MarketDataService().get_ohlcv(ticker, period=period)
        if df.empty or len(df) < 10:
            st.error(f"未获取到 `{ticker}` 的有效行情数据，请检查代码是否正确（如 `NVDA`、`0700.HK`、`06166.HK`）。")
            st.stop()

        opt = StrategyOptimizer()
        grid = {"fast_ma": [5, 10, 15, 20, 30], "slow_ma": [30, 50, 60, 90, 120]}

        try:
            with st.spinner(f"正在对 {ticker} 逐笔撮合遍历参数平原与滚动样本外折..."):
                grid_df = opt.grid_search(df, ticker, "ma_cross", grid)
                wfa = opt.walk_forward_analysis(df, ticker, "ma_cross", grid, n_splits=3)
        except ValueError as exc:
            st.warning(f"`{ticker}` 无法完成 3 折 Walk-Forward 验证：{exc}")
            st.stop()

        st.success(
            f"过拟合诊断：**{wfa.overfit_verdict}**（样本内均夏普 {wfa.avg_is_sharpe} → 样本外均夏普 {wfa.avg_oos_sharpe}，留存比 {wfa.oos_degradation_ratio}）"
        )
        st.dataframe(pd.DataFrame([asdict(f) for f in wfa.folds]), use_container_width=True)

        if not grid_df.empty:
            pivot = grid_df.pivot(index="fast_ma", columns="slow_ma", values="sharpe")
            fig = px.imshow(
                pivot,
                text_auto=True,
                color_continuous_scale="RdYlGn",
                title=f"{ticker} 双均线夏普参数平原",
            )
            st.plotly_chart(fig, use_container_width=True)

with tab_port:
    tickers_str = st.text_input("输入组合标的（逗号分隔）", value="NVDA, AAPL, MSFT, 0700.HK, 0941.HK")
    p_period = st.selectbox("组合窗口", ["1y", "2y", "3y"], index=1)

    if st.button("🛡️ 运行相关性与波动率倒数配权分析"):
        t_list = [normalize_ticker(x) for x in tickers_str.split(",") if x.strip()]
        try:
            with st.spinner("正在拉取组合数据并计算相关性矩阵与蒙特卡洛回撤..."):
                res = PortfolioRiskAnalyzer().analyze_portfolio(t_list, period=p_period)
        except ValueError as exc:
            st.warning(str(exc))
            st.stop()

        a1, a2 = st.columns(2)
        a1.metric("等权组合年化波动率", f"{res['portfolio_eq_weight_ann_vol_pct']}%")
        a2.metric("波动率倒数配权年化波动率", f"{res['portfolio_inv_vol_ann_vol_pct']}%")

        st.subheader("建议权重分配（波动率倒数配权 %）")
        st.json(res["inverse_vol_weights_pct"])

        fig_corr = px.imshow(
            res["correlation_matrix"],
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="资产收益率相关性矩阵",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        mc = PortfolioRiskAnalyzer.monte_carlo_drawdown(res["inv_vol_equity"].pct_change().dropna())
        st.subheader("组合未来 1 年蒙特卡洛极端回撤模拟 (1000 次自助抽样)")
        st.json(mc)
