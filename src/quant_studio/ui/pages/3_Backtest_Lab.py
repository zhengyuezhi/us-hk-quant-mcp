from dataclasses import asdict
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.engine.backtester import BacktestEngine
from quant_studio.engine.models import BacktestConfig
from quant_studio.strategies import StrategyRegistry

st.set_page_config(page_title="事件驱动回测实验室", page_icon="🧪", layout="wide")
st.title("🧪 事件驱动高精度回测实验室")

st.sidebar.header("回测配置")
raw_ticker = st.sidebar.text_input("标的代码（美股/港股）", value="NVDA")
period = st.sidebar.selectbox("历史窗口", ["1y", "2y", "3y", "5y"], index=2)
strat_map = StrategyRegistry.list_strategies()
strat_name = st.sidebar.selectbox(
    "交易策略", list(strat_map.keys()), format_func=lambda k: strat_map[k]["display_name"]
)

params: dict = {}
if strat_name in ("ma_cross", "ma_rsi_stop"):
    params["fast_ma"] = st.sidebar.slider("Fast MA", 5, 60, 20)
    params["slow_ma"] = st.sidebar.slider("Slow MA", 20, 200, 60)
if strat_name == "ma_rsi_stop":
    params["rsi_buy_max"] = st.sidebar.slider("开仓 RSI 上限", 50, 85, 70)
if strat_name == "bollinger_reversion":
    params["window"] = st.sidebar.slider("布林周期", 10, 50, 20)
    params["num_std"] = st.sidebar.slider("标准差倍数", 1.5, 3.0, 2.0, 0.1)
    params["use_trend_filter"] = st.sidebar.checkbox("启用 MA200 牛市过滤", value=False)
if strat_name == "supertrend":
    params["period"] = st.sidebar.slider("ATR 周期", 5, 25, 10)
    params["multiplier"] = st.sidebar.slider("ATR 倍数", 1.5, 5.0, 3.0, 0.5)
if strat_name == "donchian_breakout":
    params["entry_window"] = st.sidebar.slider("突破入场周期 (日)", 10, 60, 20)
    params["exit_window"] = st.sidebar.slider("跌破离场周期 (日)", 5, 30, 10)
if strat_name == "rsi2_reversion":
    params["rsi_buy_threshold"] = st.sidebar.slider("RSI(2) 超卖买入阈值", 5, 25, 10)
    params["exit_ma"] = st.sidebar.slider("反抽止盈均线 (日)", 3, 10, 5)

stop_loss_pct = st.sidebar.slider("盘中移动止损 (%)", 0, 25, 0) / 100.0
initial_cap = st.sidebar.number_input("初始本金", 10000, 10000000, 100000, 10000)
enforce_lot = st.sidebar.checkbox("港股强制按每手 100 股取整", value=False)

if st.button("▶️ 运行事件驱动回测", type="primary"):
    ticker = normalize_ticker(raw_ticker)
    df = MarketDataService().get_ohlcv(ticker, period=period)
    if df.empty or len(df) < 15:
        st.error(f"未获取到 `{ticker}` 的足够行情数据，请检查代码格式（如 `NVDA`、`0700.HK`、`06166.HK`）。")
        st.stop()

    strat = StrategyRegistry.create(strat_name, params=params)
    cfg = BacktestConfig(initial_capital=float(initial_cap), stop_loss_pct=stop_loss_pct, enforce_lot_size=enforce_lot)
    res = BacktestEngine().run(df, ticker, strat, config=cfg)

    m, mb = res.metrics, res.bh_metrics
    st.caption(f"标的：**{res.ticker}** | 最新信号：**{res.latest_signal}** | 费率明细：{res.fee_summary}")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("年化收益", f"{m['cagr_pct']}%", f"vs 持有 {m['cagr_pct'] - mb['cagr_pct']:+.2f}%")
    c2.metric("夏普比率", f"{m['sharpe']}", f"持有 {mb['sharpe']}")
    c3.metric("卡玛 / 索提诺", f"{m['calmar']}", f"Sortino {m['sortino']}")
    c4.metric("最大回撤", f"{m['max_dd_pct']}%", f"持有 {mb['max_dd_pct']}%")
    c5.metric("胜率 / 盈亏比", f"{m['win_rate_pct']}%", f"PF {m['profit_factor']}")
    c6.metric("闭环交易", f"{m['trade_count']} 笔", f"均持 {m['avg_holding_days']} 天")

    eq_df = res.equity_curve
    trades_df = pd.DataFrame([asdict(t) for t in res.trades])

    t1, t2, t3 = st.tabs(["📈 K线与成交点", "💰 净值与水下回撤", "🧾 逐笔交易账本"])
    with t1:
        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=eq_df.index,
                    open=eq_df["Open"],
                    high=eq_df["High"],
                    low=eq_df["Low"],
                    close=eq_df["Close"],
                    name="K线",
                )
            ]
        )
        if not trades_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(trades_df["entry_date"]),
                    y=trades_df["entry_price"],
                    mode="markers",
                    name="买入",
                    marker=dict(symbol="triangle-up", size=11, color="#00c853"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(trades_df["exit_date"]),
                    y=trades_df["exit_price"],
                    mode="markers",
                    name="卖出",
                    marker=dict(symbol="triangle-down", size=11, color="#ff1744"),
                )
            )
        fig.update_layout(height=580, xaxis_rangeslider_visible=False, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    with t2:
        dd_s = (eq_df["equity"] / eq_df["equity"].cummax() - 1) * 100
        dd_b = (eq_df["bh_equity"] / eq_df["bh_equity"].cummax() - 1) * 100
        fig_e = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35])
        fig_e.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity"], name="策略净值", line=dict(color="#2962ff", width=2)), row=1, col=1)
        fig_e.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_equity"], name="买入持有", line=dict(color="#9e9e9e", dash="dash")), row=1, col=1)
        fig_e.add_trace(go.Scatter(x=eq_df.index, y=dd_s, name="策略回撤%", fill="tozeroy", line=dict(color="#ff1744")), row=2, col=1)
        fig_e.add_trace(go.Scatter(x=eq_df.index, y=dd_b, name="持有回撤%", line=dict(color="#bdbdbd", dash="dot")), row=2, col=1)
        fig_e.update_layout(height=580, hovermode="x unified")
        st.plotly_chart(fig_e, use_container_width=True)

    with t3:
        if trades_df.empty:
            st.info("该参数下未产生闭环交易记录。")
        else:
            st.dataframe(trades_df, use_container_width=True)
            st.download_button(
                "⬇️ 导出交易账本 (CSV)",
                trades_df.to_csv(index=False).encode("utf-8-sig"),
                f"{res.ticker}_trades.csv",
                "text/csv",
            )
