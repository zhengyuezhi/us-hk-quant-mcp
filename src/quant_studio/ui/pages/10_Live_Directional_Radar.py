import time
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analytics.directional_signal import DirectionalSignalEngine

st.set_page_config(page_title="准实时多空与翻转雷达", page_icon="⚡", layout="wide")
st.title("⚡ 准实时多空决策 · 空转多/多转空监控雷达")
st.caption("分钟级多空打分 · 精确翻多/翻空临界价 · 顶底背离预警 · 盘中自动局部刷新与策略动态切换")

c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
watchlist_raw = c1.text_input(
    "监控自选池（建议 ≤ 8 只防 Yahoo 限流，逗号分隔）",
    value="NVDA, TSLA, AAPL, 0700.HK, 9988.HK, 06166.HK",
)
interval = c2.selectbox("监控周期", ["5m", "15m", "30m", "1h", "1d"], index=1)
auto_refresh = c3.checkbox("开启准实时自动刷新", value=False)
refresh_sec = c4.selectbox("刷新间隔", [60, 180, 300], index=2, format_func=lambda s: f"{s // 60} 分钟")

tickers = [x.strip() for x in watchlist_raw.split(",") if x.strip()][:8]
engine = DirectionalSignalEngine()


def _render_radar_body():
    rows = []
    reports = {}
    errors = []

    for tk in tickers:
        try:
            rep = engine.analyze(tk, interval=interval)
            reports[rep.ticker] = rep
            flip_label = "跌破翻空价" if rep.dist_to_flip_pct < 0 else "突破翻多价"
            rows.append(
                {
                    "代码": rep.ticker,
                    "最新时间": rep.as_of_time,
                    "现价": rep.last_price,
                    "多空分(-100~100)": rep.direction_score,
                    "操作建议": rep.action,
                    "翻转状态": rep.flip_status,
                    f"临界翻转价({flip_label})": f"{rep.flip_trigger_price} ({rep.dist_to_flip_pct:+.2f}%)",
                    "参考止损": rep.stop_loss,
                    "2R目标": rep.take_profit_2r,
                    "动态调策建议": rep.strategy_adjustment,
                }
            )
            time.sleep(0.15)
        except Exception as exc:
            errors.append(f"{tk}: {exc}")

    if rows:
        st.caption(f"最近刷新周期：`{interval}` | 命中标的：{len(rows)} 只")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        # 高亮触发空转多 / 多转空的标的
        alerts = [r for r in reports.values() if ("确认" in r.flip_status or "预警" in r.flip_status)]
        if alerts:
            st.subheader("🚨 重点关注：空转多 / 多转空信号触发")
            for a in alerts:
                box = st.success if "空转多" in a.flip_status else st.error
                box(
                    f"**{a.ticker}** | {a.flip_status} | 现价 `{a.last_price}` | 临界翻转价 `{a.flip_trigger_price}`\n\n"
                    f"- **策略切换**：{a.strategy_adjustment}\n"
                    f"- **核心依据**：{'；'.join(a.reasons)}"
                )

        st.markdown("---")
        selected = st.selectbox("查看单只标的盘中多空结构与翻转轨道", list(reports.keys()))
        rep = reports[selected]
        df_plot = rep.df.tail(80)

        fig = go.Figure()
        fig.add_trace(
            go.Candlestick(
                x=df_plot.index,
                open=df_plot["Open"],
                high=df_plot["High"],
                low=df_plot["Low"],
                close=df_plot["Close"],
                name="K线",
            )
        )
        fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["ema20"], name="EMA20", line=dict(color="#2962ff", width=1.5)))
        if rep.vwap is not None:
            fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["vwap"], name="日内 VWAP", line=dict(color="#ab47bc", dash="dot")))

        # Supertrend 轨道（多头绿色托底，空头红色压顶）
        st_bull = df_plot["st_line"].where(df_plot["st_dir"] == 1)
        st_bear = df_plot["st_line"].where(df_plot["st_dir"] == -1)
        fig.add_trace(go.Scatter(x=df_plot.index, y=st_bull, name="多头防守轨（跌破多转空）", line=dict(color="#00c853", width=2)))
        fig.add_trace(go.Scatter(x=df_plot.index, y=st_bear, name="空头压制轨（突破空转多）", line=dict(color="#ff1744", width=2)))

        fig.update_layout(
            title=f"{rep.ticker} ({interval}) · {rep.action} · {rep.flip_status} · 临界价 {rep.flip_trigger_price}",
            height=480,
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
        )
        st.plotly_chart(fig, width="stretch")

        st.info(f"**动态调策指令**：{rep.strategy_adjustment}  \n**信号依据**：{' ｜ '.join(rep.reasons)}")

    for err in errors:
        st.warning(f"跳过 {err}")


if auto_refresh:
    @st.fragment(run_every=refresh_sec)
    def _live_fragment():
        _render_radar_body()

    _live_fragment()
else:
    if st.button("⚡ 立即扫描多空方向与翻转信号", type="primary"):
        with st.spinner(f"正在拉取 {len(tickers)} 只标的 {interval} 周期行情..."):
            _render_radar_body()
