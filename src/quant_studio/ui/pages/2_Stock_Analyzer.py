import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analyzer.profiler import StockAnalyzer
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.fundamentals import fetch_fundamental_profile

st.set_page_config(page_title="个股多维体检", page_icon="🩺", layout="wide")
st.title("🩺 个股多维度量化体检（量价 + 基本面 + 财报预警）")


def _fmt(val, suffix: str = "") -> str:
    return f"{val}{suffix}" if val is not None else "N/A"


c_in1, c_in2 = st.columns([3, 1])
raw_ticker = c_in1.text_input("输入股票代码（美股或港股，支持纯数字如 0700、06166）", value="0700.HK")
period = c_in2.selectbox("分析窗口", ["6mo", "1y", "2y", "3y"], index=1)

if st.button("🔍 生成诊断报告", type="primary"):
    ticker = normalize_ticker(raw_ticker)
    try:
        with st.spinner(f"正在计算 {ticker} 技术指标、风险画像与基本面估值..."):
            report = StockAnalyzer().analyze(ticker, period=period)
            fund = fetch_fundamental_profile(ticker)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"拉取 `{ticker}` 数据失败，请检查代码是否正确：{exc}")
        st.stop()

    st.subheader(f"{report.snapshot.name or report.ticker} ({report.ticker}) · 现价 {report.last_price} {report.snapshot.currency or ''}")

    if fund.earnings_warning:
        st.error(f"🚨 **财报避雷预警**：{fund.earnings_warning}")

    st.info(
        f"**策略适配建议**：{report.strategy_suitability}  |  **量化标签**：{' · '.join(report.diagnostic_tags) or '无特殊警示'}"
    )

    # 核心 KPI 栏
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("综合量化评分", f"{report.scores.composite_score} / 100")
    k2.metric("趋势状态", report.trend.regime, f"ADX: {_fmt(report.trend.adx)}")
    k3.metric("RSI(14) / MACD", _fmt(report.momentum.rsi14), report.momentum.macd_state)
    k4.metric("年化波动 / Beta", f"{report.risk.annualized_volatility_pct}%", f"Beta: {_fmt(report.risk.beta)}")
    k5.metric("2×ATR 止损参考", f"{report.sizing.stop_loss_2_0_atr}", f"1%风险上限仓位: {report.sizing.max_position_weight_for_1pct_risk}%")

    # 基本面估值卡片
    st.markdown("#### 📊 基本面估值与财报日历")
    f1, f2, f3, f4, f5, f6 = st.columns(6)
    f1.metric("总市值 (十亿)", _fmt(fund.market_cap_b, "B"))
    f2.metric("PE (TTM)", _fmt(fund.pe_ttm))
    f3.metric("市净率 (PB)", _fmt(fund.pb))
    f4.metric("ROE", _fmt(fund.roe_pct, "%"))
    f5.metric("股息率", _fmt(fund.dividend_yield_pct, "%"))
    f6.metric("下次财报日", fund.next_earnings_date or "暂未公布", f"剩 {fund.days_to_earnings} 天" if fund.days_to_earnings is not None else "")

    st.markdown("---")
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
            data=go.Scatterpolar(
                r=vals + [vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=report.ticker,
            )
        )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            height=400,
            title="4 维量化评分雷达图",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with right:
        st.markdown("#### 🎯 关键支撑与阻力位")
        lv = report.levels
        level_df = pd.DataFrame(
            [
                {"位置类型": "52周高点 / 低点", "参考价": f"{lv.week52_high} / {lv.week52_low}", "说明": f"当前处于 52 周区间 {lv.position_in_52w_range_pct}% 处"},
                {"位置类型": "60日阻力 / 支撑", "参考价": f"{lv.resistance_60d_high} / {lv.support_60d_low}", "说明": "中期波段箱体边界"},
                {"位置类型": "20日阻力 / 支撑", "参考价": f"{lv.resistance_20d_high} / {lv.support_20d_low}", "说明": "短期唐奇安通道边界"},
                {"位置类型": "Pivot 阻力 R1 / R2", "参考价": f"{lv.resistance_r1} / {lv.resistance_r2}", "说明": "经典枢轴点上方压力"},
                {"位置类型": "Pivot 支撑 S1 / S2", "参考价": f"{lv.support_s1} / {lv.support_s2}", "说明": "经典枢轴点下方支撑"},
            ]
        )
        st.dataframe(level_df, use_container_width=True, hide_index=True)

        st.markdown("#### 🛡️ 风险收益与均线偏离")
        rk = report.risk
        tr = report.trend
        risk_df = pd.DataFrame(
            [
                {"指标": "区间年化收益 (CAGR)", "数值": f"{rk.cagr_pct}%", "指标2": "夏普 / 索提诺", "数值2": f"{rk.sharpe_ratio} / {rk.sortino_ratio}"},
                {"指标": "区间最大回撤", "数值": f"{rk.max_drawdown_pct}%", "指标2": "当前距高点回撤", "数值2": f"{rk.current_drawdown_pct}%"},
                {"指标": "ATR(14) / 占比", "数值": f"{_fmt(rk.atr14)} ({_fmt(rk.atr_pct, '%')})", "指标2": "布林带 %B", "数值2": _fmt(rk.bollinger_percent_b)},
                {"指标": "偏离 MA20", "数值": _fmt(tr.dist_to_ma20_pct, "%"), "指标2": "偏离 MA200", "数值2": _fmt(tr.dist_to_ma200_pct, "%")},
            ]
        )
        st.dataframe(risk_df, use_container_width=True, hide_index=True)
