import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analyzer.profiler import StockAnalyzer
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.fundamentals import fetch_fundamental_profile
from quant_studio.data.hk_sentiment import load_hk_sentiment
from quant_studio.data.sec_edgar import fetch_sec_edgar_profile
from quant_studio.data.watchlist import add_hk_watchlist, load_hk_watchlist, remove_hk_watchlist

st.set_page_config(page_title="个股多维体检", page_icon="🩺", layout="wide")
st.title("🩺 个股多维度量化体检（量价 + 官方财报 + 港股筹码）")

with st.sidebar:
    st.subheader("🇭🇰 港股盘后同步自选池")
    hk_wl = load_hk_watchlist()
    st.caption(f"当前共 {len(hk_wl)} 只（每日 18:30 自动抓沽空与南向）")

    new_hk = st.text_input("添加港股代码（如 09988 或 01211）", value="", key="add_hk_input")
    if st.button("➕ 加入自选池", width="stretch") and new_hk.strip():
        ok, msg = add_hk_watchlist(new_hk)
        (st.success if ok else st.warning)(msg)
        st.rerun()

    if hk_wl:
        del_hk = st.selectbox("已有自选股", hk_wl, key="del_hk_select")
        if st.button("🗑️ 移出自选池", width="stretch"):
            ok, msg = remove_hk_watchlist(del_hk)
            (st.success if ok else st.warning)(msg)
            st.rerun()


def _fmt(val, suffix: str = "") -> str:
    return f"{val}{suffix}" if val is not None else "N/A"


c_in1, c_in2 = st.columns([3, 1])
raw_ticker = c_in1.text_input("输入股票代码（美股或港股，支持纯数字如 0700、06166）", value="NVDA")
period = c_in2.selectbox("分析窗口", ["6mo", "1y", "2y", "3y"], index=1)

if st.button("🔍 生成诊断报告", type="primary"):
    ticker = normalize_ticker(raw_ticker)
    try:
        with st.spinner(f"正在计算 {ticker} 技术指标、风险画像与官方数据..."):
            report = StockAnalyzer().analyze(ticker, period=period)
            fund = fetch_fundamental_profile(ticker)
            sec = fetch_sec_edgar_profile(ticker) if not ticker.endswith(".HK") else None
            hk_flow = load_hk_sentiment(ticker) if ticker.endswith(".HK") else None
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"拉取 `{ticker}` 数据失败，请检查代码是否正确：{exc}")
        st.stop()

    display_name = (sec.company_name if sec and sec.company_name else None) or report.snapshot.name or report.ticker
    st.subheader(f"{display_name} ({report.ticker}) · 现价 {report.last_price} {report.snapshot.currency or ''}")

    if fund.earnings_warning:
        st.error(f"🚨 **财报避雷预警**：{fund.earnings_warning}")

    st.info(
        f"**策略适配建议**：{report.strategy_suitability}  |  **量化标签**：{' · '.join(report.diagnostic_tags) or '无特殊警示'}"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("综合量化评分", f"{report.scores.composite_score} / 100")
    k2.metric("趋势状态", report.trend.regime, f"ADX: {_fmt(report.trend.adx)}")
    k3.metric("RSI(14) / MACD", _fmt(report.momentum.rsi14), report.momentum.macd_state)
    k4.metric("年化波动 / Beta", f"{report.risk.annualized_volatility_pct}%", f"Beta: {_fmt(report.risk.beta)}")
    k5.metric("2×ATR 止损参考", f"{report.sizing.stop_loss_2_0_atr}", f"1%风险上限仓位: {report.sizing.max_position_weight_for_1pct_risk}%")

    # 美股：优先融合 SEC EDGAR 官方审计财务 + Form 4 内幕动态
    if sec:
        st.markdown(f"#### 🏛️ SEC EDGAR 官方审计财务与高管动态（CIK: `{sec.cik}`）")
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.metric("年度营收 (USD)", _fmt(sec.revenue_b, "B"), f"YoY {sec.revenue_yoy_pct:+.1f}%" if sec.revenue_yoy_pct is not None else None)
        s2.metric("年度净利润", _fmt(sec.net_income_b, "B"))
        s3.metric("稀释 EPS", _fmt(sec.eps_diluted))
        s4.metric("ROE (SEC口径)", _fmt(sec.roe_pct if sec.roe_pct is not None else fund.roe_pct, "%"))
        s5.metric("账面现金", _fmt(sec.cash_b, "B"))
        s6.metric("近30日高管 Form 4", f"{sec.form4_count_30d} 份", f"最新季/年报: {sec.latest_filing_form or 'N/A'}")
    else:
        st.markdown("#### 📊 基本面估值与财报日历")
        f1, f2, f3, f4, f5, f6 = st.columns(6)
        f1.metric("总市值 (十亿)", _fmt(fund.market_cap_b, "B"))
        f2.metric("PE (TTM)", _fmt(fund.pe_ttm))
        f3.metric("市净率 (PB)", _fmt(fund.pb))
        f4.metric("ROE", _fmt(fund.roe_pct, "%"))
        f5.metric("股息率", _fmt(fund.dividend_yield_pct, "%"))
        f6.metric("下次财报日", fund.next_earnings_date or "暂未公布", f"剩 {fund.days_to_earnings} 天" if fund.days_to_earnings is not None else "")

    # 港股专属：HKEX 每日沽空与港股通南向资金筹码
    if ticker.endswith(".HK"):
        st.markdown("#### 🇭🇰 港股筹码面（港交所每日沽空 + 港股通南向资金）")
        if hk_flow:
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("数据日期", hk_flow.as_of_date or "N/A")
            h2.metric("当日沽空额 (HKD)", _fmt(hk_flow.short_sell_turnover_hkd_m, "M"))
            h3.metric("南向持股比例", _fmt(hk_flow.southbound_hold_ratio_pct, "%"))
            h4.metric("南向近 5 日变动", f"{hk_flow.southbound_5d_chg_pct:+.3f}%" if hk_flow.southbound_5d_chg_pct is not None else "N/A")
        else:
            st.caption("尚未生成该标的的港股筹码缓存，请先在 GitHub Actions 运行一次 `Sync HK Flow & Short Sell Cache`。")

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
        st.plotly_chart(fig_radar, width="stretch")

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
        st.dataframe(level_df, width="stretch", hide_index=True)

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
        st.dataframe(risk_df, width="stretch", hide_index=True)
