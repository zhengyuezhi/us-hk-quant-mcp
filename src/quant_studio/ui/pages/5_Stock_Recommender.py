import pandas as pd
import streamlit as st

from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.data.fundamentals import fetch_fundamental_profile
from quant_studio.recommender.engine import PROFILE_RULES, RiskProfile, StockRecommender
from quant_studio.screener.universe import UniverseManager

st.set_page_config(page_title="量化智能荐股", page_icon="🎯", layout="wide")
st.title("🎯 量化智能荐股与交易计划生成器")
st.caption("结合 4 维体检评分、大盘环境系数与财报日历预警，自动生成止损位、2R 目标价与实战仓位上限")

c1, c2, c3 = st.columns([2, 2, 1])
with c1:
    universe_choice = st.selectbox(
        "候选股票池",
        ["ALL_US", "ALL_HK", "US_TECH_CORE", "US_SEMICONDUCTORS", "HK_HSTECH_CORE", "HK_HIGH_DIVIDEND"],
        index=0,
    )
with c2:
    profile_choice = st.selectbox(
        "风险偏好",
        [RiskProfile.BALANCED, RiskProfile.CONSERVATIVE, RiskProfile.AGGRESSIVE],
        format_func=lambda p: PROFILE_RULES[p]["label"],
    )
with c3:
    top_n = st.number_input("推荐数量", min_value=1, max_value=15, value=5)

custom_input = st.text_input("附加自选标的参与评选（逗号分隔，可选）", placeholder="例如: 06166.HK, TSM, PLTR")

if st.button("🎯 生成今日量化推荐清单", type="primary"):
    custom_list = [x.strip() for x in custom_input.split(",") if x.strip()] if custom_input else None
    tickers = UniverseManager.resolve(universe_name=universe_choice, custom_tickers=custom_list)

    with st.spinner(f"正在评估大盘环境并并发深度体检 {len(tickers)} 只候选标的..."):
        regime = MarketRegimeAnalyzer().evaluate()
        report = StockRecommender().recommend(tickers, risk_profile=profile_choice, period="1y", top_n=int(top_n))

    st.info(
        f"🌡️ **宏观环境：{regime.regime_cn}**（仓位系数 {int(regime.position_multiplier * 100)}%）| {regime.summary}"
    )

    if not report.recommendations:
        st.warning("未能获取到有效标的的数据，请稍后重试。")
        st.stop()

    # 仅为最终入围 Top N 拉取财报与基本面，兼顾速度与准确度
    fund_map = {r.ticker: fetch_fundamental_profile(r.ticker) for r in report.recommendations}

    summary_rows = []
    for r in report.recommendations:
        adj_weight = round(r.suggested_max_weight_pct * regime.position_multiplier, 1)
        f = fund_map[r.ticker]
        summary_rows.append(
            {
                "排名": r.rank,
                "代码": r.ticker,
                "名称": r.name,
                "推荐评级": r.rating,
                "匹配得分": r.match_score,
                "现价": r.last_price,
                "2×ATR止损": r.stop_loss_price,
                "2R目标参考": r.target_price_2r,
                "宏观折算仓位上限%": adj_weight,
                "PE(TTM)": f.pe_ttm,
                "股息率%": f.dividend_yield_pct,
                "财报提醒": "⚠️ 临近财报" if f.earnings_warning else (f.next_earnings_date or "正常"),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ 导出推荐与风控计划 (CSV)",
        data=summary_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"recommendations_{universe_choice}_{profile_choice.value}.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.subheader("逐股详细推荐逻辑与风控计划")

    for r in report.recommendations:
        adj_weight = round(r.suggested_max_weight_pct * regime.position_multiplier, 1)
        f = fund_map[r.ticker]
        with st.expander(
            f"#{r.rank} {r.name} ({r.ticker}) — {r.rating} | 匹配分 {r.match_score} | 现价 {r.last_price} {r.currency}",
            expanded=(r.rank <= 3),
        ):
            if f.earnings_warning:
                st.error(f"🚨 {f.earnings_warning}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("当前参考价", f"{r.last_price} {r.currency}")
            m2.metric("2×ATR 止损位", f"{r.stop_loss_price}")
            m3.metric("2:1 盈亏比目标价", f"{r.target_price_2r}")
            m4.metric("折算后仓位上限", f"{adj_weight}%", f"原始 {r.suggested_max_weight_pct}% × {regime.position_multiplier}")

            st.markdown("**核心推荐依据**")
            for reason in r.reasons:
                st.markdown(f"- {reason}")

            st.markdown("**风控与交易提示**")
            for warn in r.risk_warnings:
                st.markdown(f"- ⚠️ {warn}")
            st.caption(f"策略适配建议：{r.strategy_suitability}")

    st.caption(report.disclaimer)
