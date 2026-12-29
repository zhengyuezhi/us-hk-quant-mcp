import pandas as pd
import streamlit as st

from quant_studio.recommender.engine import PROFILE_RULES, RiskProfile, StockRecommender
from quant_studio.screener.universe import UniverseManager

st.set_page_config(page_title="量化智能荐股", page_icon="🎯", layout="wide")
st.title("🎯 量化智能荐股与交易计划生成器")
st.caption("结合 4 维量化体检评分与个人风险偏好，自动筛选 Top 标的并生成止损位、2R 目标价与仓位上限")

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

    with st.spinner(f"正在并发深度体检 {len(tickers)} 只候选标的并匹配【{profile_choice.value}】风控模型..."):
        report = StockRecommender().recommend(tickers, risk_profile=profile_choice, period="1y", top_n=int(top_n))

    st.info(f"**当前模型**：{report.profile_description} | 候选池 {report.universe_size} 只，成功体检 {report.analyzed_count} 只")

    if not report.recommendations:
        st.warning("未能获取到有效标的的数据，请稍后重试。")
        st.stop()

    # 1. 汇总对比表
    summary_df = pd.DataFrame(
        [
            {
                "排名": r.rank,
                "代码": r.ticker,
                "名称": r.name,
                "推荐评级": r.rating,
                "匹配得分": r.match_score,
                "现价": r.last_price,
                "2×ATR止损": r.stop_loss_price,
                "2R目标参考": r.target_price_2r,
                "1%风险上限仓位%": r.suggested_max_weight_pct,
                "趋势结构": r.trend_regime,
                "夏普": r.sharpe_ratio,
                "年化波动%": r.ann_volatility_pct,
            }
            for r in report.recommendations
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ 导出推荐与风控计划 (CSV)",
        data=summary_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"recommendations_{universe_choice}_{profile_choice.value}.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.subheader("逐股详细推荐逻辑与风控计划")

    # 2. 逐股卡片
    for r in report.recommendations:
        with st.expander(
            f"#{r.rank} {r.name} ({r.ticker}) — {r.rating} | 匹配分 {r.match_score} | 现价 {r.last_price} {r.currency}",
            expanded=(r.rank <= 3),
        ):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("当前参考价", f"{r.last_price} {r.currency}")
            m2.metric("2×ATR 止损位", f"{r.stop_loss_price}")
            m3.metric("2:1 盈亏比目标价", f"{r.target_price_2r}")
            m4.metric("单票建议仓位上限", f"{r.suggested_max_weight_pct}%", "按 1% 风险预算")

            st.markdown("**核心推荐依据**")
            for reason in r.reasons:
                st.markdown(f"- {reason}")

            st.markdown("**风控与交易提示**")
            for warn in r.risk_warnings:
                st.markdown(f"- ⚠️ {warn}")
            st.caption(f"策略适配建议：{r.strategy_suitability}")

    st.caption(report.disclaimer)
