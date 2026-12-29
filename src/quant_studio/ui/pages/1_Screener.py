import pandas as pd
import streamlit as st
from quant_studio.screener.engine import PRESET_SCREENER_CONFIGS, ScreenerEngine
from quant_studio.screener.universe import UniverseManager

st.set_page_config(page_title="量化选股雷达", page_icon="🔎", layout="wide")
st.title("🔎 多因子量化选股雷达")

col1, col2, col3 = st.columns([2, 2, 1])
with col1:
    universe_choice = st.selectbox(
        "选择股票池",
        ["HK_HSTECH_CORE", "HK_HIGH_DIVIDEND", "US_TECH_CORE", "US_SEMICONDUCTORS", "ALL_HK", "ALL_US"],
    )
with col2:
    preset_key = st.selectbox(
        "选股模型预设",
        list(PRESET_SCREENER_CONFIGS.keys()),
        format_func=lambda k: PRESET_SCREENER_CONFIGS[k].name,
    )
with col3:
    top_n = st.number_input("输出前 N 名", min_value=5, max_value=50, value=15)

custom_input = st.text_input("附加自定义代码（逗号分隔，可选）", placeholder="例如: 06166.HK, NVDA, TSM")
ignore_filters = st.checkbox("跳过硬性过滤条件（查看股票池全量多因子打分与指标明细）", value=False)

if st.button("🚀 开始扫描选股", type="primary"):
    custom_list = [x.strip() for x in custom_input.split(",") if x.strip()] if custom_input else None
    tickers = UniverseManager.resolve(universe_name=universe_choice, custom_tickers=custom_list)
    updates: dict = {"top_n": int(top_n)}
    if ignore_filters:
        updates["filters"] = []
    cfg = PRESET_SCREENER_CONFIGS[preset_key].model_copy(update=updates)

    with st.spinner(f"正在并发扫描 {len(tickers)} 只标的（命中本地 Parquet 缓存将秒级返回）..."):
        report = ScreenerEngine().run(tickers, cfg)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("股票池总数", report.universe_size)
    m2.metric("成功扫描", report.scanned_count)
    m3.metric("符合硬性条件", report.passed_count)
    m4.metric("拉取失败/不足", len(report.failed_tickers))

    if report.results:
        df_res = pd.DataFrame([r.model_dump(exclude={"factor_scores"}) for r in report.results])
        st.dataframe(df_res, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ 导出选股结果 (CSV)",
            data=df_res.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"screen_{universe_choice}_{preset_key}.csv",
            mime="text/csv",
        )
    else:
        st.warning("当前条件下暂无符合要求的标的，可勾选上方「跳过硬性过滤条件」查看全池指标明细，或切换选股预设。")
