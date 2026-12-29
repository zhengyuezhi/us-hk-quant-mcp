import pandas as pd
import streamlit as st
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.screener.universe import UniverseManager
from quant_studio.strategies import StrategyRegistry

st.set_page_config(page_title="Quant Studio Pro", page_icon="🏛️", layout="wide")

st.title("🏛️ US-HK Quant Studio Pro")
st.caption("生产级美股/港股量化选股 · 多维个股体检 · 事件驱动回测 · Walk-Forward 验证 · 智能荐股")

c1, c2, c3, c4 = st.columns(4)
c1.metric("核心引擎", "5 大模块", "选股 / 体检 / 回测 / 风控 / 荐股")
c2.metric("内置股票池", f"{len(UniverseManager.list_presets())} 个", "美股科技/半导体 · 港股科网/高息")
c3.metric("已注册策略", f"{len(StrategyRegistry.list_strategies())} 套", "含海龟突破与 RSI(2)")
c4.metric("撮合精度", "T+1 开盘", "含盘中止损 + 港股印花税")

st.markdown("---")
st.subheader("🌡️ 美港股大盘环境温度计")

with st.spinner("正在评估宏观指数与 VIX 波动状态..."):
    regime = MarketRegimeAnalyzer().evaluate()

r1, r2, r3 = st.columns(3)
r1.metric("当前市场环境", regime.regime_cn, regime.regime)
r2.metric("VIX 恐慌指数", f"{regime.vix_level}" if regime.vix_level is not None else "N/A")
r3.metric("建议仓位系数", f"{int(regime.position_multiplier * 100)}%", "用于折算单票仓位上限")
st.info(regime.summary)

idx_rows = [
    {
        "指数": x.name,
        "最新点位": x.last_price,
        "年线(MA200)": x.ma200,
        "年线位置": "🟢 年线上方" if x.above_ma200 else ("🔴 年线下方" if x.above_ma200 is False else "未知"),
        "近20日涨跌%": f"{x.change_20d_pct:+.2f}%" if x.change_20d_pct is not None else "N/A",
    }
    for x in regime.indices
]
st.dataframe(pd.DataFrame(idx_rows), use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("功能导航（在左侧边栏切换页面）")
st.markdown(
    """
1. **Screener（量化选股雷达）**：支持美港股核心池与自定义列表，执行硬性过滤或全池多因子百分位打分排名。
2. **Stock Analyzer（个股多维体检）**：趋势、动量、风险、支撑阻力表、基本面估值、财报避雷预警及 4 维评分雷达图。
3. **Backtest Lab（事件驱动回测实验室）**：支持 6 套经典策略、T+1 开盘撮合、盘中 Low 移动止损、K 线买卖点与 CSV 交易账本导出。
4. **Optimizer Risk（寻优与组合风控）**：双均线夏普参数平原热力图、3 折 Walk-Forward 防过拟合验证、多股相关性矩阵与蒙特卡洛回撤。
5. **Stock Recommender（量化智能荐股）**：按稳健/平衡/积极偏好匹配股票池，自动生成 2×ATR 止损位、2R 目标价与宏观折算后的建议仓位。
"""
)
