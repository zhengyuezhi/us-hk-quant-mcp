import streamlit as st
from quant_studio.screener.universe import UniverseManager
from quant_studio.strategies.base import StrategyRegistry

st.set_page_config(page_title="Quant Studio Pro", page_icon="🏛️", layout="wide")

st.title("🏛️ US-HK Quant Studio Pro")
st.caption("生产级美股/港股量化选股 · 多维个股诊断 · 事件驱动回测 · Walk-Forward 样本外验证")

c1, c2, c3, c4 = st.columns(4)
c1.metric("核心模块", "4 大引擎", "选股 / 分析 / 回测 / 风控")
c2.metric("内置股票池", f"{len(UniverseManager.list_presets())} 个", "美股科技/半导体 · 港股科网/高息")
c3.metric("已注册策略", f"{len(StrategyRegistry.list_strategies())} 套", "插件化扩展")
c4.metric("撮合精度", "T+1 开盘", "含盘中止损 + 港股印花税")

st.markdown("---")
st.subheader("导航说明（请在左侧边栏切换页面）")
st.markdown(
    """
1. **1_Screener（量化选股雷达）**：基于内置美港股池或自定义列表，执行跨指标硬性过滤与截面多因子百分位打分排名。
2. **2_Stock_Analyzer（个股多维体检）**：一键输出趋势、动量、波动风险、Pivot/52周支撑阻力位、ATR 仓位止损及 4 维雷达图。
3. **3_Backtest_Lab（事件驱动回测实验室）**：严格 T+1 开盘价撮合、盘中 Low 移动止损、K 线买卖点标记、水下回撤与 CSV 交易账本导出。
4. **4_Optimizer_Risk（寻优与组合风控）**：双均线夏普参数平原热力图、Walk-Forward 样本外防过拟合验证、多股相关性矩阵与蒙特卡洛回撤模拟。
"""
)
