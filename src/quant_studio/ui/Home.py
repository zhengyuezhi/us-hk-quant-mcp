import pandas as pd
import streamlit as st
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.screener.universe import UniverseManager
from quant_studio.strategies import StrategyRegistry

st.set_page_config(page_title="Quant Studio Pro", page_icon="🏛️", layout="wide")

st.title("🏛️ US-HK Quant Studio Pro")
st.caption("生产级美股/港股量化选股 · 多维个股体检 · 事件驱动回测 · 多标的轮动 · 因子检验 · 模拟盘账本")

c1, c2, c3, c4 = st.columns(4)
c1.metric("核心模块", "8 大页面", "选股/体检/回测/轮动/因子/账本")
c2.metric("内置股票池", f"{len(UniverseManager.list_presets())} 个", "美股科技/半导体 · 港股科网/高息")
c3.metric("已注册策略", f"{len(StrategyRegistry.list_strategies())} 套", "含海龟突破与 RSI(2)")
c4.metric("数据源底座", "4 源融合", "Yahoo + FRED + SEC + HKEX")

st.markdown("---")
st.subheader("🌡️ 美港股大盘环境温度计 & 美元流动性监控 (FRED)")

with st.spinner("正在评估股指年线、VIX 与美联储宏观利率..."):
    regime = MarketRegimeAnalyzer().evaluate()

r1, r2, r3, r4, r5 = st.columns(5)
r1.metric("当前市场环境", regime.regime_cn, regime.regime)
r2.metric("建议仓位系数", f"{int(regime.position_multiplier * 100)}%", "单票仓位折算")
r3.metric("VIX 恐慌指数", f"{regime.vix_level}" if regime.vix_level is not None else "N/A")
if regime.macro:
    m = regime.macro
    r4.metric(
        "10Y 美债收益率",
        f"{m.us10y_yield_pct}%" if m.us10y_yield_pct is not None else "N/A",
        f"20日 {m.us10y_chg_20d_bps:+.1f}bps" if m.us10y_chg_20d_bps is not None else None,
    )
    r5.metric(
        "高收益债信用利差",
        f"{m.hy_credit_spread_pct}%" if m.hy_credit_spread_pct is not None else "N/A",
        f"10Y-2Y: {m.yield_curve_10y2y_pct}%" if m.yield_curve_10y2y_pct is not None else None,
    )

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
st.dataframe(pd.DataFrame(idx_rows), width="stretch", hide_index=True)

st.markdown("---")
st.subheader("功能导航（在左侧边栏切换页面）")
st.markdown(
    """
1. **Screener（量化选股雷达）**：支持美港股核心池与自定义列表，多因子百分位打分排名。
2. **Stock Analyzer（个股多维体检）**：量价雷达图 + 支撑阻力 + 美股 SEC 官方财报/Form 4 + 港股沽空与南向资金。
3. **Backtest Lab（事件驱动回测实验室）**：6 套经典策略、T+1 开盘撮合、盘中止损与 CSV 账本导出。
4. **Optimizer Risk（寻优与组合风控）**：参数平原热力图、Walk-Forward 防过拟合验证、相关性与蒙特卡洛回撤。
5. **Stock Recommender（量化智能荐股）**：按稳健/平衡/积极偏好匹配股票池，自动生成 2×ATR 止损与 2R 目标价。
6. **Portfolio Rotation（多标的轮动回测）**：共享资金池、定期调仓换股、真实换手费与大盘基准对比。
7. **Factor Lab（因子 IC 检验实验室）**：RankIC / ICIR / t 检验与分层单调性回测，科学淘汰无效因子。
8. **Paper Portfolio（持仓与模拟盘账本）**：实盘/模拟盘浮盈追踪、2×ATR 动态止损预警与 JSON 备份恢复。
"""
)
