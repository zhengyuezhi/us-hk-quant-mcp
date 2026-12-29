import pandas as pd
import streamlit as st

from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.ui.theme import inject_terminal_theme, render_page_header

st.set_page_config(page_title="Quant Studio Pro · 投研终端", page_icon="🏛️", layout="wide")
inject_terminal_theme()

with st.spinner("正在同步美港股指数、VIX、美债利率与政策不确定性..."):
    regime = MarketRegimeAnalyzer().evaluate()
    geo = fetch_geopolitical_report()

final_mult = round(regime.position_multiplier * geo.position_haircut, 2)
badge_lvl = "green" if final_mult >= 0.85 else ("amber" if final_mult >= 0.6 else "red")

render_page_header(
    title="US-HK Quant Studio Pro",
    subtitle="美港股多因子选股 · 官方财报/港股筹码 · HRP/HMM/5日概率锥 · 准实时多空翻转 · 飞书风控推送",
    badge_text=f"{regime.regime_cn} · 建议总仓位 {int(final_mult * 100)}%",
    badge_level=badge_lvl,
)

# 1. 核心宏观与流动性 5 联终端 KPI
r1, r2, r3, r4, r5 = st.columns(5)
r1.metric("综合仓位系数", f"{int(final_mult * 100)}%", f"股指 {int(regime.position_multiplier*100)}% × 政策 {int(geo.position_haircut*100)}%")
r2.metric("VIX 恐慌指数", f"{regime.vix_level}" if regime.vix_level is not None else "N/A", regime.regime)
if regime.macro:
    m = regime.macro
    r3.metric(
        "10Y 美债收益率",
        f"{m.us10y_yield_pct}%" if m.us10y_yield_pct is not None else "N/A",
        f"20D {m.us10y_chg_20d_bps:+.1f}bps" if m.us10y_chg_20d_bps is not None else None,
        delta_color="inverse",
    )
    r4.metric(
        "高收益债信用利差",
        f"{m.hy_credit_spread_pct}%" if m.hy_credit_spread_pct is not None else "N/A",
        f"10Y-2Y: {m.yield_curve_10y2y_pct}%" if m.yield_curve_10y2y_pct is not None else None,
        delta_color="inverse",
    )
r5.metric(
    "政策不确定性 (EPU)",
    f"{geo.us_epu_30d_avg}" if geo.us_epu_30d_avg is not None else "N/A",
    geo.risk_level,
    delta_color="inverse",
)

st.info(f"**宏观与政治面研判**：{regime.summary}  |  {geo.summary}")

# 2. 核心宽基指数状态表
idx_rows = [
    {
        "核心宽基": x.name,
        "最新点位": x.last_price,
        "年线 (MA200)": x.ma200,
        "趋势状态": "🟢 年线上方" if x.above_ma200 else ("🔴 年线下方" if x.above_ma200 is False else "未知"),
        "近20日涨跌": f"{x.change_20d_pct:+.2f}%" if x.change_20d_pct is not None else "N/A",
    }
    for x in regime.indices
]
st.dataframe(pd.DataFrame(idx_rows), width="stretch", hide_index=True)

st.markdown("### 🧭 投研功能矩阵（左侧边栏切换）")
modules = [
    ("1 · 量化选股雷达", "美港股核心池与自定义列表，多因子截面百分位排名。"),
    ("2 · 个股多维体检", "量价雷达 + 支撑阻力 + 美股 SEC 财报/Form4 + 港股沽空与南向。"),
    ("3 · 事件驱动回测", "6 套经典策略、T+1 开盘撮合、盘中止损与交易账本导出。"),
    ("4 · 寻优与风控", "参数平原热力图、Walk-Forward 防过拟合与蒙特卡洛回撤。"),
    ("5 · 量化智能荐股", "按稳健/平衡/积极偏好生成 2×ATR 止损与 2R 目标价。"),
    ("6 · 多标的轮动", "共享资金池定期调仓换股、真实换手费与大盘基准对比。"),
    ("7 · 因子 IC 实验室", "RankIC / ICIR / t 检验与分层单调性，淘汰失效因子。"),
    ("9 · 高阶模型实验室", "未来 5 日概率锥 + HRP 分层风险平价 + HMM 市场状态识别。"),
    ("10 · 准实时多空雷达", "分钟级多空打分、空转多/多转空精确临界价与动态调策。"),
]

for i in range(0, len(modules), 3):
    cols = st.columns(3)
    for col, (m_title, m_desc) in zip(cols, modules[i : i + 3]):
        col.markdown(
            f'<div class="qs-nav-card"><h4>{m_title}</h4><p>{m_desc}</p></div>',
            unsafe_allow_html=True,
        )
    st.write("")
