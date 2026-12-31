import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_studio.config.market_calendar import MarketCalendar
from quant_studio.ops.health_monitor import render_system_health_bar
from quant_studio.ui.shared_cache import (
    cached_geo_report,
    cached_hmm_regime,
    cached_market_regime,
    render_admin_gate,
    render_glossary_and_disclaimer,
)
from quant_studio.ui.theme import inject_terminal_theme, render_page_header, style_terminal_chart

try:
    from quant_studio.data.cn_free_feeds import fetch_jin10_macro_flash
except Exception:
    fetch_jin10_macro_flash = None  # type: ignore

st.set_page_config(page_title="Quant Studio Pro · 宏观指挥舱", page_icon="🏛️", layout="wide")
inject_terminal_theme()

# 强门禁校验：放在数据拉取之前，未通过密码直接拦截，不消耗上游行情/宏观配额
render_admin_gate(sidebar_key="home_admin_pwd", require_login=True)


@st.cache_data(ttl=180, show_spinner=False)
def _cached_jin10_flashes(limit: int = 8) -> list[dict]:
    if fetch_jin10_macro_flash is None:
        return []
    try:
        items = fetch_jin10_macro_flash(limit=limit, only_macro_relevant=True)
        return [{"time": x.time, "content": x.content, "important": x.important} for x in items]
    except Exception:
        return []


def _load_active_price_alerts() -> list[dict]:
    path = Path("data/price_alerts.json")
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return []
        rows = []
        for sym, item in raw.items():
            if not isinstance(item, dict) or not item.get("active", True):
                continue
            rows.append(
                {
                    "代码": sym,
                    "模式": item.get("mode", ""),
                    "理想买点区": f"{item.get('ideal_buy_low')} ~ {item.get('ideal_buy_high')}",
                    "突破买点": item.get("breakout_buy_price"),
                    "止损价": item.get("stop_loss_price"),
                    "TP1 / TP2": f"{item.get('tp1_price')} / {item.get('tp2_price')}",
                    "订阅时间": item.get("created_at", ""),
                }
            )
        return rows
    except Exception:
        return []


with st.spinner("正在加载全站共享宏观、无前视 HMM 与政策面缓存..."):
    regime = cached_market_regime()
    geo = cached_geo_report()
    hmm_spy, hmm_hsi = None, None
    try:
        hmm_spy = cached_hmm_regime("SPY", period="3y")
    except Exception:
        pass
    try:
        hmm_hsi = cached_hmm_regime("^HSI", period="3y")
    except Exception:
        pass

# 规则温度计 (55%) + HMM 均值概率仓位 (45%)，再叠加政治面 EPU 折算
hmm_mults = [x.position_multiplier for x in (hmm_spy, hmm_hsi) if x is not None]
hmm_avg_mult = float(sum(hmm_mults) / len(hmm_mults)) if hmm_mults else regime.position_multiplier
core_mult = 0.55 * regime.position_multiplier + 0.45 * hmm_avg_mult
final_mult = round(max(0.25, min(1.0, core_mult * geo.position_haircut)), 2)

badge_lvl = "green" if final_mult >= 0.80 else ("amber" if final_mult >= 0.55 else "red")
render_page_header(
    title="US-HK Quant Studio Pro · 宏观与风控指挥舱",
    subtitle="规则温度计 × 无前视 HMM 状态机 × FRED 美元流动性 × 政策不确定性 (EPU)",
    badge_text=f"{regime.regime_cn} · 融合总仓位上限 {int(final_mult * 100)}%",
    badge_level=badge_lvl,
)

# 市场实时时段 + 全站数据源与宏观快照健康状态栏
st.caption(f"🕒 **市场时段**：{MarketCalendar.format_dual_session_banner()}")
render_system_health_bar(macro_snapshot_path="data/macro_snapshot.json")

# 1. 核心 5 联终端 KPI
r1, r2, r3, r4, r5 = st.columns(5)
r1.metric(
    "融合总仓位上限",
    f"{int(final_mult * 100)}%",
    f"规则 {int(regime.position_multiplier * 100)}% / HMM {int(hmm_avg_mult * 100)}% / 政策 {int(geo.position_haircut * 100)}%",
)
r2.metric(
    "HMM 主导状态 (SPY / HSI)",
    f"{hmm_spy.current_state if hmm_spy else 'N/A'}",
    f"HSI: {hmm_hsi.current_state}" if hmm_hsi else "HMM 暂不可用",
)
r3.metric("VIX 恐慌指数", f"{regime.vix_level}" if regime.vix_level is not None else "N/A", regime.regime)
if regime.macro:
    m = regime.macro
    r4.metric(
        "10Y 美债 / 信用利差",
        f"{m.us10y_yield_pct}%" if m.us10y_yield_pct is not None else "N/A",
        f"HY利差 {m.hy_credit_spread_pct}%" if m.hy_credit_spread_pct is not None else None,
        delta_color="inverse",
    )
else:
    r4.metric("10Y 美债 / 信用利差", "N/A", "数据暂不可用")
r5.metric(
    "政策不确定性 (US EPU)",
    f"{geo.us_epu_30d_avg}" if geo.us_epu_30d_avg is not None else "N/A",
    geo.risk_level,
    delta_color="inverse",
)

# 直白操作基调 + 宏观融合研判
if final_mult >= 0.80:
    tone_msg = f"🟢 **今日直白基调（偏进攻 · 总仓位上限 {int(final_mult * 100)}%）**：大盘环境友好，可按终端交易执行单积极布局强共振多头标的。"
elif final_mult >= 0.55:
    tone_msg = f"🟡 **今日直白基调（均衡精选 · 总仓位上限 {int(final_mult * 100)}%）**：市场分化或波动抬头，只做回踩买点不追高，严守止损线。"
else:
    tone_msg = f"🔴 **今日直白基调（防御降仓 · 总仓位上限 {int(final_mult * 100)}%）**：宏观/波动风险偏高，优先减仓锁利或对冲，少开新仓。"

st.info(f"{tone_msg}\n\n**宏观融合研判**：{regime.summary}  |  {geo.summary}")

# 2. 金十宏观快讯 + 已订阅到价盯盘速览
flashes = _cached_jin10_flashes(limit=8)
alert_rows = _load_active_price_alerts()

f_col, a_col = st.columns([1.25, 1.0])
with f_col:
    with st.expander(f"📰 实时宏观与美港股快讯（金十 · {len(flashes)} 条）", expanded=False):
        if flashes:
            for item in flashes:
                prefix = "🔥 " if item["important"] else "• "
                t_str = str(item["time"])[-8:] if item["time"] else ""
                st.markdown(f"{prefix}`{t_str}` {item['content']}")
        else:
            st.caption("当前暂无可用宏观快讯（接口限流冷却或非活跃时段）。")

with a_col:
    with st.expander(f"🔔 已订阅飞书到价盯盘（{len(alert_rows)} 只标的）", expanded=False):
        if alert_rows:
            st.dataframe(pd.DataFrame(alert_rows), width="stretch", hide_index=True)
        else:
            st.caption("暂无订阅标的；前往「1 · Alpha Terminal」点击「🔔 订阅买卖点到飞书」即可开启自动盯盘。")

# 3. 宽基指数表 + HMM 概率演化双栏布局
left, right = st.columns([1.05, 1.35])

with left:
    st.markdown("#### 📊 核心宽基年线与动量")
    idx_rows = [
        {
            "宽基指数": x.name,
            "最新点位": x.last_price,
            "年线 MA200": x.ma200,
            "状态": "🟢 年线上方" if x.above_ma200 else ("🔴 年线下方" if x.above_ma200 is False else "未知"),
            "20日涨跌": f"{x.change_20d_pct:+.2f}%" if x.change_20d_pct is not None else "N/A",
        }
        for x in regime.indices
    ]
    st.dataframe(pd.DataFrame(idx_rows), width="stretch", hide_index=True)

    hmm_rows = []
    if hmm_spy is not None:
        hmm_rows.append(
            {
                "指数": "标普500 (SPY)",
                "当前状态": hmm_spy.current_state,
                "低波多头%": hmm_spy.probs["低波多头"],
                "震荡分化%": hmm_spy.probs["震荡分化"],
                "高波防御%": hmm_spy.probs["高波防御"],
                "建议仓位": f"{int(hmm_spy.position_multiplier * 100)}%",
            }
        )
    if hmm_hsi is not None:
        hmm_rows.append(
            {
                "指数": "恒生指数 (^HSI)",
                "当前状态": hmm_hsi.current_state,
                "低波多头%": hmm_hsi.probs["低波多头"],
                "震荡分化%": hmm_hsi.probs["震荡分化"],
                "高波防御%": hmm_hsi.probs["高波防御"],
                "建议仓位": f"{int(hmm_hsi.position_multiplier * 100)}%",
            }
        )
    if hmm_rows:
        st.markdown("#### 🌊 无前视 HMM 后验概率快照")
        st.dataframe(pd.DataFrame(hmm_rows), width="stretch", hide_index=True)

with right:
    st.markdown("#### 🌊 SPY 扩展窗口无前视 HMM 状态概率演化（近 1 年）")
    if hmm_spy is not None:
        hdf = hmm_spy.history_df.tail(252)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hdf.index, y=hdf["p_bull"], stackgroup="one", name="低波多头%", line=dict(color="#00E676", width=1)))
        fig.add_trace(go.Scatter(x=hdf.index, y=hdf["p_neutral"], stackgroup="one", name="震荡分化%", line=dict(color="#FFD740", width=1)))
        fig.add_trace(go.Scatter(x=hdf.index, y=hdf["p_bear"], stackgroup="one", name="高波防御%", line=dict(color="#FF5252", width=1)))
        fig.update_layout(yaxis_title="后验概率 (%)", yaxis=dict(range=[0, 100]))
        st.plotly_chart(style_terminal_chart(fig, height=340), width="stretch")
    else:
        st.warning("HMM 模型数据拉取暂不可用，当前仅依据规则温度计与 FRED 评估。")

st.markdown("---")
st.markdown("### 🧭 机构级投研工作台导航（左侧边栏切换）")
workbenches_row1 = [
    ("1 · Alpha Terminal（直白决策与融合终端）", "置顶交易执行单（空仓买点/持仓加减仓/4档止盈）+ 买卖点 K 线画线 + 一键飞书到价订阅 + 多源专业研报。"),
    ("2 · Strategy & Model Lab（策略与模型室）", "单票事件回测、Walk-Forward 防过拟合寻优、HRP 分层风险平价轮动与因子 RankIC 检验。"),
    ("3 · Portfolio & Alerts（持仓与风控）", "事件驱动净值账本、事前增量 VaR 模拟、极端危机压力测试、2×ATR 止损告警与飞书风控日报。"),
]
cols1 = st.columns(3)
for col, (t, desc) in zip(cols1, workbenches_row1):
    col.markdown(f'<div class="qs-nav-card"><h4>{t}</h4><p>{desc}</p></div>', unsafe_allow_html=True)

st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
workbenches_row2 = [
    ("4 · Institutional Alpha Lab（⚡ 小白 4 问算仓 · 机构预测 · OMS）", "新手推荐入口！今日 60/40 防抱团可买清单 + 输入本金直接算买几股/最多亏多少 + 持仓诊股 + 树状 HERC + 模拟盘 OMS 准入台。"),
    ("5 · Daily Market Review（📰 美港股每日正式收复盘一图流）", "30 秒看完盘后全局：一句话总收口 + SPY/QQQ/HSI 迷你走势与市场广度圆环 + 主线/风险 4 宫格裁定 + 次日观察与证伪条件。"),
]
cols2 = st.columns(2)
for col, (t, desc) in zip(cols2, workbenches_row2):
    col.markdown(f'<div class="qs-nav-card" style="border-color:rgba(56,189,248,0.32);"><h4>{t}</h4><p>{desc}</p></div>', unsafe_allow_html=True)

st.markdown("---")
render_glossary_and_disclaimer()
