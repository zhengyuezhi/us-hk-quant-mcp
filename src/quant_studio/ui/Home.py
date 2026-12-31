import importlib
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_studio.config.market_calendar import MarketCalendar
from quant_studio.data.snapshot_loader import load_json_snapshot
from quant_studio.execution_oms.forward_tracker import ForwardPaperTracker
from quant_studio.ops.health_monitor import render_system_health_bar
import quant_studio.screener.universe as _universe_mod
import quant_studio.ui.theme as _theme_mod
from quant_studio.ui.shared_cache import (
    cached_geo_report,
    cached_hmm_regime,
    cached_market_regime,
    render_admin_gate,
    render_glossary_and_disclaimer,
)

if not hasattr(_universe_mod, "get_ticker_name"):
    _universe_mod = importlib.reload(_universe_mod)
get_ticker_name = _universe_mod.get_ticker_name

if not hasattr(_theme_mod, "render_buy_list_matrix"):
    _theme_mod = importlib.reload(_theme_mod)
inject_terminal_theme = _theme_mod.inject_terminal_theme
render_buy_list_matrix = _theme_mod.render_buy_list_matrix
render_page_header = _theme_mod.render_page_header
render_section_title = _theme_mod.render_section_title
style_terminal_chart = _theme_mod.style_terminal_chart

try:
    from quant_studio.data.cn_free_feeds import fetch_jin10_macro_flash
except Exception:
    fetch_jin10_macro_flash = None  # type: ignore

st.set_page_config(page_title="Quant Studio Pro · Institutional Desk", page_icon="◆", layout="wide")
inject_terminal_theme()

# 强门禁校验：放在数据拉取之前，未通过密码直接拦截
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


# ==================== 1. 毫秒级首屏：直读 data-snapshots 预计算快照（零阻塞） ====================
inst_snap = load_json_snapshot("institutional_snapshot.json") or {}
rev_snap = load_json_snapshot("daily_market_review.json") or {}
rd = ForwardPaperTracker().evaluate_readiness()

cm = inst_snap.get("combined_metrics") or {}
bm = inst_snap.get("combined_benchmark_metrics") or {}
tw = inst_snap.get("combined_target_weights_pct") or {}
regime_title = rev_snap.get("regime_title") or "INSTITUTIONAL DESK"
breadth = rev_snap.get("breadth") or {}
up_ratio = float(breadth.get("up_ratio_pct", 50.0)) if breadth else 50.0

badge_lvl = "green" if up_ratio >= 58 else ("amber" if up_ratio >= 40 else "red")
render_page_header(
    title="US-HK Quant Studio Pro · 机构投研指挥舱",
    subtitle="60/40 双因子 HERC 防抱团轮动 × 三重障碍策略预测 × 盘后正式复盘 × 模拟盘 OMS 准入",
    badge_text=f"{regime_title} · SNAPSHOT {inst_snap.get('generated_at_utc', 'LIVE')}",
    badge_level=badge_lvl,
)

st.caption(f"MARKET SESSION  |  {MarketCalendar.format_dual_session_banner()}")

# 核心 5 联机构级 KPI（毫秒级直出）
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("60/40 策略年化", f"{cm.get('cagr_pct', 0):+.2f}%", f"基准 {bm.get('cagr_pct', 0):+.2f}%")
k2.metric("夏普比率 (Sharpe)", f"{cm.get('sharpe', 0):.2f}", f"基准 {bm.get('sharpe', 0):.2f}")
k3.metric("信息比率 (IR)", f"{cm.get('information_ratio', 0):.2f}", f"超额 {cm.get('active_return_ann_pct', 0):+.2f}%")
k4.metric("市场上涨广度", f"{up_ratio:.1f}%", regime_title)
k5.metric("Tier-2 模拟盘进度", f"{rd.trading_days_tracked}/{rd.required_trading_days} 天", f"{rd.progress_pct:.0f}%")

if rev_snap.get("one_line_summary"):
    st.info(f"**今日盘面总收口** — {rev_snap['one_line_summary']}")

# 2. 双栏 Bento 核心区：左侧 60/40 精选配置矩阵，右侧宽基指数与工作台快捷入口
left_col, right_col = st.columns([1.35, 1.0])

with left_col:
    render_section_title("", "今日 60/40 防抱团配置清单", "INSTANT ALLOCATION")
    if tw:
        matrix_rows = [
            {"ticker": tk, "name": get_ticker_name(tk), "weight": w}
            for tk, w in list(tw.items())[:8]
        ]
        render_buy_list_matrix(matrix_rows)
    else:
        st.caption("正在等待云端首次预计算快照写入 data-snapshots 分支。")

with right_col:
    render_section_title("", "核心宽基实时快照", "INDEX PULSE")
    idx_items = rev_snap.get("indices") or []
    if idx_items:
        ic = st.columns(len(idx_items))
        for col, item in zip(ic, idx_items):
            chg = float(item.get("chg_1d_pct", 0.0))
            col.metric(item.get("name", item.get("ticker", "")), f"{item.get('last_price', 0):,.2f}", f"{chg:+.2f}%")

    render_section_title("", "机构工作台导航", "WORKBENCHES")
    nav_items = [
        ("Institutional Alpha Lab", "小白 4 问算仓 · 杠杆 ETF 防呆 · 持仓批量巡检 · 树状 HERC · OMS 准入台"),
        ("Daily Market Review", "美港股每日正式收复盘一图流：市场广度、板块资金主线、次日证伪预警"),
        ("Alpha Terminal / Strategy Lab", "单票融合交易执行单、K 线买卖点画线、Walk-Forward 防过拟合寻优"),
    ]
    for title_txt, desc_txt in nav_items:
        st.markdown(
            f'<div class="qs-nav-card" style="margin-bottom:10px;"><h4>{title_txt}</h4><p>{desc_txt}</p></div>',
            unsafe_allow_html=True,
        )

# ==================== 3. 按需加载：深度实时宏观温度计 & 3年无前视 HMM 状态机 ====================
st.divider()
render_section_title("", "深度实时宏观温度计 & 3 年无前视 HMM 状态机（按需加载，不阻塞首屏）", "ON-DEMAND LIVE MACRO")

if st.button("加载实时宏观温度计、3 年 HMM 概率演化与金十快讯", type="primary"):
    st.session_state["_home_load_live_macro"] = True

if st.session_state.get("_home_load_live_macro", False):
    with st.spinner("正在拉取实时宏观指标、拟合 SPY/HSI 无前视 HMM 状态机..."):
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

    hmm_mults = [x.position_multiplier for x in (hmm_spy, hmm_hsi) if x is not None]
    hmm_avg_mult = float(sum(hmm_mults) / len(hmm_mults)) if hmm_mults else regime.position_multiplier
    core_mult = 0.55 * regime.position_multiplier + 0.45 * hmm_avg_mult
    final_mult = round(max(0.25, min(1.0, core_mult * geo.position_haircut)), 2)

    render_system_health_bar(macro_snapshot_path="data/macro_snapshot.json")

    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("融合总仓位上限", f"{int(final_mult * 100)}%", f"规则 {int(regime.position_multiplier * 100)}% / HMM {int(hmm_avg_mult * 100)}%")
    r2.metric("HMM 主导状态 (SPY)", f"{hmm_spy.current_state if hmm_spy else 'N/A'}", f"HSI: {hmm_hsi.current_state}" if hmm_hsi else None)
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
    r5.metric("政策不确定性 (EPU)", f"{geo.us_epu_30d_avg}" if geo.us_epu_30d_avg is not None else "N/A", geo.risk_level, delta_color="inverse")

    flashes = _cached_jin10_flashes(limit=8)
    alert_rows = _load_active_price_alerts()
    f_col, a_col = st.columns([1.25, 1.0])
    with f_col:
        with st.expander(f"实时宏观快讯（金十 · {len(flashes)} 条）", expanded=False):
            if flashes:
                for item in flashes:
                    t_str = str(item["time"])[-8:] if item["time"] else ""
                    st.markdown(f"`{t_str}` {item['content']}")
            else:
                st.caption("当前暂无可用宏观快讯。")
    with a_col:
        with st.expander(f"已订阅飞书到价盯盘（{len(alert_rows)} 只标的）", expanded=False):
            if alert_rows:
                st.dataframe(pd.DataFrame(alert_rows), use_container_width=True, hide_index=True)
            else:
                st.caption("暂无订阅标的。")

    left, right = st.columns([1.05, 1.35])
    with left:
        idx_rows = [
            {
                "宽基指数": x.name,
                "最新点位": x.last_price,
                "年线 MA200": x.ma200,
                "状态": "年线上方" if x.above_ma200 else ("年线下方" if x.above_ma200 is False else "未知"),
                "20日涨跌": f"{x.change_20d_pct:+.2f}%" if x.change_20d_pct is not None else "N/A",
            }
            for x in regime.indices
        ]
        st.dataframe(pd.DataFrame(idx_rows), use_container_width=True, hide_index=True)
    with right:
        if hmm_spy is not None:
            hdf = hmm_spy.history_df.tail(252)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hdf.index, y=hdf["p_bull"], stackgroup="one", name="低波多头%", line=dict(color="#10B981", width=1)))
            fig.add_trace(go.Scatter(x=hdf.index, y=hdf["p_neutral"], stackgroup="one", name="震荡分化%", line=dict(color="#F59E0B", width=1)))
            fig.add_trace(go.Scatter(x=hdf.index, y=hdf["p_bear"], stackgroup="one", name="高波防御%", line=dict(color="#F43F5E", width=1)))
            fig.update_layout(title="SPY 无前视 HMM 状态概率演化（近 1 年）", yaxis_title="后验概率 (%)", yaxis=dict(range=[0, 100]))
            st.plotly_chart(style_terminal_chart(fig, height=310), use_container_width=True)

st.markdown("---")
render_glossary_and_disclaimer()
