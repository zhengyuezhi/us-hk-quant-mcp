"""v4.1 开盘交易台驾驶舱（Trading Desk Cockpit）。

按华尔街专业交易员开盘前 5 分钟工作流设计，一屏回答三个核心问题：
1. 今天能动多少钱？（资金曲线三档回撤大灯 + 风险预算 + 滞回保护）
2. 我的持仓谁要处理？（6 状态持仓机卡片 + 今日动作清单 + 一键生成执行单 + 同链 RS 审计）
3. 市场有什么被迫交易流与产业链传导？（美港股产业链节点传导图 + PIT 数据资产健康监控）
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analytics.v3_execution import generate_v3_order_ticket
from quant_studio.analytics.v4_chain_graph import CHAIN_GRAPH, compute_chain_lead_lag_signals
from quant_studio.analytics.v4_lifecycle import get_risk_budget, run_position_lifecycle_report
from quant_studio.jobs.sync_v4_pit_snapshots import get_pit_store_health_summary, read_pit_alpha_history
from quant_studio.ui.shared_cache import render_admin_gate, render_glossary_and_disclaimer
from quant_studio.ui.theme import inject_terminal_theme, render_page_header, style_terminal_chart

st.set_page_config(page_title="Trading Desk Cockpit · 开盘交易台驾驶舱", page_icon="🎛️", layout="wide")
inject_terminal_theme()
is_admin = render_admin_gate(sidebar_key="desk_cockpit_pwd", require_login=True)

render_page_header(
    title="Trading Desk Cockpit · v4.1 开盘交易台驾驶舱",
    subtitle="回撤档位大灯 × 6状态持仓机 × 一键执行单 × 美港股产业链传导图 × PIT 数据资产监控",
    badge="v4.1 专业交易台",
)

# ==================== 顶部全局数据新鲜度与 PIT 状态条 ====================
pit_health = get_pit_store_health_summary()
now_utc = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
st.info(
    f"🕒 **全局状态栏** ｜ 当前时间：`{now_utc}` ｜ "
    f"PIT 美股预期/期权快照：**{pit_health['estimates_options_days']} 天**（距 60 天完整分位解锁还差 {pit_health['days_to_unlock_estimates']} 天） ｜ "
    f"PIT 港股供给快照：**{pit_health['hk_supply_days']} 天**"
)

# ==================== 侧边栏：账户资金曲线与持仓输入 ====================
with st.sidebar:
    st.markdown("### 💰 资金曲线与回撤参数")
    equity_usd = st.number_input("当前账户总净值 (USD)", min_value=100.0, value=2227.0, step=100.0)
    hwm_usd = st.number_input("历史最高净值 HWM (USD)", min_value=100.0, value=2350.0, step=100.0)
    avail_cash_usd = st.number_input("可用现金 (USD)", min_value=0.0, value=1671.0, step=50.0)
    prev_tier = st.selectbox("上一交易日回撤档位（滞回检查）", ["NORMAL", "CAUTION", "LOCKDOWN"], index=0)
    base_risk_pct = st.slider("单笔基础 1R 风险上限 (%)", 0.5, 3.0, 1.5, 0.25)

    st.markdown("### 📋 当前持仓 JSON（标准字段）")
    default_holdings = json.dumps(
        [
            {
                "ticker": "CBRS",
                "shares": 5,
                "entry_price": 120.0,
                "stop_loss": 100.0,
                "entry_date": "2026-12-15",
                "thesis_type": "swing",
            },
        ],
        ensure_ascii=False,
        indent=2,
    )
    holdings_raw = st.text_area("持仓明细 (JSON)", value=default_holdings, height=220)

# ==================== 第一区：回撤档位大灯 ====================
rb = get_risk_budget(
    equity_usd=equity_usd,
    high_water_mark_usd=hwm_usd,
    base_risk_per_trade_pct=base_risk_pct,
    prev_tier=prev_tier,
)
tier_color = {"NORMAL": "🟢", "CAUTION": "🟡", "LOCKDOWN": "🔴"}.get(rb["tier"], "⚪")

st.markdown("### 1. 组合资金曲线回撤大灯（Fail-Closed 组合层入口）")
c1, c2, c3, c4 = st.columns(4)
c1.metric("当前回撤档位", f"{tier_color} {rb['tier']}", f"{rb['drawdown_pct']:+.2f}%")
c2.metric("新开仓许可", rb["new_probe_permission"], f"风险乘数 {rb['risk_multiplier']:.1f}×")
c3.metric("单笔最大允许亏损", f"${rb['max_single_trade_loss_usd']:,.2f}", f"有效 1R = {rb['effective_risk_per_trade_pct']:.2f}%")
c4.metric("恢复正常线（滞回）", f"{rb['recovery_threshold_pct']:.1f}%", "防报复性加仓")

if rb["tier"] == "LOCKDOWN":
    st.error(f"🚨 {rb['guidance']}")
elif rb["tier"] == "CAUTION":
    st.warning(f"⚠️ {rb['guidance']}")
else:
    st.success(f"✅ {rb['guidance']}")

# ==================== 第二/三区：持仓状态机 + 今日动作清单 + 一键执行单 ====================
tab_desk, tab_chain, tab_pit = st.tabs([
    "🎯 持仓状态机 & 今日动作清单",
    "🕸️ 美港股产业链传导图谱",
    "📦 PIT 数据资产健康监控",
])

with tab_desk:
    run_btn = st.button("🔄 刷新持仓状态机与今日动作清单", type="primary")
    if run_btn or "v4_desk_report" not in st.session_state:
        try:
            parsed_h = json.loads(holdings_raw) if holdings_raw.strip() else []
            with st.spinner("正在拉取实时行情、ATR、20日 RS 与 7日事件红线..."):
                st.session_state["v4_desk_report"] = run_position_lifecycle_report(
                    parsed_h,
                    total_equity_usd=equity_usd,
                    high_water_mark_usd=hwm_usd,
                    prev_drawdown_tier=prev_tier,
                )
        except Exception as exc:
            st.error(f"持仓 JSON 解析或运行失败：{exc}")

    rep: dict[str, Any] | None = st.session_state.get("v4_desk_report")
    if rep:
        if rep.get("input_warnings"):
            for w in rep["input_warnings"]:
                st.warning(f"⚠️ 输入校验警告：{w}")

        st.markdown("#### ⚡ 今日动作清单（按优先级排序）")
        actions = rep.get("action_queue") or []
        if not actions:
            st.success("✅ 今日无紧急止损/减仓/移动止盈触发，按原计划持有观察即可。")
        else:
            for idx, act in enumerate(actions):
                a_col1, a_col2 = st.columns([4, 1])
                icon = {"EXIT": "🔴", "TRIM": "🟠", "RAISE_STOP": "🟢", "NEED_INPUT": "⚠️"}.get(act["action"], "•")
                a_col1.markdown(
                    f"**{icon} [{act['action']}] {act['ticker']} · {act['name']}**（规则 `{act['rule_id']}`，建议股数 `{act['suggested_shares']}`）  \n"
                    f"{act['reason']}"
                )
                if a_col2.button("生成执行单", key=f"ticket_btn_{idx}_{act['ticker']}"):
                    with st.spinner(f"正在生成 {act['ticker']} 账户感知订单票据..."):
                        tk_res = generate_v3_order_ticket(
                            act["ticker"],
                            available_cash_usd=avail_cash_usd,
                            total_equity_usd=equity_usd,
                            max_loss_usd=rb["max_single_trade_loss_usd"] or (equity_usd * 0.015),
                            macro_cap_pct=100.0 * rb["risk_multiplier"],
                        )
                        st.session_state["v4_last_ticket"] = tk_res

        if "v4_last_ticket" in st.session_state:
            tk = st.session_state["v4_last_ticket"]
            with st.expander(f"🧾 最新生成执行单：{tk.get('ticker')} · {tk.get('direction')}（点击展开）", expanded=True):
                st.json(
                    {
                        "ticker": tk.get("ticker"),
                        "direction": tk.get("direction"),
                        "executable": tk.get("executable"),
                        "shares": tk.get("shares"),
                        "limit_price": tk.get("limit_price"),
                        "stop_loss": tk.get("stop_loss"),
                        "tp1": tk.get("tp1"),
                        "round_trip_cost_pct": tk.get("round_trip_cost_pct"),
                        "tp1_upside_pct": tk.get("tp1_upside_pct"),
                        "no_trade_reasons": tk.get("no_trade_reasons"),
                    }
                )

        st.markdown("#### 🃏 持仓 6 状态机一览")
        positions = rep.get("positions") or []
        if positions:
            rows = []
            for p in positions:
                rows.append(
                    {
                        "代码": p["ticker"],
                        "名称": p["name"],
                        "状态": p["state"],
                        "主题链": p["theme_chain"],
                        "成本": p["entry_price"],
                        "现价": p["current_price"],
                        "浮盈(R)": p["r_multiple"],
                        "建议止损": p["recommended_stop_loss"],
                        "20日RS(%)": p["rs_20d_pct"],
                        "论点剩余(天)": p["thesis_days_remaining"],
                        "可盈利加仓": "✅" if p["next_triggers"]["pyramiding_allowed"] else "❌",
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        rs_audit = rep.get("same_chain_rs_audit") or []
        if rs_audit:
            st.markdown("#### 🔁 同链 20 日 RS 换强去弱审计")
            st.dataframe(pd.DataFrame(rs_audit), use_container_width=True, hide_index=True)

with tab_chain:
    chain_sel = st.selectbox("选择产业链", ["ALL"] + list(CHAIN_GRAPH.keys()), index=0)
    force_live = st.checkbox("跳过预计算缓存强制实时拉取", value=False)
    if st.button("🕸️ 生成美港股产业链传导图", type="primary") or "v4_chain_res" not in st.session_state:
        with st.spinner("正在加载产业链传导信号..."):
            st.session_state["v4_chain_res"] = compute_chain_lead_lag_signals(
                chain_id=chain_sel,
                use_precomputed_cache=(not force_live),
            )

    cres = st.session_state.get("v4_chain_res") or {}
    st.caption(cres.get("gap_formula_note", ""))
    sigs = cres.get("all_signals") or []
    if sigs:
        # 绘制交互式左右二分传导网络图（左侧龙头、右侧跟随者）
        leaders = list(dict.fromkeys(s["leader"] for s in sigs))
        followers = list(dict.fromkeys(s["follower"] for s in sigs))
        pos_l = {tk: (0.0, -i) for i, tk in enumerate(leaders)}
        pos_f = {tk: (2.2, -i * (len(leaders) / max(len(followers), 1))) for i, tk in enumerate(followers)}

        fig = go.Figure()
        for s in sigs:
            x0, y0 = pos_l[s["leader"]]
            x1, y1 = pos_f[s["follower"]]
            edge_color = (
                "#ef4444" if s["signal_type"] == "CONTAGION_RISK"
                else "#22c55e" if s["signal_type"] == "CATCH_UP_LONG"
                else "#64748b"
            )
            fig.add_trace(
                go.Scatter(
                    x=[x0, x1],
                    y=[y0, y1],
                    mode="lines",
                    line=dict(color=edge_color, width=2.5 if s["signal_type"] in {"CONTAGION_RISK", "CATCH_UP_LONG"} else 1.2),
                    hoverinfo="text",
                    text=f"{s['leader']} → {s['follower']}<br>Gap: {s['propagation_gap_pct']:+.1f}% ({s['gap_semantics']})<br>{s['action_hint']}",
                    showlegend=False,
                )
            )

        l_ret_map = {s["leader"]: (s["leader_ret_pct"], s["leader_zscore"]) for s in sigs}
        f_ret_map = {s["follower"]: (s["follower_ret_pct"], s["gap_semantics"]) for s in sigs}
        fig.add_trace(
            go.Scatter(
                x=[pos_l[k][0] for k in leaders],
                y=[pos_l[k][1] for k in leaders],
                mode="markers+text",
                text=[f"{k} ({l_ret_map[k][0]:+.1f}%)" for k in leaders],
                textposition="middle left",
                marker=dict(
                    size=18,
                    color=["#22c55e" if l_ret_map[k][1] >= 1.5 else ("#ef4444" if l_ret_map[k][1] <= -1.5 else "#3b82f6") for k in leaders],
                ),
                name="龙头节点（美股主导）",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[pos_f[k][0] for k in followers],
                y=[pos_f[k][1] for k in followers],
                mode="markers+text",
                text=[f"{k} ({f_ret_map[k][0]:+.1f}% · {f_ret_map[k][1]})" for k in followers],
                textposition="middle right",
                marker=dict(size=16, color="#a855f7"),
                name="跟随节点（美港二线）",
            )
        )
        fig.update_layout(
            title="美港股产业链领先—滞后传导网络（绿线=补涨缺口 / 红线=传染预警）",
            xaxis=dict(visible=False, range=[-1.0, 3.8]),
            yaxis=dict(visible=False),
            height=460,
        )
        st.plotly_chart(style_terminal_chart(fig), use_container_width=True)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "产业链": s["chain_id"],
                        "龙头": f"{s['leader']} ({s['leader_ret_pct']:+.1f}%, Z={s['leader_zscore']:+.1f})",
                        "跟随": f"{s['follower']} ({s['follower_ret_pct']:+.1f}%)",
                        "缺口(%)": s["propagation_gap_pct"],
                        "缺口语义": s["gap_semantics"],
                        "信号": s["signal_type"],
                        "提示": s["action_hint"],
                    }
                    for s in sigs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

with tab_pit:
    st.markdown("#### 📦 Point-in-Time (PIT) 数据资产积累进度")
    p1, p2 = st.columns(2)
    est_prog = min(1.0, pit_health["estimates_options_days"] / max(pit_health["target_maturity_days"], 1))
    hk_prog = min(1.0, pit_health["hk_supply_days"] / max(pit_health["target_maturity_days"], 1))
    with p1:
        st.metric("管线 A · 美股预期/期权快照", f"{pit_health['estimates_options_days']} / 60 天", f"最新: {pit_health['latest_est_date'] or '积累中'}")
        st.progress(est_prog, text=f"距解锁完整预期修正 & IV 分位还差 {pit_health['days_to_unlock_estimates']} 天")
    with p2:
        st.metric("管线 B · 港股供给/席位快照", f"{pit_health['hk_supply_days']} / 60 天", f"最新: {pit_health['latest_hk_date'] or '积累中'}")
        st.progress(hk_prog, text=f"距解锁完整港股供给分位还差 {pit_health['days_to_unlock_hk_supply']} 天")

    logs = pit_health.get("recent_health_logs") or []
    if logs:
        st.markdown("##### 最近管线健康日志")
        st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
    else:
        st.info("⏳ PIT 每日管线刚启动，正在积累第一批快照数据（冷启动期衍生分位为空属正常现象）。")

    check_tk = st.text_input("抽查单票 PIT 快照", value="MRVL")
    if st.button("查询 PIT 快照"):
        with st.spinner(f"正在查询 {check_tk} PIT 历史..."):
            st.json(read_pit_alpha_history(check_tk, live_fallback=True))

render_glossary_and_disclaimer()
