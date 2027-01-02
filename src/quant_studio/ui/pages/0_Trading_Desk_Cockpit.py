"""v4.1.2 开盘交易台驾驶舱（Trading Desk Cockpit）。

按华尔街专业交易员开盘前 5 分钟工作流设计，一屏回答三个核心问题：
1. 今天能动多少钱？（资金曲线三档回撤大灯 + 自动滚动 HWM + 风险预算 + 滞回保护）
2. 我的持仓谁要处理？（表单化持仓持久化 + 6状态持仓机 + 今日动作清单 + 一键可复制执行单 + 同链 RS 审计）
3. 市场有什么被迫交易流与产业链传导？（中文语义美港股产业链传导网络图 + PIT 数据资产健康监控）
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib
from quant_studio.analytics.v3_decision_ledger import backfill_v3_ledger_outcomes, evaluate_v3_calibration
from quant_studio.analytics.v3_execution import generate_v3_order_ticket
from quant_studio.analytics.v4_chain_graph import CHAIN_GRAPH, compute_chain_lead_lag_signals
import quant_studio.analytics.v4_lifecycle as _lc_mod

if getattr(_lc_mod, "_V4_LIFECYCLE_REV", 0) < 4:
    _lc_mod = importlib.reload(_lc_mod)
get_risk_budget = _lc_mod.get_risk_budget
run_position_lifecycle_report = _lc_mod.run_position_lifecycle_report
from quant_studio.config.market_calendar import MarketCalendar
from quant_studio.jobs.sync_v4_pit_snapshots import get_pit_store_health_summary, read_pit_alpha_history
from quant_studio.ui.shared_cache import render_admin_gate, render_glossary_and_disclaimer
from quant_studio.ui.theme import inject_terminal_theme, style_terminal_chart

st.set_page_config(page_title="Trading Desk Cockpit · 开盘交易台驾驶舱", page_icon="🎛️", layout="wide")
inject_terminal_theme()
st.markdown(
    """
    <style>
      .block-container { padding-top: 2.8rem !important; }
      @media (max-width: 768px) {
        div[data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)
is_admin = render_admin_gate(sidebar_key="desk_cockpit_pwd", require_login=True)

CST = timezone(timedelta(hours=8))

DESK_STATE_PATH = Path("data/desk_state.json")

_GAP_SEMANTICS_CN = {
    "BULLISH_CATCH_UP_GAP": "补涨缺口",
    "BEARISH_CONTAGION_GAP": "传染补跌风险",
    "FOLLOWER_OVERSHOT_DOWN": "下游已超跌",
    "FOLLOWER_OVERSHOT_UP": "下游已超涨",
    "SYNCED": "已同步",
    "NEUTRAL": "无显著异动",
}


def _load_desk_state() -> dict[str, Any]:
    default_state = {
        "equity_usd": 2227.0,
        "high_water_mark_usd": 2227.0,
        "available_cash_usd": 1671.0,
        "prev_tier": "NORMAL",
        "base_risk_pct": 1.5,
        "holdings": [
            {
                "ticker": "CBRS",
                "shares": 5.0,
                "entry_price": 120.0,
                "stop_loss": 100.0,
                "entry_date": "2026-12-15",
                "thesis_type": "swing",
            }
        ],
    }
    if DESK_STATE_PATH.exists():
        try:
            saved = json.loads(DESK_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                default_state.update(saved)
        except Exception:
            pass
    return default_state


def _save_desk_state(state: dict[str, Any]) -> None:
    try:
        DESK_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        DESK_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        # 同步写入 paper_portfolio.json，确保 Portfolio Cockpit 与驾驶舱持仓完全一致
        pp_path = Path("data/paper_portfolio.json")
        pp_holdings = [
            {
                "ticker": str(h.get("ticker") or ""),
                "shares": float(h.get("shares") or 0.0),
                "avg_cost": float(h.get("entry_price") or h.get("avg_cost") or 0.0),
            }
            for h in (state.get("holdings") or [])
            if float(h.get("shares") or 0.0) > 0
        ]
        pp_path.write_text(json.dumps({"holdings": pp_holdings}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


desk_state = _load_desk_state()

# ==================== 顶部全局数据新鲜度与 PIT 状态条 ====================
try:
    pit_health = get_pit_store_health_summary()
except Exception:
    pit_health = {
        "estimates_options_days": 0,
        "hk_supply_days": 0,
        "target_maturity_days": 60,
        "days_to_unlock_estimates": 60,
        "days_to_unlock_hk_supply": 60,
        "latest_est_date": None,
        "latest_hk_date": None,
        "recent_health_logs": [],
    }

now_dt = datetime.now(tz=CST)
now_cst = now_dt.strftime("%Y-%m-%d %H:%M CST")
_hk_td = MarketCalendar.is_trading_day(now_dt.date(), "HK")
_us_td = MarketCalendar.is_trading_day(now_dt.date(), "US")
_cal_note = "休市日·上一交易日收盘" if (not _hk_td and not _us_td) else ("港股休市" if not _hk_td else ("美股休市" if not _us_td else "正常交易日"))
st.markdown(
    f"""
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;padding:8px 14px;border-radius:8px;background:rgba(30,41,59,0.55);border:1px solid rgba(148,163,184,0.2);margin-bottom:10px;">
      <div style="font-size:17px;font-weight:700;color:#f8fafc;white-space:nowrap;">🎛️ 开盘交易台驾驶舱 <span style="font-size:12px;font-weight:500;color:#94a3b8;margin-left:6px;">{__import__('quant_studio').MODEL_VERSION}</span></div>
      <div style="font-size:12px;color:#cbd5e1;white-space:nowrap;">🕒 as_of: {now_cst}（{_cal_note}）｜ 来源: Tencent/Yahoo/PIT ｜ PIT 美股 {pit_health['estimates_options_days']}/60天 · 港股 {pit_health['hk_supply_days']}/60天</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==================== 侧边栏：自动滚动 HWM 与账户参数 ====================
with st.sidebar:
    st.markdown("### 💰 账户净值与自动 HWM")
    equity_usd = st.number_input("当前账户总净值 (USD)", min_value=100.0, value=float(desk_state["equity_usd"]), step=50.0)
    avail_cash_usd = st.number_input("可用现金 (USD)", min_value=0.0, value=float(desk_state["available_cash_usd"]), step=50.0)
    avail_cash_hkd = st.number_input("可用现金 (HKD · 双币种合并)", min_value=0.0, value=float(desk_state.get("available_cash_hkd", 0.0)), step=500.0)
    hkd_per_usd = st.number_input("港币汇率 (HKD/USD)", min_value=7.50, max_value=8.10, value=float(desk_state.get("hkd_per_usd", 7.78)), step=0.01)
    max_chain_pct = st.slider("单产业链总仓位硬上限 (%)", 15, 50, int(desk_state.get("max_chain_weight_pct", 30)), 5)
    # 自动滚动维护历史最高净值 HWM（防止手填错误导致回撤失真）
    auto_hwm = max(float(desk_state.get("high_water_mark_usd") or equity_usd), equity_usd)
    manual_hwm_override = st.checkbox("手动校准历史最高净值 (HWM)", value=False)
    if manual_hwm_override:
        hwm_usd = st.number_input("校准 HWM (USD)", min_value=100.0, value=auto_hwm, step=50.0)
    else:
        hwm_usd = auto_hwm
        st.caption(f"自动滚动 HWM：`${hwm_usd:,.2f}`")

    prev_tier = st.selectbox(
        "上一交易日回撤档位（滞回保护）",
        ["NORMAL", "CAUTION", "LOCKDOWN"],
        index=["NORMAL", "CAUTION", "LOCKDOWN"].index(desk_state.get("prev_tier", "NORMAL")),
    )
    base_risk_pct = st.slider("单笔基础 1R 风险上限 (%)", 0.5, 3.0, float(desk_state.get("base_risk_pct", 1.5)), 0.25)

# ==================== 提前评估持仓状态机 + 账目硬校验（现金 + 持仓市值 ≡ 净值） ====================
if "v4_desk_report" not in st.session_state or st.session_state.get("v4_desk_rev") != 4:
    try:
        st.session_state["v4_desk_report"] = run_position_lifecycle_report(
            desk_state.get("holdings") or [],
            total_equity_usd=equity_usd,
            high_water_mark_usd=hwm_usd,
            available_cash_usd=avail_cash_usd,
            available_cash_hkd=avail_cash_hkd,
            max_chain_weight_pct=float(max_chain_pct),
            prev_drawdown_tier=prev_tier,
            hkd_per_usd=hkd_per_usd,
        )
        st.session_state["v4_desk_rev"] = 4
    except Exception:
        pass

_top_rep = st.session_state.get("v4_desk_report") or {}
_acct_rec = _top_rep.get("account_reconciliation") or {}
_acct_consistent = bool(_acct_rec.get("consistent", True))

# ==================== 第一区：紧凑无截断 KPI 卡（安静时中性，出事时高亮） ====================
rb = (_top_rep.get("risk_budget") if isinstance(_top_rep.get("risk_budget"), dict) else None) or get_risk_budget(
    equity_usd=equity_usd,
    high_water_mark_usd=hwm_usd,
    base_risk_per_trade_pct=base_risk_pct,
    prev_tier=prev_tier,
)
tier_border = "#ef4444" if not _acct_consistent else {"NORMAL": "rgba(148,163,184,0.28)", "CAUTION": "#f59e0b", "LOCKDOWN": "#ef4444"}.get(rb["tier"], "rgba(148,163,184,0.28)")
tier_accent = "#f87171" if not _acct_consistent else {"NORMAL": "#e2e8f0", "CAUTION": "#fbbf24", "LOCKDOWN": "#f87171"}.get(rb["tier"], "#e2e8f0")
perm_cn = {
    "ALLOWED": "允许新开仓",
    "WATCH_ONLY": "仅管旧仓",
    "FORBIDDEN": "禁止新开仓",
    "RECONCILIATION_BLOCKED": "账目不一致·停仓位建议",
}.get(rb["new_probe_permission"], rb["new_probe_permission"])

def _kpi_card(label: str, value: str, sub: str, border: str = "rgba(148,163,184,0.22)", val_color: str = "#f8fafc") -> str:
    return f"""
    <div style="padding:10px 12px;border-radius:8px;background:rgba(15,23,42,0.6);border:1px solid {border};">
      <div style="font-size:12px;color:#94a3b8;margin-bottom:4px;white-space:nowrap;">{label}</div>
      <div style="font-size:20px;font-weight:700;color:{val_color};line-height:1.2;word-break:keep-all;">{value}</div>
      <div style="font-size:12px;color:#cbd5e1;margin-top:4px;white-space:nowrap;">{sub}</div>
    </div>
    """

c1, c2, c3, c4 = st.columns(4)
c1.markdown(_kpi_card("组合回撤档位", rb["tier"], f"回撤 {rb['drawdown_pct']:+.2f}%", border=tier_border, val_color=tier_accent), unsafe_allow_html=True)
c2.markdown(_kpi_card("新开仓许可", perm_cn, f"{rb['new_probe_permission']} · {rb['risk_multiplier']:.1f}×", border=tier_border, val_color=tier_accent), unsafe_allow_html=True)
c3.markdown(_kpi_card("单笔最大亏损", f"${rb['max_single_trade_loss_usd']:,.2f}", f"有效 1R = {rb['effective_risk_per_trade_pct']:.2f}%"), unsafe_allow_html=True)
c4.markdown(_kpi_card("滞回恢复线", f"{rb['recovery_threshold_pct']:.1f}%", f"自动 HWM ${hwm_usd:,.0f}"), unsafe_allow_html=True)

if not _acct_consistent:
    _mv = float(_acct_rec.get("holdings_market_value_usd") or 0.0)
    _imp = float(_acct_rec.get("implied_equity_usd") or 0.0)
    _disc = float(_acct_rec.get("discrepancy_usd") or 0.0)
    st.error(
        f"🚨 **账户账目硬校验未通过（Fail-Closed 拦截新开仓位建议）**："
        f"当前净值 `${equity_usd:,.2f}` ≠ 现金 `${avail_cash_usd:,.2f}` + 持仓市值 `${_mv:,.2f}`（合计 `${_imp:,.2f}`，差额 `${_disc:+,.2f}`）。"
        "请先核对券商真实余额，在左侧栏更正净值或现金后点击「保存并刷新状态机」解锁新开仓建议。"
    )
elif rb["tier"] == "LOCKDOWN":
    st.error(f"🚨 {rb['guidance']}")
elif rb["tier"] == "CAUTION":
    st.warning(f"⚠️ {rb['guidance']}")
else:
    st.caption(f"规则状态：{rb['guidance']}")

# ==================== P1-4 置顶红色止损/强制离场动作卡（永不埋在 Tab 里） ====================
_urgent_exits = [
    a for a in (_top_rep.get("action_queue") or [])
    if str(a.get("action", "")).upper() in ("EXIT", "STOP_LOSS", "TRIM")
]
if _urgent_exits:
    _pos_map = {str(p.get("ticker", "")): p for p in (_top_rep.get("positions") or [])}
    _card_items = []
    for _a in _urgent_exits:
        _tk = str(_a.get("ticker", ""))
        _p = _pos_map.get(_tk) or {}
        _px = _p.get("current_price", "N/A")
        _cost = _p.get("entry_price", "N/A")
        _rm = _p.get("r_multiple", "N/A")
        _card_items.append(
            f'<div style="padding:8px 10px;border-radius:6px;background:rgba(127,29,29,0.45);border:1px solid rgba(248,113,113,0.45);margin-top:6px;">'
            f'<span style="font-weight:700;color:#FCA5A5;">🔴 [{_a.get("action")}] {_tk} · {_a.get("name", "")}</span> '
            f'<span class="qs-mono" style="font-size:12px;color:#FECACA;">（规则 {_a.get("rule_id")} ｜ 现价 {_px} vs 成本 {_cost} ｜ 浮动 {_rm}R ｜ 建议股数 {_a.get("suggested_shares")}）</span>'
            f'<div style="font-size:12px;color:#FEE2E2;margin-top:3px;">{_a.get("reason", "")}</div>'
            f'</div>'
        )
    st.markdown(
        f"""
        <div style="padding:12px 16px;border-radius:10px;background:rgba(153,27,27,0.28);border:1px solid #EF4444;border-left:5px solid #EF4444;margin:10px 0 12px 0;">
          <div style="font-size:14px;font-weight:700;color:#FCA5A5;">🚨 持仓硬止损 / 强制处理触发（共 {len(_urgent_exits)} 只 · 请优先处理）</div>
          {"".join(_card_items)}
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==================== 主功能标签页 ====================
tab_desk, tab_chain, tab_pit = st.tabs([
    "🎯 持仓状态机 & 今日动作清单",
    "🕸️ 美港股产业链传导图谱",
    "📦 PIT 数据资产健康监控",
])

with tab_desk:
    try:
        hdr_c1, hdr_c2 = st.columns([3, 1])
        is_demo = not DESK_STATE_PATH.exists()
        hdr_c1.markdown(
            "#### 📝 持仓维护（表单编辑 + 自动持久化）" + ("  `当前为示例持仓，修改后点击右侧保存`" if is_demo else "")
        )
        run_btn = hdr_c2.button("🔄 保存并刷新状态机", type="primary", use_container_width=True)
        holdings_df_init = pd.DataFrame(desk_state.get("holdings") or [])
        for col, default_v in [
            ("ticker", ""),
            ("shares", 0.0),
            ("entry_price", 0.0),
            ("stop_loss", 0.0),
            ("entry_date", datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")),
            ("thesis_type", "swing"),
        ]:
            if col not in holdings_df_init.columns:
                holdings_df_init[col] = default_v

        edited_df = st.data_editor(
            holdings_df_init[["ticker", "shares", "entry_price", "stop_loss", "entry_date", "thesis_type"]],
            num_rows="dynamic",
            use_container_width=True,
            key="desk_holdings_editor",
            column_config={
                "ticker": st.column_config.TextColumn("代码", help="如 CBRS / NVDA / 06166.HK"),
                "shares": st.column_config.NumberColumn("股数", min_value=0.0, step=0.01, format="%.4f"),
                "entry_price": st.column_config.NumberColumn("成本价", min_value=0.0, step=0.01, format="%.2f"),
                "stop_loss": st.column_config.NumberColumn("止损价", min_value=0.0, step=0.01, format="%.2f"),
                "entry_date": st.column_config.TextColumn("建仓日期", help="YYYY-MM-DD"),
                "thesis_type": st.column_config.SelectboxColumn("论点类型", options=["swing", "event", "trend"]),
            },
        )

        parsed_holdings = [
            {
                "ticker": str(row["ticker"]).strip(),
                "shares": float(row["shares"] or 0.0),
                "entry_price": float(row["entry_price"] or 0.0),
                "stop_loss": float(row["stop_loss"] or 0.0),
                "entry_date": str(row["entry_date"] or "").strip(),
                "thesis_type": str(row["thesis_type"] or "swing").strip(),
            }
            for _, row in edited_df.iterrows()
            if str(row.get("ticker") or "").strip()
        ]

        with st.expander("⚙️ 高级：JSON 批量导入（可选）", expanded=False):
            raw_json_in = st.text_area("粘贴持仓 JSON 数组", value=json.dumps(parsed_holdings, ensure_ascii=False, indent=2), height=140)
            if st.button("覆盖导入 JSON"):
                try:
                    parsed_holdings = json.loads(raw_json_in)
                    st.success("JSON 解析成功，点击下方刷新生效。")
                except Exception as exc:
                    st.error(f"JSON 格式错误：{exc}")

        if run_btn:
            _save_desk_state({
                "equity_usd": equity_usd,
                "high_water_mark_usd": hwm_usd,
                "available_cash_usd": avail_cash_usd,
                "available_cash_hkd": avail_cash_hkd,
                "hkd_per_usd": hkd_per_usd,
                "max_chain_weight_pct": float(max_chain_pct),
                "prev_tier": rb["tier"],
                "base_risk_pct": base_risk_pct,
                "holdings": parsed_holdings,
            })

        if run_btn or "v4_desk_report" not in st.session_state:
            with st.spinner("正在拉取行情、ATR、20日 RS 与 7日事件红线..."):
                st.session_state["v4_desk_report"] = run_position_lifecycle_report(
                    parsed_holdings,
                    total_equity_usd=equity_usd,
                    high_water_mark_usd=hwm_usd,
                    available_cash_usd=avail_cash_usd,
                    available_cash_hkd=avail_cash_hkd,
                    max_chain_weight_pct=float(max_chain_pct),
                    prev_drawdown_tier=prev_tier,
                    hkd_per_usd=hkd_per_usd,
                )
                st.session_state["v4_desk_rev"] = 4
            if run_btn:
                st.rerun()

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
                    if a_col2.button("一键生成执行单", key=f"ticket_btn_{idx}_{act['ticker']}"):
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
                with st.expander(f"🧾 一键执行单：{tk.get('ticker')} · {tk.get('direction')}", expanded=True):
                    order_summary = (
                        f"标的: {tk.get('ticker')} ({tk.get('name')})\n"
                        f"方向: {tk.get('direction')} | 可执行: {tk.get('executable')}\n"
                        f"建议股数: {tk.get('shares')} | 限价参考: {tk.get('limit_price')} | 止损: {tk.get('stop_loss')} | TP1: {tk.get('tp1')}\n"
                        f"往返成本: {tk.get('round_trip_cost_pct')}% | TP1空间: {tk.get('tp1_upside_pct')}%\n"
                        f"拦截原因: {tk.get('no_trade_reasons')}"
                    )
                    st.code(order_summary, language="text")

            st.markdown("#### 🃏 持仓 6 状态机一览")
            positions = rep.get("positions") or []
            if positions:
                rows = [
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
                    for p in positions
                ]
                from quant_studio.ui.theme import render_split_market_dataframe

                render_split_market_dataframe(pd.DataFrame(rows), ticker_col="代码", show_empty_markets=True)

            rs_audit = rep.get("same_chain_rs_audit") or []
            if rs_audit:
                st.markdown("#### 🔁 同链 20 日 RS 换强去弱审计")
                st.dataframe(pd.DataFrame(rs_audit), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"持仓状态机模块暂不可用（已隔离降级，不影响其他模块）：{exc}")

with tab_chain:
    try:
        chain_sel = st.selectbox("选择产业链", ["ALL"] + list(CHAIN_GRAPH.keys()), index=0)
        force_live = st.checkbox("跳过预计算缓存强制实时拉取", value=False)
        if st.button("🕸️ 刷新美港股产业链传导图", type="primary") or "v4_chain_res" not in st.session_state:
            with st.spinner("正在加载产业链传导信号..."):
                st.session_state["v4_chain_res"] = compute_chain_lead_lag_signals(
                    chain_id=chain_sel,
                    use_precomputed_cache=(not force_live),
                )

        cres = st.session_state.get("v4_chain_res") or {}
        st.caption(cres.get("gap_formula_note", ""))
        sigs = cres.get("all_signals") or []
        if sigs:
            leaders = list(dict.fromkeys(s["leader"] for s in sigs))
            followers = list(dict.fromkeys(s["follower"] for s in sigs))
            overlap_nodes = set(leaders) & set(followers)
            pos_l = {tk: (0.0, -i) for i, tk in enumerate(leaders)}
            pos_f = {tk: (2.4, -i * (len(leaders) / max(len(followers), 1))) for i, tk in enumerate(followers)}

            def _ret_color(ret_val: float) -> str:
                if ret_val >= 5.0:
                    return "#16a34a"
                if ret_val >= 1.0:
                    return "#4ade80"
                if ret_val <= -5.0:
                    return "#dc2626"
                if ret_val <= -1.0:
                    return "#f87171"
                return "#94a3b8"

            fig = go.Figure()
            for s in sigs:
                x0, y0 = pos_l[s["leader"]]
                x1, y1 = pos_f[s["follower"]]
                is_act = s["signal_type"] in {"CONTAGION_RISK", "CATCH_UP_LONG"}
                edge_color = (
                    "#ef4444" if s["signal_type"] == "CONTAGION_RISK"
                    else "#22c55e" if s["signal_type"] == "CATCH_UP_LONG"
                    else "rgba(148,163,184,0.22)"
                )
                sem_cn = _GAP_SEMANTICS_CN.get(s.get("gap_semantics", ""), s.get("gap_semantics", ""))
                fig.add_trace(
                    go.Scatter(
                        x=[x0, x1],
                        y=[y0, y1],
                        mode="lines",
                        line=dict(color=edge_color, width=3.0 if is_act else 1.0),
                        hoverinfo="text",
                        text=f"{s['leader']} → {s['follower']}<br>缺口: {s['propagation_gap_pct']:+.1f}% ({sem_cn})<br>{s['action_hint']}",
                        showlegend=False,
                    )
                )

            l_ret_map = {s["leader"]: (s["leader_ret_pct"], s["leader_zscore"], s.get("leader_name", s["leader"])) for s in sigs}
            f_ret_map = {s["follower"]: (s["follower_ret_pct"], _GAP_SEMANTICS_CN.get(s.get("gap_semantics", ""), ""), s.get("follower_name", s["follower"])) for s in sigs}
            def _fmt_node_label(code: str, cn: str) -> str:
                c_clean = (cn or "").strip()
                if not c_clean or c_clean.upper() == code.upper():
                    return code
                return f"{code} {c_clean}"

            fig.add_trace(
                go.Scatter(
                    x=[pos_l[k][0] for k in leaders],
                    y=[pos_l[k][1] for k in leaders],
                    mode="markers+text",
                    text=[f"{_fmt_node_label(k, l_ret_map[k][2])}{'*' if k in overlap_nodes else ''} {l_ret_map[k][0]:+.1f}%" for k in leaders],
                    textposition="middle left",
                    textfont=dict(size=11, color="#e2e8f0"),
                    marker=dict(
                        size=16,
                        color=[_ret_color(l_ret_map[k][0]) for k in leaders],
                        line=dict(width=1.5, color="#f8fafc"),
                    ),
                    hovertext=[f"龙头 {k} ({l_ret_map[k][2]})<br>5日涨跌: {l_ret_map[k][0]:+.1f}% | Z={l_ret_map[k][1]:+.2f}" for k in leaders],
                    hoverinfo="text",
                    name="左列：龙头（绿涨/红跌/灰平）",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[pos_f[k][0] for k in followers],
                    y=[pos_f[k][1] for k in followers],
                    mode="markers+text",
                    text=[
                        f"{_fmt_node_label(k, f_ret_map[k][2])}{'*' if k in overlap_nodes else ''} {f_ret_map[k][0]:+.1f}%"
                        + (f" [{f_ret_map[k][1]}]" if f_ret_map[k][1] not in {"", "无显著异动"} else "")
                        for k in followers
                    ],
                    textposition="middle right",
                    textfont=dict(size=11, color="#e2e8f0"),
                    marker=dict(
                        size=14,
                        symbol="diamond",
                        color=[_ret_color(f_ret_map[k][0]) for k in followers],
                        line=dict(width=1.2, color="#cbd5e1"),
                    ),
                    hovertext=[f"跟随 {k} ({f_ret_map[k][2]})<br>5日涨跌: {f_ret_map[k][0]:+.1f}% | 语义: {f_ret_map[k][1]}" for k in followers],
                    hoverinfo="text",
                    name="右列：跟随（*跨链节点；粗绿补涨/粗红传染）",
                )
            )
            fig = style_terminal_chart(fig)
            fig.update_layout(
                title=dict(text="美港股产业链领先—滞后传导网络", y=0.97, x=0.01, xanchor="left"),
                xaxis=dict(visible=False, range=[-2.8, 5.8]),
                yaxis=dict(visible=False),
                legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="left", x=0.0, font=dict(size=11)),
                margin=dict(t=58, b=82, l=16, r=16),
                height=580,
            )
            st.plotly_chart(fig, use_container_width=True)

            act_sigs = cres.get("actionable_signals") or []
            if act_sigs:
                st.markdown("##### 🚨 今日显著传导信号（Actionable）")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "产业链": s["chain_id"],
                                "龙头": f"{s['leader']} ({s['leader_ret_pct']:+.1f}%, Z={s['leader_zscore']:+.1f})",
                                "跟随": f"{s['follower']} ({s['follower_ret_pct']:+.1f}%)",
                                "缺口(%)": s["propagation_gap_pct"],
                                "中文语义": _GAP_SEMANTICS_CN.get(s.get("gap_semantics", ""), s.get("gap_semantics", "")),
                                "提示": s["action_hint"],
                            }
                            for s in act_sigs
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("✅ 今日无显著传导信号（全部传导边处于常态或已同步定价）。")

            with st.expander(f"展开全部 {len(sigs)} 条传导边明细", expanded=False):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "产业链": s["chain_id"],
                                "龙头": f"{s['leader']} {s.get('leader_name', '')} ({s['leader_ret_pct']:+.1f}%, Z={s['leader_zscore']:+.1f})",
                                "跟随": f"{s['follower']} {s.get('follower_name', '')} ({s['follower_ret_pct']:+.1f}%)",
                                "缺口(%)": s["propagation_gap_pct"],
                                "中文语义": _GAP_SEMANTICS_CN.get(s.get("gap_semantics", ""), s.get("gap_semantics", "")),
                                "信号": s["signal_type"],
                            }
                            for s in sigs
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
    except Exception as exc:
        st.error(f"产业链传导图模块暂不可用（已隔离降级）：{exc}")

with tab_pit:
    try:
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
            st.info("⏳ PIT 每日管线已启动，正在积累第一批快照数据（冷启动期衍生分位为空属正常现象）。")

        st.divider()
        st.markdown("#### 🎯 决策台账 5/20 日真实收益自动回填 & 30 样本校准闭环")
        _cal_now = evaluate_v3_calibration(min_samples=30)
        _m5 = int(_cal_now.get("matured_5d") or 0)
        _m20 = int(_cal_now.get("matured_20d") or 0)
        _tot_d = int(_cal_now.get("total_decisions") or 0)
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("台账累计决策", f"{_tot_d} 笔", f"满 5 日可验 {_m5} / 30 笔")
        cc2.metric("满 20 日可验样本", f"{_m20} 笔", str(_cal_now.get("calibration_status", "")))
        _brier = (_cal_now.get("forecast_calibration") or {}).get("brier_score")
        cc3.metric("P_win 校准 Brier 分", f"{_brier:.4f}" if isinstance(_brier, (int, float)) else "待满样本", "越接近 0 越准（<0.25 优于抛硬币）")
        st.progress(min(1.0, _m5 / 30.0), text=f"样本校准进度：{_m5}/30 笔（满 30 笔自动落盘 data/calibration_report_v3.json）")
        if st.button("🔄 立即回填 5/20 日真实收益 & 刷新校准报告", key="btn_backfill_v3_ledger"):
            with st.spinner("正在拉取历史收盘价并回填 1/5/20 日真实收益、MFE/MAE 与先触止盈/止损..."):
                _bf = backfill_v3_ledger_outcomes(auto_calibrate_min_samples=30)
            st.success(
                f"回填完成：更新 `{_bf['updated_rows']}` 条记录 ｜ 状态 `{_bf['status']}`"
                + (f" ｜ 已自动生成 `{_bf['report_path']}`" if _bf.get("auto_report_generated") else "")
            )

        check_tk = st.text_input("抽查单票 PIT 快照 & Day-1 无前视波动/换手分位", value="MRVL")
        if st.button("查询 PIT 与 Day-1 衍生信号"):
            with st.spinner(f"正在查询 {check_tk} PIT 历史与 1 年无前视波动/换手分位..."):
                pit_res = read_pit_alpha_history(check_tk, live_fallback=True)
                bs = (pit_res.get("derived_signals") or {}).get("day1_bootstrap_signals") or {}
                if bs:
                    bc1, bc2, bc3 = st.columns(3)
                    bc1.metric("20日年化已实现波动率", f"{bs.get('rv_20d_ann_pct', 'N/A')}%", f"1年分位 {bs.get('rv_20d_percentile_1y', 'N/A')}%")
                    bc2.metric("波动率状态", str(bs.get("vol_regime", "N/A")), f"IV/RV={bs.get('iv_vs_rv_ratio', 'N/A')}")
                    bc3.metric("60日成交/换手压力分位", f"{bs.get('turnover_stress_percentile_60d', 'N/A')}%", f"PIT 积累 {pit_res.get('history_days', 0)}/60 天")
                st.json(pit_res)
    except Exception as exc:
        st.error(f"PIT 数据资产模块暂不可用（已隔离降级）：{exc}")

render_glossary_and_disclaimer()
