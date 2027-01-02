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
import quant_studio.ui.shared_cache as _sc_mod

if getattr(_sc_mod, "_SHARED_CACHE_REV", 0) < 3:
    _sc_mod = importlib.reload(_sc_mod)
cached_geo_report = _sc_mod.cached_geo_report
cached_hmm_regime = _sc_mod.cached_hmm_regime
cached_market_regime = _sc_mod.cached_market_regime
render_admin_gate = _sc_mod.render_admin_gate
render_glossary_and_disclaimer = _sc_mod.render_glossary_and_disclaimer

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

st.set_page_config(page_title="Quant Studio Pro · 美港股投研主页", page_icon="◆", layout="wide")
inject_terminal_theme()

# 强门禁校验：未通过口令直接拦截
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


# ==================== 毫秒级直读云端快照（零阻塞、零专业术语压迫感） ====================
inst_snap = load_json_snapshot("institutional_snapshot.json") or {}
rev_snap = load_json_snapshot("daily_market_review.json") or {}
radar_snap = load_json_snapshot("geo_macro_radar.json") or {}
rd = ForwardPaperTracker().evaluate_readiness()

cm = inst_snap.get("combined_metrics") or {}
bm = inst_snap.get("combined_benchmark_metrics") or {}
tw = inst_snap.get("combined_target_weights_pct") or {}
breadth = rev_snap.get("breadth") or {}
up_ratio = float(breadth.get("breadth_pct", breadth.get("up_ratio_pct", 50.0))) if breadth else 50.0
updated_at = rev_snap.get("generated_at_utc") or inst_snap.get("generated_at_utc") or "自动同步中"

# 用大白话翻译市场天气与建议总仓位
if up_ratio >= 58.0:
    weather_tag = "偏暖 · 可分批买"
    weather_headline = "大盘环境偏暖：可以按计划分批买，总仓位建议控制在 70% ~ 80% 以内"
    weather_color = "#10B981"
    weather_bg = "rgba(16, 185, 129, 0.10)"
    badge_lvl = "green"
elif up_ratio >= 40.0:
    weather_tag = "震荡 · 别追高"
    weather_headline = "大盘震荡分化：只低吸不追高，总仓位建议控制在 50% ~ 60% 以内"
    weather_color = "#F59E0B"
    weather_bg = "rgba(245, 158, 11, 0.10)"
    badge_lvl = "amber"
else:
    weather_tag = "偏冷 · 多看少动"
    weather_headline = "大盘偏弱防守：管住手保本金，少开新仓，总仓位建议压在 30% ~ 40% 以内"
    weather_color = "#F43F5E"
    weather_bg = "rgba(244, 63, 94, 0.10)"
    badge_lvl = "red"

render_page_header(
    title="美港股智能投研主页 · Quant Studio",
    subtitle=f"盘中行情与快讯每 60 秒自动直拉 · 10 秒看懂今天能不能买、核心异动与精选清单",
    badge_text=f"今日天气：{weather_tag}",
    badge_level=badge_lvl,
)

# 交易时段与休市 / 半日市明确告知条
from datetime import datetime as _dt, timedelta as _td
from zoneinfo import ZoneInfo as _ZI

_now_hk = _dt.now(_ZI("Asia/Hong_Kong"))
_today_hk = _now_hk.date()
_tmr_hk = _today_hk + _td(days=1)
_closure_notes: list[str] = []
if not MarketCalendar.is_trading_day(_today_hk, "HK"):
    _closure_notes.append(f"今日（{_today_hk.strftime('%m-%d')}）港股全天休市")
elif MarketCalendar.is_half_day(_today_hk, "HK"):
    _closure_notes.append(f"今日（{_today_hk.strftime('%m-%d')}）港股半日市（仅上午 09:30–12:00 交易，下午休市）")
if not MarketCalendar.is_trading_day(_today_hk, "US"):
    _closure_notes.append(f"今日（{_today_hk.strftime('%m-%d')}）美股全天休市")

_tmr_closed = []
if not MarketCalendar.is_trading_day(_tmr_hk, "HK") and _tmr_hk.weekday() < 5:
    _tmr_closed.append("港股")
if not MarketCalendar.is_trading_day(_tmr_hk, "US") and _tmr_hk.weekday() < 5:
    _tmr_closed.append("美股")
if _tmr_closed:
    _closure_notes.append(f"明日（{_tmr_hk.strftime('%m-%d')}）{'、'.join(_tmr_closed)}法定节假日全天休市")

_sess_banner = MarketCalendar.format_dual_session_banner()
if _closure_notes:
    st.warning(f"**📅 休市 / 半日市告知**：{' ｜ '.join(_closure_notes)}  \n当前时段：{_sess_banner}")
else:
    st.caption(f"📅 交易时段：{_sess_banner}")

# 置顶 Tier-0 重大异动实时播报条（原油/黄金/期指共振 + 南向百亿资金 + 高危黑天鹅，0 延迟第一时间提醒）
_top_ca = _cached_cross_asset_pulse() if "_cached_cross_asset_pulse" in globals() else {}
_top_sb = None
try:
    import quant_studio.data.cn_free_feeds as _cn_top
    if hasattr(_cn_top, "fetch_cross_asset_pulse"):
        _top_ca = _cn_top.fetch_cross_asset_pulse(timeout=4)
    if hasattr(_cn_top, "fetch_hk_southbound_flow"):
        _top_sb = _cn_top.fetch_hk_southbound_flow(timeout=4)
except Exception:
    pass

_urgent_msgs: list[str] = list(_top_ca.get("resonance_alerts") or [])
if _top_sb and abs(float(_top_sb.get("total_net_buy_yi", 0.0))) >= 80.0:
    _v = float(_top_sb["total_net_buy_yi"])
    _urgent_msgs.append(f"港股通南向资金今日{'大幅净流入' if _v > 0 else '大幅净流出'} {_v:+.2f} 亿元")
if _urgent_msgs:
    st.error("**🚨 实时核心异动提醒（最影响当前走势）**：" + "  ｜  ".join(_urgent_msgs))

@st.cache_data(ttl=60, show_spinner=False)
def _cached_live_vix() -> dict | None:
    try:
        import quant_studio.data.cn_free_feeds as _cn_mod

        if not hasattr(_cn_mod, "fetch_live_vix_analysis"):
            _cn_mod = importlib.reload(_cn_mod)
        return _cn_mod.fetch_live_vix_analysis()
    except Exception:
        return None


# ==================== 第一屏：今天大盘能买吗？ ====================
vix_live = _cached_live_vix()
summary_line = rev_snap.get("one_line_summary") or "当前市场数据已同步，可先查看下方三大指数涨跌与精选关注清单。"
vix_line_html = ""
if vix_live:
    vix_line_html = (
        f'<div style="font-size:0.84rem;color:#E2E8F0;margin-top:8px;padding-top:8px;'
        f'border-top:1px solid rgba(148,163,184,0.16);">'
        f'<b>VIX 恐慌指数 {vix_live["vix"]:.2f}（{vix_live["chg_pct"]:+.2f}% · {vix_live["zone"]}）</b>：{vix_live["advice"]}'
        f'</div>'
    )
st.markdown(
    f"""
    <div style="background:{weather_bg};border:1px solid {weather_color}55;border-left:4px solid {weather_color};
                border-radius:12px;padding:16px 20px;margin-bottom:16px;">
        <div style="font-size:0.74rem;font-weight:700;color:{weather_color};letter-spacing:0.8px;text-transform:uppercase;">
            TODAY'S ACTION · 今天大盘能不能买？
        </div>
        <div style="font-size:1.15rem;font-weight:700;color:#F8FAFC;margin-top:5px;">
            {weather_headline}
        </div>
        <div style="font-size:0.88rem;color:#CBD5E1;margin-top:6px;line-height:1.55;">
            {summary_line}
        </div>
        {vix_line_html}
    </div>
    """,
    unsafe_allow_html=True,
)

@st.cache_data(ttl=60, show_spinner=False)
def _cached_hk_southbound() -> dict | None:
    try:
        import quant_studio.data.cn_free_feeds as _cn_mod

        if not hasattr(_cn_mod, "fetch_hk_southbound_flow"):
            _cn_mod = importlib.reload(_cn_mod)
        return _cn_mod.fetch_hk_southbound_flow(timeout=4)
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def _cached_sina_indices() -> list[dict]:
    try:
        import quant_studio.data.cn_free_feeds as _cn_mod

        if not hasattr(_cn_mod, "fetch_sina_live_indices"):
            _cn_mod = importlib.reload(_cn_mod)
        return _cn_mod.fetch_sina_live_indices(timeout=4)
    except Exception:
        return []


@st.cache_data(ttl=60, show_spinner=False)
def _cached_cross_asset_pulse() -> dict:
    try:
        import quant_studio.data.cn_free_feeds as _cn_mod

        if not hasattr(_cn_mod, "fetch_cross_asset_pulse"):
            _cn_mod = importlib.reload(_cn_mod)
        return _cn_mod.fetch_cross_asset_pulse(timeout=4)
    except Exception:
        return {}


# 三大宽基指数（优先新浪秒级实时，离线回退快照）+ VIX恐慌指数 + 港股通南向资金实时净流入一眼看懂
idx_items = _cached_sina_indices() or (rev_snap.get("indices") or [])
sb_flow = _cached_hk_southbound()
if idx_items:
    def _home_kpi(title: str, val: str, sub: str, sub_color: str = "#94A3B8") -> str:
        return (
            f'<div style="background:rgba(15,23,42,0.78);border:1px solid rgba(148,163,184,0.18);'
            f'border-radius:10px;padding:10px 12px;min-width:0;">'
            f'<div style="font-size:0.74rem;color:#94A3B8;line-height:1.3;">{title}</div>'
            f'<div class="qs-mono" style="font-size:1.18rem;font-weight:700;color:#F8FAFC;margin-top:4px;line-height:1.2;">{val}</div>'
            f'<div class="qs-mono" style="font-size:0.74rem;font-weight:600;color:{sub_color};margin-top:4px;line-height:1.3;">{sub}</div>'
            f'</div>'
        )

    kpi_cards: list[str] = []
    for item in idx_items:
        chg = float(item.get("chg_1d_pct", 0.0))
        tag = "新浪实时" if item.get("source") == "sina_live" else "最近收盘"
        c_col = "#34D399" if chg > 0 else ("#FB7185" if chg < 0 else "#94A3B8")
        kpi_cards.append(
            _home_kpi(item.get("name", item.get("ticker", "")), f"{item.get('last_price', 0):,.2f}", f"{tag} {chg:+.2f}%", c_col)
        )
    if vix_live:
        v_chg = float(vix_live["chg_pct"])
        v_col = "#FB7185" if v_chg > 0 else "#34D399"
        kpi_cards.append(
            _home_kpi("VIX 恐慌指数", f"{vix_live['vix']:.2f}", f"{v_chg:+.2f}% · {vix_live['zone'].split('（')[0]}", v_col)
        )
    if sb_flow:
        sb_v = float(sb_flow["total_net_buy_yi"])
        sb_col = "#34D399" if sb_v >= 0 else "#FB7185"
        kpi_cards.append(
            _home_kpi(
                "港股通南向净流入",
                f"{sb_v:+.2f} 亿",
                f"沪 {sb_flow['sh2hk_net_buy_yi']:+.1f}亿 / 深 {sb_flow['sz2hk_net_buy_yi']:+.1f}亿",
                sb_col,
            )
        )
    kpi_cards.append(
        _home_kpi("核心股上涨比例", f"{up_ratio:.0f}%", "超过 55% 才算偏强", "#34D399" if up_ratio >= 55 else "#94A3B8")
    )
    st.markdown(
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:8px 0 10px 0;">'
        + "".join(kpi_cards)
        + "</div>",
        unsafe_allow_html=True,
    )

# 全球跨资产秒级领先指标条（汇率 · 美股盘前期货 · 港股夜期 · 黄金原油，每 60 秒自动更新）
ca_pulse = _cached_cross_asset_pulse()
ca_items = ca_pulse.get("items") or {}
if ca_items:
    order_keys = ["fx_susdcnh", "DINIW", "hf_NQ", "hf_ES", "hf_HSI", "hf_CHA50CFD", "hf_GC", "hf_CL"]
    cells = []
    for k in order_keys:
        it = ca_items.get(k)
        if not it:
            continue
        chg = float(it.get("chg_pct", 0.0))
        c_col = "#34D399" if chg > 0 else ("#FB7185" if chg < 0 else "#94A3B8")
        cells.append(
            f'<div style="background:rgba(15,23,42,0.72);border:1px solid rgba(148,163,184,0.12);'
            f'border-radius:8px;padding:8px 10px;min-width:0;">'
            f'<div style="font-size:0.70rem;color:#94A3B8;">{it["name"]}</div>'
            f'<div class="qs-mono" style="font-size:0.94rem;font-weight:700;color:#F8FAFC;margin-top:2px;">{it["price"]}</div>'
            f'<div class="qs-mono" style="font-size:0.74rem;font-weight:600;color:{c_col};">{chg:+.2f}%</div>'
            f'</div>'
        )
    if cells:
        st.markdown(
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:8px;margin:10px 0 6px 0;">'
            + "".join(cells)
            + "</div>",
            unsafe_allow_html=True,
        )
    for ca_alert in ca_pulse.get("resonance_alerts") or []:
        st.warning(ca_alert)

# ==================== 第二屏：我想做什么？直接点按钮直达 ====================
render_section_title("", "你想做什么？直接点下面进入", "QUICK START")

q1, q2, q3, q4 = st.columns(4)
with q1:
    st.markdown(
        '<div class="qs-nav-card" style="border-color:rgba(56,189,248,0.40);margin-bottom:8px;">'
        '<h4>1. 查一只股票能不能买</h4>'
        '<p>输入股票代码和本金，直接告诉你<b>能不能买、买几股、最多亏多少、什么价卖出</b>，还能批量查你手里的持仓。</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.page_link("pages/4_Institutional_Alpha_Lab.py", label="去查股算仓 / 持仓巡检 →", width="stretch")

with q2:
    st.markdown(
        '<div class="qs-nav-card" style="margin-bottom:8px;">'
        '<h4>2. 看今天收盘复盘</h4>'
        '<p>30 秒看懂今天美港股<b>谁涨谁跌、资金在炒哪个板块、明天重点盯什么</b>，不用自己翻几十条新闻。</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.page_link("pages/5_Daily_Market_Review.py", label="去看每日收盘复盘 →", width="stretch")

with q3:
    st.markdown(
        '<div class="qs-nav-card" style="margin-bottom:8px;">'
        '<h4>3. 看 K 线买点 & 设提醒</h4>'
        '<p>在 K 线图上自动画出<b>买点区、止损线、止盈目标</b>，还能一键订阅飞书到价提醒，到了买点自动喊你。</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_Alpha_Terminal.py", label="去看 K 线买点与盯盘 →", width="stretch")

with q4:
    st.markdown(
        '<div class="qs-nav-card" style="margin-bottom:8px;">'
        '<h4>4. 进阶：回测与风险体检</h4>'
        '<p>想验证某个策略过去几年赚不赚钱，或者测一下你整个账户遇到暴跌会亏多少时，点这里进入。</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Strategy_Lab.py", label="策略历史回测 →", width="stretch")
    st.page_link("pages/3_Portfolio_Cockpit.py", label="账户风险压力测试 →", width="stretch")

@st.cache_data(ttl=60, show_spinner=False)
def _cached_live_geo_radar() -> dict:
    """每 60 秒自动准实时直拉金十 + 新浪7×24 + US 两党/X/黑天鹅专线（不阻塞等待 FRED）。"""
    try:
        from datetime import datetime, timezone, timedelta
        import quant_studio.data.cn_free_feeds as _cn_mod
        import quant_studio.data.geo_politics as _geo_mod

        if not hasattr(_cn_mod, "fetch_weekend_and_credit_proxies") or not hasattr(_cn_mod, "fetch_sina_7x24_flash"):
            importlib.reload(_cn_mod)
        if getattr(_geo_mod, "_GEO_REV", 0) < 5:
            _geo_mod = importlib.reload(_geo_mod)
        rep = _geo_mod.fetch_geopolitical_report(force_refresh=False, include_fred=False).model_dump()
        bjt = (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%H:%M:%S")
        rep["fetched_bjt"] = bjt
        return rep
    except Exception as exc:
        return {"_error": str(exc)}


# ==================== 第三屏：全球宏观（非农/美联储）× 特朗普政策 × 黑天鹅准实时监听 ====================
render_section_title("", "准实时风控雷达：金十 × 新浪7×24 × 美国两党/X舆情 × 跨资产黑天鹅", "LIVE · 60S AUTO")
r_btn_col, r_info_col = st.columns([0.28, 0.72])
if r_btn_col.button("立即强刷全部实时源", key="btn_refresh_geo_radar"):
    st.cache_data.clear()

_live_r = _cached_live_geo_radar()
active_radar = (_live_r if (_live_r and not _live_r.get("_error")) else None) or radar_snap

if not active_radar and _live_r and _live_r.get("_error"):
    st.warning(f"实时雷达热重载中（{_live_r['_error']}），请点击左侧「立即强刷全部实时源」重试。")

if active_radar:
    st_score = int(active_radar.get("stress_score", 25))
    rlvl = str(active_radar.get("risk_level", "NORMAL"))
    geo_haircut = float(active_radar.get("position_haircut", 1.0))
    haircut_pct = int(round(geo_haircut * 100))
    # v5.5.2 与 MCP run_macro_hmm_regime 统一综合仓位上限口径：rule_position_multiplier × geo_haircut
    _rule_mult = 1.0
    try:
        _reg_home = cached_market_regime()
        if _reg_home is not None:
            _rule_mult = float(_reg_home.position_multiplier)
    except Exception:
        pass
    combined_cap_pct = int(round(max(0.25, min(1.0, _rule_mult * geo_haircut)) * 100))
    sess_state = str(active_radar.get("session_state") or "LIVE")
    freeze_new = bool(active_radar.get("freeze_new_entries", False))
    audit_req = bool(active_radar.get("existing_position_audit_required", False))
    unpriced_cnt = int(active_radar.get("unpriced_events_count", 0) or 0)
    dfresh = active_radar.get("data_freshness") or {}
    srcs = " / ".join(active_radar.get("sources_used") or ["金十实时快讯", "US新闻专线"])
    ts_str = active_radar.get("fetched_bjt") or active_radar.get("generated_at_utc") or "实时"
    r_info_col.caption(
        f"每 2 分钟自动同步（`{ts_str} BJT` · 时段 `{sess_state}`）｜ 风险指数：**{st_score}/100**（`{rlvl}`）"
        f"｜ 地缘折算 `{haircut_pct}%` × 宏观规则 `{int(round(_rule_mult * 100))}%` → **综合仓位上限 `{combined_cap_pct}%`**（来源：{srcs}）"
    )
    if freeze_new or rlvl == "HIGH_ALERT":
        action_banner = "⛔ **已冻结新开仓**" + (" ｜ ⚠️ **需执行存量持仓跳空/对冲体检**" if audit_req else "")
        st.error(f"**高危黑天鹅/休市未定价预警** — {action_banner}｜{active_radar.get('summary', '')}")
    elif rlvl == "ELEVATED":
        st.warning(f"**地缘/政策波动抬头提醒** — {active_radar.get('summary', '')}")
    else:
        st.caption(active_radar.get("summary", ""))

    # v5.5.0 领先代理与新鲜度徽章条（BTC 24/7、布伦特原油、HYG/LQD 信用利差、10Y 美债、VIX 新鲜度、未定价事件）
    if dfresh or unpriced_cnt > 0:
        btc_s = f"{dfresh['btc_24h_chg_pct']:+.2f}%" if dfresh.get("btc_24h_chg_pct") is not None else "N/A"
        brent_s = f"{dfresh['brent_chg_pct']:+.2f}%" if dfresh.get("brent_chg_pct") is not None else "N/A"
        hyg_s = f"{dfresh['hyg_lqd_chg_pct']:+.2f}%" if dfresh.get("hyg_lqd_chg_pct") is not None else "N/A"
        y10_s = f"{dfresh['us10y_chg_bps']:+.1f}bps" if dfresh.get("us10y_chg_bps") is not None else "N/A"
        vix_s = f"{dfresh.get('vix_val')} ({'休市过期' if dfresh.get('vix_stale') else '实时'})" if dfresh.get("vix_val") is not None else "N/A"
        st.caption(
            f"📡 **领先代理与新鲜度**：BTC 24h `{btc_s}` ｜ 布伦特原油 `{brent_s}` ｜ HYG/LQD `{hyg_s}` ｜ 10Y美债 `{y10_s}` ｜ VIX `{vix_s}` ｜ 休市未定价事件 `{unpriced_cnt}` 类"
        )

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.markdown("**美国重磅宏观（非农 / CPI / 美联储）**")
        m_items = active_radar.get("macro_event_alerts") or []
        if m_items:
            for it in m_items[:4]:
                st.markdown(f"- `{it.get('time', '')}` [{it.get('source', '')}] {it.get('title', '')}")
        else:
            st.caption("暂无新增非农/美联储重磅快讯。")
    with rc2:
        st.markdown("**美国两党（特朗普 / 民主党 / 国会 / X 舆情）**")
        t_items = active_radar.get("trump_policy_alerts") or []
        if t_items:
            for it in t_items[:4]:
                st.markdown(f"- `{it.get('time', '')}` [{it.get('source', '')}] {it.get('title', '')}")
        else:
            st.caption("暂无新增特朗普/关税政策突发动态。")
    with rc3:
        st.markdown("**黑天鹅 / 战争 / 突发危机预警**")
        s_items = active_radar.get("black_swan_alerts") or []
        if s_items:
            for it in s_items[:4]:
                st.markdown(f"- ⚠️ `{it.get('time', '')}` [{it.get('source', '')}] {it.get('title', '')}")
        else:
            st.caption("当前未检测到极端黑天鹅突发警报。")

# ==================== 第四屏：南北向资金双看板（港股通南向 × 沪深股通北向 · 前10榜） ====================
@st.cache_data(ttl=60, show_spinner=False)
def _cached_ns_boards() -> dict:
    try:
        import quant_studio.data.cn_free_feeds as _cn_mod

        if not hasattr(_cn_mod, "fetch_north_south_boards"):
            _cn_mod = importlib.reload(_cn_mod)
        return _cn_mod.fetch_north_south_boards(timeout=6)
    except Exception:
        return {}


render_section_title("", "南北向资金双看板（港股通南向 × 沪深股通北向 · 流入/流出 Top 10）", "STOCK CONNECT")
ns_data = _cached_ns_boards()
tab_sb, tab_nb = st.tabs(["港股通 · 南向资金看板（内地买港股）", "沪深股通 · 北向资金看板（外资买A股）"])

with tab_sb:
    sb_l = ns_data.get("southbound_live") or sb_flow or {}
    sb_dt = ns_data.get("southbound_trade_date") or "最新交易日"
    if sb_l:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("南向今日总净流入", f"{sb_l.get('total_net_buy_yi', 0):+.2f} 亿", "实时更新")
        s2.metric("港股通（沪）净流入", f"{sb_l.get('sh2hk_net_buy_yi', 0):+.2f} 亿")
        s3.metric("港股通（深）净流入", f"{sb_l.get('sz2hk_net_buy_yi', 0):+.2f} 亿")
        s4.metric("南向今日总成交额", f"{sb_l.get('total_turnover_yi', 0):,.2f} 亿")
    st.caption(f"南向十大成交活跃股（沪+深合并净额，统计日：`{sb_dt}`）")
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("**南向资金净流入 Top 10**")
        in_rows = ns_data.get("southbound_inflow_top10") or []
        if in_rows:
            st.dataframe(pd.DataFrame(in_rows), width="stretch", hide_index=True)
        else:
            st.caption("暂无南向净流入榜单数据。")
    with sc2:
        st.markdown("**南向资金净流出 Top 10**")
        out_rows = ns_data.get("southbound_outflow_top10") or []
        if out_rows:
            st.dataframe(pd.DataFrame(out_rows), width="stretch", hide_index=True)
        else:
            st.caption("暂无南向净流出榜单数据。")

with tab_nb:
    nb_s = ns_data.get("northbound_summary") or {}
    nb_dt = ns_data.get("northbound_trade_date") or nb_s.get("trade_date") or "最新交易日"
    n1, n2, n3 = st.columns(3)
    n1.metric("北向最新总成交额", f"{nb_s['total_deal_yi']:,.2f} 亿" if nb_s.get("total_deal_yi") is not None else "N/A", f"统计日 {nb_dt}")
    n2.metric("沪股通成交额", f"{nb_s['sh_deal_yi']:,.2f} 亿" if nb_s.get("sh_deal_yi") is not None else "N/A")
    n3.metric("深股通成交额", f"{nb_s['sz_deal_yi']:,.2f} 亿" if nb_s.get("sz_deal_yi") is not None else "N/A")
    st.caption(
        f"注：交易所规则已停止披露北向单日净买额，仅披露成交总额与十大活跃股（统计日：`{nb_dt}`），以下按强弱分列活跃前 10："
    )
    nc1, nc2 = st.columns(2)
    with nc1:
        st.markdown("**北向强势活跃 Top 10（收涨 · 偏流入）**")
        up_rows = ns_data.get("northbound_up_top10") or []
        if up_rows:
            st.dataframe(pd.DataFrame(up_rows), width="stretch", hide_index=True)
        else:
            st.caption("暂无北向强势活跃榜单数据。")
    with nc2:
        st.markdown("**北向承压活跃 Top 10（收跌 · 偏流出）**")
        dn_rows = ns_data.get("northbound_down_top10") or []
        if dn_rows:
            st.dataframe(pd.DataFrame(dn_rows), width="stretch", hide_index=True)
        else:
            st.caption("暂无北向承压活跃榜单数据。")

# ==================== 第五屏：今天重点看哪几只股票？ ====================
render_section_title("", "今日精选关注清单（美股 60% + 港股 40% · 自动防抱团）", "TODAY'S WATCHLIST")
st.caption(
    "系统每天自动从美港股优质蓝筹中筛出趋势较强、且不会全都挤在同一板块的候选股（单只上限 15% 防踩雷）。"
    "想看其中某只今天具体买几股、什么价买、跌到哪止损，点上方「去查股算仓」即可。"
)
if tw:
    from quant_studio.ui.shared_cache import cached_fail_closed_watchlist_rows

    matrix_rows = cached_fail_closed_watchlist_rows(tw, limit=8)
    pass_cnt = sum(1 for r in matrix_rows if r.get("gate_status") == "PASS")
    if pass_cnt == 0:
        st.warning(
            "🛡️ **Fail-Closed 门禁生效**：当前精选池中 **0 只** 满足可执行门槛（融合分 ≥ +20 且置信度 ≥ 55% 且无熔断），"
            "已自动将未达标标的有效权重归零并标注 `NO-TRADE`（与 Alpha Terminal 100% 同口径）。建议今日管住手空仓观望。"
        )
    else:
        st.info(f"🛡️ **Fail-Closed 门禁同步**：今日精选池 `{pass_cnt}/{len(matrix_rows)}` 只通过可执行门槛，未通过标的已自动权重归零并标 `NO-TRADE`。")
    render_buy_list_matrix(matrix_rows)
else:
    st.caption("正在等待云端快照同步。")

# ==================== 底部折叠区：专业量化指标与实时宏观（不干扰小白阅读） ====================
with st.expander("专业量化指标与实时宏观数据（进阶用户展开查看）", expanded=False):
    st.caption(f"当前市场时段：{MarketCalendar.format_dual_session_banner()}")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("60/40 策略年化", f"{cm.get('cagr_pct', 0):+.2f}%", f"基准 {bm.get('cagr_pct', 0):+.2f}%")
    p2.metric("夏普比率 (Sharpe)", f"{cm.get('sharpe', 0):.2f}", f"基准 {bm.get('sharpe', 0):.2f}")
    p3.metric("信息比率 (IR)", f"{cm.get('information_ratio', 0):.2f}", f"超额 {cm.get('active_return_ann_pct', 0):+.2f}%")
    p4.metric("前向模拟盘打卡", f"{rd.trading_days_tracked}/{rd.required_trading_days} 天", f"{rd.progress_pct:.0f}%")

    if st.button("加载实时宏观温度计、3 年 HMM 概率演化与金十快讯"):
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

        render_system_health_bar(macro_snapshot_path="data/macro_snapshot.json")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("VIX 恐慌指数", f"{regime.vix_level}" if regime.vix_level is not None else "N/A", regime.regime)
        r2.metric("HMM 状态 (SPY)", f"{hmm_spy.current_state if hmm_spy else 'N/A'}", f"HSI: {hmm_hsi.current_state}" if hmm_hsi else None)
        if regime.macro:
            r3.metric("10Y 美债利率", f"{regime.macro.us10y_yield_pct}%" if regime.macro.us10y_yield_pct is not None else "N/A")
        else:
            r3.metric("10Y 美债利率", "N/A")
        r4.metric(
            "政治与黑天鹅压力指数",
            f"{getattr(geo, 'stress_score', 25)}/100",
            f"{geo.risk_level}" + (f" · EPU {geo.us_epu_30d_avg}" if geo.us_epu_30d_avg is not None else ""),
        )

        flashes = _cached_jin10_flashes(limit=8)
        if flashes:
            st.markdown("**实时宏观快讯（金十）**")
            for item in flashes[:5]:
                t_str = str(item["time"])[-8:] if item["time"] else ""
                st.markdown(f"- `{t_str}` {item['content']}")

        if hmm_spy is not None:
            hdf = hmm_spy.history_df.tail(252)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hdf.index, y=hdf["p_bull"], stackgroup="one", name="低波多头%", line=dict(color="#10B981", width=1)))
            fig.add_trace(go.Scatter(x=hdf.index, y=hdf["p_neutral"], stackgroup="one", name="震荡分化%", line=dict(color="#F59E0B", width=1)))
            fig.add_trace(go.Scatter(x=hdf.index, y=hdf["p_bear"], stackgroup="one", name="高波防御%", line=dict(color="#F43F5E", width=1)))
            fig.update_layout(title="SPY 无前视 HMM 状态概率演化（近 1 年）", yaxis_title="后验概率 (%)", yaxis=dict(range=[0, 100]))
            st.plotly_chart(style_terminal_chart(fig, height=300), width="stretch")

st.markdown("---")
render_glossary_and_disclaimer()
