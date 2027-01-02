from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

TERMINAL_COLORWAY = ["#38BDF8", "#10B981", "#F59E0B", "#F43F5E", "#A78BFA", "#2DD4BF"]

TERMINAL_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    /* 1. 深邃黑曜石量化终端底色 + 顶部微弱冷光氛围 */
    .stApp {
        background-color: #060911 !important;
        background-image:
            radial-gradient(ellipse 65% 40% at 88% 0%, rgba(56, 189, 248, 0.08), transparent 60%),
            radial-gradient(ellipse 50% 35% at 10% 5%, rgba(99, 102, 241, 0.07), transparent 55%);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #E2E8F0;
    }

    /* 压缩顶部留白，最大化机构屏效 */
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 97% !important;
    }

    /* 2. 全局等宽数字（价格、收益率、IC 垂直严格对齐） */
    [data-testid="stMetricValue"], [data-testid="stMetricDelta"], .stDataFrame, .qs-mono {
        font-family: 'JetBrains Mono', 'SF Mono', Menlo, monospace !important;
        font-variant-numeric: tabular-nums !important;
    }

    /* 3. 毛玻璃发光细边框 KPI 卡片 */
    div[data-testid="stMetric"] {
        background: linear-gradient(155deg, rgba(16, 22, 36, 0.88) 0%, rgba(11, 15, 25, 0.94) 100%);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-top: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 12px;
        padding: 15px 18px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        transition: border-color 0.2s ease, transform 0.18s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(56, 189, 248, 0.55);
        transform: translateY(-2px);
        box-shadow: 0 12px 28px rgba(56, 189, 248, 0.10);
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.76rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-size: 1.52rem !important;
        font-weight: 700 !important;
    }

    /* 4. 侧边栏深色玻璃质感 */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #090D16 0%, #060911 100%) !important;
        border-right: 1px solid rgba(148, 163, 184, 0.12) !important;
    }

    /* 5. 现代分段式胶囊标签页 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(15, 23, 42, 0.55);
        padding: 5px;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.12);
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border-radius: 7px !important;
        padding: 8px 16px !important;
        color: #94A3B8 !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        transition: all 0.18s ease;
    }
    .stTabs [aria-selected="true"] {
        color: #F8FAFC !important;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.22) 0%, rgba(37, 99, 235, 0.25) 100%) !important;
        border: 1px solid rgba(56, 189, 248, 0.40) !important;
        box-shadow: 0 2px 12px rgba(56, 189, 248, 0.15);
    }

    /* 6. 主操作按钮：电光蓝渐变质感 */
    button[kind="primary"] {
        background: linear-gradient(135deg, #0EA5E9 0%, #2563EB 100%) !important;
        border: 1px solid rgba(125, 211, 252, 0.35) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        letter-spacing: 0.3px;
        box-shadow: 0 4px 16px rgba(14, 165, 233, 0.28);
        transition: all 0.18s ease !important;
    }
    button[kind="primary"]:hover {
        filter: brightness(1.1);
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(14, 165, 233, 0.40);
    }

    /* 7. 终端顶部指挥栏 + 呼吸状态灯 */
    @keyframes qs-pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.45; transform: scale(0.85); }
    }
    .qs-header-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        padding: 16px 22px;
        margin-bottom: 18px;
        background: linear-gradient(120deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 29, 52, 0.85) 100%);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(56, 189, 248, 0.20);
        border-left: 4px solid #38BDF8;
        border-radius: 12px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.38);
    }
    .qs-title {
        font-size: 1.42rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.3px;
        margin: 0;
    }
    .qs-subtitle {
        font-size: 0.83rem;
        color: #94A3B8;
        margin-top: 5px;
    }
    .qs-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 6px 13px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.77rem;
        font-weight: 600;
        letter-spacing: 0.4px;
        white-space: nowrap;
        flex-shrink: 0;
    }
    /* 全局 st.metric 防省略号截断（穿透内部 div 彻底清除 text-overflow: ellipsis） */
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {
        font-size: clamp(0.95rem, 1.3vw, 1.35rem) !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere !important;
        line-height: 1.25 !important;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] > div,
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] > div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        overflow-wrap: anywhere !important;
        font-size: 0.78rem !important;
    }
    .qs-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        animation: qs-pulse 2.2s infinite ease-in-out;
    }
    .qs-badge-green { background: rgba(16, 185, 129, 0.14); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.38); }
    .qs-badge-green .qs-dot { background: #10B981; box-shadow: 0 0 8px #10B981; }
    .qs-badge-amber { background: rgba(245, 158, 11, 0.14); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.38); }
    .qs-badge-amber .qs-dot { background: #F59E0B; box-shadow: 0 0 8px #F59E0B; }
    .qs-badge-red   { background: rgba(244, 63, 94, 0.14);  color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.38); }
    .qs-badge-red .qs-dot { background: #F43F5E; box-shadow: 0 0 8px #F43F5E; }

    /* 8. 导航卡片与执行票据卡片 */
    .qs-matrix-wrap {
        background: linear-gradient(160deg, rgba(13, 19, 33, 0.94) 0%, rgba(8, 12, 22, 0.98) 100%);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        overflow: hidden;
        margin: 8px 0 18px 0;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.36);
    }
    .qs-matrix-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.85rem;
    }
    .qs-matrix-table th {
        text-align: left;
        padding: 11px 16px;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        color: #64748B;
        background: rgba(15, 23, 42, 0.85);
        border-bottom: 1px solid rgba(148, 163, 184, 0.14);
    }
    .qs-matrix-table td {
        padding: 11px 16px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.07);
        color: #E2E8F0;
        vertical-align: middle;
    }
    .qs-matrix-table tr:last-child td { border-bottom: none; }
    .qs-matrix-table tbody tr:hover { background: rgba(56, 189, 248, 0.06); }
    .qs-pill-us {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 600;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.28);
    }
    .qs-pill-hk {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 600;
        color: #FBBF24;
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.28);
    }
    .qs-tier-core {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        color: #34D399;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.28);
    }
    .qs-tier-sat {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        color: #94A3B8;
        background: rgba(148, 163, 184, 0.10);
        border: 1px solid rgba(148, 163, 184, 0.22);
    }
    .qs-bar-track {
        width: 110px;
        height: 6px;
        background: rgba(148, 163, 184, 0.14);
        border-radius: 999px;
        overflow: hidden;
        display: inline-block;
        vertical-align: middle;
        margin-right: 10px;
    }
    .qs-bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #0EA5E9 0%, #34D399 100%);
    }
    .qs-nav-card {
        background: linear-gradient(155deg, rgba(16, 22, 36, 0.85) 0%, rgba(11, 15, 25, 0.92) 100%);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 16px 18px;
        height: 100%;
        transition: border-color 0.2s ease, transform 0.18s ease;
    }
    .qs-nav-card:hover {
        border-color: rgba(56, 189, 248, 0.45);
        transform: translateY(-2px);
    }
    .qs-nav-card h4 {
        margin: 0 0 6px 0;
        font-size: 0.96rem;
        color: #F8FAFC;
    }
    .qs-nav-card p {
        margin: 0;
        font-size: 0.82rem;
        color: #94A3B8;
        line-height: 1.5;
    }
    .qs-ticket {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.92) 0%, rgba(9, 14, 26, 0.96) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 10px 0 14px 0;
    }
    .qs-ticket-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin-top: 10px;
    }
    .qs-ticket-cell {
        background: rgba(30, 41, 59, 0.42);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 8px;
        padding: 10px 12px;
    }
    .qs-ticket-label {
        font-size: 0.72rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .qs-ticket-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.12rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 3px;
    }
    .qs-section-bar {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 14px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    }
    .qs-section-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .qs-section-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.25);
        padding: 2px 8px;
        border-radius: 999px;
    }

    /* 隐藏底部 Made with Streamlit */
    footer { visibility: hidden; }
</style>
"""


def inject_terminal_theme() -> None:
    """在每个页面开头调用，注入机构级暗黑毛玻璃金融终端样式。"""
    st.markdown(TERMINAL_CSS, unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    badge_text: str = "",
    badge_level: str = "green",
    as_of: str = "",
    data_source: str = "Tencent/Sina/Yahoo · PIT",
) -> None:
    """渲染统一的机构终端顶部指挥栏（含呼吸状态灯 + 全站统一 as_of/来源/休市日口径条）。"""
    from datetime import datetime, timedelta, timezone
    from quant_studio import MODEL_VERSION
    from quant_studio.config.market_calendar import MarketCalendar

    cst = timezone(timedelta(hours=8))
    now_cst = datetime.now(tz=cst)
    today_d = now_cst.date()
    hk_open_day = MarketCalendar.is_trading_day(today_d, "HK")
    us_open_day = MarketCalendar.is_trading_day(today_d, "US")
    if not hk_open_day and not us_open_day:
        cal_tag = "📅 休市日 · 行情口径：上一交易日收盘"
    elif not hk_open_day:
        cal_tag = "📅 港股休市（上一交易日收盘）· 美股交易日"
    elif not us_open_day:
        cal_tag = "📅 美股休市（上一交易日收盘）· 港股交易日"
    else:
        cal_tag = "🟢 美港股正常交易日"

    as_of_str = as_of or now_cst.strftime("%Y-%m-%d %H:%M CST")
    badge_html = ""
    if badge_text:
        cls = f"qs-badge qs-badge-{badge_level}"
        badge_html = f'<span class="{cls}"><span class="qs-dot"></span>{badge_text}</span>'
    st.markdown(
        f"""
        <div class="qs-header-bar">
            <div style="flex:1 1 520px;min-width:0;">
                <div class="qs-title">{title}</div>
                <div class="qs-subtitle">{subtitle}</div>
                <div style="display:flex;flex-wrap:wrap;align-items:center;gap:4px 10px;font-size:0.74rem;color:#94A3B8;margin-top:6px;font-family:'JetBrains Mono',monospace;">
                    <span>🕒 as_of: {as_of_str}</span>
                    <span>｜ 来源: {data_source}</span>
                    <span>｜ {cal_tag}</span>
                    <span style="white-space:nowrap;color:#E2E8F0;font-weight:600;">｜ 🏷️ {MODEL_VERSION}</span>
                </div>
            </div>
            <div style="flex:0 0 auto;">{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(icon: str, title: str, tag: str = "") -> None:
    tag_html = f'<span class="qs-section-tag">{tag}</span>' if tag else ""
    prefix = f"{icon} " if icon else ""
    st.markdown(
        f'<div class="qs-section-bar"><span class="qs-section-title">{prefix}{title}</span>{tag_html}</div>',
        unsafe_allow_html=True,
    )


def _render_single_market_matrix(rows: list[dict], heading: str | None = None, pill_cls: str = "qs-pill-us", pill_txt: str = "US") -> None:
    if not rows:
        return
    if heading:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;margin:8px 0 6px 0;">'
            f'<span class="{pill_cls}" style="font-size:0.72rem;font-weight:700;">{pill_txt}</span>'
            f'<span style="font-weight:700;color:#F8FAFC;font-size:0.95rem;">{heading}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    max_w = max((float(r.get("weight", 0.0)) for r in rows), default=15.0)
    max_w = max(max_w, 15.0)
    has_gate = any("gate_status" in r or "p_win_pct" in r for r in rows)
    tr_html = []
    for r in rows:
        tk = str(r.get("ticker", ""))
        name = str(r.get("name", tk))
        raw_w = float(r.get("raw_weight", r.get("weight", 0.0)))
        gate = str(r.get("gate_status", "PASS" if not has_gate else "NO-TRADE")).upper()
        is_frozen = gate == "FREEZE"
        is_blocked = is_frozen or gate in ("NO-TRADE", "NO_TRADE", "BLOCKED", "FAIL")
        eff_w = 0.0 if is_blocked else float(r.get("weight", raw_w))
        bar_pct = 0.0 if eff_w <= 0 else min(100.0, max(4.0, (eff_w / max_w) * 100.0))

        if is_frozen:
            tier = '<span style="display:inline-block;padding:3px 9px;border-radius:999px;background:#B91C1C;color:#FFFFFF;font-size:0.72rem;font-weight:700;white-space:nowrap;">⛔ FREEZE · 黑天鹅冻结</span>'
            w_cell = (
                f'<span class="qs-mono" style="font-weight:700;color:#FCA5A5;">0.00%</span> '
                f'<span class="qs-mono" style="font-size:0.72rem;color:#64748B;text-decoration:line-through;">({raw_w:.1f}%)</span>'
            )
        elif is_blocked:
            tier = '<span style="display:inline-block;padding:3px 9px;border-radius:999px;background:rgba(244,63,94,0.22);color:#FFE4E6;border:1px solid rgba(251,113,133,0.45);font-size:0.72rem;font-weight:600;white-space:nowrap;">NO-TRADE · 门禁拦截</span>'
            w_cell = (
                f'<span class="qs-mono" style="font-weight:700;color:#FB7185;">0.00%</span> '
                f'<span class="qs-mono" style="font-size:0.72rem;color:#64748B;text-decoration:line-through;">({raw_w:.1f}%)</span>'
            )
        else:
            tier = '<span class="qs-tier-core" style="white-space:nowrap;">CORE · 核心重仓</span>' if eff_w >= 10.0 else '<span class="qs-tier-sat" style="white-space:nowrap;">SATELLITE · 卫星配置</span>'
            w_cell = (
                f'<span class="qs-bar-track"><span class="qs-bar-fill" style="width:{bar_pct:.1f}%;"></span></span>'
                f'<span class="qs-mono" style="font-weight:700;color:#F8FAFC;">{eff_w:.2f}%</span>'
            )

        extra_td = ""
        if has_gate:
            p_win = r.get("p_win_pct")
            f_score = r.get("fusion_score")
            p_txt = f"{float(p_win):.1f}%" if isinstance(p_win, (int, float)) else "数据不足"
            f_txt = f"{float(f_score):+.1f}" if isinstance(f_score, (int, float)) else "N/A"
            extra_td = f'<td class="qs-mono" style="color:#CBD5E1;white-space:nowrap;">{p_txt} / {f_txt}</td>'

        tr_html.append(
            f'<tr>'
            f'<td class="qs-mono" style="font-weight:700;color:#F8FAFC;white-space:nowrap;">{tk}</td>'
            f'<td style="color:#E2E8F0;font-weight:500;white-space:nowrap;min-width:90px;">{name}</td>'
            f'<td style="white-space:nowrap;">{w_cell}</td>'
            f'{extra_td}'
            f'<td style="white-space:nowrap;">{tier}</td>'
            f'</tr>'
        )
    extra_th = '<th style="white-space:nowrap;">P_win / Fusion</th>' if has_gate else ""
    # v6.0.0 分表后砍掉冗余 Market 列 + 开启横向滚动与 nowrap，彻底解决公司名逐字换行与徽章截断
    html = (
        '<div class="qs-matrix-wrap" style="overflow-x:auto;">'
        '<table class="qs-matrix-table" style="width:100%;table-layout:auto;">'
        '<thead><tr>'
        '<th style="white-space:nowrap;padding:7px 8px;">代码</th>'
        '<th style="white-space:nowrap;padding:7px 8px;">公司名称</th>'
        '<th style="white-space:nowrap;padding:7px 8px;">有效仓位</th>'
        f'{extra_th}'
        '<th style="white-space:nowrap;padding:7px 8px;">门禁分级</th>'
        '</tr></thead>'
        f'<tbody>{"".join(tr_html)}</tbody>'
        '</table>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_split_market_dataframe(
    df: Any,
    *,
    ticker_col: str = "代码",
    us_label: str = "美股（US · USD）",
    hk_label: str = "港股（HK · HKD · 整手）",
    show_empty_markets: bool = False,
) -> None:
    """v6.0.0 全站通用分市场表格渲染：采用专业 US/HK 胶囊徽章（替换国旗 emoji）并支持空仓侧显式空状态卡片。"""
    if df is None or getattr(df, "empty", True):
        if show_empty_markets:
            st.caption("当前美股与港股均无记录。")
        return
    if ticker_col not in df.columns:
        st.dataframe(df, width="stretch", hide_index=True)
        return
    is_hk_mask = df[ticker_col].astype(str).str.upper().str.endswith(".HK")
    us_df = df[~is_hk_mask]
    hk_df = df[is_hk_mask]

    def _hdr(pill_cls: str, pill_txt: str, label: str, cnt: int) -> None:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;margin:8px 0 4px 0;">'
            f'<span class="{pill_cls}" style="font-size:0.72rem;font-weight:700;">{pill_txt}</span>'
            f'<span style="font-weight:700;color:#F8FAFC;font-size:0.92rem;">{label}（{cnt} 只）</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if (not us_df.empty) or show_empty_markets:
        _hdr("qs-pill-us", "US", us_label, len(us_df))
        if not us_df.empty:
            st.dataframe(us_df, width="stretch", hide_index=True)
        else:
            st.caption("当前无美股记录。")

    if (not hk_df.empty) or show_empty_markets:
        _hdr("qs-pill-hk", "HK", hk_label, len(hk_df))
        if not hk_df.empty:
            st.dataframe(hk_df, width="stretch", hide_index=True)
        else:
            st.caption("当前无港股记录。")


def render_buy_list_matrix(rows: list[dict]) -> None:
    """v6.0.0 美港股彻底分表渲染：专业 US/HK 徽章 + 砍掉冗余市场列 + 冻结状态联动。"""
    if not rows:
        return
    us_rows = [r for r in rows if not str(r.get("ticker", "")).upper().endswith(".HK")]
    hk_rows = [r for r in rows if str(r.get("ticker", "")).upper().endswith(".HK")]
    if us_rows and hk_rows:
        _render_single_market_matrix(us_rows, heading="美股精选配置池（USD · 60% 资产配额）", pill_cls="qs-pill-us", pill_txt="US")
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        _render_single_market_matrix(hk_rows, heading="港股精选配置池（HKD · 40% 资产配额 · 整手）", pill_cls="qs-pill-hk", pill_txt="HK")
    elif us_rows:
        _render_single_market_matrix(us_rows, heading="美股精选配置池（USD）", pill_cls="qs-pill-us", pill_txt="US")
    else:
        _render_single_market_matrix(hk_rows, heading="港股精选配置池（HKD · 整手）", pill_cls="qs-pill-hk", pill_txt="HK")


def render_quant_ticket_card(
    ticker: str,
    action: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    expected_value_r: float,
    risk_scale: float,
    summary: str = "",
) -> None:
    """渲染机构级交易执行票据（Action Ticket）。"""
    sl_pct = ((stop_loss / max(entry_price, 1e-9)) - 1.0) * 100.0
    tp_pct = ((take_profit / max(entry_price, 1e-9)) - 1.0) * 100.0
    st.markdown(
        f"""
        <div class="qs-ticket">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div style="font-weight:700;font-size:1.05rem;color:#F8FAFC;">
                    ⚡ 策略执行票据 · <span class="qs-mono" style="color:#38BDF8;">{ticker}</span>
                </div>
                <div style="font-weight:600;font-size:0.88rem;color:#E2E8F0;">{action}</div>
            </div>
            <div style="font-size:0.82rem;color:#94A3B8;margin-top:6px;">{summary}</div>
            <div class="qs-ticket-grid">
                <div class="qs-ticket-cell">
                    <div class="qs-ticket-label">参考现价 / 仓位系数</div>
                    <div class="qs-ticket-val">{entry_price:.3f} <span style="font-size:0.78rem;color:#38BDF8;">({risk_scale*100:.0f}%)</span></div>
                </div>
                <div class="qs-ticket-cell">
                    <div class="qs-ticket-label">止损位 (-1.5 ATR)</div>
                    <div class="qs-ticket-val" style="color:#FB7185;">{stop_loss:.3f} <span style="font-size:0.78rem;">({sl_pct:+.1f}%)</span></div>
                </div>
                <div class="qs-ticket-cell">
                    <div class="qs-ticket-label">止盈位 (+2.0 ATR)</div>
                    <div class="qs-ticket-val" style="color:#34D399;">{take_profit:.3f} <span style="font-size:0.78rem;">({tp_pct:+.1f}%)</span></div>
                </div>
                <div class="qs-ticket-cell">
                    <div class="qs-ticket-label">策略期望值 (EV)</div>
                    <div class="qs-ticket-val" style="color:{'#34D399' if expected_value_r > 0 else '#FB7185'};">{expected_value_r:+.3f} R</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_beginner_4q_card(
    ticker: str,
    last_price: float,
    win_prob_pct: float,
    expected_value_r: float,
    risk_scale: float,
    stop_loss: float,
    take_profit: float,
    horizon_days: int,
    top_reason: str = "",
    top_risk: str = "",
) -> None:
    """面向小白/非专业投资者的「4 问直答」卡片：能不能买/加仓、什么时候买、什么时候卖、为什么。"""
    if risk_scale >= 0.65 and win_prob_pct >= 58.0:
        can_add = "🟢 可以买 / 可按计划分批加仓"
        can_add_color = "#34D399"
        buy_timing = f"现价 {last_price:.2f} 附近可先买一半，若回踩到 {last_price * 0.975:.2f} ~ {last_price * 0.99:.2f} 可补齐"
    elif risk_scale > 0.0:
        can_add = "🟡 只能轻仓试探，暂不建议重仓加仓"
        can_add_color = "#FBBF24"
        buy_timing = f"别追高，优先等回踩至 {last_price * 0.965:.2f} ~ {last_price * 0.985:.2f} 再分批低吸"
    else:
        can_add = "🔴 暂时别买，也别盲目补仓/加仓"
        can_add_color = "#FB7185"
        buy_timing = f"当前胜算偏低，先观望；等趋势企稳或站稳 {last_price * 1.03:.2f} 上方再重新评估"

    tp1 = last_price + (take_profit - last_price) * 0.55
    sell_timing = (
        f"涨到 {tp1:.2f} 先落袋一半，主目标 {take_profit:.2f} 止盈；"
        f"若跌破 {stop_loss:.2f} 必须果断止损（最长拿 {horizon_days} 个交易日）"
    )

    st.markdown(
        f"""
        <div class="qs-ticket" style="border-color: rgba(16, 185, 129, 0.35);">
            <div style="font-weight:700;font-size:1.05rem;color:#F8FAFC;margin-bottom:10px;">
                🧭 小白 4 问直答 · <span class="qs-mono" style="color:#38BDF8;">{ticker}</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:12px;">
                <div class="qs-ticket-cell">
                    <div class="qs-ticket-label">1. 现在能不能买 / 能不能加仓？</div>
                    <div style="font-size:0.96rem;font-weight:700;color:{can_add_color};margin-top:4px;">{can_add}</div>
                    <div style="font-size:0.78rem;color:#94A3B8;margin-top:4px;">建议仓位强度：{risk_scale*100:.0f}%（历史先触及止盈概率 {win_prob_pct:.1f}%）</div>
                </div>
                <div class="qs-ticket-cell">
                    <div class="qs-ticket-label">2. 什么时候买最合适？</div>
                    <div style="font-size:0.86rem;color:#E2E8F0;margin-top:4px;line-height:1.45;">{buy_timing}</div>
                </div>
                <div class="qs-ticket-cell">
                    <div class="qs-ticket-label">3. 什么时候卖（止盈 & 止损底线）？</div>
                    <div style="font-size:0.86rem;color:#E2E8F0;margin-top:4px;line-height:1.45;">{sell_timing}</div>
                </div>
                <div class="qs-ticket-cell">
                    <div class="qs-ticket-label">4. 为什么给出这个建议（核心依据）？</div>
                    <div style="font-size:0.83rem;color:#CBD5E1;margin-top:4px;line-height:1.45;">
                        ✅ <b>最大加分项</b>：{top_reason or '趋势与动量共振'}<br/>
                        ⚠️ <b>最大风险点</b>：{top_risk or '注意控制单票仓位与财报波动'}
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_terminal_chart(fig: go.Figure, height: int = 420) -> go.Figure:
    """统一所有 Plotly 图表为机构级暗夜金融终端风格。"""
    fig.update_layout(
        template="plotly_dark",
        colorway=TERMINAL_COLORWAY,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11, 16, 28, 0.85)",
        height=height,
        margin=dict(l=14, r=14, t=44, b=14),
        font=dict(family="Inter, JetBrains Mono, sans-serif", color="#CBD5E1", size=12),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="rgba(15, 23, 42, 0.95)", bordercolor="#38BDF8", font_color="#F8FAFC"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.08)", zerolinecolor="rgba(148, 163, 184, 0.18)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.08)", zerolinecolor="rgba(148, 163, 184, 0.18)"),
    )
    return fig
