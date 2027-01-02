import importlib
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analytics.daily_review_engine import (
    build_daily_market_review,
    save_daily_review_snapshot,
)
from quant_studio.data.cache import MarketDataService
import quant_studio.screener.universe as _universe_mod

if not hasattr(_universe_mod, "format_ticker_label"):
    _universe_mod = importlib.reload(_universe_mod)
UniverseManager = _universe_mod.UniverseManager
format_ticker_label = _universe_mod.format_ticker_label
get_ticker_name = _universe_mod.get_ticker_name
from quant_studio.ui.shared_cache import render_admin_gate
from quant_studio.ui.theme import inject_terminal_theme, render_page_header, style_terminal_chart

st.set_page_config(page_title="Quant Studio Pro · 美港股正式收复盘", page_icon="📰", layout="wide")
inject_terminal_theme()
render_admin_gate(sidebar_key="daily_review_pwd", require_login=True)

# 专属 Bento Grid 复盘战报微调样式
st.markdown(
    """
    <style>
    .rv-card {
        background: linear-gradient(155deg, rgba(16, 22, 36, 0.92) 0%, rgba(10, 14, 24, 0.96) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 15px 18px;
        margin-bottom: 12px;
        height: 100%;
    }
    .rv-card-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 10px;
        padding-bottom: 6px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.14);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .rv-pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .rv-green { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .rv-cyan  { background: rgba(56, 189, 248, 0.16); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.35); }
    .rv-amber { background: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .rv-red   { background: rgba(244, 63, 94, 0.16);  color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.35); }
    .rv-chip {
        display: inline-block;
        background: rgba(30, 41, 59, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 6px;
        padding: 3px 8px;
        margin: 3px 4px 3px 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #E2E8F0;
    }
    .rv-risk-banner {
        background: linear-gradient(90deg, rgba(127, 29, 29, 0.42) 0%, rgba(30, 15, 25, 0.85) 100%);
        border: 1px solid rgba(244, 63, 94, 0.45);
        border-left: 4px solid #F43F5E;
        border-radius: 12px;
        padding: 15px 20px;
        margin-top: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

REVIEW_PATH = Path("data/daily_market_review.json")


def _load_or_build_review(force_refresh: bool = False) -> dict | None:
    if not force_refresh:
        try:
            from quant_studio.data.snapshot_loader import load_json_snapshot

            snap = load_json_snapshot("daily_market_review.json", local_path=REVIEW_PATH)
            if snap:
                return snap
        except Exception:
            pass
        if REVIEW_PATH.exists():
            try:
                return json.loads(REVIEW_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
    if not force_refresh:
        return None
    ds = MarketDataService()
    tks = list(dict.fromkeys(UniverseManager.resolve("ALL_US") + UniverseManager.resolve("ALL_HK")))
    ohlcv_map = {}
    for tk in tks:
        try:
            df = ds.get_ohlcv(tk, period="6mo")
            if df is not None and len(df) >= 25:
                ohlcv_map[tk] = df
        except Exception:
            continue
    index_map = {}
    for bm in ("SPY", "QQQ", "^HSI"):
        try:
            df = ds.get_ohlcv(bm, period="6mo")
            if df is not None and len(df) >= 10:
                index_map[bm] = df
        except Exception:
            continue
    payload = build_daily_market_review(ohlcv_map, index_map)
    save_daily_review_snapshot(payload, REVIEW_PATH)
    return payload


def _svg_sparkline(vals: list[float], color: str, width: int = 86, height: int = 24) -> str:
    """纯内联 SVG 20日迷你走势图（零 Plotly 开销，秒级渲染）。"""
    if not vals or len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1e-6)
    step_x = width / max(len(vals) - 1, 1)
    pts = [
        f"{i * step_x:.1f},{height - 2 - ((v - lo) / span) * (height - 4):.1f}"
        for i, v in enumerate(vals)
    ]
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" style="vertical-align:middle;">'
        f'<polyline fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" points="{" ".join(pts)}" /></svg>'
    )


review = _load_or_build_review(force_refresh=st.session_state.pop("_force_refresh_review", False))

if review is None:
    render_page_header(
        title="美港股正式收复盘 · AI 复盘系统",
        subtitle="尚未找到预计算快照 data/daily_market_review.json，请点击下方「刷新实时复盘」生成。",
        badge_text="WAITING DATA",
        badge_level="amber",
    )
    if st.button("🔄 立即生成实时复盘", type="primary"):
        st.session_state["_force_refresh_review"] = True
        st.rerun()
    st.stop()

risk_lvl = review.get("risk_level", "中")
badge_lvl = "green" if risk_lvl == "低" else ("amber" if risk_lvl == "中" else "red")
render_page_header(
    title=f"{review.get('as_of_date', '')} 美港股正式收复盘 · AI 复盘系统",
    subtitle=f"盘型：{review.get('regime_title', '')} ｜ 零延迟快照（06:15 美股盘后 / 12:15 港股午盘 / 16:30 港股收盘自动刷新，盘中可随时点刷新）",
    badge_text=f"风险等级：{risk_lvl}",
    badge_level=badge_lvl,
)

bar_l, bar_r = st.columns([4.5, 1.1])
bar_l.caption(f"🕒 快照更新时间：`{review.get('generated_at_utc', 'N/A')}` ｜ 配色标准：🟢 国际绿涨 / 🔴 国际红跌")
if bar_r.button("🔄 刷新实时复盘", width="stretch"):
    st.session_state["_force_refresh_review"] = True
    st.rerun()

# ==================== ROW 1: 一句话总收口 + 盘型/市场广度圆环 ====================
r1_l, r1_r = st.columns([1.15, 1.85])
with r1_l:
    st.markdown(
        f"""
        <div class="rv-card" style="border-left: 3px solid #38BDF8;">
            <div class="rv-card-title">1. 一句话总收口 <span class="rv-pill rv-cyan">EXECUTIVE BRIEF</span></div>
            <div style="font-size:0.98rem;line-height:1.75;color:#E2E8F0;margin-top:8px;">
                {review.get("one_line_summary", "")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with r1_r:
    br = review.get("breadth", {})
    indices = review.get("indices", [])
    # 分两行排布：上行全宽显示核心指数盘型，下行左右分列显示广度环图与明细，彻底杜绝窄屏遮挡
    st.markdown('<div class="rv-card-title">2. 核心指数盘型（含 20日趋势）</div>', unsafe_allow_html=True)
    for idx_item in indices:
        c_pct = idx_item["chg_1d_pct"]
        col = "#34D399" if c_pct >= 0 else "#FB7185"
        spark_svg = _svg_sparkline(idx_item.get("sparkline", []), color=col)
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid rgba(148,163,184,0.10);">
                <span style="color:#CBD5E1;font-size:0.84rem;white-space:nowrap;">{idx_item['label']}</span>
                <span>{spark_svg}</span>
                <span class="qs-mono" style="color:{col};font-weight:700;font-size:0.84rem;text-align:right;white-space:nowrap;">{idx_item['last_price']} ({c_pct:+.2f}%)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    ic2, ic3 = st.columns([1.0, 1.2])
    with ic2:
        donut = go.Figure(
            go.Pie(
                labels=["上涨", "下跌"],
                values=[br.get("up", 1), br.get("down", 1)],
                hole=0.68,
                marker_colors=["#10B981", "#F43F5E"],
                textinfo="none",
            )
        )
        donut.add_annotation(
            text=f"<b>{br.get('breadth_pct', 0)}%</b><br><span style='font-size:10px;color:#94A3B8'>上涨广度</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(size=15, color="#F8FAFC"),
        )
        donut = style_terminal_chart(donut, height=175)
        donut.update_layout(showlegend=False, margin=dict(l=8, r=8, t=12, b=8))
        st.plotly_chart(donut, width="stretch")
    with ic3:
        st.markdown(
            f"""
            <div class="rv-card" style="padding:12px 14px;">
                <div style="font-size:0.78rem;color:#94A3B8;">市场广度明细（核心 {br.get('total', 0)} 股）</div>
                <div class="qs-mono" style="margin-top:8px;font-size:0.86rem;line-height:1.7;">
                    上涨家数：<span style="color:#34D399;font-weight:700;">{br.get('up', 0)}</span><br/>
                    下跌家数：<span style="color:#FB7185;font-weight:700;">{br.get('down', 0)}</span><br/>
                    大涨 ≥3%：<span style="color:#34D399;">{br.get('strong_up_3pct', 0)} 只</span><br/>
                    大跌 ≤-3%：<span style="color:#FB7185;">{br.get('sharp_down_3pct', 0)} 只</span><br/>
                    站上20日线：<span style="color:#38BDF8;">{br.get('trend_breadth_pct', 0)}%</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==================== ROW 2: 强弱证据（板块强弱 | 强势领涨 TOP5 | 弱势流出 TOP5） ====================
c_sec, c_up, c_dn = st.columns([1.1, 1.0, 1.0])
with c_sec:
    st.markdown('<div class="rv-card-title">3. 板块强弱排行（5日趋势 vs 当日）</div>', unsafe_allow_html=True)
    sec_df = pd.DataFrame(
        [
            {
                "板块": f"{t['icon']} {t['theme_cn']}",
                "当日(%)": t["avg_1d_pct"],
                "5日(%)": t["avg_5d_pct"],
                "站上MA20": f"{t['above_ma20_count']}/{t['count']}",
            }
            for t in review.get("theme_cards", [])
        ]
    )
    st.dataframe(sec_df, width="stretch", hide_index=True)

with c_up:
    st.markdown('<div class="rv-card-title" style="color:#34D399;">🟢 强势领涨 TOP 5</div>', unsafe_allow_html=True)
    up_df = pd.DataFrame(
        [
            {"代码": r["ticker"], "名称": get_ticker_name(r["ticker"]), "当日(%)": f"{float(r['chg_1d_pct']):+.2f}%", "现价": r["last_price"]}
            for r in review.get("top_gainers", [])
        ]
    )
    from quant_studio.ui.theme import render_split_market_dataframe

    render_split_market_dataframe(up_df, ticker_col="代码")

with c_dn:
    st.markdown('<div class="rv-card-title" style="color:#FB7185;">🔴 弱势领跌 TOP 5</div>', unsafe_allow_html=True)
    dn_df = pd.DataFrame(
        [
            {"代码": r["ticker"], "名称": get_ticker_name(r["ticker"]), "当日(%)": f"{float(r['chg_1d_pct']):+.2f}%", "现价": r["last_price"]}
            for r in review.get("top_losers", [])
        ]
    )
    from quant_studio.ui.theme import render_split_market_dataframe

    render_split_market_dataframe(dn_df, ticker_col="代码")

# ==================== ROW 3: 4. 主线 / 次主线 / 观察 / 风险方向 4 宫格 ====================
st.markdown('<div class="rv-card-title" style="margin-top:8px;">4. 主线 / 次主线 / 观察 / 风险方向轮动裁定</div>', unsafe_allow_html=True)
t_cards = review.get("theme_cards", [])
if t_cards:
    cols_t = st.columns(len(t_cards))
    for col_box, tc in zip(cols_t, t_cards):
        pill_cls = f"rv-{tc.get('color', 'cyan')}"
        chips = "".join(f'<span class="rv-chip">{format_ticker_label(tk)}</span>' for tk in tc.get("leaders", []))
        col_box.markdown(
            f"""
            <div class="rv-card">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                    <span class="rv-pill {pill_cls}">{tc['role']}</span>
                    <span class="qs-mono" style="font-size:0.75rem;color:#94A3B8;">综合分 {tc.get('theme_score', 0):+.1f}</span>
                </div>
                <div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;margin-bottom:6px;">{tc['icon']} {tc['theme_cn']}</div>
                <div class="qs-mono" style="font-size:0.76rem;color:#CBD5E1;margin-bottom:6px;">
                    当日 {tc['avg_1d_pct']:+.1f}% ｜ 5日 {tc['avg_5d_pct']:+.1f}% ｜ 20日 {tc.get('avg_20d_pct', 0):+.1f}%
                </div>
                <div style="font-size:0.78rem;color:#94A3B8;margin-bottom:8px;">
                    宽度：<b>{tc['up_count']}/{tc['count']}</b> 上涨 ｜ <b>{tc['above_ma20_count']}/{tc['count']}</b> 站稳MA20
                </div>
                <div style="margin-bottom:10px;">{chips}</div>
                <div style="font-size:0.78rem;font-weight:600;color:#CBD5E1;padding-top:6px;border-top:1px solid rgba(148,163,184,0.12);">
                    {tc['verdict']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==================== ROW 4: 5. 次日观察与证伪 + 6. 股票池三色更新 ====================
r4_l, r4_r = st.columns([1.05, 1.0])
with r4_l:
    watch_html = "".join(f"<li style='margin-bottom:6px;'>{x}</li>" for x in review.get("next_day_watch", []))
    falsify_html = "".join(f"<li style='margin-bottom:6px;'>{x}</li>" for x in review.get("falsification_triggers", []))
    st.markdown(
        f"""
        <div class="rv-card">
            <div class="rv-card-title">5. 次日观察与证伪条件 <span class="rv-pill rv-amber">NEXT-DAY PLAYBOOK</span></div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
                <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.28);border-radius:8px;padding:10px 12px;">
                    <div style="color:#34D399;font-weight:700;font-size:0.85rem;margin-bottom:6px;">🟢 次日三大观察</div>
                    <ul style="margin:0;padding-left:16px;font-size:0.81rem;color:#CBD5E1;line-height:1.5;">{watch_html}</ul>
                </div>
                <div style="background:rgba(244,63,94,0.08);border:1px solid rgba(244,63,94,0.28);border-radius:8px;padding:10px 12px;">
                    <div style="color:#FB7185;font-weight:700;font-size:0.85rem;margin-bottom:6px;">🔴 证伪条件（重点预警）</div>
                    <ul style="margin:0;padding-left:16px;font-size:0.81rem;color:#CBD5E1;line-height:1.5;">{falsify_html}</ul>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with r4_r:
    pu = review.get("pool_updates", {})
    up_chips = "".join(
        f"<div class='qs-mono' style='font-size:0.78rem;margin:4px 0;color:#34D399;'>{format_ticker_label(x['ticker'])} ({x['chg_5d_pct']:+.1f}%)</div>"
        for x in pu.get("upgraded", [])
    )
    hw_chips = "".join(
        f"<div class='qs-mono' style='font-size:0.78rem;margin:4px 0;color:#FBBF24;'>{format_ticker_label(x['ticker'])} ({x['chg_5d_pct']:+.1f}%)</div>"
        for x in pu.get("hold_watch", [])
    )
    dn_chips = "".join(
        f"<div class='qs-mono' style='font-size:0.78rem;margin:4px 0;color:#FB7185;'>{format_ticker_label(x['ticker'])} ({x['chg_5d_pct']:+.1f}%)</div>"
        for x in pu.get("downgraded", [])
    )
    st.markdown(
        f"""
        <div class="rv-card">
            <div class="rv-card-title">6. 股票池三色更新 <span class="rv-pill rv-green">WATCHLIST DIFF</span></div>
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;text-align:center;">
                <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.28);border-radius:8px;padding:10px 8px;">
                    <div style="color:#34D399;font-weight:700;font-size:0.82rem;margin-bottom:6px;">🟢 新补入/可买</div>
                    {up_chips or '<span style="color:#64748B;font-size:0.78rem;">暂无</span>'}
                </div>
                <div style="background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.28);border-radius:8px;padding:10px 8px;">
                    <div style="color:#FBBF24;font-weight:700;font-size:0.82rem;margin-bottom:6px;">🟡 保留观察</div>
                    {hw_chips or '<span style="color:#64748B;font-size:0.78rem;">暂无</span>'}
                </div>
                <div style="background:rgba(244,63,94,0.08);border:1px solid rgba(244,63,94,0.28);border-radius:8px;padding:10px 8px;">
                    <div style="color:#FB7185;font-weight:700;font-size:0.82rem;margin-bottom:6px;">🔴 降级/风险</div>
                    {dn_chips or '<span style="color:#64748B;font-size:0.78rem;">暂无</span>'}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==================== ROW 5: 7. 底部红框：市场风险与参与边界 ====================
st.markdown(
    f"""
    <div class="rv-risk-banner">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <span style="color:#FB7185;font-weight:700;font-size:0.95rem;">7. 市场风险与参与边界</span>
            <span class="rv-pill rv-red">风险等级：{risk_lvl}</span>
        </div>
        <div style="font-size:0.86rem;color:#F1F5F9;line-height:1.6;">
            {review.get("risk_boundary", "")}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
