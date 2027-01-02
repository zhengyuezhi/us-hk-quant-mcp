import importlib
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import quant_studio as _qs_root
import quant_studio.analytics.action_ticket as _at_mod
import quant_studio.analytics.fundamental_quality as _fq_mod
import quant_studio.analytics.fusion_engine as _fe_mod
import quant_studio.data.alt_fundamentals as _altf_mod
import quant_studio.data.cn_free_feeds as _cn_mod
import quant_studio.data.fundamentals as _fund_mod
import quant_studio.data.geo_politics as _geo_mod
import quant_studio.data.hk_sentiment as _hk_sent_mod
import quant_studio.data.news_events as _nw_ev_mod
import quant_studio.data.sec_edgar as _sec_mod
import quant_studio.ui.shared_cache as _sc_mod
import quant_studio.ui.theme as _th_mod

if getattr(_qs_root, "APP_VERSION", "") != "6.0.1" or getattr(_sc_mod, "_SHARED_CACHE_REV", 0) < 14:
    for _m in (
        _qs_root, _cn_mod, _geo_mod, _altf_mod, _fund_mod, _fq_mod,
        _nw_ev_mod, _hk_sent_mod, _sec_mod, _at_mod, _fe_mod, _th_mod, _sc_mod,
    ):
        try:
            importlib.reload(_m)
        except Exception:
            pass

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analytics.action_ticket import (
    ActionTicket,
    build_action_ticket,
    evaluate_market_gate,
    overlay_action_ticket_on_chart,
)
from quant_studio.analytics.flip_confirm import evaluate_flip_confirmation
from quant_studio.analytics.fusion_engine import FusedDecisionReport
from quant_studio.analytics.signal_audit import evaluate_signal_ledger
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.data.watchlist import add_hk_watchlist, load_hk_watchlist, remove_hk_watchlist
from quant_studio.ops.price_alerts import get_alert, remove_alert, upsert_alert_from_ticket
from quant_studio.screener.universe import UniverseManager
from quant_studio.ui.shared_cache import (
    cached_directional,
    cached_five_day_forecast,
    cached_fusion_evaluate,
    cached_stock_context,
    clear_realtime_market_caches,
    current_utc_stamp,
    render_admin_gate,
    render_glossary_and_disclaimer,
)
from quant_studio.ui.theme import inject_terminal_theme, render_page_header, style_terminal_chart

st.set_page_config(page_title="Alpha Terminal · 统一融合终端", page_icon="⚡", layout="wide")
inject_terminal_theme()

render_page_header(
    title="Alpha Terminal · 多源信号融合投研终端",
    subtitle="双轨直白交易执行单 × 大盘弱势门禁 × 多周期共振 × 样本外校准 5日概率 × SEC/港股筹码 × 财报排雷",
    badge_text="准实时分层缓存 · 生产版",
    badge_level="green",
)

MAX_SCAN_TARGETS = 25
MAX_LIVE_RADAR_TARGETS = 10


def _session_banner() -> str:
    now_utc = datetime.now(timezone.utc)
    hk_now = now_utc.astimezone(ZoneInfo("Asia/Hong_Kong"))
    ny_now = now_utc.astimezone(ZoneInfo("America/New_York"))
    hk_mins = hk_now.hour * 60 + hk_now.minute
    us_mins = ny_now.hour * 60 + ny_now.minute
    hk_open = hk_now.weekday() < 5 and ((570 <= hk_mins <= 720) or (780 <= hk_mins <= 970))
    us_open = ny_now.weekday() < 5 and (570 <= us_mins <= 960)
    return (
        f"港股 {'🟢 交易中' if hk_open else '⚪ 休市/盘外'} ({hk_now.strftime('%H:%M')} HKT) · "
        f"美股 {'🟢 交易中' if us_open else '⚪ 休市/盘外'} ({ny_now.strftime('%H:%M')} ET)"
    )


def _is_flip_event(status: str) -> bool:
    text = (status or "").lower()
    return any(k in text for k in ("转多", "转空", "flip", "reversal", "多转空", "空转多"))


def _build_candlestick_fig(
    dir_rep,
    intra_iv: str,
    ticket: ActionTicket | None = None,
    show_ticket_levels: bool = True,
) -> go.Figure:
    df_plot = dir_rep.df.tail(85)
    fig_k = go.Figure()
    fig_k.add_trace(
        go.Candlestick(
            x=df_plot.index,
            open=df_plot["Open"],
            high=df_plot["High"],
            low=df_plot["Low"],
            close=df_plot["Close"],
            name="K线",
        )
    )
    fig_k.add_trace(go.Scatter(x=df_plot.index, y=df_plot["ema20"], name="EMA20", line=dict(color="#2962FF", width=1.5)))
    if dir_rep.vwap is not None:
        fig_k.add_trace(go.Scatter(x=df_plot.index, y=df_plot["vwap"], name="VWAP", line=dict(color="#AB47BC", dash="dot")))
    fig_k.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["st_line"].where(df_plot["st_dir"] == 1),
            name="多头防守轨",
            line=dict(color="#00E676", width=2),
        )
    )
    fig_k.add_trace(
        go.Scatter(
            x=df_plot.index,
            y=df_plot["st_line"].where(df_plot["st_dir"] == -1),
            name="空头压制轨",
            line=dict(color="#FF5252", width=2),
        )
    )
    fig_k.update_layout(
        title=f"{dir_rep.ticker} ({intra_iv}) · {dir_rep.flip_status} · 临界价 {dir_rep.flip_trigger_price}",
        xaxis_rangeslider_visible=False,
    )
    if show_ticket_levels and ticket is not None:
        fig_k = overlay_action_ticket_on_chart(fig_k, ticket)
    return fig_k


def _build_markdown_report(
    f_rep: FusedDecisionReport,
    dir_rep,
    fc_rep,
    fq_rep,
    nw_rep,
    flip_conf=None,
    health_rep=None,
    ticket: ActionTicket | None = None,
) -> str:
    lines = [
        f"# {f_rep.ticker} 量化融合诊断简报（{f_rep.as_of_time}）",
        "",
        f"- **当前价格**：`{f_rep.last_price}`",
        f"- **融合总分**：`{f_rep.fusion_score:+.1f}`（置信度 `{f_rep.conviction_pct}%` / 跨源分歧 `{f_rep.conflict_pct}%` / 数据覆盖 `{f_rep.data_coverage_pct}%`）",
        f"- **统一建议**：{f_rep.action}（单票仓位上限 `{f_rep.max_position_pct}%`）",
        f"- **翻转状态**：{f_rep.flip_status}｜临界翻转价 `{f_rep.flip_trigger_price}`｜2×ATR 止损 `{f_rep.stop_loss}`｜2R 目标 `{f_rep.take_profit_2r}`",
    ]
    if ticket is not None:
        hz_cn = "短期 (2–8天)" if ticket.horizon == "short_term" else "中长期 (15–50天)"
        lines.extend(
            [
                "",
                f"## 直白交易执行单（{ticket.mode} · {hz_cn}）",
                f"- **核心结论**：{ticket.headline}",
                f"- **人话解读**：{ticket.one_liner}",
                f"- **大盘门禁**：{ticket.market_gate_note or '未启用'}",
                f"- **理想买点区间**：`{ticket.ideal_buy_low} ~ {ticket.ideal_buy_high}`｜**突破追击价**：`{ticket.breakout_buy_price}`",
                f"- **止损价**：`{ticket.stop_loss_price}`｜**触发/含费保本位**：`{ticket.breakeven_trigger_price} / {ticket.net_breakeven_price}`｜**TP1/TP2**：`{ticket.tp1_price} / {ticket.tp2_price}`",
                f"- **分批节奏**：{ticket.batch_plan}",
            ]
        )
    if flip_conf is not None:
        lines.append(f"- **翻转确认等级**：{flip_conf.label}")
    if health_rep is not None:
        health_note = "正常" if (health_rep.ok and not health_rep.flags) else "；".join(health_rep.flags)
        lines.append(f"- **数据哨兵**：来源 `{health_rep.source}`｜尾K `{health_rep.last_bar_time}`｜状态：{health_note}")
    lines.extend(
        [
            f"- **基本面质量**：{fq_rep.grade}（{fq_rep.quality_score} 分）",
            f"- **新闻舆情**：{nw_rep.sentiment_label}（{nw_rep.sentiment_score} 分，高相关新闻 {nw_rep.matched_count} 条）",
        ]
    )
    if fc_rep:
        lines.append(
            f"- **未来 5 日概率锥**：上涨概率 `{fc_rep.prob_up_5d_pct}%`｜P10~P90 `[{fc_rep.p10_5d_price}, {fc_rep.p90_5d_price}]`｜样本外胜率 `{fc_rep.oos_directional_accuracy_pct}%`（Brier `{fc_rep.brier_score}`）"
        )
    lines.extend(["", "## 动态调策与风控标签", f"- {dir_rep.strategy_adjustment}"])
    for fl in f_rep.flags:
        lines.append(f"- {fl}")
    lines.extend(["", "> 免责声明：本报告由量化模型自动生成，仅作投研参考，不构成投资建议。"])
    return "\n".join(lines)


def _bump_realtime_bust(clear_cache: bool = True) -> int:
    if clear_cache:
        clear_realtime_market_caches()
    st.session_state["realtime_bust_token"] = int(st.session_state.get("realtime_bust_token", 0)) + 1
    return st.session_state["realtime_bust_token"]


if "realtime_bust_token" not in st.session_state:
    st.session_state["realtime_bust_token"] = 0
if "last_detail_snapshots" not in st.session_state:
    st.session_state["last_detail_snapshots"] = {}

# ==================== 侧边栏：参数 + 管理员权限锁 + 港股自选池 ====================
with st.sidebar:
    st.subheader("⚙️ 融合扫描配置")
    is_admin = render_admin_gate(sidebar_key="alpha_admin_pwd")

    presets = ["自定义自选", "港股自选池 (云端)"] + list(UniverseManager.list_presets())
    pool_choice = st.selectbox("选择扫描股票池", presets, index=0)
    custom_raw = st.text_input(
        f"自定义代码（逗号分隔，最多 {MAX_SCAN_TARGETS} 只）",
        value="NVDA, AAPL, MSFT, TSLA, 0700.HK, 9988.HK, 06166.HK",
        disabled=(pool_choice != "自定义自选"),
    )
    merge_watchlist_in_custom = st.checkbox(
        "自定义模式下自动合并港股自选池",
        value=False,
        disabled=(pool_choice != "自定义自选"),
    )
    intra_iv = st.selectbox("盘中共振周期", ["15m", "30m", "1h", "1d"], index=2)
    force_realtime = st.checkbox("⚡ 强制实时拉取（跳过行情缓存）", value=False)
    auto_refresh_sec = st.selectbox(
        "⏱️ 雷达自动刷新频率",
        options=[0, 60, 120, 300],
        format_func=lambda x: "关闭（手动触发）" if x == 0 else f"每 {x} 秒局部刷新（前 {MAX_LIVE_RADAR_TARGETS} 只）",
        index=0,
    )
    base_cap = st.slider("单票基础仓位上限 (%)", 5.0, 25.0, 15.0, step=1.0)
    hide_veto = st.checkbox("排行表自动隐藏避雷熔断标的", value=False)
    only_flip_rows = st.checkbox("排行表仅看「多转空 / 空转多」信号", value=False)

    st.markdown("---")
    st.subheader("🇭🇰 港股盘后同步自选池")
    if "visitor_hk_wl" not in st.session_state:
        st.session_state["visitor_hk_wl"] = load_hk_watchlist()
    hk_wl = load_hk_watchlist() if is_admin else st.session_state["visitor_hk_wl"]

    if hk_wl:
        st.caption(f"当前共 {len(hk_wl)} 只（{'管理员同步模式' if is_admin else '访客本地试用模式'}）")
    else:
        st.caption("当前自选池为空，请先在下方添加港股。")

    new_hk = st.text_input("添加港股（如 01211 / 09988）", value="", key="alpha_add_hk")
    if st.button("➕ 加入自选池", width="stretch") and new_hk.strip():
        if is_admin:
            ok, msg = add_hk_watchlist(new_hk)
            (st.success if ok else st.warning)(msg)
        else:
            sym = normalize_ticker(new_hk)
            if sym.endswith(".HK") and sym not in st.session_state["visitor_hk_wl"]:
                st.session_state["visitor_hk_wl"].append(sym)
                st.info(f"已加入当前浏览器试用列表：{sym}")
        st.rerun()

    if len(hk_wl) > 0:
        del_hk = st.selectbox("已有自选股", hk_wl, key="alpha_del_hk")
        if st.button("🗑️ 移出自选池", width="stretch"):
            if is_admin:
                ok, msg = remove_hk_watchlist(del_hk)
                (st.success if ok else st.warning)(msg)
            else:
                st.session_state["visitor_hk_wl"] = [x for x in st.session_state["visitor_hk_wl"] if x != del_hk]
            st.rerun()

# 解析目标池（保序去重 + 支持合并自选池）
empty_cloud_hk_pool = (pool_choice == "港股自选池 (云端)") and (len(hk_wl) == 0)

if pool_choice == "自定义自选":
    raw_list = [x.strip() for x in custom_raw.split(",") if x.strip()]
    if merge_watchlist_in_custom:
        raw_list.extend(hk_wl)
elif pool_choice == "港股自选池 (云端)":
    raw_list = list(hk_wl)
else:
    raw_list = list(UniverseManager.resolve(universe_name=pool_choice))

scan_targets: list[str] = []
seen_tickers: set[str] = set()
for raw_t in raw_list:
    norm_t = normalize_ticker(raw_t)
    if norm_t and norm_t not in seen_tickers:
        seen_tickers.add(norm_t)
        scan_targets.append(norm_t)
    if len(scan_targets) >= MAX_SCAN_TARGETS:
        break

if empty_cloud_hk_pool:
    st.info("港股自选池当前为 0 只，已禁用空扫。请先在左侧边栏添加港股，或切换至「自定义自选」/预设股票池。")

scan_signature = (tuple(scan_targets), intra_iv, float(base_cap))

# ==================== 上半区：准实时局部轮询雷达（可选） + 批量融合排行 ====================
if auto_refresh_sec > 0 and scan_targets and not empty_cloud_hk_pool:
    @st.fragment(run_every=f"{auto_refresh_sec}s")
    def _live_radar_fragment() -> None:
        live_rows = []
        confirmed_alerts = []
        live_errors = []
        bust = int(st.session_state.get("realtime_bust_token", 0))
        mds = MarketDataService()
        health_period = "60d" if intra_iv != "1d" else "1y"

        for tk in scan_targets[:MAX_LIVE_RADAR_TARGETS]:
            try:
                rep = cached_fusion_evaluate(
                    tk,
                    intraday_interval=intra_iv,
                    base_single_cap_pct=base_cap,
                    force_refresh=False,
                    bust_token=bust,
                )
                d_rep = cached_directional(
                    tk,
                    interval=intra_iv,
                    force_refresh=False,
                    bust_token=bust,
                )
                conf = evaluate_flip_confirmation(d_rep)
                _, h_rep = mds.get_ohlcv_with_health(tk, period=health_period, interval=intra_iv, force_refresh=False)

                if hide_veto and rep.hard_veto:
                    continue
                if only_flip_rows and not (_is_flip_event(rep.flip_status) or conf.stage != "continuation"):
                    continue

                if conf.allow_alert:
                    confirmed_alerts.append(f"{rep.ticker}（{conf.label} @ {rep.flip_trigger_price}）")

                live_rows.append(
                    {
                        "代码": rep.ticker,
                        "现价": rep.last_price,
                        "融合总分": rep.fusion_score,
                        "翻转确认": conf.label,
                        "临界翻转价": rep.flip_trigger_price,
                        "建议上限%": rep.max_position_pct,
                        "数据健康": "🟢 正常" if (h_rep.ok and not h_rep.flags) else f"⚠️ {h_rep.source}",
                        "尾K时间": h_rep.last_bar_time,
                    }
                )
            except Exception as exc:
                live_errors.append(f"{tk}: {exc}")

        st.markdown(f"#### 📡 准实时局部轮询雷达（每 {auto_refresh_sec}s 自动刷新 · 前 {min(len(scan_targets), MAX_LIVE_RADAR_TARGETS)} 只）")
        st.caption(f"{_session_banner()} · 最近轮询：`{current_utc_stamp()}` · 周期：`{intra_iv}`")
        if confirmed_alerts:
            st.error(f"🚨 **收盘确认换挡信号**：{'、'.join(confirmed_alerts)}")
        if live_rows:
            _th_mod.render_split_market_dataframe(
                pd.DataFrame(live_rows).sort_values("融合总分", ascending=False),
                ticker_col="代码",
            )
        else:
            st.info("当前局部轮询筛选条件下暂无匹配标的。")
        if live_errors:
            st.caption(f"轮询跳过：{'; '.join(live_errors[:3])}")

    _live_radar_fragment()
    st.markdown("---")

c_btn1, c_btn2 = st.columns([1.7, 3.3])
run_scan = c_btn1.button(
    f"⚡ 一键融合扫描 ({len(scan_targets)} 只标的)",
    type="primary",
    width="stretch",
    disabled=(len(scan_targets) == 0 or empty_cloud_hk_pool),
)
ttl_label = "45s 盘中档" if intra_iv in {"15m", "30m"} else ("120s 1h档" if intra_iv == "1h" else "300s 日线档")
mode_label = "强制直连实时" if force_realtime else f"共享缓存 ({ttl_label})"
c_btn2.caption(f"{_session_banner()} · 当前模式：{mode_label}（SEC/筹码保持长缓存）。")

if run_scan:
    bust = _bump_realtime_bust(clear_cache=force_realtime)

    results: dict[str, FusedDecisionReport] = {}
    confirm_map: dict[str, str] = {}
    errors: list[str] = []
    prog = st.progress(0.0, text="正在启动多源融合扫描...")
    sleep_sec = 0.25 if force_realtime else 0.05

    for i, raw_t in enumerate(scan_targets):
        prog.progress((i + 1) / max(len(scan_targets), 1), text=f"正在融合分析 {raw_t} ({i + 1}/{len(scan_targets)})...")
        try:
            rep = cached_fusion_evaluate(
                raw_t,
                intraday_interval=intra_iv,
                base_single_cap_pct=base_cap,
                force_refresh=force_realtime,
                bust_token=bust,
            )
            results[rep.ticker] = rep
            try:
                d_rep = cached_directional(
                    raw_t,
                    interval=intra_iv,
                    force_refresh=False,
                    bust_token=bust,
                )
                confirm_map[rep.ticker] = evaluate_flip_confirmation(d_rep).label
            except Exception:
                confirm_map[rep.ticker] = rep.flip_status
            time.sleep(sleep_sec)
        except Exception as exc:
            errors.append(f"{raw_t}: {exc}")

    prog.empty()
    st.session_state["alpha_scan_sig"] = scan_signature
    st.session_state["alpha_scan_results"] = results
    st.session_state["alpha_scan_confirms"] = confirm_map
    st.session_state["alpha_scan_errors"] = errors
    st.session_state["alpha_scan_fetched_at"] = current_utc_stamp()
    st.session_state["alpha_scan_was_realtime"] = force_realtime

scan_map: dict[str, FusedDecisionReport] = st.session_state.get("alpha_scan_results", {})
scan_confirms: dict[str, str] = st.session_state.get("alpha_scan_confirms", {})
cached_sig = st.session_state.get("alpha_scan_sig")
if scan_map and cached_sig != scan_signature:
    st.caption("ℹ️ 当前侧边栏名单或参数已变更，上方结果仍为上次扫描快照；点击按钮可刷新。")

if scan_map:
    fetched_at = st.session_state.get("alpha_scan_fetched_at", "未知")
    was_rt = "实时直连" if st.session_state.get("alpha_scan_was_realtime") else "共享缓存"
    st.caption(f"🕒 最近扫描时间：`{fetched_at}` · 来源：`{was_rt}` · 提示：`15m/30m` 翻转偏预警，建议结合 `1h/1d` 确认。")

    flip_reps = [rep for rep in scan_map.values() if _is_flip_event(rep.flip_status)]
    if flip_reps:
        flip_labels = "、".join(f"{r.ticker}（{r.flip_status} @ {r.flip_trigger_price}）" for r in flip_reps)
        st.warning(f"🔄 **本轮探测到多空翻转信号**：{flip_labels}")
    else:
        st.caption("🔄 本轮扫描暂无刚触发的「多转空 / 空转多」信号，当前均处于趋势延续或震荡观察区间。")

    rows = []
    for rep in scan_map.values():
        if hide_veto and rep.hard_veto:
            continue
        if only_flip_rows and not _is_flip_event(rep.flip_status):
            continue
        rows.append(
            {
                "代码": rep.ticker,
                "现价": rep.last_price,
                "融合总分": rep.fusion_score,
                "操作指令": rep.action,
                "置信度%": rep.conviction_pct,
                "分歧度%": rep.conflict_pct,
                "覆盖率%": rep.data_coverage_pct,
                "建议上限%": rep.max_position_pct,
                "翻转状态": rep.flip_status,
                "翻转确认": scan_confirms.get(rep.ticker, rep.flip_status),
                "临界翻转价": rep.flip_trigger_price,
                "参考止损": rep.stop_loss,
                "2R目标": rep.take_profit_2r,
                "截面时间": rep.as_of_time,
            }
        )
    if rows:
        rank_df = pd.DataFrame(rows).sort_values("融合总分", ascending=False)
        _th_mod.render_split_market_dataframe(rank_df, ticker_col="代码")
    else:
        st.info("当前筛选条件下没有匹配的标的（可取消「仅看多转空/空转多」或「隐藏避雷熔断」）。")

    for err in st.session_state.get("alpha_scan_errors", []):
        st.warning(f"跳过 {err}")

st.markdown("---")

# ==================== 下半区：单票直白执行单 & 全维度融合诊断 ====================
st.subheader("🔬 单票直白交易决策与全维度诊断")
d_c1, d_c2, d_c3 = st.columns([2, 2, 1])
default_tk = next(iter(scan_map.keys()), "NVDA")
picked = d_c1.selectbox("从扫描结果快速切换", list(scan_map.keys())) if scan_map else default_tk
manual_tk = d_c2.text_input("或直接输入任意美港股代码", value=picked)
diagnose_btn = d_c3.button("🔍 深度诊断", type="primary", width="stretch")

active_ticker = normalize_ticker(manual_tk or picked)
if diagnose_btn and active_ticker:
    st.session_state["alpha_active_detail_ticker"] = active_ticker

should_render_detail = (
    diagnose_btn
    or (active_ticker in scan_map)
    or (bool(active_ticker) and st.session_state.get("alpha_active_detail_ticker") == active_ticker)
)

if should_render_detail:
    bust = _bump_realtime_bust(clear_cache=force_realtime) if diagnose_btn else int(st.session_state["realtime_bust_token"])
    mds = MarketDataService()

    with st.spinner(f"正在加载 {active_ticker} 全维度融合诊断视图..."):
        f_rep = cached_fusion_evaluate(
            active_ticker,
            intraday_interval=intra_iv,
            base_single_cap_pct=base_cap,
            force_refresh=force_realtime,
            bust_token=bust,
        )
        dir_rep = cached_directional(
            active_ticker,
            interval=intra_iv,
            force_refresh=force_realtime,
            bust_token=bust,
        )
        flip_conf = evaluate_flip_confirmation(dir_rep)
        _, health_rep = mds.get_ohlcv_with_health(
            active_ticker,
            period="60d" if intra_iv != "1d" else "1y",
            interval=intra_iv,
            force_refresh=False,
        )
        fc_rep = None
        try:
            fc_rep = cached_five_day_forecast(
                active_ticker,
                period="2y",
                force_refresh=force_realtime,
                bust_token=bust,
            )
        except Exception:
            pass
        sec_rep, hk_rep, fq_rep, nw_rep = cached_stock_context(
            active_ticker,
            force_refresh=force_realtime,
            bust_token=bust,
        )

    prev_snap = st.session_state["last_detail_snapshots"].get(active_ticker)
    delta_hint = ""
    if prev_snap:
        px_diff = float(f_rep.last_price) - float(prev_snap["last_price"])
        sc_diff = float(f_rep.fusion_score) - float(prev_snap["fusion_score"])
        delta_hint = f" · 较上次快照：现价 `{px_diff:+.2f}` / 总分 `{sc_diff:+.1f}`（截面 `{prev_snap['as_of_time']}`）"

    st.session_state["last_detail_snapshots"][active_ticker] = {
        "last_price": f_rep.last_price,
        "fusion_score": f_rep.fusion_score,
        "as_of_time": f_rep.as_of_time,
    }

    # P2-7: 一键带入驾驶舱持仓成本算浮动 R（无需手动输入成本与止损）
    try:
        import json as _json
        from pathlib import Path as _Path

        _desk_p = _Path("data/desk_state.json")
        _desk_holdings = []
        if _desk_p.exists():
            _desk_holdings = (_json.loads(_desk_p.read_text(encoding="utf-8")).get("holdings") or [])
        _matched_h = next(
            (h for h in _desk_holdings if normalize_ticker(str(h.get("ticker", ""))) == active_ticker and float(h.get("shares") or 0) > 0),
            None,
        )
        if _matched_h is not None:
            _sh = float(_matched_h.get("shares") or 0.0)
            _cost = float(_matched_h.get("entry_price") or _matched_h.get("avg_cost") or 0.0)
            _sl = float(_matched_h.get("stop_loss") or 0.0)
            _px_now = float(f_rep.last_price)
            _pnl_pct = ((_px_now / _cost) - 1.0) * 100.0 if _cost > 0 else 0.0
            _pnl_cash = (_px_now - _cost) * _sh if _cost > 0 else 0.0
            _risk_1r = (_cost - _sl) if (_cost > 0 and _sl > 0 and _cost > _sl) else (_cost * 0.08 if _cost > 0 else 1.0)
            _float_r = (_px_now - _cost) / max(_risk_1r, 1e-6) if _cost > 0 else 0.0
            _breached_sl = (_sl > 0 and _px_now <= _sl)
            _border = "#EF4444" if _breached_sl else ("#10B981" if _float_r >= 0 else "#F59E0B")
            _status_tag = "🚨 已破止损位" if _breached_sl else ("🟢 浮盈运行" if _float_r >= 0 else "🟠 浮亏观察")
            st.markdown(
                f"""
                <div style="padding:10px 14px;border-radius:8px;background:rgba(15,23,42,0.72);border:1px solid {_border};border-left:4px solid {_border};margin:6px 0 10px 0;">
                  <div style="font-size:0.84rem;font-weight:700;color:#F8FAFC;">
                    📥 已自动带入驾驶舱持仓成本 · {active_ticker}（{_status_tag}）
                  </div>
                  <div class="qs-mono" style="font-size:0.82rem;color:#CBD5E1;margin-top:4px;">
                    持仓 {_sh:g} 股 ｜ 成本 {_cost:.2f} ｜ 止损 {_sl:.2f} ｜ 现价 {_px_now:.2f} ｜ 浮盈亏 {_pnl_pct:+.2f}%（{_pnl_cash:+.2f}）｜ <b>浮动 R = {_float_r:+.2f}R</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif _desk_holdings:
            _held_tks = [normalize_ticker(str(h.get("ticker", ""))) for h in _desk_holdings if float(h.get("shares") or 0) > 0]
            if _held_tks:
                st.caption(f"💡 驾驶舱当前持仓：`{' / '.join(_held_tks)}`（切换至对应标的即可自动带入成本计算浮动 R，无需手输）。")
    except Exception:
        pass

    # 视图模式 + 短期/中长期双轨切换 + 简报导出占位栏
    c_mode, c_hz, c_dl = st.columns([2.0, 2.0, 1.0])
    view_mode = c_mode.radio(
        "界面模式",
        ["⚡ 直白决策模式", "🔬 专业投研模式"],
        horizontal=True,
        index=0,
        key="alpha_view_mode",
    )
    horizon_label = c_hz.radio(
        "交易周期",
        ["短期 (2–8天)", "中长期 (15–50天)"],
        horizontal=True,
        index=0,
        key="alpha_horizon_mode",
    )
    horizon_key = "short_term" if "短期" in horizon_label else "mid_long_term"
    dl_slot = c_dl.empty()

    gate_open, gate_note = evaluate_market_gate(active_ticker, horizon=horizon_key, mds=mds)
    is_degraded = (not health_rep.ok) or bool(health_rep.flags) or any("降级" in flg for flg in f_rep.flags)
    # 始终优先读取驾驶舱 desk_state.json 的真实持仓（杜绝旧 session/mock 6股 VRT 串入）
    _ticket_holdings = st.session_state.get("cockpit_holdings")
    try:
        import json as _json_tk
        from pathlib import Path as _Path_tk

        _dp_tk = _Path_tk("data/desk_state.json")
        if _dp_tk.exists():
            _dh_tk = _json_tk.loads(_dp_tk.read_text(encoding="utf-8")).get("holdings") or []
            if _dh_tk:
                _ticket_holdings = [
                    {
                        "ticker": str(h.get("ticker", "")),
                        "shares": float(h.get("shares") or 0.0),
                        "avg_cost": float(h.get("entry_price") or h.get("avg_cost") or 0.0),
                    }
                    for h in _dh_tk
                    if float(h.get("shares") or 0.0) > 0
                ]
    except Exception:
        pass
    ticket = build_action_ticket(
        f_rep,
        dir_rep,
        session_holdings=_ticket_holdings,
        is_data_degraded=is_degraded,
        horizon=horizon_key,
        market_gate_open=gate_open,
        market_gate_note=gate_note,
    )

    md_report = _build_markdown_report(
        f_rep,
        dir_rep,
        fc_rep,
        fq_rep,
        nw_rep,
        flip_conf=flip_conf,
        health_rep=health_rep,
        ticket=ticket,
    )
    dl_slot.download_button(
        "⬇️ 导出诊断简报",
        data=md_report.encode("utf-8"),
        file_name=f"{f_rep.ticker}_{horizon_key}_quant_report.md",
        mime="text/markdown",
        width="stretch",
    )

    st.caption(
        f"🕒 诊断截面：`{f_rep.as_of_time}` · 拉取时间戳：`{current_utc_stamp()}`"
        f" · 模式：`{'实时直连' if force_realtime else '分层缓存'}`{delta_hint}"
    )

    # ==================== 置顶：一屏直白交易执行单 (Action Ticket) ====================
    import importlib as _imp_u
    import quant_studio.screener.universe as _u_mod

    if not hasattr(_u_mod, "_fetch_sina_cn_name"):
        _u_mod = _imp_u.reload(_u_mod)
    _tk_label = _u_mod.format_ticker_label(ticket.ticker)
    with st.container(border=True):
        h_col, btn_col = st.columns([3.4, 1.2])
        src_tag = f"（已联动 {ticket.holding_source}）" if ticket.holding_source else ""
        h_col.markdown(f"### 🎯 {_tk_label} · {horizon_label} · {ticket.mode}{src_tag}：{ticket.headline}")

        existing_alert = get_alert(ticket.ticker)
        if existing_alert is None:
            if btn_col.button(
                "🔔 订阅买卖点到飞书",
                type="primary",
                width="stretch",
                key=f"sub_alert_{ticket.ticker}",
            ):
                upsert_alert_from_ticket(ticket)
                st.success(f"已订阅 {ticket.ticker} 关键点位，盘中触及将自动推送飞书！")
                st.rerun()
        else:
            if btn_col.button(
                "🔕 取消点位订阅",
                width="stretch",
                key=f"unsub_alert_{ticket.ticker}",
            ):
                remove_alert(ticket.ticker)
                st.info(f"已取消 {ticket.ticker} 的到价盯盘。")
                st.rerun()

        if gate_open:
            st.caption(gate_note)
        else:
            st.error(gate_note)

        st.write(ticket.one_liner)
        if ticket.data_trust_warning:
            st.warning(ticket.data_trust_warning)
        if ticket.chase_warning:
            st.warning(f"⚠️ {ticket.chase_warning}")

        tk1, tk2, tk3, tk4 = st.columns(4)
        tk1.metric("理想回踩买点", f"{ticket.ideal_buy_low} ~ {ticket.ideal_buy_high}", f"现价 {ticket.last_price}")
        tk2.metric("突破追击价", f"{ticket.breakout_buy_price}", f"参考股数 {ticket.suggested_shares}")
        tk3.metric("止损价", f"{ticket.stop_loss_price}", "严守风控", delta_color="inverse")
        tk4.metric(
            "第一 / 第二止盈",
            f"{ticket.tp1_price} / {ticket.tp2_price}",
            f"含费保本 {ticket.net_breakeven_price} (触发 {ticket.breakeven_trigger_price})",
        )

        # 6 档分数凯利仓位级别 + 3 态入仓时机提示（立即入仓 vs 等回踩 vs 突破）
        _ptier = getattr(ticket, "position_tier", "")
        _tmode = getattr(ticket, "entry_timing_mode", "")
        _tnote = getattr(ticket, "entry_timing_note", "")
        if _ptier:
            _k_info = f"（0.30×凯利 `{getattr(ticket, 'kelly_raw_pct', 0.0)}%` × 波动率缩放 `{getattr(ticket, 'vol_scale_factor', 1.0)}×`）"
            if _tmode == "IMMEDIATE_ENTRY":
                st.success(f"**🎯 仓位等级：{_ptier}** {_k_info}\n\n{_tnote}")
            elif _ptier.startswith(("🔴", "🟠")):
                st.error(f"**🎯 仓位等级：{_ptier}** {_k_info}\n\n{_tnote}")
            elif _tmode in ("WAIT_PULLBACK", "BREAKOUT_OR_PULLBACK"):
                st.warning(f"**🎯 仓位等级：{_ptier}** {_k_info}\n\n{_tnote}")
            else:
                st.info(f"**🎯 仓位等级：{_ptier}** {_k_info}\n\n{_tnote}")

        st.caption(f"📌 **分批节奏**：{ticket.batch_plan} ｜ **止损执行**：{ticket.stop_loss_rule}")
        if ticket.track_record_note:
            st.caption(ticket.track_record_note)

        with st.expander("📤 什么时候卖？查看 4 档阶梯退出计划", expanded=(view_mode == "⚡ 直白决策模式")):
            for rule in ticket.exit_rules:
                st.markdown(f"- {rule}")

    # ==================== 分支渲染：极简直白模式 vs 专业投研模式 ====================
    # 1 分钟准实时个股事件日历与暴雷/解禁监测（直白与专业双模式均可见）
    try:
        import importlib as _imp
        import quant_studio.data.stock_events as _ev_mod

        if getattr(_ev_mod, "_STOCK_EVENTS_REV", 0) < 6:
            _ev_mod = _imp.reload(_ev_mod)
        ev_cal = _ev_mod.fetch_stock_event_calendar(f_rep.ticker)
        # v3.1 数据可信度 A/B/C 闸门横幅
        try:
            from quant_studio.analytics.v3_quality import evaluate_data_quality as _eval_dq

            _dq = _eval_dq(
                f_rep.ticker,
                fusion_score=f_rep.fusion_score,
                conviction_pct=f_rep.conviction_pct,
                conflict_pct=f_rep.conflict_pct,
                coverage_pct=f_rep.data_coverage_pct,
                hard_veto=f_rep.hard_veto,
                forecast_prob_up_pct=(fc_rep.prob_up_5d_pct if fc_rep else None),
                event_cal=ev_cal,
                account_state_known=False,
            )
            _dq_msg = (
                f"**v3.1 数据可信度闸门：{_dq['grade_label']}** ｜ "
                f"仓位折算 `{int(_dq['position_multiplier'] * 100)}%` ｜ {_dq['summary_reason']}"
            )
            if _dq["grade"] == "A":
                st.success(_dq_msg)
            elif _dq["grade"] == "B":
                st.warning(_dq_msg)
            else:
                st.error(_dq_msg)
        except Exception:
            pass
        crit_flags = ev_cal.get("critical_blowup_flags") or []
        risk_flags = ev_cal.get("risk_flags") or []
        e_days = ev_cal.get("earnings_days")
        lu_date = ev_cal.get("next_lockup_date")
        lu_days = ev_cal.get("next_lockup_days")
        lu_label = ev_cal.get("next_lockup_label") or "已过IPO禁售期"
        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric(
            "下次财报日",
            ev_cal.get("earnings_date") or "暂未披露",
            f"距今 {e_days} 天" if e_days is not None else "ETF或暂无披露",
        )
        ec2.metric(
            "IPO 解禁日",
            lu_date or "已全流通",
            f"距今 {lu_days} 天 · {lu_label}" if lu_days is not None else lu_label,
            delta_color="inverse" if (lu_days is not None and lu_days <= 30) else "off",
        )
        ec3.metric("下次除权除息日", ev_cal.get("ex_dividend_date") or "近期无除息")
        ec4.metric(
            "暴雷 / 减持 / 配股扫描",
            f"{len(crit_flags)} 红牌 / {len(risk_flags)} 提醒",
            "高危暴雷预警" if crit_flags else ("命中风险公告" if risk_flags else "未见异常"),
        )
        if lu_days is not None and 0 <= lu_days <= 30:
            st.error(
                f"🚨 **临近 IPO 解禁日硬警报**：`{_tk_label}` 预计于 **`{lu_date}`**（距今仅 **{lu_days} 天**）"
                f"迎来 **{lu_label}**（上市日 `{ev_cal.get('listing_date')}`），解禁前后抛压极大，严禁重仓博弈！"
            )
        elif lu_days is not None and lu_days <= 90:
            st.warning(
                f"⚠️ **解禁日提前预警**：`{_tk_label}` 预计于 **`{lu_date}`**（距今 **{lu_days} 天**）迎来 **{lu_label}**，提前留意筹码松动。"
            )
        for cf in crit_flags:
            st.error(f"**重大暴雷熔断警报**：{cf}")
        for rf in risk_flags:
            st.warning(rf)
        for pf in ev_cal.get("positive_flags") or []:
            st.success(pf)
        if ev_cal.get("recent_news"):
            with st.expander(f"查看 {_tk_label} 最新财报 / 解禁 / 暴雷动态（{len(ev_cal['recent_news'])} 条）", expanded=False):
                for n in ev_cal["recent_news"]:
                    st.markdown(f"- `{n.get('time', '')}` {n.get('title', '')}")
    except Exception:
        pass

    if view_mode == "⚡ 直白决策模式":
        fig_simple = _build_candlestick_fig(dir_rep, intra_iv, ticket=ticket, show_ticket_levels=True)
        st.plotly_chart(style_terminal_chart(fig_simple, height=460), width="stretch")
        st.caption("已隐藏多因子归因、厚尾概率锥与财报/筹码明细；切换上方「🔬 专业投研模式」可查看完整投研视图。")
    else:
        # 双态翻转确认 + 数据质量哨兵横幅
        if flip_conf.is_confirmed:
            st.success(f"**翻转确认等级**：{flip_conf.label}")
        elif flip_conf.stage == "intrabar_preview":
            st.warning(f"**翻转确认等级**：{flip_conf.label}")
        else:
            st.caption(f"**翻转确认等级**：{flip_conf.label} · **数据哨兵**：来源 `{health_rep.source}` · 尾K `{health_rep.last_bar_time}`")

        if not health_rep.ok or health_rep.flags:
            st.warning(
                f"⚠️ **数据质量哨兵提示**（来源 `{health_rep.source}` · 尾K `{health_rep.last_bar_time}`）："
                f"{'；'.join(health_rep.flags)}"
            )

        if f_rep.hard_veto:
            st.error(f"🚨 **{_tk_label} 触发重大事件避雷熔断，建议仓位已归零**：{f_rep.summary}")
        elif f_rep.fusion_score >= 35:
            st.success(f"**{_tk_label} 综合研判**：{f_rep.summary}")
        elif f_rep.fusion_score <= -35:
            st.warning(f"**{_tk_label} 综合研判**：{f_rep.summary}")
        else:
            st.info(f"**{_tk_label} 综合研判**：{f_rep.summary}")

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("融合总分", f"{f_rep.fusion_score:+.1f}", f"置信 {f_rep.conviction_pct}%")
        k2.metric("最终建议", f_rep.action.split("(")[0].strip().lstrip("🟢🟡🔴⚪ "), f"单票上限 {f_rep.max_position_pct}%")
        k3.metric("跨源分歧 / 覆盖", f"{f_rep.conflict_pct}%", f"覆盖率 {f_rep.data_coverage_pct}%", delta_color="inverse")
        k4.metric("翻转 / 临界价", f"{f_rep.flip_trigger_price}", f"{f_rep.flip_status} ({dir_rep.dist_to_flip_pct:+.2f}%)")
        k5.metric("2×ATR 参考止损", f"{f_rep.stop_loss}", f"2R 目标 {f_rep.take_profit_2r}")
        k6.metric("5日上涨概率", f"{fc_rep.prob_up_5d_pct}%" if fc_rep else "N/A", f"可靠性 {fc_rep.reliability_weight}" if fc_rep else "")

        t1, t2, t3, t4, t5 = st.tabs(
            ["📊 融合归因与风控", "⚡ 多空翻转 K 线", "🔮 5日厚尾概率锥", "🏛️ 财报 · 筹码 · 舆情", "📜 历史信号实盘追踪"]
        )

        with t1:
            col_a, col_b = st.columns([1.2, 1])
            with col_a:
                dim_df = pd.DataFrame(
                    {
                        "维度": list(f_rep.dimension_scores.keys()),
                        "标准化得分": list(f_rep.dimension_scores.values()),
                        "生效权重%": [f_rep.active_weights.get(k, 0.0) for k in f_rep.dimension_scores.keys()],
                    }
                )
                fig_dim = px.bar(
                    dim_df,
                    x="标准化得分",
                    y="维度",
                    orientation="h",
                    text="生效权重%",
                    color="标准化得分",
                    color_continuous_scale=["#FF5252", "#848E9C", "#00E676"],
                    range_color=[-100, 100],
                    title="各正交维度得分与动态重归一化权重",
                )
                fig_dim.update_traces(texttemplate="权重 %{text:.1f}%", textposition="outside")
                st.plotly_chart(style_terminal_chart(fig_dim, height=340), width="stretch")
            with col_b:
                st.markdown("#### 🛡️ 策略执行与风控提示")
                st.write(f"- **大盘门禁**：{gate_note}")
                st.write(f"- **翻转确认**：{flip_conf.label}")
                st.write(f"- **翻转状态**：{f_rep.flip_status}（临界价 `{f_rep.flip_trigger_price}`，距现价 `{dir_rep.dist_to_flip_pct:+.2f}%`）")
                st.write(f"- **动态调策**：{dir_rep.strategy_adjustment}")
                st.write(f"- **多周期共振**：{'🟢 日线与盘中方向一致' if f_rep.mtf_aligned else '🟡 大小周期存在分歧（已自动降权）'}")
                st.write(f"- **数据健康**：{'🟢 正常' if (health_rep.ok and not health_rep.flags) else '⚠️ ' + '；'.join(health_rep.flags)}（尾K `{health_rep.last_bar_time}`）")
                if f_rep.flags:
                    st.markdown("**触发风控/校准标签：**")
                    for fl in f_rep.flags:
                        st.write(f"- {fl}")
                else:
                    st.write("- 当前无异常风控警示。")

        with t2:
            fig_k = _build_candlestick_fig(dir_rep, intra_iv, ticket=ticket, show_ticket_levels=True)
            st.plotly_chart(style_terminal_chart(fig_k, height=440), width="stretch")

        with t3:
            if fc_rep is None:
                st.warning("该标的样本不足，跳过 5 日厚尾概率预测。")
            else:
                st.info(fc_rep.signal_summary)
                c_fc1, c_fc2, c_fc3, c_fc4 = st.columns(4)
                c_fc1.metric("样本外胜率", f"{fc_rep.oos_directional_accuracy_pct}%", f"独立块≈{fc_rep.effective_oos_blocks}")
                c_fc2.metric("Brier 校准分", f"{fc_rep.brier_score}", "越低于 0.25 越准", delta_color="inverse")
                c_fc3.metric("5日 P10 ~ P90", f"{fc_rep.p10_5d_price} ~ {fc_rep.p90_5d_price}")
                c_fc4.metric("Purged CV α", f"{fc_rep.selected_alpha}", f"融合权重 {fc_rep.reliability_weight}")

                hist_df = mds.get_ohlcv(fc_rep.ticker, period="3mo").tail(35)
                if not hist_df.empty:
                    ft = fc_rep.forecast_table
                    x_hist = [d.strftime("%Y-%m-%d") for d in hist_df.index]
                    y_hist = hist_df["Close"].tolist()
                    x_fut = [x_hist[-1]] + ft["预测交易日"].tolist()

                    fig_fc = go.Figure()
                    fig_fc.add_trace(go.Scatter(x=x_hist, y=y_hist, name="历史收盘", line=dict(color="#2962FF", width=2)))
                    fig_fc.add_trace(go.Scatter(x=x_fut, y=[y_hist[-1]] + ft["P90乐观上沿"].tolist(), name="P90 上沿", line=dict(color="#00E676", dash="dot")))
                    fig_fc.add_trace(
                        go.Scatter(
                            x=x_fut,
                            y=[y_hist[-1]] + ft["P10悲观下沿"].tolist(),
                            name="P10 下沿",
                            fill="tonexty",
                            fillcolor="rgba(41, 98, 255, 0.14)",
                            line=dict(color="#FF5252", dash="dot"),
                        )
                    )
                    fig_fc.add_trace(go.Scatter(x=x_fut, y=[y_hist[-1]] + ft["P50中性中枢"].tolist(), name="P50 中枢", line=dict(color="#FFD740", width=2.5, dash="dash")))
                    fig_fc.update_layout(title=f"{fc_rep.ticker} 未来 5 日残差 Bootstrap 厚尾概率锥")
                    st.plotly_chart(style_terminal_chart(fig_fc, height=390), width="stretch")
                else:
                    st.warning("历史行情拉取为空，暂无法绘制概率锥曲线。")

        with t4:
            m_left, m_right = st.columns(2)
            with m_left:
                st.markdown(f"#### 🏛️ 基本面质量：{fq_rep.grade}（{fq_rep.quality_score} 分）")
                if sec_rep:
                    st.write(f"- **SEC CIK**：`{sec_rep.cik}` | 最新报告：`{sec_rep.latest_filing_form}` ({sec_rep.latest_filing_date})")
                    st.write(f"- **营收 / 增速**：`{sec_rep.revenue_b}B` (`{sec_rep.revenue_yoy_pct}%`) | **净利润**：`{sec_rep.net_income_b}B` | **ROE**：`{sec_rep.roe_pct}%`")
                    _f144_cnt = getattr(sec_rep, "form144_count_30d", 0)
                    _f144_dates = getattr(sec_rep, "recent_form144_dates", [])
                    _f144_tag = f"`{_f144_cnt}` 份（最近 {_f144_dates[0]}）" if _f144_cnt > 0 and _f144_dates else f"`{_f144_cnt}` 份"
                    st.write(f"- **近 30 天高管 Form 4 买卖**：`{sec_rep.form4_count_30d}` 份 | **Form 144 拟减持预告**：{_f144_tag}")
                if hk_rep:
                    st.markdown("#### 🇭🇰 港股筹码面（HKEX 沽空 + 披露易南向持股）")
                    ss_txt = f"{hk_rep.short_sell_turnover_hkd_m}M HKD" if hk_rep.short_sell_turnover_hkd_m is not None else "当日未上榜"
                    sb_txt = f"{hk_rep.southbound_hold_ratio_pct}%" if hk_rep.southbound_hold_ratio_pct is not None else "非港股通 / 暂未披露"
                    chg_txt = f"{hk_rep.southbound_5d_chg_pct:+.3f}%" if hk_rep.southbound_5d_chg_pct is not None else "官方日报单日口径"
                    st.write(f"- **数据日期**：`{hk_rep.as_of_date}` | **当日沽空额**：`{ss_txt}`")
                    st.write(f"- **南向持股比例**：`{sb_txt}` | **近 5 日变动**：`{chg_txt}`")
                    _anns = getattr(hk_rep, "recent_announcements", []) or []
                    if _anns:
                        st.markdown("**📜 港交所披露易最新一手官方公告**")
                        for _a in _anns[:4]:
                            _ad, _at, _au = _a.get("date", ""), _a.get("title", ""), _a.get("url", "")
                            if _au:
                                st.markdown(f"- `{_ad}` [{_at}]({_au})")
                            else:
                                st.markdown(f"- `{_ad}` {_at}")
                for hl in fq_rep.highlights:
                    st.success(f"✅ {hl}")
                for rf in fq_rep.red_flags:
                    st.warning(f"⚠️ {rf}")

            with m_right:
                st.markdown(f"#### 📰 舆情与事件避雷：{nw_rep.sentiment_label}（{nw_rep.sentiment_score} 分 · 有效新闻 {nw_rep.matched_count} 条）")
                for vr in nw_rep.veto_reasons:
                    st.error(vr)
                if nw_rep.headlines:
                    for h in nw_rep.headlines:
                        st.write(f"- {h}")
                else:
                    st.caption("近期未检索到高相关公司新闻。")

        with t5:
            st.caption("由每日盘后定时任务自动落盘至 `data/signal_ledger.jsonl`，满 5 个交易日后自动回验真实涨跌幅。")
            stats, audit_df = evaluate_signal_ledger()
            if stats["total"] == 0:
                st.info("暂无历史信号台账记录；等每日飞书日报任务跑过 1 次后，这里会自动累计真实胜率与回验明细。")
            else:
                a1, a2, a3, a4 = st.columns(4)
                a1.metric("累计记录信号", f"{stats['total']} 条")
                a2.metric("已满 5 日可验样本", f"{stats['matured']} 条")
                a3.metric("实盘方向胜率", f"{stats['win_rate_pct']}%")
                a4.metric("看多信号 5 日均收益", f"{stats['avg_long_ret_pct']:+.2f}%")
                st.dataframe(audit_df, width="stretch", hide_index=True)

st.markdown("---")
render_glossary_and_disclaimer()
