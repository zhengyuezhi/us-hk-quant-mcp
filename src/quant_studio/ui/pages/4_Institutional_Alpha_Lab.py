import importlib
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_studio.analytics.cross_sectional_alpha import (
    audit_subfactors_monotonicity,
    build_causal_icir_composite,
)
import quant_studio.analytics.evidence_forecaster as _fc_mod

if not hasattr(_fc_mod, "detect_conflicting_etf_pairs"):
    _fc_mod = importlib.reload(_fc_mod)
EvidenceBasedForecaster = _fc_mod.EvidenceBasedForecaster
LEVERAGED_ETF_CATALOG = _fc_mod.LEVERAGED_ETF_CATALOG
compute_beginner_action_plan = _fc_mod.compute_beginner_action_plan
detect_conflicting_etf_pairs = _fc_mod.detect_conflicting_etf_pairs
from quant_studio.analytics.hrp import compute_hrp_weights, compute_vol_target_leverage
from quant_studio.analytics.institutional_sizing import fetch_upcoming_earnings_days
from quant_studio.config.markets import get_market_rule, normalize_ticker
import quant_studio.data.cache as _cache_mod

if not hasattr(_cache_mod.MarketDataService, "get_snapshot"):
    _cache_mod = importlib.reload(_cache_mod)
MarketDataService = _cache_mod.MarketDataService
from quant_studio.data.provider_registry import MarketDataProviderRouter
from quant_studio.execution_oms import (
    ForwardPaperTracker,
    OMSPreTradeRiskConfig,
    PaperBrokerAdapter,
    PreTradeRiskGate,
)
from quant_studio.portfolio.reconciliation import ExecutionRecord, reconcile_executions
import quant_studio.screener.universe as _universe_mod

if not hasattr(_universe_mod, "format_ticker_label"):
    _universe_mod = importlib.reload(_universe_mod)
UniverseManager = _universe_mod.UniverseManager
format_ticker_label = _universe_mod.format_ticker_label
get_ticker_name = _universe_mod.get_ticker_name
from quant_studio.ui.shared_cache import render_admin_gate
import quant_studio.ui.theme as _theme_mod

if not hasattr(_theme_mod, "render_buy_list_matrix"):
    _theme_mod = importlib.reload(_theme_mod)
inject_terminal_theme = _theme_mod.inject_terminal_theme
render_beginner_4q_card = _theme_mod.render_beginner_4q_card
render_buy_list_matrix = _theme_mod.render_buy_list_matrix
render_page_header = _theme_mod.render_page_header
render_quant_ticket_card = _theme_mod.render_quant_ticket_card
render_section_title = _theme_mod.render_section_title
style_terminal_chart = _theme_mod.style_terminal_chart

st.set_page_config(page_title="Quant Studio Pro · Institutional Alpha Desk", page_icon="◆", layout="wide")
inject_terminal_theme()
render_admin_gate(sidebar_key="inst_alpha_pwd", require_login=True)

render_page_header(
    title="Institutional Alpha & Forecast Desk · 机构级预测与风控实验室",
    subtitle="三重障碍策略预测 × 证据归因瀑布图 × 正交因子 ICIR 门禁 × 树状 HERC × 实盘滑点对账",
    badge_text=f"INSTITUTIONAL DESK · {__import__('quant_studio').MODEL_VERSION}",
    badge_level="green",
    data_source="Tencent/Yahoo · Fail-Closed Fusion + Institutional Snapshot",
)

with st.expander("术语速查 · 10 秒看懂机构指标（小白指南）", expanded=False):
    st.markdown(
        """
        - **先触及止盈胜率 (P_win)**：不是瞎猜明天涨跌，而是假设你按系统给的**止盈价和止损价**拿 20 天，先赚到止盈线的历史概率（超过 **55%** 就算不错，超过 **60%** 胜算很高）。
        - **Conformal 价格区间 (P10 ~ P90)**：你可以理解成“天气预报温度带”——历史上 **80%** 的正常情况下，20 天后的股价都会落在这个区间里，用来判断最坏会跌到哪、最好能涨到哪。
        - **策略期望值 (EV, 单位 R)**：你每愿意承担 **1 块钱**的止损风险，平均能换回多少净收益（`> +0.20R` 才值得出手，负数绝对不做）。
        - **夏普比率 (Sharpe) / 信息比率 (IR)**：赚钱的“性价比”。夏普 `> 0.8` 算优秀，IR `> 0.5` 说明稳定跑赢大盘，不是靠运气。
        - **树状分叉 HERC 配权**：自动识别同涨同跌的股票（比如几只芯片股），把它们打包限额，防止你“以为买了 5 只股很分散，其实全在赌同一个板块”。
        - **实盘对账 (bps)**：`100 bps = 1%`。用来核对“系统算出来的价格”和“你券商实际成交价”差了多少，超过 `15 bps` 说明下单滑点偏大。
        """
    )

tab_fc, tab_ls, tab_alpha, tab_herc, tab_recon, tab_oms = st.tabs(
    [
        "个股预测与算仓",
        "多空双边推荐 & 对冲",
        "因子体检 & 60/40",
        "HERC 防抱团配权",
        "实盘滑点对账",
        "模拟盘 OMS 准入",
    ]
)


@st.cache_data(ttl=1800, show_spinner=False)
def _load_universe_ohlcv(universe_key: str, period: str = "3y") -> dict[str, pd.DataFrame]:
    ds = MarketDataService()
    tickers = UniverseManager.resolve(universe_key)
    out: dict[str, pd.DataFrame] = {}
    for tk in tickers:
        try:
            df = ds.get_ohlcv(tk, period=period)
            if df is not None and len(df) >= 160:
                out[tk] = df
        except Exception:
            continue
    return out


def _load_institutional_snapshot() -> dict | None:
    try:
        from quant_studio.data.snapshot_loader import load_json_snapshot

        snap = load_json_snapshot("institutional_snapshot.json", local_path=Path("data/institutional_snapshot.json"))
        if snap:
            return snap
    except Exception:
        pass
    p = Path("data/institutional_snapshot.json")
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


with tab_fc:
    # 0. 小白最关心问题之一：「今天可以买哪些股票？」（秒读 data-snapshots / 本地预计算 60/40 精选清单）
    _quick_picks: list[str] = ["NVDA", "AAPL", "0700.HK", "MSFT", "0002.HK"]
    _snap = _load_institutional_snapshot()
    if _snap:
        try:
            _tw = _snap.get("combined_target_weights_pct") or {}
            if _tw:
                _quick_picks = list(_tw.keys())[:10]
                render_section_title("", "今日 60/40 防抱团精选配置清单", "INSTANT BUY LIST")
                st.caption(
                    f"基于 10 年跨市场实证双因子 + 树状 HERC 防抱团配权自动筛选（快照更新于 `{_snap.get('generated_at_utc', '')}`），"
                    "并实时过 Fail-Closed 门禁（未达标权重归零标 `NO-TRADE`，无真实胜率则显式标「数据不足」，绝不使用占位值）。"
                )
                from quant_studio.ui.shared_cache import cached_fail_closed_watchlist_rows

                matrix_rows = cached_fail_closed_watchlist_rows(_tw, limit=10)
                render_buy_list_matrix(matrix_rows)
        except Exception:
            pass

    render_section_title("", "单股深度诊断：能不能买/加仓 · 买几股 · 何时卖", "SIGNAL & SIZING DESK")
    f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.2, 1.0])
    quick_options = ["（自定义输入）"] + [format_ticker_label(t) for t in _quick_picks]
    picked_lbl = f1.selectbox("从今日精选清单快选", quick_options, index=1 if _quick_picks else 0)
    picked = picked_lbl.split(" · ")[0] if picked_lbl != "（自定义输入）" else "（自定义输入）"
    custom_tk = f2.text_input(
        "或输入任意代码",
        value=picked if picked != "（自定义输入）" else "NVDA",
        key=f"alpha_custom_tk_{picked}",
        placeholder="如 NVDA / AAPL / 0700.HK",
    )
    raw_ticker = custom_tk.strip() or (picked if picked != "（自定义输入）" else "NVDA")
    user_budget = f3.number_input("计划投入本金（对应币种）", min_value=1000.0, max_value=10_000_000.0, value=20_000.0, step=1000.0)
    max_loss_pct = f4.slider("单笔最多愿亏 (%)", min_value=1, max_value=5, value=2) / 100.0

    h_c1, h_c2 = st.columns([1.4, 1.2])
    already_holding = h_c1.checkbox("我手里已经持有这只股（开启持仓诊股：判断能否加仓/移动止损）", value=False)
    avg_cost = h_c2.number_input(
        "我的持仓成本价", min_value=0.01, max_value=100_000.0, value=120.0, step=1.0, disabled=not already_holding
    )

    # 将 ATR 倍数等专业参数收进折叠区，避免干扰小白决策
    with st.expander("⚙️ 专业参数微调（默认已按 10 年实证设为最优，小白无需修改）", expanded=False):
        adv1, adv2, adv3 = st.columns(3)
        horizon_d = adv1.selectbox("打算持有周期 (交易日)", [10, 20, 40], index=1)
        tp_atr = adv2.number_input("止盈倍数 (ATR)", min_value=1.0, max_value=4.0, value=2.0, step=0.25)
        sl_atr = adv3.number_input("止损倍数 (ATR)", min_value=0.5, max_value=3.0, value=1.5, step=0.25)

    if st.button("一键诊断：能不能买/加仓 + 算好买几股", type="primary"):
        sym = normalize_ticker(raw_ticker)
        rule = get_market_rule(sym)
        uni_name = "ALL_HK" if sym.endswith(".HK") else "ALL_US"
        with st.spinner(f"正在加载 {uni_name} 截面池并拟合 {format_ticker_label(sym)} 的无前视三重障碍预测模型..."):
            try:
                ds = MarketDataService()
                pool = dict(_load_universe_ohlcv(uni_name, period="3y"))
                if sym not in pool:
                    df_sym = ds.get_ohlcv(sym, period="3y")
                    if df_sym is not None and len(df_sym) >= 160:
                        pool[sym] = df_sym
                if sym not in pool:
                    st.error(f"未能获取到 `{sym}` 足够的 3 年历史行情（需至少 160 个交易日），请检查代码是否正确。")
                    st.stop()
                bm_df = ds.get_ohlcv(rule.benchmark_symbol, period="3y")

                fc = EvidenceBasedForecaster(horizon_days=horizon_d, tp_atr_mult=tp_atr, sl_atr_mult=sl_atr)
                rep = fc.forecast_from_frames(sym, pool, bm_df, benchmark_symbol=rule.benchmark_symbol)
                plan = compute_beginner_action_plan(
                    rep,
                    budget=user_budget,
                    max_loss_pct_of_budget=max_loss_pct,
                    already_holding=already_holding,
                    avg_cost=avg_cost if already_holding else None,
                )
            except Exception as exc:
                st.error(f"诊断 `{sym}` 时发生异常：{exc}")
                st.stop()

        # 杠杆 / 反向损耗型 ETF 显式警示（如 SOXL / SOXS / TQQQ / SQQQ）
        if sym in LEVERAGED_ETF_CATALOG:
            _em = LEVERAGED_ETF_CATALOG[sym]
            st.error(
                f"**杠杆/反向损耗型 ETF 机构风控提示**：`{sym}`（{_em['label']}）与 `{_em['pair']}` 互为完全对冲，"
                "严禁同时做多！此类标的日内再平衡存在显著复利波动损耗，系统已自动叠加损耗折算与趋势方向硬门禁，仅限极短线轻仓对冲，切勿当正股长拿。"
            )

        # 财报日历跳空避雷自动检测（未来 7 天内发财报自动预警）
        try:
            edays, edate = fetch_upcoming_earnings_days(sym)
            if edays is not None and 0 <= edays <= 7:
                st.warning(
                    f"⚠️ **财报日历避雷提醒**：`{format_ticker_label(sym)}` 距离下次财报仅剩 **{edays} 天**（预计 `{edate}`），"
                    "财报前后跳空风险极高，建议将上述建议买入股数**减半**或等财报落地后再出手。"
                )
        except Exception:
            pass

        # v3.1 双引擎交叉校验（Evidence Forecaster × FusionSignalEngine）：模型打架时强制降级 🔴 C 级 NO-TRADE · 0 股
        _cross_conflict = False
        _cross_msg = None
        try:
            from quant_studio.analytics.fusion_engine import FusionSignalEngine as _FSE
            from quant_studio.analytics.v3_quality import evaluate_data_quality as _eval_dq
            import quant_studio.data.stock_events as _ev_mod_pre

            if getattr(_ev_mod_pre, "_STOCK_EVENTS_REV", 0) < 6:
                _ev_mod_pre = importlib.reload(_ev_mod_pre)
            _f_cross = _FSE().evaluate(sym, intraday_interval="1h")
            _ev_pre = _ev_mod_pre.fetch_stock_event_calendar(sym)
            _dq_cross = _eval_dq(
                sym,
                fusion_score=_f_cross.fusion_score,
                conviction_pct=_f_cross.conviction_pct,
                conflict_pct=_f_cross.conflict_pct,
                coverage_pct=_f_cross.data_coverage_pct,
                hard_veto=_f_cross.hard_veto,
                forecast_prob_up_pct=rep.win_prob_pct,
                event_cal=_ev_pre,
                account_state_known=False,
            )
            if _dq_cross["grade"] == "C":
                _cross_conflict = True
                plan["recommended_shares"] = 0
                plan["estimated_cost"] = 0.0
                plan["max_loss_cash"] = 0.0
                plan["headline"] = f"🔴 暂时别买（v3.1 C 级拦截 · NO-TRADE · 建议 0 股）"
                plan["coach_advice"] = (
                    f"{_dq_cross['summary_reason']}（20日证据胜率 {rep.win_prob_pct:.1f}% / EV {rep.expected_value_r:+.2f}R "
                    f"vs 多源融合分 {_f_cross.fusion_score:+.1f} / 分歧度 {_f_cross.conflict_pct:.1f}%），按纪律观望不硬凑方向。"
                )
            elif _dq_cross["grade"] == "B" and plan["recommended_shares"] > 0:
                _lot = max(int(plan.get("lot_size") or 1), 1)
                _half = (int(plan["recommended_shares"]) // 2 // _lot) * _lot
                plan["recommended_shares"] = _half
                plan["estimated_cost"] = round(_half * rep.last_price, 2)
                plan["max_loss_cash"] = round(_half * max(rep.last_price - plan["stop_loss_price"], 0.0), 2)
                _cross_msg = f"🟡 **v3.1 数据可信度 B 级（仓位已自动减半）**：{_dq_cross['summary_reason']}（多源融合分 `{_f_cross.fusion_score:+.1f}`）"
            else:
                _cross_msg = f"🟢 **v3.1 双引擎同向共振（A 级可执行）**：20日证据胜率 `{rep.win_prob_pct:.1f}%` × 多源融合分 `{_f_cross.fusion_score:+.1f}` 方向一致。"
        except Exception:
            pass

        # 黄金三段式输出（信息零重复）：1) 傻瓜算仓 4 KPI -> 2) 小白 4 问直答 -> 3) 仪表盘与价格锥图
        _verdict_msg = f"**{plan['headline']}** — {plan['coach_advice']}"
        if "🔴" in plan["headline"]:
            st.error(_verdict_msg)
        elif "🟡" in plan["headline"] or "🟠" in plan["headline"]:
            st.warning(_verdict_msg)
        else:
            st.success(_verdict_msg)
        if _cross_msg:
            (st.warning if _cross_msg.startswith("🟡") else st.info)(_cross_msg)
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("建议买入股数", f"{plan['recommended_shares']} 股", f"每手 {plan['lot_size']} 股")
        p2.metric("预计需要资金", f"{plan['estimated_cost']:,.0f} {plan['currency']}")
        p3.metric("最坏止损最多亏", f"-{plan['max_loss_cash']:,.0f} {plan['currency']}", f"止损价 {plan['stop_loss_price']:.2f}", delta_color="inverse")
        p4.metric("涨到主目标预计赚", f"+{plan['tp2_profit_cash']:,.0f} {plan['currency']}", f"TP1 {plan['tp1_price']:.2f} / TP2 {plan['tp2_price']:.2f}")
        st.caption(plan["volatility_warning"])

        render_beginner_4q_card(
            ticker=format_ticker_label(rep.ticker),
            last_price=rep.last_price,
            win_prob_pct=rep.win_prob_pct,
            expected_value_r=rep.expected_value_r,
            risk_scale=rep.suggested_risk_scale,
            stop_loss=rep.stop_loss_price,
            take_profit=rep.take_profit_price,
            horizon_days=rep.horizon_days,
            top_reason=rep.supporting_evidence[0].label_cn if rep.supporting_evidence else "",
            top_risk=rep.risk_evidence[0].label_cn if rep.risk_evidence else "",
        )
        _oos_ev = rep.oos_validation or {}
        if _oos_ev.get("p_tp_pct") is not None:
            st.caption(
                f"📐 **三分类净期望值 EV 拆解（与 MCP 同口径）**："
                f"`P_TP = {_oos_ev['p_tp_pct']}%` ｜ `P_SL = {_oos_ev['p_sl_pct']}%` ｜ "
                f"`P_到期 = {_oos_ev['p_expiry_pct']}%`（到期均 R `{_oos_ev.get('e_r_given_expiry', 0.0):+.3f}R`）｜ "
                f"扣费净期望 `EV = {rep.expected_value_r:+.3f}R`"
            )

        g_col, cone_col = st.columns([1, 1.5])
        with g_col:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=rep.win_prob_pct,
                    number={"suffix": "%", "font": {"size": 36, "family": "JetBrains Mono"}},
                    delta={"reference": 50.0, "suffix": "% vs 50%"},
                    title={"text": f"{horizon_d}日先触及止盈胜率 (P_win)", "font": {"size": 14}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#38BDF8"},
                        "bgcolor": "rgba(15, 23, 42, 0.7)",
                        "steps": [
                            {"range": [0, 48], "color": "rgba(244, 63, 94, 0.22)"},
                            {"range": [48, 58], "color": "rgba(245, 158, 11, 0.22)"},
                            {"range": [58, 100], "color": "rgba(16, 185, 129, 0.25)"},
                        ],
                    },
                )
            )
            st.plotly_chart(style_terminal_chart(gauge, height=300), width="stretch")

        with cone_col:
            cone = go.Figure()
            cone.add_trace(
                go.Bar(
                    x=[
                        f"止损线 (-{sl_atr:.2g}ATR)",
                        "Conformal P10",
                        "当前价",
                        "Conformal P50",
                        f"止盈线 (+{tp_atr:.2g}ATR)",
                        "Conformal P90",
                    ],
                    y=[rep.stop_loss_price, rep.p10_price, rep.last_price, rep.p50_price, rep.take_profit_price, rep.p90_price],
                    marker_color=["#F43F5E", "#FB7185", "#94A3B8", "#38BDF8", "#10B981", "#34D399"],
                    text=[
                        f"{v:.2f}"
                        for v in [rep.stop_loss_price, rep.p10_price, rep.last_price, rep.p50_price, rep.take_profit_price, rep.p90_price]
                    ],
                    textposition="outside",
                )
            )
            cone.update_layout(title=f"{format_ticker_label(rep.ticker)} 未来 {horizon_d} 日 Conformal 价格区间与策略防线", yaxis_title=rule.currency)
            st.plotly_chart(style_terminal_chart(cone, height=300), width="stretch")

        # 证据归因水平柱状图
        all_ev = rep.supporting_evidence + rep.risk_evidence
        if all_ev:
            ev_sorted = sorted(all_ev, key=lambda x: x.prob_impact_pct)
            ev_fig = go.Figure(
                go.Bar(
                    y=[f"{e.label_cn} (z={e.z_score:+.2f})" for e in ev_sorted],
                    x=[e.prob_impact_pct for e in ev_sorted],
                    orientation="h",
                    marker_color=["#10B981" if e.prob_impact_pct >= 0 else "#F43F5E" for e in ev_sorted],
                    text=[f"{e.prob_impact_pct:+.2f}%" for e in ev_sorted],
                    textposition="outside",
                )
            )
            ev_fig.update_layout(title="可解释证据归因（各因子对胜率的边际贡献 %）", xaxis_title="胜率边际影响 (%)")
            st.plotly_chart(style_terminal_chart(ev_fig, height=290), width="stretch")

        # 个股事件日历与风险动态（财报日 · IPO解禁日 · 除息日 · 暴雷红牌监测，1分钟准实时）
        try:
            import quant_studio.data.stock_events as _ev_mod

            if getattr(_ev_mod, "_STOCK_EVENTS_REV", 0) < 5:
                _ev_mod = importlib.reload(_ev_mod)
            ev_cal = _ev_mod.fetch_stock_event_calendar(sym)
            render_section_title("", f"个股事件日历与暴雷监测 · {format_ticker_label(sym)}", "1MIN LIVE · EARNINGS · LOCKUP · BLOWUP")
            crit_flags = ev_cal.get("critical_blowup_flags") or []
            risk_flags = ev_cal.get("risk_flags") or []
            lu_date = ev_cal.get("next_lockup_date")
            lu_days = ev_cal.get("next_lockup_days")
            lu_label = ev_cal.get("next_lockup_label") or "已过IPO禁售期"
            ec1, ec2, ec3, ec4 = st.columns(4)
            e_days = ev_cal.get("earnings_days")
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
                    f"🚨 **临近 IPO 解禁日硬警报**：`{format_ticker_label(sym)}` 预计于 **`{lu_date}`**（距今仅 **{lu_days} 天**）"
                    f"迎来 **{lu_label}**（上市日 `{ev_cal.get('listing_date')}`），解禁前后抛压极大，严禁重仓博弈！"
                )
            elif lu_days is not None and lu_days <= 90:
                st.warning(
                    f"⚠️ **解禁日提前预警**：`{format_ticker_label(sym)}` 预计于 **`{lu_date}`**（距今 **{lu_days} 天**）迎来 **{lu_label}**，提前留意筹码松动。"
                )
            for cf in crit_flags:
                st.error(f"**重大暴雷熔断警报**：{cf}")
            for rf in risk_flags:
                st.warning(rf)
            for pf in ev_cal.get("positive_flags") or []:
                st.success(pf)
            if ev_cal.get("recent_news"):
                with st.expander(f"查看 {format_ticker_label(sym)} 最新事件与公告动态（{len(ev_cal['recent_news'])} 条）", expanded=False):
                    for n in ev_cal["recent_news"]:
                        st.markdown(f"- `{n.get('time', '')}` {n.get('title', '')}")
        except Exception:
            pass

    # 4. 小白高频刚需：「我的持仓批量巡检」
    st.divider()
    render_section_title("", "我的持仓批量巡检（浮盈亏 · 移动止损 · 互斥对冲检测）", "HOLDINGS PATROL")
    default_holdings = pd.DataFrame(
        [
            {"股票代码": "NVDA", "持仓成本价": 125.0},
            {"股票代码": "0700.HK", "持仓成本价": 400.0},
            {"股票代码": "0941.HK", "持仓成本价": 72.0},
        ]
    )
    hold_df = st.data_editor(default_holdings, num_rows="dynamic", width="stretch", key="beginner_holdings_editor")
    if st.button("一键批量巡检我的持仓", key="btn_patrol_holdings"):
        input_tks = [str(r.get("股票代码", "")).strip() for r in hold_df.dropna().to_dict(orient="records")]
        conflicts = detect_conflicting_etf_pairs(input_tks)
        for t1, t2, under in conflicts:
            st.error(
                f"**检测到互斥多空杠杆 ETF 冲突（`{t1}` ↔ `{t2}` · 标的 `{under}`）**："
                "同时持有 3 倍/2 倍多空对冲 ETF 不会锁定利润，反而会被双边波动率损耗持续吃掉本金，请立即清理其中一侧！"
            )
        with st.spinner("正在批量拉取现价、计算 2×ATR 移动止损与财报风险..."):
            ds_p = MarketDataService()
            patrol_rows = []
            for row in hold_df.dropna().to_dict(orient="records"):
                try:
                    tk = normalize_ticker(str(row["股票代码"]).strip())
                    cost = float(row["持仓成本价"])
                    if not tk or cost <= 0:
                        continue
                    df_h = ds_p.get_ohlcv(tk, period="6mo")
                    if df_h is None or len(df_h) < 25:
                        patrol_rows.append({"股票代码": tk, "公司名称": get_ticker_name(tk), "操作建议": "⚠️ 暂无足够行情数据"})
                        continue
                    last_px = float(df_h["Close"].iloc[-1])
                    high_20 = float(df_h["High"].tail(20).max())
                    tr = pd.concat(
                        [
                            df_h["High"] - df_h["Low"],
                            (df_h["High"] - df_h["Close"].shift(1)).abs(),
                            (df_h["Low"] - df_h["Close"].shift(1)).abs(),
                        ],
                        axis=1,
                    ).max(axis=1)
                    atr14 = float(tr.tail(14).mean())
                    trail_stop = round(max(high_20 - 2.0 * atr14, 0.01), 2)
                    pnl_pct = (last_px / cost - 1.0) * 100.0
                    ma20 = float(df_h["Close"].tail(20).mean())

                    edays, _ = fetch_upcoming_earnings_days(tk)
                    earn_tag = f" ⚠️{edays}天内财报" if (edays is not None and 0 <= edays <= 7) else ""

                    if last_px < trail_stop:
                        advice = f"🔴 已跌破移动止损（{trail_stop:.2f}），建议减仓/止损{earn_tag}"
                    elif pnl_pct >= 8.0 and last_px > ma20:
                        advice = f"🟢 浮盈且站稳20日线，可上移止损至 {max(trail_stop, cost):.2f} 锁利或轻加{earn_tag}"
                    elif pnl_pct <= -6.0:
                        advice = f"🟠 浮亏较大，暂不盲目补仓，紧盯止损 {trail_stop:.2f}{earn_tag}"
                    else:
                        advice = f"🟡 趋势平稳，继续持有观察（止损底线 {trail_stop:.2f}）{earn_tag}"

                    patrol_rows.append(
                        {
                            "股票代码": tk,
                            "公司名称": get_ticker_name(tk),
                            "最新价": round(last_px, 2),
                            "成本价": round(cost, 2),
                            "浮盈亏(%)": round(pnl_pct, 2),
                            "2×ATR移动止损": trail_stop,
                            "操作建议": advice,
                        }
                    )
                except Exception:
                    continue
        if patrol_rows:
            _theme_mod.render_split_market_dataframe(pd.DataFrame(patrol_rows), ticker_col="股票代码")
        else:
            st.warning("请至少填写 1 行有效的股票代码与持仓成本价。")

with tab_alpha:
    render_section_title("📐", "正交截面因子体检 & 预计算 60/40 轮动看板", "ZERO-OOM SNAPSHOT")
    snap = _load_institutional_snapshot()
    if snap:
        try:
            cm = snap.get("combined_metrics", {})
            bm = snap.get("combined_benchmark_metrics", {})
            st.caption(f"⚡ 已秒级加载离线预计算快照（更新于 `{snap.get('generated_at_utc', 'N/A')}`，保护免费云内存不超时）")
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("60/40 联合年化", f"{cm.get('cagr_pct', 0):+.2f}%", f"基准 {bm.get('cagr_pct', 0):+.2f}%")
            k2.metric("夏普比率 (Sharpe)", f"{cm.get('sharpe', 0):.2f}", f"基准 {bm.get('sharpe', 0):.2f}")
            k3.metric("信息比率 (IR)", f"{cm.get('information_ratio', 0):.2f}", f"超额 {cm.get('active_return_ann_pct', 0):+.2f}%")
            k4.metric("Jensen Alpha", f"{cm.get('alpha_ann_pct', 0):+.2f}%", f"Beta {cm.get('beta', 0):.2f}")
            k5.metric("最大回撤", f"{cm.get('max_dd_pct', 0):.2f}%", f"Calmar {cm.get('calmar', 0):.2f}")
        except Exception:
            pass

    c1, c2, c3 = st.columns([2, 1, 1])
    uni_key = c1.selectbox(
        "实时体检股票池",
        ["ALL_US", "ALL_HK", "US_TECH_CORE", "US_SEMICONDUCTORS", "HK_HSTECH_CORE", "HK_HIGH_DIVIDEND"],
        index=0,
    )
    fwd_days = c2.selectbox("预测周期 (交易日)", [10, 20, 40], index=1, key="alpha_fwd")
    top_k = c3.slider("Top-K 持仓数", min_value=3, max_value=15, value=8)

    if st.button("运行实时无前视正交因子体检", type="primary"):
        with st.spinner(f"正在加载 {uni_key} 历史行情并运行 Purged Rank IC 审计..."):
            ohlcv_map = _load_universe_ohlcv(uni_key, period="2y")
            audits = audit_subfactors_monotonicity(ohlcv_map, forward_days=fwd_days, n_quantiles=5)
            comp, _ = build_causal_icir_composite(ohlcv_map, forward_days=fwd_days, ic_window=60)

        if not audits:
            st.warning("有效样本不足，请更换股票池重试。")
        else:
            rows = [
                {
                    "因子": a.factor_name,
                    "均值 RankIC": a.rank_ic_mean,
                    "ICIR": a.icir,
                    "Q5-Q1 年化差(%)": a.top_minus_bottom_ann_pct,
                    "单调递增": "✅" if a.is_monotonic else "❌",
                    "门禁状态": "🟢 纳入" if a.passed_gate else "⏸️ 降权/熔断",
                }
                for a in audits.values()
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            if not comp.empty:
                latest_dt = comp.index[-1]
                latest_scores = comp.loc[latest_dt].dropna().sort_values(ascending=False)
                fig = go.Figure(
                    go.Bar(
                        x=[format_ticker_label(t) for t in latest_scores.head(top_k).index.tolist()],
                        y=latest_scores.head(top_k).values.round(3),
                        marker_color="#38BDF8",
                        text=[f"{v:+.2f}" for v in latest_scores.head(top_k).values],
                        textposition="outside",
                    )
                )
                fig.update_layout(
                    title=f"最新截面 Top-{top_k} 强 Alpha 候选（截至 {latest_dt.strftime('%Y-%m-%d')}）",
                    yaxis_title="Composite Alpha Z-Score",
                )
                st.plotly_chart(style_terminal_chart(fig, height=340), width="stretch")

with tab_herc:
    render_section_title("🌲", "树状真实分叉 HERC 风险平价 & 动态波动率目标", "DENDROGRAM HERC")
    tickers_txt = st.text_input(
        "输入组合标的（逗号分隔，至少 3 只）",
        value="NVDA, AVGO, AMD, MSFT, 0700.HK, 0005.HK",
    )
    target_vol = st.slider("组合年化波动率目标 (%)", 8, 30, 16) / 100.0

    if st.button("对比 Dendrogram HERC vs Midpoint HRP", type="primary"):
        tks = [normalize_ticker(x.strip()) for x in tickers_txt.split(",") if x.strip()]
        with st.spinner("正在拉取组合历史行情并计算 Dendrogram HERC 配权..."):
            ds = MarketDataService()
            close_map = {}
            for tk in tks:
                try:
                    df = ds.get_ohlcv(tk, period="2y")
                    if df is not None and len(df) >= 60:
                        close_map[tk] = df["Close"]
                except Exception:
                    continue

        if len(close_map) < 3:
            st.error("至少需要 3 只有效标的。")
        else:
            rets = pd.DataFrame(close_map).dropna().pct_change().dropna()
            w_herc = compute_hrp_weights(rets, split_mode="dendrogram")
            w_mid = compute_hrp_weights(rets, split_mode="midpoint")
            port_ret = (rets * w_herc).sum(axis=1)
            lev = compute_vol_target_leverage(port_ret, target_ann_vol=target_vol)

            k1, k2, k3 = st.columns(3)
            k1.metric("HERC 组合年化波动率", f"{port_ret.std() * (252 ** 0.5) * 100:.2f}%")
            k2.metric("动态波动率目标仓位系数", f"{lev * 100:.1f}%", f"目标波动 {target_vol * 100:.0f}%")
            k3.metric("有效标的数量", str(len(close_map)))

            bar = go.Figure()
            bar.add_trace(
                go.Bar(
                    name="Dendrogram HERC (%)",
                    x=[format_ticker_label(t) for t in w_herc.index.tolist()],
                    y=(w_herc * 100).round(2),
                    marker_color="#38BDF8",
                )
            )
            bar.add_trace(
                go.Bar(
                    name="Midpoint HRP (%)",
                    x=[format_ticker_label(t) for t in w_mid.index.tolist()],
                    y=(w_mid * 100).round(2),
                    marker_color="#64748B",
                )
            )
            bar.update_layout(barmode="group", title="树状分叉 HERC vs 机械中点 HRP 权重对比", yaxis_title="权重 (%)")
            st.plotly_chart(style_terminal_chart(bar, height=340), width="stretch")

with tab_recon:
    render_section_title("🧾", "实盘 / 模拟盘成交滑点对账（Implementation Shortfall）", "OMS RECONCILIATION")
    sample_exp = pd.DataFrame(
        [
            {"trade_date": "2026-12-28", "ticker": "NVDA", "side": "BUY", "shares": 100, "price": 140.0, "fees": 7.0},
            {"trade_date": "2026-12-29", "ticker": "0700.HK", "side": "SELL", "shares": 200, "price": 410.0, "fees": 120.0},
        ]
    )
    sample_act = pd.DataFrame(
        [
            {"trade_date": "2026-12-28", "ticker": "NVDA", "side": "BUY", "shares": 100, "price": 140.15, "fees": 7.0},
            {"trade_date": "2026-12-29", "ticker": "0700.HK", "side": "SELL", "shares": 200, "price": 409.50, "fees": 125.0},
        ]
    )
    c_l, c_r = st.columns(2)
    with c_l:
        st.markdown("**理论信号成交记录**")
        exp_df = st.data_editor(sample_exp, num_rows="dynamic", width="stretch")
    with c_r:
        st.markdown("**券商实际成交记录**")
        act_df = st.data_editor(sample_act, num_rows="dynamic", width="stretch")

    if st.button("执行实盘滑点对账", type="primary"):
        try:
            exp_recs = [
                ExecutionRecord(
                    trade_date=str(row["trade_date"]),
                    ticker=normalize_ticker(str(row["ticker"])),
                    side=str(row["side"]).upper(),
                    shares=int(float(row["shares"])),
                    price=float(row["price"]),
                    fees=float(row["fees"]),
                )
                for row in exp_df.dropna().to_dict(orient="records")
            ]
            act_recs = [
                ExecutionRecord(
                    trade_date=str(row["trade_date"]),
                    ticker=normalize_ticker(str(row["ticker"])),
                    side=str(row["side"]).upper(),
                    shares=int(float(row["shares"])),
                    price=float(row["price"]),
                    fees=float(row["fees"]),
                )
                for row in act_df.dropna().to_dict(orient="records")
            ]
        except Exception as exc:
            st.error(f"成交记录格式有误，请检查空行或数值列：{exc}")
            st.stop()
        rep = reconcile_executions(exp_recs, act_recs)
        st.info(rep.verdict)
        m1, m2, m3 = st.columns(3)
        m1.metric("匹配成交笔数", str(rep.matched_count))
        m2.metric("平均实现落差 (bps)", f"{rep.avg_implementation_shortfall_bps:+.2f}")
        m3.metric("总费用偏差", f"{rep.total_fee_drift:+.2f}")
        if rep.diffs:
            st.dataframe(pd.DataFrame([d.__dict__ for d in rep.diffs]), width="stretch", hide_index=True)

with tab_oms:
    render_section_title("🚀", "Tier-2 实盘准入进度 & 统一 OMS 事前风控调仓台", "OMS + PROVIDER ROUTER")
    router_st = MarketDataProviderRouter().status()
    tracker = ForwardPaperTracker()
    rd = tracker.evaluate_readiness()

    o1, o2, o3, o4 = st.columns(4)
    o1.metric("前向模拟盘进度", f"{rd.trading_days_tracked}/{rd.required_trading_days} 天", f"{rd.progress_pct:.0f}%")
    o2.metric("前向累计超额", f"{rd.forward_active_return_pct:+.2f}%", f"组合 {rd.forward_return_pct:+.2f}% vs 基准 {rd.benchmark_return_pct:+.2f}%")
    o3.metric("实盘平均滑点", f"{rd.avg_slippage_bps:.1f} bps", f"红线 ≤ {rd.max_allowed_slippage_bps:.0f} bps")
    o4.metric(
        "数据源容灾路由",
        " → ".join(router_st.active_priority),
        "已接机构源" if router_st.configured_institutional_feeds else "可配 POLYGON/TIINGO_API_KEY 升级",
    )

    st.info(rd.verdict)
    st.dataframe(pd.DataFrame(rd.gate_checks), width="stretch", hide_index=True)

    render_section_title("🛡️", "一键生成事前硬风控调仓单（Dry-Run 预演 / 写入模拟盘）", "PRE-TRADE RISK GATE")
    oms_c1, oms_c2, oms_c3 = st.columns([1.2, 1.0, 1.0])
    oms_cash = oms_c1.number_input("模拟盘账户现金", min_value=5000.0, max_value=5_000_000.0, value=100_000.0, step=5000.0)
    oms_max_w = oms_c2.slider("单票硬上限 (%)", 10, 35, 20)
    oms_dry = oms_c3.checkbox("仅预演不真实落单 (Dry-Run)", value=True)

    if st.button("按最新 60/40 精选清单生成风控调仓单", type="primary"):
        snap_data = _load_institutional_snapshot()
        if not snap_data:
            st.warning("尚未生成预计算快照 data/institutional_snapshot.json。")
        else:
            with st.spinner("正在拉取最新报价并执行事前硬风控校验..."):
                tgt_w = snap_data.get("combined_target_weights_pct") or {}
                gate = PreTradeRiskGate(OMSPreTradeRiskConfig(max_single_weight_pct=float(oms_max_w)))
                broker = PaperBrokerAdapter(initial_cash=oms_cash, risk_gate=gate)
                ds = MarketDataService()
                px_map = {}
                for tk in tgt_w:
                    try:
                        s = ds.get_snapshot(tk)
                        if s.current_price and s.current_price > 0:
                            px_map[tk] = float(s.current_price)
                    except Exception:
                        continue
                orders, warns = broker.generate_rebalance_orders(tgt_w, px_map)
                fills = broker.submit_orders(orders, dry_run=oms_dry)
            for w_msg in warns:
                st.warning(w_msg)
            if orders:
                order_rows = []
                for o in orders:
                    row = dict(o.__dict__)
                    row["公司名称"] = get_ticker_name(o.ticker)
                    order_rows.append(row)
                _theme_mod.render_split_market_dataframe(pd.DataFrame(order_rows), ticker_col="ticker")
            else:
                st.caption("当前持仓已接近目标权重，无需调仓。")
            if fills:
                st.success(f"已在本地模拟盘成交 {len(fills)} 笔订单，剩余现金 {broker.get_account_state().cash:,.2f}。")


# ==================== Tab 6 (置于第二位): 多空双边推荐 & 存量对冲计算器 ====================
with tab_ls:
    st.caption(
        "与 MCP `recommend_long_short` 100% 同源：独立 4 因子做空引擎 + 5 条防逼空/流动性 Fail-Closed 硬门禁 + 宏观净敞口治理 + 中小资金反向 ETF/Put 工具分层"
    )
    lc1, lc2, lc3, lc4 = st.columns([1.1, 0.9, 1.0, 1.2])
    ls_mkt = lc1.selectbox("扫描市场", ["ALL", "US", "HK"], index=0, key="ls_mkt")
    ls_topn = lc2.number_input("每市场多空各展示 Top N", min_value=2, max_value=10, value=10, step=1, key="ls_topn")
    ls_target_beta = lc3.slider("存量对冲目标净 Beta", min_value=0.0, max_value=0.60, value=0.30, step=0.05, key="ls_beta")
    ls_allow_direct = lc4.checkbox("显示直接融券做空（需融券权限）", value=False, key="ls_direct")
    ls_custom = st.text_input("自定义扫描池（可选，逗号分隔，如 NVDA,AMD,INTC,0700.HK,9988.HK；留空用默认高流动性池）", value="", key="ls_custom")

    if st.button("🚀 生成做多 / 做空双边推荐与存量对冲方案", type="primary", key="btn_run_ls"):
        st.session_state["_ls_run_requested"] = True

    if st.session_state.get("_ls_run_requested", False):
        with st.spinner("正在执行宏观净敞口判定、多头融合评估、独立 4 因子空头门禁扫描与存量 Beta 对冲测算..."):
            import quant_studio.analytics.long_short_engine as _ls_mod

            if not hasattr(_ls_mod, "DEFAULT_US_LS_UNIVERSE") or len(getattr(_ls_mod, "DEFAULT_US_LS_UNIVERSE", ())) < 25:
                _ls_mod = importlib.reload(_ls_mod)
            run_long_short_recommendation = _ls_mod.run_long_short_recommendation

            custom_list = [x.strip() for x in ls_custom.split(",") if x.strip()] or None
            ls_res = run_long_short_recommendation(
                market=ls_mkt,
                tickers=custom_list,
                top_n=int(ls_topn),
                allow_direct_short=bool(ls_allow_direct),
                target_net_beta=float(ls_target_beta),
            )

        mg = ls_res.get("macro_governance") or {}
        if mg.get("long_frozen"):
            st.error(
                f"**⛔ 黑天鹅/高危状态（{mg.get('geo_risk_level')} · 压力 {mg.get('geo_stress_score')}/100 · 时段 `{mg.get('session_state')}`）** — {mg.get('guidance', '')}"
            )
        else:
            st.info(f"**🧭 宏观多空净敞口指导（{mg.get('regime_band')}）** — {mg.get('guidance', '')}")

        m1, m2, m3, m4 = st.columns(4)
        mkt_caps_ui = mg.get("market_caps") or {}
        us_cap_ui = (mkt_caps_ui.get("US") or {}).get("cap_pct", mg.get("combined_gross_cap_pct", 0))
        hk_cap_ui = (mkt_caps_ui.get("HK") or {}).get("cap_pct", mg.get("combined_gross_cap_pct", 0))
        m1.metric("目标净敞口 (Net Exposure)", str(mg.get("target_net_exposure_range", "N/A")))
        m2.metric("US / HK 分市场上限", f"US {us_cap_ui}% / HK {hk_cap_ui}%", "做多已冻结" if mg.get("long_frozen") else "按各自 HMM 分市场计算")
        m3.metric("单票方向性空头上限", f"≤ {mg.get('base_single_directional_short_cap_pct')}%", "HIGH_ALERT 已砍半" if mg.get("long_frozen") else "常规上限")
        m4.metric("组合空头总上限", f"≤ {mg.get('max_portfolio_short_pct')}% NAV", f"扫描 {ls_res.get('universe_scanned', 0)} 只")

        # v6.0.0 彻底分市场渲染（专业 US / HK 标题，替换国旗 emoji，明确金额单位 USD/HKD，空池默认展开被拦名单）
        markets_map = ls_res.get("markets") or {}
        for mk_key, mk_title in [("US", "[US] 美股多空与对冲区（USD · 支持碎股）"), ("HK", "[HK] 港股多空与对冲区（HKD · 整手交易）")]:
            mk_data = markets_map.get(mk_key)
            if not mk_data:
                continue
            ccy_sym = "HK$" if mk_key == "HK" else "$"
            ccy_code = "HKD" if mk_key == "HK" else "USD"
            st.markdown("---")
            st.subheader(f"{mk_title} ｜ 市场上限 {mk_data.get('market_cap_pct')}%（HMM {mk_data.get('hmm_multiplier')} · 扫描 {mk_data.get('universe_scanned')} 只）")

            hp_m = mk_data.get("hedge_plan") or {}
            if hp_m.get("has_holdings"):
                hk1, hk2, hk3, hk4 = st.columns(4)
                hk1.metric(f"{mk_key} 持仓市值 ({ccy_code})", f"{ccy_sym}{hp_m.get('total_mv_local', 0):,.2f}", f"Beta({hp_m.get('benchmark')}) {hp_m.get('portfolio_beta')}")
                hk2.metric("大盘跳空 -5% 预计损失", f"-{ccy_sym}{hp_m.get('gap_5pct_est_loss_local', 0):,.2f}", f"-10% 约 -{ccy_sym}{hp_m.get('gap_10pct_est_loss_local', 0):,.2f}", delta_color="inverse")
                etf_rec = hp_m.get("recommended_inverse_etf") or {}
                hk3.metric(
                    f"推荐反向 ETF ({etf_rec.get('ticker', '')}) 投入金额({ccy_code})",
                    f"半额 {ccy_sym}{etf_rec.get('half_hedge_cash_local', 0):,.2f} / 全额 {ccy_sym}{etf_rec.get('full_hedge_cash_local', 0):,.2f}",
                    f"杠杆 {etf_rec.get('leverage')}x · 占持仓 {etf_rec.get('half_hedge_pct_of_holdings', 0)}% / {etf_rec.get('full_hedge_pct_of_holdings', 0)}%",
                )
                put_rec = hp_m.get("recommended_put_option") or {}
                hk4.metric(
                    f"买 Put 对冲参考 ({put_rec.get('underlying', '')})",
                    f"权利金 ≤ {ccy_sym}{put_rec.get('max_premium_budget_local', 0):,.2f}",
                    str(put_rec.get("strike_rule", "")),
                )
                if etf_rec.get("decay_warning"):
                    st.warning(etf_rec["decay_warning"])
            else:
                st.caption(f"🛡️ 存量对冲：{hp_m.get('message', '当前无该市场存量持仓。')}")

            col_long, col_short = st.columns(2)
            with col_long:
                st.markdown(f"#### 🟢 {mk_key} 做多推荐池（独立 Top-N）")
                l_recs = mk_data.get("long_top_n") or []
                if not l_recs:
                    st.info(
                        f"⛔ 当前 {mk_key} 做多池为空：{'黑天鹅风控已冻结新开仓' if mg.get('long_frozen') else '扫描池内暂无达到融合多头门槛（≥ +20）的标的'}，宁缺毋滥不硬凑。"
                    )
                    l_watch_ui = mk_data.get("long_watchlist_top5") or []
                    if l_watch_ui:
                        w_items_html = "".join(
                            f'<div style="padding:4px 0;border-bottom:1px solid rgba(148,163,184,0.12);font-size:0.83rem;color:#CBD5E1;">'
                            f'<span style="font-weight:700;color:#E2E8F0;">{w["ticker"]}</span> {w["name"]} ｜ '
                            f'<span style="color:#94A3B8;">融合 {w["fusion_score"]:+.1f}（{w.get("primary_driver", "趋势")}）</span> ｜ '
                            f'现价 {ccy_sym}{w["last_price"]} ｜ {w["qualification_gap"]} · <b>0%</b>'
                            f'</div>'
                            for w in l_watch_ui[:5]
                        )
                        st.markdown(
                            f'<div style="border:1px dashed #64748B;border-radius:10px;padding:12px 14px;background:rgba(30,41,59,0.45);margin-top:8px;">'
                            f'<div style="font-size:0.82rem;font-weight:700;color:#94A3B8;margin-bottom:6px;">👀 观察梯队 · 仅观察 · 仓位 0%（不构成买入指令）</div>'
                            f'{w_items_html}</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "代码": x["ticker"],
                                    "名称": x["name"],
                                    f"现价({ccy_sym})": x["last_price"],
                                    "融合分": x["fusion_score"],
                                    "分歧%": x["conflict_pct"],
                                    "覆盖%": x["data_coverage_pct"],
                                    "建议上限%": x["suggested_max_weight_pct"],
                                    "指令": x["action"],
                                }
                                for x in l_recs
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )

            with col_short:
                st.markdown(f"#### 🔴 {mk_key} 做空独立推荐池（5 门禁 + 4 因子）")
                s_recs = mk_data.get("short_top_n") or []
                if not s_recs:
                    st.info(
                        f"⚪ 当前 {mk_key} 做空池为空（0/{mk_data.get('universe_scanned')} 只）：无同时通过 5 条防逼空硬门禁与独立 4 因子 ≥60 的标的，详见下方观察梯队与已拦截明细。"
                    )
                    s_watch_ui = mk_data.get("short_watchlist_top3") or []
                    if s_watch_ui:
                        sw_items_html = "".join(
                            f'<div style="padding:4px 0;border-bottom:1px solid rgba(148,163,184,0.12);font-size:0.83rem;color:#CBD5E1;">'
                            f'<span style="font-weight:700;color:#E2E8F0;">{w["ticker"]}</span> {w["name"]} ｜ '
                            f'<span style="color:#94A3B8;">空头分 {w["short_score"]}（趋势 {w["trend_score"]}/25）</span> ｜ '
                            f'现价 {ccy_sym}{w["last_price"]} ｜ {w["qualification_gap"]} · <b>0%</b>'
                            f'</div>'
                            for w in s_watch_ui[:3]
                        )
                        st.markdown(
                            f'<div style="border:1px dashed #64748B;border-radius:10px;padding:12px 14px;background:rgba(30,41,59,0.45);margin-top:8px;">'
                            f'<div style="font-size:0.82rem;font-weight:700;color:#94A3B8;margin-bottom:6px;">👀 接近做空门槛观察梯队 · 仅观察 · 仓位 0%</div>'
                            f'{sw_items_html}</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "代码": x["ticker"],
                                    "名称": x["name"],
                                    f"现价({ccy_sym})": x["last_price"],
                                    "空头总分": x["short_score"],
                                    "趋势破位": x["factors"]["趋势破位"],
                                    "RSI14": x["rsi14"],
                                    "上方止损": x["stop_loss_above"],
                                    "单票上限%": x["suggested_max_weight_pct"],
                                }
                                for x in s_recs
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                    for x in s_recs[:3]:
                        fq = x.get("five_questions") or {}
                        with st.expander(f"📋 做空 5 问直答 · {x['ticker']} ({x['name']}) · 独立空头分 {x['short_score']}/100", expanded=False):
                            for qk, qv in fq.items():
                                st.markdown(f"- **{qk}**：{qv}")
                            inv_inst = (x.get("execution_instruments") or [{}])[0]
                            if inv_inst.get("decay_warning"):
                                st.warning(inv_inst["decay_warning"])

            pairs = mk_data.get("same_chain_pairs") or []
            if pairs:
                st.markdown(f"#### ⚖️ {mk_key} 同市场同链多空配对（Beta 中性）")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "产业链": p["chain_label"],
                                "做多龙头": f"{p['long_ticker']} ({p['long_name']})",
                                "做空弱势": f"{p['short_ticker']} ({p['short_name']})",
                                "相关性": p["correlation"],
                                "Beta配平比": p["beta_hedge_ratio"],
                                "1Y价差分位%": p["spread_1y_percentile"],
                                "配平建议": p["execution_note"],
                            }
                            for p in pairs
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

            blocked = mk_data.get("blocked_short_candidates") or []
            if blocked:
                with st.expander(f"🛡️ {mk_key} Fail-Closed 门禁已拦截 {len(blocked)} 只高危做空候选（防逼空/低流动性/临近财报）", expanded=(len(s_recs) == 0)):
                    for b in blocked:
                        st.markdown(f"- **`{b['ticker']}` ({b['name']})** 空头分 {b['short_score']} → `NO-TRADE`：{'；'.join(b['block_reasons'])}")
