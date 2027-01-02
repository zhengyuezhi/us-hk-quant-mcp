"""v4.2 盘前自动检查清单（09:00 HKT / 20:30 HKT）：一键聚合回撤档位、持仓动作、产业链异动与 PIT 健康并推送飞书。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Any

from quant_studio import MODEL_VERSION
from quant_studio.analytics.v4_chain_graph import compute_chain_lead_lag_signals
from quant_studio.analytics.v4_lifecycle import get_risk_budget, run_position_lifecycle_report
from quant_studio.jobs.sync_v4_pit_snapshots import get_pit_store_health_summary
from quant_studio.notify.feishu import (
    DEFAULT_APP_BASE_URL,
    send_feishu_card,
    send_feishu_structured_card,
)

CST = timezone(timedelta(hours=8))
DESK_STATE_PATH = Path("data/desk_state.json")
OUTPUT_PATH = Path("data/premarket_cockpit_latest.json")


def build_premarket_cockpit_brief(
    state_path: Path = DESK_STATE_PATH,
    *,
    market_session: str = "ALL",
) -> dict[str, Any]:
    """生成一页盘前交易台检查清单（含 v5.8.0 做多/做空双边推荐 + 存量半额/全额对冲 + 失效条件与止损）。"""
    state: dict[str, Any] = {
        "equity_usd": 2227.0,
        "high_water_mark_usd": 2227.0,
        "prev_tier": "NORMAL",
        "base_risk_pct": 1.5,
        "holdings": [],
    }
    if state_path.exists():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            pass

    rb = get_risk_budget(
        equity_usd=float(state["equity_usd"]),
        high_water_mark_usd=float(state["high_water_mark_usd"]),
        base_risk_per_trade_pct=float(state.get("base_risk_pct", 1.5)),
        prev_tier=str(state.get("prev_tier", "NORMAL")),
    )
    lifecycle = run_position_lifecycle_report(
        state.get("holdings") or [],
        total_equity_usd=float(state["equity_usd"]),
        high_water_mark_usd=float(state["high_water_mark_usd"]),
        prev_drawdown_tier=str(state.get("prev_tier", "NORMAL")),
    )
    chains = compute_chain_lead_lag_signals("ALL", use_precomputed_cache=True)
    pit_h = get_pit_store_health_summary()

    now_cst = datetime.now(tz=CST).strftime("%Y-%m-%d %H:%M 北京时间")
    lines = [
        f"### 🎛️ 盘前交易台自动检查清单（{now_cst}）",
        f"- **回撤档位**：`{rb['tier']}`（回撤 `{rb['drawdown_pct']:+.2f}%` ｜ 许可 `{rb['new_probe_permission']}` ｜ 单笔最大亏损 `${rb['max_single_trade_loss_usd']:,.2f}`）",
        f"- **PIT 数据资产**：美股 `{pit_h['estimates_options_days']}/60` 天 ｜ 港股 `{pit_h['hk_supply_days']}/60` 天",
    ]

    acts = lifecycle.get("action_queue") or []
    if acts:
        lines.append("\n**⚡ 今日持仓硬规则动作**")
        for a in acts[:5]:
            lines.append(f"- `[{a['action']}]` **{a['ticker']}**（{a['rule_id']}，建议股数 `{a['suggested_shares']}`）：{a['reason']}")
    else:
        lines.append("\n- **持仓动作**：今日无紧急止损/减仓触发。")

    act_chains = chains.get("actionable_signals") or []
    if act_chains:
        lines.append("\n**🕸️ 产业链显著传导信号**")
        for s in act_chains[:4]:
            lines.append(f"- `{s['signal_type']}` **{s['leader']} → {s['follower']}**（缺口 `{s['propagation_gap_pct']:+.1f}%`）：{s['action_hint']}")
    else:
        lines.append("- **产业链传导**：今日无显著领先-滞后缺口信号。")

    # 关键观察触发位距离检查（破位/接近触发位自动高亮预警）
    watch_triggers = state.get("watch_triggers") or [
        {"ticker": "0100.HK", "label": "MiniMax 暂停线", "trigger_price": 186.0, "direction": "below"},
        {"ticker": "6166.HK", "label": "剑桥科技前低", "trigger_price": 46.70, "direction": "below"},
        {"ticker": "9988.HK", "label": "阿里巴巴观察位", "trigger_price": 81.45, "direction": "below"},
        {"ticker": "CBRS", "label": "CBRS 反弹减仓位", "trigger_price": 132.0, "direction": "above"},
        {"ticker": "SOXX", "label": "SOXX 强弱分界线", "trigger_price": 140.0, "direction": "above"},
    ]
    alert_rows: list[dict[str, Any]] = []
    try:
        from quant_studio.data.cache import MarketDataService

        mds = MarketDataService()
        for wt in watch_triggers:
            snap = mds.get_snapshot(wt["ticker"])
            px = getattr(snap, "current_price", None)
            if px is None or px <= 0:
                continue
            trig = float(wt["trigger_price"])
            dist_pct = round(((px - trig) / max(trig, 1e-6)) * 100.0, 2)
            breached = (px <= trig) if wt.get("direction") == "below" else (px >= trig)
            alert_rows.append({**wt, "last_price": px, "dist_pct": dist_pct, "breached": breached})
    except Exception:
        pass

    if alert_rows:
        lines.append("\n**🎯 观察线与破位告警**")
        for ar in alert_rows:
            flag = "🚨 已触发" if ar["breached"] else "👀 观察中"
            lines.append(f"- {flag} **{ar['ticker']} ({ar['label']})**：现价 `{ar['last_price']}` vs 触发位 `{ar['trigger_price']}`（偏离 `{ar['dist_pct']:+.2f}%`）")

    # P1-5: 盘前飞书推送附当日候选 Fail-Closed 门槛通过情况（0 通过时明牌建议空仓观望）
    candidate_gate_rows: list[dict[str, Any]] = []
    try:
        from quant_studio.analytics.fusion_engine import FusionSignalEngine
        from quant_studio.data.snapshot_loader import load_json_snapshot

        inst_snap = load_json_snapshot("institutional_snapshot.json") or {}
        tw = inst_snap.get("combined_target_weights_pct") or {}
        fse = FusionSignalEngine()
        for tk in list(tw.keys())[:6]:
            try:
                fr = fse.evaluate(tk, intraday_interval="1h")
                f_score = round(float(getattr(fr, "fusion_score", 0.0)), 1)
                conv = round(float(getattr(fr, "conviction_pct", 0.0)), 1)
                veto = bool(getattr(fr, "hard_veto", False))
                passed = (f_score >= 20.0) and (conv >= 55.0) and (not veto)
                candidate_gate_rows.append({
                    "ticker": tk,
                    "fusion_score": f_score,
                    "conviction_pct": conv,
                    "hard_veto": veto,
                    "passed": passed,
                    "status": "PASS" if passed else "NO-TRADE",
                })
            except Exception:
                candidate_gate_rows.append({"ticker": tk, "fusion_score": None, "conviction_pct": None, "hard_veto": False, "passed": False, "status": "NO-TRADE"})
    except Exception:
        pass

    passed_cands = [c for c in candidate_gate_rows if c.get("passed")]
    lines.append("\n**📋 当日候选 Fail-Closed 门槛审查**")
    if rb.get("new_probe_permission") != "ALLOWED":
        lines.append(f"- 🚫 账户回撤档位为 `{rb['tier']}`（`{rb['new_probe_permission']}`）→ **明牌建议：今日禁止新开仓，优先管旧仓！**")
    elif not passed_cands:
        lines.append(f"- 🚫 今日 **0/{len(candidate_gate_rows)}** 只候选通过 Fail-Closed 门槛（需融合分≥+20 且置信度≥55% 且无熔断）→ **明牌建议：今日空仓观望，严禁强行开新仓！**")
    else:
        lines.append(f"- ✅ 今日 **{len(passed_cands)}/{len(candidate_gate_rows)}** 只候选通过门槛：")
        for c in passed_cands:
            lines.append(f"  - ✅ **{c['ticker']}**（融合分 `{c['fusion_score']:+.1f}` ｜ 置信度 `{c['conviction_pct']:.1f}%`）")
    for c in candidate_gate_rows:
        if not c.get("passed"):
            lines.append(f"  - 🔴 `NO-TRADE` **{c['ticker']}**（融合分 `{c['fusion_score']}` ｜ 置信度 `{c['conviction_pct']}%`）")

    # v6.0.0 接入美股 30 / 港股 25 扩池 Top-10 做多/做空拆双卡推送（宁缺毋滥 Fail-Closed + 池内排名分位）
    ls_res: dict[str, Any] = {}
    try:
        from quant_studio.analytics.long_short_engine import run_long_short_recommendation

        ls_res = run_long_short_recommendation(
            market=market_session,
            top_n=10,
            allow_direct_short=False,
            holdings=state.get("holdings") or [],
            target_net_beta=0.30,
        )
    except Exception:
        ls_res = {}

    mg = ls_res.get("macro_governance") or {}
    markets_map = ls_res.get("markets") or {}
    if mg:
        mkt_caps = mg.get("market_caps") or {}
        us_cap = (mkt_caps.get("US") or {}).get("cap_pct", mg.get("combined_gross_cap_pct"))
        hk_cap = (mkt_caps.get("HK") or {}).get("cap_pct", mg.get("combined_gross_cap_pct"))
        lines.append(
            f"\n**🧭 多空宏观净敞口（`{market_session}` 场 · `{MODEL_VERSION}`）**"
        )
        lines.append(
            f"- 压力 **`{mg.get('geo_stress_score')}/100` (`{mg.get('geo_risk_level')}`)** ｜ "
            f"分市场上限：**美股 `{us_cap}%` / 港股 `{hk_cap}%`** ｜ 净敞口目标 `{mg.get('target_net_exposure_range')}` ｜ "
            f"{'⛔ 今日做多冻结' if mg.get('long_frozen') else '✅ 做多放行'}"
        )

    for mk_key, mk_label in [("US", "🇺🇸 美股市场（USD）"), ("HK", "🇭🇰 港股市场（HKD · 整手）")]:
        mk_d = markets_map.get(mk_key)
        if not mk_d:
            continue
        ccy_s = "HK$" if mk_key == "HK" else "$"
        lines.append(f"\n---\n**{mk_label} · 市场上限 `{mk_d.get('market_cap_pct')}%`**")
        hp_m = mk_d.get("hedge_plan") or {}
        if hp_m.get("has_holdings"):
            etf_r = hp_m.get("recommended_inverse_etf") or {}
            lines.append(
                f"- **🛡️ 存量对冲**：市值 `{ccy_s}{hp_m.get('total_mv_local', 0):,.2f}` ｜ Beta({hp_m.get('benchmark')}) `{hp_m.get('portfolio_beta')}` ｜ "
                f"-5%/-10% 跳空损 `-{ccy_s}{hp_m.get('gap_5pct_est_loss_local', 0):,.2f} / -{ccy_s}{hp_m.get('gap_10pct_est_loss_local', 0):,.2f}`"
            )
            lines.append(
                f"- **反向 ETF `{etf_r.get('ticker')}`（{etf_r.get('leverage')}x）**："
                f"半额 `{ccy_s}{etf_r.get('half_hedge_cash_local', 0):,.2f}`（`{etf_r.get('half_hedge_pct_of_holdings', 0)}%`）｜ "
                f"全额 `{ccy_s}{etf_r.get('full_hedge_cash_local', 0):,.2f}`（`{etf_r.get('full_hedge_pct_of_holdings', 0)}%`）"
            )
            if etf_r.get("decay_warning"):
                lines.append(f"- {etf_r['decay_warning']}")
        else:
            lines.append(f"- **🛡️ 存量对冲**：{hp_m.get('message', '当前无该市场存量持仓。')}")

        l_recs_m = mk_d.get("long_top_n") or []
        if mg.get("long_frozen"):
            lines.append("- **🟢 做多池**：⛔ 今日做多新开仓全面冻结，优先管旧仓与对冲。")
        elif not l_recs_m:
            lines.append("- **🟢 做多池**：⚪ 无达到融合多头门槛（≥+20）的标的。")
        else:
            lines.append("- **🟢 做多 Top-N（含止损/失效条件）**：")
            for x in l_recs_m[:4]:
                lines.append(
                    f"  - **{x['ticker']} ({x['name']})** 现价 `{ccy_s}{x['last_price']}` ｜ 融合 `{x['fusion_score']:+.1f}` ｜ "
                    f"上限 `{x['suggested_max_weight_pct']}%` ｜ 止损 `{x['stop_loss']}` ｜ 目标 `{x['take_profit']}`"
                )

        s_recs_m = mk_d.get("short_top_n") or []
        blk_m = mk_d.get("blocked_short_candidates") or []
        if not s_recs_m:
            blk_txt = f"（门禁已拦截 {len(blk_m)} 只高危/超卖标的）" if blk_m else ""
            lines.append(f"- **🔴 做空池**：⚪ 无同时通过 5 门禁与 4 因子 ≥60 的方向性做空标的{blk_txt}。")
        else:
            lines.append("- **🔴 做空 Top-N（5 门禁 + 4 因子 ≥60）**：")
            for x in s_recs_m[:4]:
                inv0 = (x.get("execution_instruments") or [{}])[0]
                lines.append(
                    f"  - **{x['ticker']} ({x['name']})** 空头分 `{x['short_score']}/100` ｜ 上限 `≤{x['suggested_max_weight_pct']}%` ｜ "
                    f"上方止损 `{x['stop_loss_above']}` 或站回 MA20 失效 ｜ 工具 `{inv0.get('ticker', 'Put')}`"
                )

    l_recs = ls_res.get("long_recommendations") or []
    s_recs = ls_res.get("short_recommendations") or []
    blocked_s = ls_res.get("blocked_short_candidates") or []

    # v6.2.0 统一飞书 Design System：每市场拆发两张 5 层结构化卡片（Header+标签 -> 一句话结论 -> 3列KPI -> hr分段含灰字观察梯队 -> 深链按钮）
    dual_cards: list[dict[str, Any]] = []
    short_ts = datetime.now(tz=CST).strftime("%Y-%m-%d %H:%M BJT")
    lab_url = f"{DEFAULT_APP_BASE_URL}/Institutional_Alpha_Lab"
    for mk_key, mk_cn in [("US", "美股 US"), ("HK", "港股 HK")]:
        mk_d = markets_map.get(mk_key)
        if not mk_d:
            continue
        ccy_s = "HK$" if mk_key == "HK" else "$"
        cap_m = mk_d.get("market_cap_pct")
        scanned_m = mk_d.get("universe_scanned", 0)
        l_list = mk_d.get("long_top_n") or []
        l_watch = mk_d.get("long_watchlist_top5") or []
        s_list = mk_d.get("short_top_n") or []
        s_watch = mk_d.get("short_watchlist_top3") or []
        blk_list = mk_d.get("blocked_short_candidates") or []
        hp_m = mk_d.get("hedge_plan") or {}
        is_frz = bool(mg.get("long_frozen"))
        geo_sc = mg.get("geo_stress_score", 25)
        geo_lv = str(mg.get("geo_risk_level", "NORMAL"))

        # 卡 1：做多 Top-10 结构化卡片
        l_tags = [(mk_key, "blue"), ("FREEZE", "red") if is_frz else ("LONG", "green")]
        if geo_lv in ("ELEVATED", "HIGH_ALERT"):
            l_tags.append((geo_lv, "red" if geo_lv == "HIGH_ALERT" else "orange"))
        l_sections: list[dict[str, Any]] = []
        if is_frz:
            l_headline = f"**⛔ 今日 {mk_cn} 做多新开仓全面冻结（仓位 0%），请先查看做空/对冲卡保护存量。**"
            if l_watch:
                w_lines = [
                    f"- {w['ticker']} {w['name']} ｜ 融合 {w['fusion_score']:+.1f}（{w.get('primary_driver', '趋势')}）｜ 现价 {ccy_s}{w['last_price']} ｜ {w['qualification_gap']} · 0%"
                    for w in l_watch[:5]
                ]
                l_sections.append({"title": "👀 观察梯队 · 仅观察 · 仓位 0%（不构成买入指令）", "body": "\n".join(w_lines), "muted": True})
        elif not l_list:
            l_headline = f"**⚪ 今日 {mk_cn} 池（{scanned_m} 只）无达到融合多头门槛（≥+20）的标的，空仓观望。**"
            if l_watch:
                w_lines = [
                    f"- {w['ticker']} {w['name']} ｜ 融合 {w['fusion_score']:+.1f}（{w.get('primary_driver', '趋势')}）｜ 现价 {ccy_s}{w['last_price']} ｜ {w['qualification_gap']} · 0%"
                    for w in l_watch[:5]
                ]
                l_sections.append({"title": "👀 观察梯队 · 仅观察 · 仓位 0%（距达标最近 Top-5）", "body": "\n".join(w_lines), "muted": True})
        else:
            l_headline = f"**🟢 今日 {mk_cn} 池共 {len(l_list)}/{scanned_m} 只通过多头硬门槛，严守单票上限与止损。**"
            rec_lines = [
                f"- **{x['ticker']} {x['name']}**（{x.get('pool_rank', '')}）｜ 融合 **{x['fusion_score']:+.1f}** ｜ 上限 **{x['suggested_max_weight_pct']}%** ｜ 止损 **{ccy_s}{x['stop_loss']}** ｜ 目标 **{ccy_s}{x['take_profit']}**"
                for x in l_list[:10]
            ]
            l_sections.append({"title": f"{mk_cn} 做多 Top-{len(l_list)}", "body": "\n".join(rec_lines), "muted": False})

        dual_cards.append({
            "market": mk_key,
            "side": "LONG",
            "title": f"{'⛔' if is_frz else '🟢'} [{mk_cn}] 盘前做多 Top-10{'（已冻结）' if is_frz else ''}",
            "template": "red" if is_frz else "green",
            "tags": l_tags,
            "headline": l_headline,
            "kpis": [
                (f"{geo_sc}/100", "黑天鹅压力"),
                (f"{cap_m}%", f"{mk_key}上限"),
                ("⛔ 冻结" if is_frz else f"{len(l_list)} 只", "可执行多"),
            ],
            "sections": l_sections,
            "buttons": [("打开多空实验室", lab_url, "primary")],
            "as_of_bjt": short_ts,
        })

        # 卡 2：做空 Top-10 + 存量对冲结构化卡片
        s_tags = [(mk_key, "blue"), ("SHORT", "orange"), ("HEDGE", "red" if is_frz else "neutral")]
        s_sections: list[dict[str, Any]] = []
        if not s_list:
            s_headline = f"**⚪ 今日 {mk_cn} 池（{scanned_m} 只）0 只通过 5 条防逼空门禁与 4 因子 ≥60，宁缺毋滥不凑数。**"
            if blk_list:
                b_lines = [f"- **{b['ticker']} {b['name']}**（空头分 **{b['short_score']}**）：{b['block_reasons'][0]}" for b in blk_list[:3]]
                s_sections.append({"title": "🛡️ 防逼空门禁拦截 Top-3（严禁追空）", "body": "\n".join(b_lines), "muted": False})
            if s_watch:
                sw_lines = [
                    f"- {w['ticker']} {w['name']} ｜ 空头分 {w['short_score']}（趋势 {w['trend_score']}/25）｜ 现价 {ccy_s}{w['last_price']} ｜ {w['qualification_gap']} · 0%"
                    for w in s_watch[:3]
                ]
                s_sections.append({"title": "👀 接近做空门槛观察梯队 · 仅观察 · 仓位 0%", "body": "\n".join(sw_lines), "muted": True})
        else:
            s_headline = f"**🔴 今日 {mk_cn} 池共 {len(s_list)}/{scanned_m} 只通过独立做空硬门槛，严守上方止损与 10 日时间止损。**"
            sr_lines = [
                f"- **{x['ticker']} {x['name']}**（{x.get('pool_rank', '')}）｜ 空头分 **{x['short_score']}** ｜ 上限 **≤{x['suggested_max_weight_pct']}%** ｜ 止损 **{ccy_s}{x['stop_loss_above']}**/MA20 ｜ 工具 **{(x.get('execution_instruments') or [{}])[0].get('ticker', 'Put')}**"
                for x in s_list[:10]
            ]
            s_sections.append({"title": f"{mk_cn} 做空 Top-{len(s_list)}", "body": "\n".join(sr_lines), "muted": False})

        if hp_m.get("has_holdings"):
            etf_r = hp_m.get("recommended_inverse_etf") or {}
            h_body = "\n".join([
                f"- 持仓市值 **{ccy_s}{hp_m.get('total_mv_local', 0):,.2f}** ｜ Beta **{hp_m.get('portfolio_beta')}** ｜ -5%/-10% 跳空损 **-{ccy_s}{hp_m.get('gap_5pct_est_loss_local', 0):,.2f} / -{ccy_s}{hp_m.get('gap_10pct_est_loss_local', 0):,.2f}**",
                f"- 反向 ETF **{etf_r.get('ticker')}（{etf_r.get('leverage')}x）**：半额 **{ccy_s}{etf_r.get('half_hedge_cash_local', 0):,.2f}**（{etf_r.get('half_hedge_pct_of_holdings', 0)}%）｜ 全额 **{ccy_s}{etf_r.get('full_hedge_cash_local', 0):,.2f}**（{etf_r.get('full_hedge_pct_of_holdings', 0)}%）",
                f"- {etf_r.get('decay_warning', '')}",
            ])
            s_sections.append({"title": f"🛡️ {mk_cn} 存量对冲方案（半额 / 全额）", "body": h_body, "muted": False})
        else:
            s_sections.append({"title": f"🛡️ {mk_cn} 存量对冲", "body": hp_m.get("message", "当前无该市场存量持仓。"), "muted": True})

        dual_cards.append({
            "market": mk_key,
            "side": "SHORT_HEDGE",
            "title": f"🔴 [{mk_cn}] 盘前做空与存量对冲",
            "template": "red" if is_frz else "orange",
            "tags": s_tags,
            "headline": s_headline,
            "kpis": [
                (f"≤{mg.get('base_single_directional_short_cap_pct')}%", "单票空头"),
                (f"≤{mg.get('max_portfolio_short_pct')}%", "总空头"),
                (f"{len(s_list)} 只", "合格空头"),
            ],
            "sections": s_sections,
            "buttons": [("打开多空实验室", lab_url, "primary")],
            "as_of_bjt": short_ts,
        })

    markdown = "\n".join(lines)
    payload = {
        "model_version": MODEL_VERSION,
        "market_session": market_session,
        "generated_at_cst": now_cst,
        "risk_budget": rb,
        "lifecycle_summary": lifecycle.get("summary"),
        "action_queue": acts,
        "actionable_chain_signals": act_chains,
        "watch_trigger_alerts": alert_rows,
        "candidate_gate_audit": candidate_gate_rows,
        "passed_candidates_count": len(passed_cands),
        "long_short_summary": {
            "macro_governance": mg,
            "long_count": len(l_recs),
            "short_count": len(s_recs),
            "blocked_short_count": len(blocked_s),
        },
        "dual_cards": dual_cards,
        "pit_health": pit_h,
        "markdown": markdown,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def build_post_close_review_brief(state_path: Path = DESK_STATE_PATH) -> dict[str, Any]:
    """v5.8.0 每日收盘复盘卡：回填 V3 决策台账实盘收益 + 总结持仓表现与明日观察线。"""
    now_cst = datetime.now(tz=CST).strftime("%Y-%m-%d %H:%M 北京时间")
    backfill_info: dict[str, Any] = {}
    try:
        from quant_studio.analytics.v3_decision_ledger import backfill_v3_ledger_outcomes

        backfill_info = backfill_v3_ledger_outcomes() or {}
    except Exception as exc:
        backfill_info = {"error": str(exc)}

    brief = build_premarket_cockpit_brief(state_path=state_path, market_session="ALL")
    rb = brief.get("risk_budget") or {}
    ls_sum = brief.get("long_short_summary") or {}
    mg = ls_sum.get("macro_governance") or {}

    lines = [
        f"### 📒 每日收盘复盘与明日观察卡（{now_cst} · `{MODEL_VERSION}`）",
        f"- **决策台账实盘回填**：更新 `{backfill_info.get('updated_rows', 0)}` 条 ｜ 累计成熟样本 `{backfill_info.get('matured_20d_samples', 0)}` 条",
        f"- **账户回撤状态**：`{rb.get('tier', 'NORMAL')}`（回撤 `{rb.get('drawdown_pct', 0.0):+.2f}%`）",
        f"- **收盘宏观风控**：压力 `{mg.get('geo_stress_score', 'N/A')}/100` (`{mg.get('geo_risk_level', 'N/A')}`) ｜ 综合上限 `{mg.get('combined_gross_cap_pct', 'N/A')}%` ｜ {'⛔ 冻结新开仓' if mg.get('long_frozen') else '✅ 正常'}",
        f"- **明日多空初筛**：多头候选 `{ls_sum.get('long_count', 0)}` 只 ｜ 空头候选 `{ls_sum.get('short_count', 0)}` 只 ｜ 防逼空拦截 `{ls_sum.get('blocked_short_count', 0)}` 只",
    ]
    watch_rows = brief.get("watch_trigger_alerts") or []
    if watch_rows:
        lines.append("\n**👀 明日重点观察位**")
        for ar in watch_rows[:5]:
            flag = "🚨 已触及" if ar.get("breached") else "👀 跟踪"
            lines.append(f"- {flag} **{ar['ticker']} ({ar['label']})**：收盘 `{ar['last_price']}` vs 触发位 `{ar['trigger_price']}`（`{ar['dist_pct']:+.2f}%`）")

    return {
        "model_version": MODEL_VERSION,
        "generated_at_cst": now_cst,
        "backfill": backfill_info,
        "markdown": "\n".join(lines),
    }


def main() -> None:
    import sys

    alerts_only = "--alerts-only" in sys.argv
    close_review = "--close-review" in sys.argv
    respect_schedule = "--respect-schedule" in sys.argv
    session = "ALL"
    if "--session" in sys.argv:
        idx = sys.argv.index("--session")
        if idx + 1 < len(sys.argv):
            session = sys.argv[idx + 1].strip().upper() or "ALL"

    # v6.0.1 休市日历自动静默 + 美东夏/冬令时动态校验（仅在 --respect-schedule 定时任务模式下生效，手动 workflow_dispatch 始终执行）
    if respect_schedule:
        from zoneinfo import ZoneInfo
        from quant_studio.config.market_calendar import MarketCalendar

        now_ny = datetime.now(tz=ZoneInfo("America/New_York"))
        now_hk = datetime.now(tz=CST)
        if session == "HK" and not MarketCalendar.is_trading_day(now_hk.date(), "HK"):
            print(f"HK market holiday ({now_hk.date()}); skipping HK premarket push.")
            return
        if session == "US":
            if not MarketCalendar.is_trading_day(now_ny.date(), "US"):
                print(f"US market holiday ({now_ny.date()}); skipping US premarket push.")
                return
            # 美东开盘 09:30 ET：盘前卡仅在 08:00~09:20 ET 窗口推送；开盘 30m 确认仅在 09:45~10:35 ET 窗口推送
            et_min = now_ny.hour * 60 + now_ny.minute
            if (not alerts_only) and not (8 * 60 <= et_min <= 9 * 60 + 20):
                print(f"Outside US premarket DST window ({now_ny.strftime('%H:%M ET')}); skipping duplicate UTC slot.")
                return
            if alerts_only and not (9 * 60 + 45 <= et_min <= 10 * 60 + 35):
                print(f"Outside US 30m post-open DST window ({now_ny.strftime('%H:%M ET')}); skipping duplicate UTC slot.")
                return

    webhook = os.environ.get("FEISHU_WEBHOOK_URL", "").strip()
    secret = os.environ.get("FEISHU_WEBHOOK_SECRET", "").strip() or None

    if close_review:
        rev = build_post_close_review_brief()
        delivered = False
        if webhook:
            delivered = bool(
                send_feishu_structured_card(
                    title="📒 每日收盘复盘与明日观察",
                    template="blue",
                    tags=[("收盘复盘", "blue"), ("台账回填", "neutral")],
                    headline=f"**收盘风控与台账同步已完成，明日观察位已刷新。**",
                    sections=[{"body": rev["markdown"]}],
                    buttons=[("打开每日复盘页", f"{DEFAULT_APP_BASE_URL}/Daily_Market_Review", "primary")],
                    webhook_url=webhook,
                    secret=secret,
                )
            )
        print(json.dumps({"mode": "close_review", "delivered": delivered}, ensure_ascii=False))
        print(rev["markdown"])
        return

    payload = build_premarket_cockpit_brief(market_session=session)
    breached = [a for a in (payload.get("watch_trigger_alerts") or []) if a.get("breached")]

    delivered = False
    should_send = bool(webhook) and ((not alerts_only) or bool(breached))
    if should_send:
        if alerts_only:
            delivered = bool(
                send_feishu_card(
                    title=f"🚨 Quant Studio 盘中破位/触发告警（{len(breached)} 条 · {MODEL_VERSION}）",
                    markdown_body=payload["markdown"],
                    template="red",
                    webhook_url=webhook,
                    secret=secret,
                )
            )
        else:
            # v6.2.0 每个市场拆发两张统一结构化 Top-10 卡片（Header+标签 -> 一句话结论 -> 3列KPI -> hr分段 -> 深链按钮）
            cards = payload.get("dual_cards") or []
            ok_cnt = 0
            for c in cards:
                if send_feishu_structured_card(
                    title=c["title"],
                    template=c["template"],
                    tags=c.get("tags"),
                    headline=c.get("headline", ""),
                    kpis=c.get("kpis"),
                    sections=c.get("sections"),
                    buttons=c.get("buttons"),
                    as_of_bjt=c.get("as_of_bjt"),
                    webhook_url=webhook,
                    secret=secret,
                ):
                    ok_cnt += 1
            delivered = ok_cnt > 0

    payload["feishu_receipt"] = {
        "mode": "alerts_only" if alerts_only else f"premarket_{session.lower()}",
        "webhook_configured": bool(webhook),
        "breached_alerts_count": len(breached),
        "delivered": delivered,
        "receipt_at_cst": datetime.now(tz=CST).strftime("%Y-%m-%d %H:%M:%S 北京时间"),
    }
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["feishu_receipt"], ensure_ascii=False))
    print(payload["markdown"])


if __name__ == "__main__":
    main()
