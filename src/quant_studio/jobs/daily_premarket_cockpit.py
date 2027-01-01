"""v4.2 盘前自动检查清单（09:00 HKT / 20:30 HKT）：一键聚合回撤档位、持仓动作、产业链异动与 PIT 健康并推送飞书。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Any

from quant_studio.analytics.v4_chain_graph import compute_chain_lead_lag_signals
from quant_studio.analytics.v4_lifecycle import get_risk_budget, run_position_lifecycle_report
from quant_studio.jobs.sync_v4_pit_snapshots import get_pit_store_health_summary
from quant_studio.notify.feishu import send_feishu_card

CST = timezone(timedelta(hours=8))
DESK_STATE_PATH = Path("data/desk_state.json")
OUTPUT_PATH = Path("data/premarket_cockpit_latest.json")


def build_premarket_cockpit_brief(state_path: Path = DESK_STATE_PATH) -> dict[str, Any]:
    """生成一页盘前交易台检查清单（结构化 JSON + Markdown 摘要）。"""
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

    markdown = "\n".join(lines)
    payload = {
        "generated_at_cst": now_cst,
        "risk_budget": rb,
        "lifecycle_summary": lifecycle.get("summary"),
        "action_queue": acts,
        "actionable_chain_signals": act_chains,
        "watch_trigger_alerts": alert_rows,
        "pit_health": pit_h,
        "markdown": markdown,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = build_premarket_cockpit_brief()
    webhook = os.environ.get("FEISHU_WEBHOOK_URL", "").strip()
    if webhook:
        send_feishu_card(
            webhook_url=webhook,
            title="🎛️ Quant Studio v4.2 盘前交易台自动检查清单",
            markdown_content=payload["markdown"],
            header_color="red" if payload["risk_budget"]["tier"] == "LOCKDOWN" else ("orange" if payload["risk_budget"]["tier"] == "CAUTION" else "blue"),
        )
    print(payload["markdown"])


if __name__ == "__main__":
    main()
