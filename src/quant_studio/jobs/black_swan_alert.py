"""Tier-0 高危黑天鹅 / 重磅宏观(非农/CPI/美联储) / 跨资产共振 / 南向巨额异动 5 分钟飞书实时警报。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

from quant_studio.data.cn_free_feeds import fetch_cross_asset_pulse, fetch_hk_southbound_flow
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.data.snapshot_loader import load_json_snapshot
from quant_studio.notify.feishu import send_feishu_card

_TIER0_BREAKING_KW = (
    "非农", "利率决议", "紧急降息", "熔断", "闪崩", "加征关税", "芯片禁令",
    "战争", "空袭", "导弹", "伊朗", "以色列", "霍尔木兹", "报复", "油价暴涨",
)
_STATE_PATH = Path("data/last_alert_state.json")
_COOLDOWN_SEC = 3600.0  # 同类事件 60 分钟冷却去重（若状态升级/冻结状态翻红则立刻穿透推送）
_RISK_RANK = {"NORMAL": 0, "ELEVATED": 1, "HIGH_ALERT": 2}


def _should_suppress_duplicate(sig: str, score: int, risk_level: str, freeze_new: bool) -> bool:
    prev = load_json_snapshot("last_alert_state.json", local_path=_STATE_PATH, ttl_sec=30) or {}
    last_ts = float(prev.get("sent_ts", 0.0) or 0.0)
    last_sig = str(prev.get("signature", ""))
    last_score = int(prev.get("stress_score", 0) or 0)
    last_risk = str(prev.get("risk_level", "NORMAL"))
    last_freeze = bool(prev.get("freeze_new_entries", False))
    elapsed = time.time() - last_ts
    # 状态升级（如 ELEVATED -> HIGH_ALERT）或新触发冻结开仓时，绝不吞掉告警！
    if _RISK_RANK.get(risk_level, 0) > _RISK_RANK.get(last_risk, 0):
        return False
    if freeze_new and not last_freeze:
        return False
    if elapsed < _COOLDOWN_SEC and last_sig == sig and (score - last_score) < 10:
        return True
    return False


def main() -> None:
    force = "--force" in sys.argv
    webhook = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip()

    rep = fetch_geopolitical_report(force_refresh=True, include_fred=False)
    ca = fetch_cross_asset_pulse(timeout=4, force_refresh=True)
    sb = fetch_hk_southbound_flow(timeout=4)

    triggers: list[str] = []
    if rep.risk_level == "HIGH_ALERT":
        triggers.append(f"综合地缘/黑天鹅风险飙升至 {rep.stress_score}/100 (HIGH_ALERT)")
    elif rep.freeze_new_entries:
        triggers.append(f"触发新开仓冻结红线（压力 {rep.stress_score}/100 · {rep.session_state} · 未定价事件 {rep.unpriced_events_count} 类）")
    elif rep.session_state == "WEEKEND_CLOSED" and rep.unpriced_events_count > 0:
        triggers.append(f"周末休市期间监测到 {rep.unpriced_events_count} 类未定价突发黑天鹅事件（谨防周一跳空！）")
    if int(ca.get("risk_boost") or 0) >= 10:
        triggers.extend(ca.get("resonance_alerts") or [])
    if sb and abs(float(sb.get("total_net_buy_yi", 0.0))) >= 100.0:
        val = float(sb["total_net_buy_yi"])
        direction = "巨额净流入" if val > 0 else "巨额净流出"
        triggers.append(f"港股通南向资金今日{direction} {val:+.2f} 亿元（沪 {sb['sh2hk_net_buy_yi']:+.1f}亿 / 深 {sb['sz2hk_net_buy_yi']:+.1f}亿）")

    # v6.2.1 当 Render 常驻哨兵健康在线且已配置飞书 Webhook 时，GitHub Actions 仅负责死人开关（避免双边重复推黑天鹅卡）
    render_patrol_healthy = False
    render_health_url = os.getenv("RENDER_HEALTH_URL", "https://us-hk-quant-mcp.onrender.com/health").strip()
    if render_health_url:
        try:
            import requests

            r_h = requests.get(render_health_url, timeout=8)
            if r_h.status_code != 200:
                triggers.append(f"🔥 Render MCP 服务健康检查异常（HTTP {r_h.status_code}），请检查服务状态！")
            else:
                hd = r_h.json()
                mem_pct = float(hd.get("mem_pct") or 0.0)
                rss_mb = float(hd.get("rss_mb") or 0.0)
                cpu_load = float(hd.get("cpu_load_1m") or 0.0)
                if mem_pct >= 80.0:
                    triggers.append(f"🔥 Render MCP 内存告警：当前 {rss_mb:.1f} MB / 512 MB（{mem_pct:.1f}%），临近 OOM 上限！")
                if r_h.elapsed.total_seconds() >= 5.0:
                    triggers.append(f"🔥 Render MCP 响应过慢：/health 耗时 {r_h.elapsed.total_seconds():.1f} 秒，请检查 CPU 负载（host load={cpu_load:.2f}）！")
                patrol_hb = hd.get("black_swan_patrol") or {}
                if patrol_hb.get("patrol_stale") or (patrol_hb and not patrol_hb.get("patrol_alive", True)):
                    triggers.append("⚠️ 死人开关告警：Render 实时黑天鹅巡检线程中断/心跳超时，请立即检查！")
                elif patrol_hb.get("patrol_alive") and patrol_hb.get("feishu_webhook_configured"):
                    render_patrol_healthy = True
        except Exception as exc:
            triggers.append(f"🔥 Render MCP 服务无法连接/超时（{str(exc)[:60]}），可能正在重启或异常！")

    # 检查最新实时快讯中是否命中 Tier-0 立即推送关键词
    tier0_news = []
    for bucket in (rep.black_swan_alerts, rep.macro_event_alerts, rep.trump_policy_alerts):
        for it in bucket:
            title = str(it.get("title") or "")
            if any(k in title for k in _TIER0_BREAKING_KW):
                tier0_news.append(it)
    if tier0_news:
        triggers.append(f"命中 {len(tier0_news)} 条 Tier-0 重大突发快讯（非农/央行/关税/黑天鹅）")

    if render_patrol_healthy and not force:
        # Render 实时哨兵健康且已配置飞书 Webhook 时，GitHub Actions 仅作死人开关/健康告警，不再重复推送常规黑天鹅或快讯
        triggers = [t for t in triggers if ("Render" in t or "死人开关" in t)]

    should_alert = force or bool(triggers)
    print(
        f"Tier0AlertCheck: score={rep.stress_score}/100 risk={rep.risk_level} "
        f"ca_boost={ca.get('risk_boost', 0)} sb_yi={sb.get('total_net_buy_yi') if sb else None} "
        f"triggers={len(triggers)} should_alert={should_alert}"
    )

    if not should_alert:
        print("No Tier-0 market-moving trigger; staying quiet.")
        return

    if not webhook:
        print("Tier-0 trigger fired but FEISHU_WEBHOOK_URL secret is not set; skipping push.")
        return

    sig_raw = "|".join(sorted(triggers[:5]) + [str(it.get("title", ""))[:40] for it in tier0_news[:3]])
    sig = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:16]
    if not force and _should_suppress_duplicate(sig, rep.stress_score, rep.risk_level, rep.freeze_new_entries):
        print(f"Suppressed duplicate alert within 60m cooldown (sig={sig}, score={rep.stress_score}).")
        return

    dfresh = rep.data_freshness or {}
    btc_str = f"{dfresh['btc_24h_chg_pct']:+.2f}%" if dfresh.get("btc_24h_chg_pct") is not None else "N/A"
    brent_str = f"{dfresh['brent_chg_pct']:+.2f}%" if dfresh.get("brent_chg_pct") is not None else "N/A"
    vix_tag = f"{dfresh.get('vix_val')} ({'休市过期' if dfresh.get('vix_stale') else '实时'})" if dfresh.get("vix_val") is not None else "N/A"

    lines = [
        f"**🚨 风险级别：`{rep.risk_level}` ｜ 综合压力：`{rep.stress_score}/100` ｜ 建议仓位上限折算：`{int(round(rep.position_haircut * 100))}%`**",
        f"**🛡️ 动作指令：{'⛔ 冻结新开仓' if rep.freeze_new_entries else '允许按上限轻仓'} ｜ {'⚠️ 必须执行存量持仓跳空/对冲体检' if rep.existing_position_audit_required else '存量常规跟踪'} ｜ 时段：`{rep.session_state}`**",
        f"**📡 领先代理新鲜度：BTC 24h `{btc_str}` ｜ 布伦特原油 `{brent_str}` ｜ VIX `{vix_tag}` ｜ 未定价休市事件：`{rep.unpriced_events_count}` 类**",
        "",
        "**⚡ 触发核心警报原因：**",
    ]
    for t in triggers[:6]:
        lines.append(f"- {t}")
    lines.append("")

    if tier0_news:
        lines.append("**📢 Tier-0 重大突发快讯：**")
        for it in tier0_news[:4]:
            lines.append(f"- `{it.get('time', '')}` [{it.get('source', '')}] {it.get('title', '')}")
        lines.append("")

    if rep.trump_policy_alerts:
        lines.append("**🇺🇸 美国两党（特朗普 / 民主党 / 国会 / X 舆情）：**")
        for it in rep.trump_policy_alerts[:3]:
            lines.append(f"- `{it.get('time', '')}` [{it.get('source', '')}] {it.get('title', '')}")

    resp = send_feishu_card(
        title=f"🚨 Quant Studio 黑天鹅与跨资产预警（压力 {rep.stress_score}/100 · {rep.risk_level}）",
        markdown_body="\n".join(lines),
        template="red" if (rep.risk_level == "HIGH_ALERT" or rep.freeze_new_entries) else "orange",
        secret=secret,
    )
    print("Feishu Tier-0 alert response:", resp)
    _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _STATE_PATH.write_text(
        json.dumps(
            {
                "sent_ts": time.time(),
                "signature": sig,
                "stress_score": rep.stress_score,
                "risk_level": rep.risk_level,
                "freeze_new_entries": rep.freeze_new_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
