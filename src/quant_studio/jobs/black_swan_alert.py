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

_TIER0_BREAKING_KW = ("非农", "利率决议", "紧急降息", "熔断", "闪崩", "加征关税", "芯片禁令", "战争", "空袭", "导弹")
_STATE_PATH = Path("data/last_alert_state.json")
_COOLDOWN_SEC = 3600.0  # 同类事件 60 分钟冷却去重，防止每 5 分钟刷屏


def _should_suppress_duplicate(sig: str, score: int) -> bool:
    prev = load_json_snapshot("last_alert_state.json", local_path=_STATE_PATH, ttl_sec=30) or {}
    last_ts = float(prev.get("sent_ts", 0.0) or 0.0)
    last_sig = str(prev.get("signature", ""))
    last_score = int(prev.get("stress_score", 0) or 0)
    elapsed = time.time() - last_ts
    # 60 分钟内若触发指纹相同且风险分未再暴涨 >= 10 分，则静默跳过防刷屏
    if elapsed < _COOLDOWN_SEC and last_sig == sig and (score - last_score) < 10:
        return True
    return False


def main() -> None:
    force = "--force" in sys.argv
    webhook = os.getenv("FEISHU_WEBHOOK_URL", "").strip()

    rep = fetch_geopolitical_report(force_refresh=True, include_fred=False)
    ca = fetch_cross_asset_pulse(timeout=4, force_refresh=True)
    sb = fetch_hk_southbound_flow(timeout=4)

    triggers: list[str] = []
    if rep.risk_level == "HIGH_ALERT":
        triggers.append(f"综合政治/黑天鹅风险飙升至 {rep.stress_score}/100 (HIGH_ALERT)")
    if int(ca.get("risk_boost") or 0) >= 10:
        triggers.extend(ca.get("resonance_alerts") or [])
    if sb and abs(float(sb.get("total_net_buy_yi", 0.0))) >= 100.0:
        val = float(sb["total_net_buy_yi"])
        direction = "巨额净流入" if val > 0 else "巨额净流出"
        triggers.append(f"港股通南向资金今日{direction} {val:+.2f} 亿元（沪 {sb['sh2hk_net_buy_yi']:+.1f}亿 / 深 {sb['sz2hk_net_buy_yi']:+.1f}亿）")

    # 检查最新实时快讯中是否命中 Tier-0 立即推送关键词
    tier0_news = []
    for bucket in (rep.black_swan_alerts, rep.macro_event_alerts, rep.trump_policy_alerts):
        for it in bucket:
            title = str(it.get("title") or "")
            if any(k in title for k in _TIER0_BREAKING_KW):
                tier0_news.append(it)
    if tier0_news:
        triggers.append(f"命中 {len(tier0_news)} 条 Tier-0 重大突发快讯（非农/央行/关税/黑天鹅）")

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
    if not force and _should_suppress_duplicate(sig, rep.stress_score):
        print(f"Suppressed duplicate alert within 60m cooldown (sig={sig}, score={rep.stress_score}).")
        return

    lines = [
        f"**🚨 风险级别：`{rep.risk_level}` ｜ 综合压力：`{rep.stress_score}/100` ｜ 建议仓位折算：`{int(rep.position_haircut * 100)}%`**",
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
        title=f"🚨 Quant Studio 重大行情异动预警（压力 {rep.stress_score}/100）",
        markdown_body="\n".join(lines),
        template="red" if rep.risk_level == "HIGH_ALERT" else "orange",
    )
    print("Feishu Tier-0 alert response:", resp)
    _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _STATE_PATH.write_text(
        json.dumps({"sent_ts": time.time(), "signature": sig, "stress_score": rep.stress_score}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
