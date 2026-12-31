"""高危黑天鹅 / 特朗普政策 / 重磅宏观突发事件触发式飞书警报（平时安静不打扰，仅高危时推送）。"""
from __future__ import annotations

import os
import sys

from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.notify.feishu import send_feishu_card


def main() -> None:
    force = "--force" in sys.argv
    webhook = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    rep = fetch_geopolitical_report(force_refresh=True, include_fred=False)

    should_alert = force or rep.risk_level == "HIGH_ALERT" or len(rep.black_swan_alerts) >= 3
    print(
        f"BlackSwanCheck: score={rep.stress_score}/100 risk={rep.risk_level} "
        f"swan={len(rep.black_swan_alerts)} trump={len(rep.trump_policy_alerts)} "
        f"macro={len(rep.macro_event_alerts)} should_alert={should_alert}"
    )

    if not should_alert:
        print("Risk within normal bounds; staying quiet.")
        return

    if not webhook:
        print("HIGH_ALERT triggered but FEISHU_WEBHOOK_URL secret is not set; skipping push.")
        return

    lines = [
        f"**🚨 风险级别：`{rep.risk_level}` ｜ 压力指数：`{rep.stress_score}/100` ｜ 建议仓位折算：`{int(rep.position_haircut * 100)}%`**",
        f"- 综合研判：{rep.summary}",
        "",
    ]
    if rep.black_swan_alerts:
        lines.append("**🦢 触发黑天鹅 / 突发危机预警：**")
        for it in rep.black_swan_alerts[:4]:
            lines.append(f"- `{it.get('time', '')}` [{it.get('source', '')}] {it.get('title', '')}")
        lines.append("")
    if rep.trump_policy_alerts:
        lines.append("**🇺🇸 特朗普 / 关税 / 美国政策动态：**")
        for it in rep.trump_policy_alerts[:3]:
            lines.append(f"- `{it.get('time', '')}` [{it.get('source', '')}] {it.get('title', '')}")
        lines.append("")
    if rep.macro_event_alerts:
        lines.append("**📊 美国重磅宏观（非农 / CPI / 美联储）：**")
        for it in rep.macro_event_alerts[:3]:
            lines.append(f"- `{it.get('time', '')}` [{it.get('source', '')}] {it.get('title', '')}")

    resp = send_feishu_card(
        title=f"🚨 Quant Studio 高危黑天鹅/政策预警（压力 {rep.stress_score}/100）",
        markdown_body="\n".join(lines),
        template="red",
    )
    print("Feishu black swan alert response:", resp)


if __name__ == "__main__":
    main()
