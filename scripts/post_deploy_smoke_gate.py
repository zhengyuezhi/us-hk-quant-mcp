"""v4.6 部署后自动冒烟门禁（Post-Deploy Smoke Gate）。

验证线上 MCP 服务 /health 版本号与代码仓库预期版本一致；若不一致或服务不可达，自动推送飞书告警并退出非零状态码。
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

from quant_studio.analytics.v3_quality import MODEL_VERSION_V3
from quant_studio.notify.feishu import send_feishu_card


def run_smoke_gate(base_url: str, expected_version: str, retries: int = 3, sleep_sec: int = 15) -> tuple[bool, dict]:
    health_url = base_url.rstrip("/") + "/health"
    last_err = ""
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(health_url, headers={"User-Agent": "QuantStudioSmokeGate/4.6"})
            raw = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", errors="ignore")
            data = json.loads(raw)
            live_ver = str(data.get("version") or "")
            expected_short = expected_version.replace("quant-studio-v", "")
            if live_ver == expected_short and data.get("status") == "ok":
                return True, {"url": health_url, "live_version": live_ver, "expected": expected_short, "attempt": attempt + 1}
            last_err = f"版本未对齐：线上={live_ver}，预期={expected_short}"
        except Exception as exc:
            last_err = str(exc)
        if attempt < retries - 1:
            time.sleep(sleep_sec)
    return False, {"url": health_url, "expected": expected_version, "error": last_err}


def main() -> None:
    base_url = os.environ.get("MCP_HEALTH_BASE_URL", "").strip()
    if not base_url:
        print("MCP_HEALTH_BASE_URL not configured; skipping remote smoke gate.")
        return
    ok, info = run_smoke_gate(base_url, MODEL_VERSION_V3)
    print(json.dumps({"ok": ok, **info}, ensure_ascii=False, indent=2))
    if not ok:
        webhook = os.environ.get("FEISHU_WEBHOOK_URL", "").strip()
        if webhook:
            send_feishu_card(
                title="🚨 Quant Studio 部署冒烟门禁告警（版本未对齐）",
                markdown_body=f"线上 MCP 服务冒烟校验失败：\n```json\n{json.dumps(info, ensure_ascii=False, indent=2)}\n```",
                template="red",
                webhook_url=webhook,
                secret=os.environ.get("FEISHU_WEBHOOK_SECRET", "").strip() or None,
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
