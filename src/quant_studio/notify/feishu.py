import base64
import hashlib
import hmac
import json
import os
import time
import urllib.request


def _gen_feishu_sign(timestamp: str, secret: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    hmac_code = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def send_feishu_card(
    title: str,
    markdown_body: str,
    template: str = "blue",              # blue / green / orange / red
    webhook_url: str | None = None,
    secret: str | None = None,
) -> dict:
    """发送飞书交互式消息卡片。"""
    url = (webhook_url or os.environ.get("FEISHU_WEBHOOK_URL", "")).strip()
    if not url:
        raise ValueError("未配置 FEISHU_WEBHOOK_URL 环境变量或 Secrets。")

    sec = (secret or os.environ.get("FEISHU_WEBHOOK_SECRET", "")).strip()
    payload: dict = {
        "msg_type": "interactive",
        "card": {
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": template,
            },
            "elements": [
                {"tag": "markdown", "content": markdown_body},
                {"tag": "hr"},
                {
                    "tag": "note",
                    "elements": [{"tag": "plain_text", "content": "Quant Studio Pro 自动投研风控推送 · 仅作量化参考"}],
                },
            ],
        },
    }

    if sec:
        ts = str(int(time.time()))
        payload["timestamp"] = ts
        payload["sign"] = _gen_feishu_sign(ts, sec)

    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8"))
