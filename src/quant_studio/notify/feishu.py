"""v6.2.0 Quant Studio Pro 统一飞书交互卡片 Design System。

核心规范（全站 6 类卡片共用）：
1. 配色语义：颜色 = 状态（red 危险/冻结/HIGH_ALERT、orange 警戒/ELEVATED/做空对冲、green 正常做多/风险解除、blue 复盘/常规、indigo 2FA 极简工具卡）；
2. 手机端 5 层固定层级：Header(色+标题+最多3标签) -> 一句话加粗结论 -> 3列短字符KPI(column_set) -> hr物理分隔正文(禁令在上/灰字观察在下) -> 底部深链按钮 + note页脚；
3. 2FA 验证码卡保持极简（无按钮、无 KPI、无标签，防误点与防截图泄露系统信息）。
"""
from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
import time
from typing import Any
import urllib.request

from quant_studio import MODEL_VERSION

CST = timezone(timedelta(hours=8))
DEFAULT_APP_BASE_URL = "https://us-hk-quant-mcp-mlgxsswvaw5pwftcqgeu9t.streamlit.app"


def _gen_feishu_sign(timestamp: str, secret: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    hmac_code = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def build_feishu_structured_card_payload(
    *,
    title: str,
    template: str = "blue",
    tags: list[tuple[str, str]] | None = None,         # [(text, color)] 最多 3 个，color: red/orange/green/blue/neutral/indigo
    headline: str = "",                                # 第 2 层：一句话加粗结论（动作先行）
    kpis: list[tuple[str, str]] | None = None,         # 第 3 层：3 列短字符 KPI [(value, label)]，每列 <=6 字符
    sections: list[dict[str, Any]] | None = None,      # 第 4 层：[{"title": str, "body": str, "muted": bool}]
    buttons: list[tuple[str, str, str]] | None = None, # 第 5 层：[(text, url, style)] style: primary/default/danger
    footer_note: str | None = None,
    as_of_bjt: str | None = None,
    minimal_mode: bool = False,                        # True 仅用于 2FA 验证码卡：无标签/无KPI/无按钮
) -> dict[str, Any]:
    """构造飞书交互式卡片 JSON（纯函数，可直接单测校验结构）。"""
    header: dict[str, Any] = {
        "title": {"tag": "plain_text", "content": title},
        "template": template,
    }
    if (not minimal_mode) and tags:
        header["text_tag_list"] = [
            {
                "tag": "text_tag",
                "text": {"tag": "plain_text", "content": str(txt)[:14]},
                "color": str(clr or "neutral"),
            }
            for txt, clr in tags[:3]
            if txt
        ]

    elements: list[dict[str, Any]] = []

    if headline:
        elements.append({"tag": "markdown", "content": headline})

    if (not minimal_mode) and kpis:
        cols = []
        for val, lbl in kpis[:3]:
            cols.append(
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "vertical_align": "top",
                    "elements": [
                        {
                            "tag": "markdown",
                            "content": f"**{val}**\n<font color='grey'>{lbl}</font>",
                        }
                    ],
                }
            )
        elements.append(
            {
                "tag": "column_set",
                "flex_mode": "none",
                "background_style": "grey",
                "columns": cols,
            }
        )

    for sec in sections or []:
        body = str(sec.get("body") or "").strip()
        s_title = str(sec.get("title") or "").strip()
        is_muted = bool(sec.get("muted", False))
        if not body and not s_title:
            continue
        if elements:
            elements.append({"tag": "hr"})
        if is_muted:
            # 观察梯队强视觉隔离：全段灰字小号，与上方禁令区形成强反差
            md = f"<font color='grey'>**{s_title}**\n{body}</font>" if s_title else f"<font color='grey'>{body}</font>"
        else:
            md = f"**{s_title}**\n{body}" if s_title else body
        elements.append({"tag": "markdown", "content": md})

    if (not minimal_mode) and buttons:
        actions = []
        for b_text, b_url, b_style in buttons[:2]:
            if not b_url:
                continue
            actions.append(
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": b_text},
                    "type": b_style if b_style in ("primary", "default", "danger") else "default",
                    "url": b_url,
                }
            )
        if actions:
            elements.append({"tag": "action", "actions": actions})

    if footer_note is not None:
        note_txt = footer_note
    elif minimal_mode:
        note_txt = "安全提醒：验证码仅限本人本次登录使用，5 分钟内有效，切勿转发他人。"
    else:
        ts_bjt = as_of_bjt or datetime.now(tz=CST).strftime("%Y-%m-%d %H:%M BJT")
        note_txt = f"as_of {ts_bjt} · {MODEL_VERSION} · Quant Studio Pro 仅作量化参考"

    if note_txt:
        elements.append({"tag": "hr"})
        elements.append({"tag": "note", "elements": [{"tag": "plain_text", "content": note_txt}]})

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": header,
            "elements": elements,
        },
    }


def _post_feishu_payload(
    payload: dict[str, Any],
    *,
    webhook_url: str | None = None,
    secret: str | None = None,
) -> dict[str, Any]:
    url = (webhook_url or os.environ.get("FEISHU_WEBHOOK_URL", "")).strip()
    if not url:
        raise ValueError("未配置 FEISHU_WEBHOOK_URL 环境变量或 Secrets。")

    sec = (secret or os.environ.get("FEISHU_WEBHOOK_SECRET", "")).strip()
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


def send_feishu_structured_card(
    *,
    title: str,
    template: str = "blue",
    tags: list[tuple[str, str]] | None = None,
    headline: str = "",
    kpis: list[tuple[str, str]] | None = None,
    sections: list[dict[str, Any]] | None = None,
    buttons: list[tuple[str, str, str]] | None = None,
    footer_note: str | None = None,
    as_of_bjt: str | None = None,
    minimal_mode: bool = False,
    webhook_url: str | None = None,
    secret: str | None = None,
) -> dict[str, Any]:
    """发送 v6.2.0 统一结构化飞书交互卡片。"""
    payload = build_feishu_structured_card_payload(
        title=title,
        template=template,
        tags=tags,
        headline=headline,
        kpis=kpis,
        sections=sections,
        buttons=buttons,
        footer_note=footer_note,
        as_of_bjt=as_of_bjt,
        minimal_mode=minimal_mode,
    )
    return _post_feishu_payload(payload, webhook_url=webhook_url, secret=secret)


def send_feishu_card(
    title: str,
    markdown_body: str,
    template: str = "blue",              # blue / green / orange / red / indigo
    webhook_url: str | None = None,
    secret: str | None = None,
) -> dict[str, Any]:
    """兼容旧调用方的简洁 Markdown 飞书卡片接口。"""
    payload = build_feishu_structured_card_payload(
        title=title,
        template=template,
        sections=[{"body": markdown_body}],
    )
    return _post_feishu_payload(payload, webhook_url=webhook_url, secret=secret)
