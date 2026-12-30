from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

from quant_studio.analytics.action_ticket import ActionTicket
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cn_free_feeds import fetch_realtime_quote
from quant_studio.notify.feishu import send_feishu_card

logger = logging.getLogger(__name__)

PRICE_ALERTS_PATH = Path("data/price_alerts.json")
DEFAULT_COOLDOWN_SEC = 14400.0  # 同类点位 4 小时内不重复刷屏


@dataclass
class PriceAlertRule:
    ticker: str
    mode: str
    ideal_buy_low: float
    ideal_buy_high: float
    breakout_buy_price: float
    stop_loss_price: float
    tp1_price: float
    tp2_price: float
    created_at: str = ""
    cooldown_sec: float = DEFAULT_COOLDOWN_SEC
    active: bool = True
    last_triggered: dict[str, float] = field(default_factory=dict)


def _load_rules_dict(path: Path = PRICE_ALERTS_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _save_rules_dict(data: dict[str, dict[str, Any]], path: Path = PRICE_ALERTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def upsert_alert_from_ticket(ticket: ActionTicket, path: Path = PRICE_ALERTS_PATH) -> PriceAlertRule:
    """将当前交易执行单的关键点位写入订阅表，供盘中哨兵自动盯盘。"""
    sym = normalize_ticker(ticket.ticker)
    rules = _load_rules_dict(path)
    old = rules.get(sym, {})
    rule = PriceAlertRule(
        ticker=sym,
        mode=ticket.mode,
        ideal_buy_low=float(ticket.ideal_buy_low),
        ideal_buy_high=float(ticket.ideal_buy_high),
        breakout_buy_price=float(ticket.breakout_buy_price),
        stop_loss_price=float(ticket.stop_loss_price),
        tp1_price=float(ticket.tp1_price),
        tp2_price=float(ticket.tp2_price),
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        cooldown_sec=float(old.get("cooldown_sec", DEFAULT_COOLDOWN_SEC)),
        active=True,
        last_triggered={},  # 重新订阅时重置冷却
    )
    rules[sym] = asdict(rule)
    _save_rules_dict(rules, path)
    return rule


def remove_alert(ticker: str, path: Path = PRICE_ALERTS_PATH) -> bool:
    sym = normalize_ticker(ticker)
    rules = _load_rules_dict(path)
    if sym in rules:
        del rules[sym]
        _save_rules_dict(rules, path)
        return True
    return False


def get_alert(ticker: str, path: Path = PRICE_ALERTS_PATH) -> PriceAlertRule | None:
    sym = normalize_ticker(ticker)
    raw = _load_rules_dict(path).get(sym)
    if not raw or not raw.get("active", True):
        return None
    return PriceAlertRule(**raw)


def check_and_dispatch_price_alerts(
    *,
    webhook_url: str | None = None,
    secret: str | None = None,
    path: Path = PRICE_ALERTS_PATH,
) -> list[str]:
    """
    供 intraday_event_sentinel.py 调用的到价巡检器。
    返回本次触发的告警摘要列表。
    """
    rules = _load_rules_dict(path)
    if not rules:
        return []

    wh_url = (webhook_url or os.getenv("FEISHU_WEBHOOK_URL") or "").strip()
    wh_sec = (secret or os.getenv("FEISHU_WEBHOOK_SECRET") or "").strip() or None
    now = time.time()
    triggered_msgs: list[str] = []
    dirty = False

    for sym, raw in rules.items():
        if not raw.get("active", True):
            continue
        quote = fetch_realtime_quote(sym)
        if not quote or float(quote.get("price", 0.0)) <= 0:
            continue

        px = float(quote["price"])
        chg = float(quote.get("change_pct", 0.0))
        src = str(quote.get("source", "realtime"))
        last_map: dict[str, float] = dict(raw.get("last_triggered") or {})
        cd = float(raw.get("cooldown_sec", DEFAULT_COOLDOWN_SEC))

        # 按风控优先级判定单次触发事件
        event_kind = None
        title = ""
        body = ""
        template = "blue"

        if px <= float(raw["stop_loss_price"]):
            event_kind = "STOP_LOSS"
            template = "red"
            title = f"🚨 触及止损线：{sym} 现价 {px:.2f}"
            body = (
                f"- **标的**：`{sym}`（{raw.get('mode', '')}）\n"
                f"- **现价**：`{px:.2f}`（日内 `{chg:+.2f}%`，源 `{src}`）\n"
                f"- **触发条件**：已跌破设定止损线 **`{raw['stop_loss_price']}`**\n"
                f"- **直白动作**：请立即核对盘口执行风控止损，禁止盲目补仓摊平。"
            )
        elif px >= float(raw["tp2_price"]):
            event_kind = "TP2"
            template = "green"
            title = f"🚀 到达第二目标位：{sym} 现价 {px:.2f}"
            body = (
                f"- **标的**：`{sym}`｜现价 `{px:.2f}`（`{chg:+.2f}%`）\n"
                f"- **触发条件**：到达 TP2 目标位 **`{raw['tp2_price']}`**\n"
                f"- **直白动作**：大幅兑现利润，或将移动止损大幅上移至最新低点/EMA20。"
            )
        elif px >= float(raw["tp1_price"]):
            event_kind = "TP1"
            template = "orange"
            title = f"🎯 到达第一止盈位：{sym} 现价 {px:.2f}"
            body = (
                f"- **标的**：`{sym}`｜现价 `{px:.2f}`（`{chg:+.2f}%`）\n"
                f"- **触发条件**：到达 TP1 锁利位 **`{raw['tp1_price']}`**\n"
                f"- **直白动作**：建议先落袋 35%~50% 仓位，剩余仓位上移保本止损。"
            )
        elif float(raw["ideal_buy_low"]) <= px <= float(raw["ideal_buy_high"]):
            event_kind = "BUY_ZONE"
            template = "green"
            title = f"✅ 进入理想回踩买点区：{sym} 现价 {px:.2f}"
            body = (
                f"- **标的**：`{sym}`｜现价 `{px:.2f}`（`{chg:+.2f}%`）\n"
                f"- **触发条件**：进入订阅买点区间 **`{raw['ideal_buy_low']} ~ {raw['ideal_buy_high']}`**\n"
                f"- **参考止损**：`{raw['stop_loss_price']}`｜第一止盈：`{raw['tp1_price']}`\n"
                f"- **直白动作**：若盘口未放量破位，可按计划执行首仓/分批介入。"
            )
        elif px >= float(raw["breakout_buy_price"]):
            event_kind = "BREAKOUT"
            template = "blue"
            title = f"⚡ 触发突破买点：{sym} 现价 {px:.2f}"
            body = (
                f"- **标的**：`{sym}`｜现价 `{px:.2f}`（`{chg:+.2f}%`）\n"
                f"- **触发条件**：向上突破关键价位 **`{raw['breakout_buy_price']}`**\n"
                f"- **直白动作**：确认量能配合后可执行右侧加仓或跟进。"
            )

        if event_kind and (now - float(last_map.get(event_kind, 0.0))) >= cd:
            msg = f"{sym} [{event_kind}] @ {px:.2f}"
            triggered_msgs.append(msg)
            last_map[event_kind] = now
            raw["last_triggered"] = last_map
            dirty = True

            if wh_url:
                try:
                    send_feishu_card(
                        title=title,
                        markdown_body=body,
                        template=template,
                        webhook_url=wh_url,
                        secret=wh_sec,
                    )
                except Exception as exc:
                    logger.warning("Failed to push price alert for %s: %s", sym, exc)
            else:
                logger.info("Price alert triggered (no FEISHU_WEBHOOK_URL): %s", msg)

    if dirty:
        _save_rules_dict(rules, path)

    return triggered_msgs
