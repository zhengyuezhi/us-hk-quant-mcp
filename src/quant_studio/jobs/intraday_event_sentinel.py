from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from quant_studio.analytics.directional_signal import DirectionalSignalEngine
from quant_studio.analytics.flip_confirm import evaluate_flip_confirmation
from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.config.market_calendar import MarketCalendar
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.watchlist import load_hk_watchlist
from quant_studio.ops.price_alerts import check_and_dispatch_price_alerts
from quant_studio.portfolio.trade_ledger import TradeLedger

COOLDOWN_PATH = Path("data/alert_cooldown.json")
PORTFOLIO_PATH = Path("data/paper_portfolio.json")
COOLDOWN_SECONDS = int(os.getenv("QS_ALERT_COOLDOWN_SEC", str(4 * 3600)))
DEFAULT_US_CORE = ["NVDA", "TSLA", "AAPL", "MSFT"]


def _load_cooldown() -> dict[str, float]:
    if not COOLDOWN_PATH.exists():
        return {}
    try:
        return json.loads(COOLDOWN_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cooldown(state: dict[str, float]) -> None:
    now = time.time()
    pruned = {k: v for k, v in state.items() if (now - float(v)) < COOLDOWN_SECONDS * 2}
    COOLDOWN_PATH.parent.mkdir(parents=True, exist_ok=True)
    COOLDOWN_PATH.write_text(json.dumps(pruned, ensure_ascii=False, indent=2), encoding="utf-8")


def _can_emit(cooldown: dict[str, float], event_key: str) -> bool:
    last_ts = float(cooldown.get(event_key, 0.0))
    return (time.time() - last_ts) >= COOLDOWN_SECONDS


def _load_merged_positions() -> dict[str, dict[str, float]]:
    """合并 TradeLedger 与 data/paper_portfolio.json 持仓（优先 TradeLedger）。"""
    merged: dict[str, dict[str, float]] = {}

    if PORTFOLIO_PATH.exists():
        try:
            raw = json.loads(PORTFOLIO_PATH.read_text(encoding="utf-8"))
            for h in raw.get("holdings", []) or []:
                tk = normalize_ticker(str(h.get("ticker", "")))
                sh = float(h.get("shares", 0.0) or 0.0)
                cost = float(h.get("avg_cost", 0.0) or 0.0)
                if tk and sh > 0:
                    merged[tk] = {"shares": sh, "avg_cost": cost}
        except Exception:
            pass

    try:
        ledger = TradeLedger()
        for tk, pos in ledger.get_open_positions().items():
            norm_tk = normalize_ticker(tk)
            if norm_tk and pos.shares > 0:
                merged[norm_tk] = {"shares": float(pos.shares), "avg_cost": float(pos.avg_cost)}
    except Exception:
        pass

    return merged


def send_feishu_alert(title: str, lines: list[str]) -> bool:
    url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    if not url:
        print("[Sentinel] 未配置 FEISHU_WEBHOOK_URL，仅控制台输出告警：")
        print(title, "\n", "\n".join(lines))
        return False

    secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip()
    payload: dict[str, Any] = {
        "msg_type": "post",
        "content": {
            "post": {
                "zh_cn": {
                    "title": title,
                    "content": [[{"tag": "text", "text": ln}] for ln in lines],
                }
            }
        },
    }
    if secret:
        ts = str(int(time.time()))
        string_to_sign = f"{ts}\n{secret}".encode("utf-8")
        hmac_code = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
        payload["timestamp"] = ts
        payload["sign"] = base64.b64encode(hmac_code).decode("utf-8")

    resp = requests.post(url, json=payload, timeout=8.0)
    resp.raise_for_status()
    return True


def run_intraday_sentinel(interval: str = "1h", force_run: bool = False) -> list[dict[str, str]]:
    """仅在目标市场开盘（或 force_run=True）时运行：检测换挡、避雷熔断、持仓破止损与订阅点位到价。"""
    hk_open = MarketCalendar.get_session_status("HK").is_open
    us_open = MarketCalendar.get_session_status("US").is_open

    if not force_run and not hk_open and not us_open:
        print(f"[Sentinel] 当前美港股均未开盘，跳过轮询。{MarketCalendar.format_dual_session_banner()}")
        return []

    # 1. 优先执行用户订阅的「买卖点 / 止损 / 止盈」到价盯盘
    try:
        price_hits = check_and_dispatch_price_alerts()
        if price_hits:
            print(f"[Sentinel] 触发订阅到价告警 {len(price_hits)} 条: {', '.join(price_hits)}")
        else:
            print("[Sentinel] 订阅到价盯盘巡检完成，暂无触发。")
    except Exception as exc:
        print(f"[Sentinel] 订阅到价盯盘异常（已跳过不影响主哨兵）: {exc}")

    # 2. 主哨兵：扫描核心池 + 港股自选 + 合并持仓
    open_positions = _load_merged_positions()
    candidates = list(
        dict.fromkeys(
            [normalize_ticker(t) for t in (DEFAULT_US_CORE + load_hk_watchlist() + list(open_positions.keys()))]
        )
    )

    active_tickers = []
    for tk in candidates:
        mkt = MarketCalendar.detect_market(tk)
        if force_run or (mkt == "HK" and hk_open) or (mkt == "US" and us_open):
            active_tickers.append(tk)

    if not active_tickers:
        return []

    cooldown = _load_cooldown()
    triggered: list[dict[str, str]] = []
    fusion_engine = FusionSignalEngine()
    dir_engine = DirectionalSignalEngine()

    for tk in active_tickers[:15]:
        try:
            f_rep = fusion_engine.evaluate(tk, intraday_interval=interval)
            d_rep = dir_engine.analyze(tk, interval=interval)
            conf = evaluate_flip_confirmation(d_rep)
        except Exception as exc:
            print(f"[Sentinel] 跳过 {tk}: {exc}")
            continue

        # 事件 1：收盘确认换挡（多转空 / 空转多）
        if conf.allow_alert:
            key = f"{tk}:flip:{conf.stage}"
            if _can_emit(cooldown, key):
                triggered.append(
                    {
                        "ticker": tk,
                        "type": "收盘确认换挡",
                        "detail": f"{conf.label}｜现价 {f_rep.last_price}｜临界价 {f_rep.flip_trigger_price}｜总分 {f_rep.fusion_score:+.1f}",
                    }
                )
                cooldown[key] = time.time()

        # 事件 2：重大舆情/事件避雷熔断
        if f_rep.hard_veto:
            key = f"{tk}:hard_veto"
            if _can_emit(cooldown, key):
                triggered.append(
                    {
                        "ticker": tk,
                        "type": "避雷熔断",
                        "detail": f"🚨 触发 hard_veto，建议仓位归零｜{f_rep.summary}",
                    }
                )
                cooldown[key] = time.time()

        # 事件 3：现有多头持仓跌破参考止损位（兼容 TradeLedger 与 paper_portfolio.json）
        pos = open_positions.get(tk)
        if pos and pos["shares"] > 0 and f_rep.stop_loss > 0:
            if float(f_rep.last_price) <= float(f_rep.stop_loss) and float(f_rep.stop_loss) < float(pos["avg_cost"]) * 1.15:
                key = f"{tk}:stop_breach"
                if _can_emit(cooldown, key):
                    triggered.append(
                        {
                            "ticker": tk,
                            "type": "持仓破止损",
                            "detail": f"现价 {f_rep.last_price} <= 参考止损 {f_rep.stop_loss}（持仓均价 {pos['avg_cost']:.2f}，数量 {pos['shares']:g}）",
                        }
                    )
                    cooldown[key] = time.time()

    if triggered:
        ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines = [f"时间：{ts_str}｜{MarketCalendar.format_dual_session_banner()}", ""]
        for ev in triggered:
            lines.append(f"• [{ev['type']}] {ev['ticker']}：{ev['detail']}")
        send_feishu_alert("⚡ Quant Studio Pro 盘中事件告警", lines)
        _save_cooldown(cooldown)

    return triggered


if __name__ == "__main__":
    force_flag = os.getenv("QS_FORCE_RUN", "").strip().lower() in {"1", "true", "yes"}
    run_intraday_sentinel(
        interval=os.getenv("QS_SENTINEL_INTERVAL", "1h"),
        force_run=force_flag,
    )
