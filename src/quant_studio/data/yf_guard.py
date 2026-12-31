"""Yahoo Finance Crumb/401 全局熔断器。

Streamlit Cloud / Render 等共享云端 IP 访问 Yahoo Finance 的 quoteSummary 接口
（`.info` / `.calendar` / `.get_earnings_dates()`）经常返回：
- HTTP 401 Invalid Crumb
- HTTP 401 User is unable to access this feature

本模块提供进程级共享熔断器：一旦任意模块命中 401/429/Crumb 拒绝，
立即熔断 15 分钟，避免全站反复撞墙刷屏与拖慢响应；行情与 IPO 上市日
继续走免 Crumb 的 Yahoo v8 chart / 新浪 / 港交所披露易等直连通道。
"""
from __future__ import annotations

import logging
import time
from typing import Any

# 静音 yfinance 内部刷屏日志（如 "No earnings dates found, symbol may be delisted"）
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

_CRUMB_BLOCKED_UNTIL: float = 0.0
_CRUMB_ERR_TOKENS = (
    "401",
    "429",
    "invalid crumb",
    "crumb",
    "unauthorized",
    "unable to access this feature",
    "too many requests",
)


def is_yf_crumb_blocked() -> bool:
    return time.monotonic() < _CRUMB_BLOCKED_UNTIL


def trip_yf_crumb_breaker(seconds: float = 900.0) -> None:
    global _CRUMB_BLOCKED_UNTIL
    _CRUMB_BLOCKED_UNTIL = max(_CRUMB_BLOCKED_UNTIL, time.monotonic() + float(seconds))


def is_crumb_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in _CRUMB_ERR_TOKENS)


def safe_yf_info(tk_obj: Any) -> dict[str, Any]:
    """带全局 401/Crumb 熔断的 yfinance .info 安全读取。"""
    if is_yf_crumb_blocked():
        return {}
    try:
        info = getattr(tk_obj, "info", None) or {}
        if not isinstance(info, dict) or len(info) <= 2:
            trip_yf_crumb_breaker(900.0)
            return {}
        return info
    except Exception as exc:
        if is_crumb_error(exc):
            trip_yf_crumb_breaker(900.0)
        return {}
