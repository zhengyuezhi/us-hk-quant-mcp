from __future__ import annotations

import hmac
import importlib
import os
from datetime import datetime, timezone
from typing import Any, Callable

import streamlit as st

from quant_studio.analytics.directional_signal import DirectionalSignalEngine
from quant_studio.analytics.five_day_forecast import forecast_five_day_distribution
from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.fundamentals_sec import fetch_sec_fundamentals
from quant_studio.data.hk_flow import fetch_hk_flow_snapshot
from quant_studio.data.news_sentiment import fetch_news_sentiment
from quant_studio.fundamentals.quality import evaluate_fundamental_quality


def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key, default).strip()


def _logout_admin(sidebar_key: str, auth_key: str) -> None:
    """使用回调清空登录态与密码输入框，避免点击退出后立刻被旧输入值重新登录。"""
    st.session_state[auth_key] = False
    st.session_state[sidebar_key] = ""


def render_admin_gate(
    sidebar_key: str = "admin_pwd",
    require_login: bool = True,
    gate_message: str = "🔒 本系统已启用访问密码保护，请输入正确的管理员口令后再进入。",
) -> bool:
    """校验管理员密码；当 require_login=True 且未通过时直接阻断页面渲染。"""
    expected = get_secret("ADMIN_PASSWORD")
    if not expected:
        with st.sidebar:
            st.caption("🔓 未配置 ADMIN_PASSWORD，当前为开放模式")
        return True

    auth_key = "_admin_authenticated"
    if auth_key not in st.session_state:
        st.session_state[auth_key] = False

    with st.sidebar:
        pwd = st.text_input("访问/管理员口令", type="password", key=sidebar_key)
        if pwd:
            st.session_state[auth_key] = hmac.compare_digest(pwd, expected)
        ok = bool(st.session_state[auth_key])

        if ok:
            st.success("✅ 密码校验通过")
            st.button(
                "退出登录",
                key=f"{sidebar_key}_logout",
                on_click=_logout_admin,
                args=(sidebar_key, auth_key),
                width="stretch",
            )
        else:
            st.error("❌ 密码错误或未输入")

    if require_login and not ok:
        st.warning(gate_message)
        st.stop()

    return ok


def _resolve_callable(candidates: list[tuple[str, str]], label: str) -> Callable[..., Any]:
    """按候选模块路径动态解析函数，避免因不同页面不共用宏观模块而在 import 阶段直接报错。"""
    for mod_name, attr_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr_name, None)
            if callable(fn):
                return fn
        except Exception:
            continue
    tried = ", ".join(f"{m}.{a}" for m, a in candidates)
    raise ImportError(f"未能定位 {label} 对应的底层函数（已尝试：{tried}）")


# ==================== 宏观、政策面与无前视 HMM 共享缓存（供 Home.py 使用） ====================

@st.cache_data(ttl=900, show_spinner=False)
def cached_market_regime() -> Any:
    fn = _resolve_callable(
        [
            ("quant_studio.macro.regime", "evaluate_market_regime"),
            ("quant_studio.macro.regime", "detect_market_regime"),
            ("quant_studio.macro.regime", "get_market_regime"),
            ("quant_studio.analytics.regime", "evaluate_market_regime"),
            ("quant_studio.analytics.regime", "detect_market_regime"),
            ("quant_studio.analytics.market_regime", "evaluate_market_regime"),
        ],
        "cached_market_regime",
    )
    return fn()


@st.cache_data(ttl=1800, show_spinner=False)
def cached_geo_report() -> Any:
    fn = _resolve_callable(
        [
            ("quant_studio.macro.geopolitics", "evaluate_geopolitical_risk"),
            ("quant_studio.macro.geopolitics", "fetch_geo_report"),
            ("quant_studio.macro.geopolitics", "evaluate_geo_risk"),
            ("quant_studio.data.geopolitics", "evaluate_geopolitical_risk"),
            ("quant_studio.data.geopolitics", "fetch_geo_report"),
            ("quant_studio.analytics.geopolitics", "evaluate_geopolitical_risk"),
            ("quant_studio.macro.epu", "evaluate_geopolitical_risk"),
        ],
        "cached_geo_report",
    )
    return fn()


@st.cache_data(ttl=1800, show_spinner=False)
def cached_hmm_regime(ticker: str = "SPY", period: str = "3y") -> Any:
    fn = _resolve_callable(
        [
            ("quant_studio.analytics.hmm_regime", "fit_hmm_regime"),
            ("quant_studio.analytics.hmm_regime", "evaluate_hmm_regime"),
            ("quant_studio.analytics.hmm_regime", "detect_hmm_regime"),
            ("quant_studio.analytics.hmm_regime", "run_hmm_regime"),
            ("quant_studio.macro.hmm_regime", "fit_hmm_regime"),
            ("quant_studio.macro.hmm_regime", "evaluate_hmm_regime"),
            ("quant_studio.analytics.regime", "fit_hmm_regime"),
            ("quant_studio.analytics.regime", "evaluate_hmm_regime"),
        ],
        "cached_hmm_regime",
    )
    sym = normalize_ticker(ticker)
    return fn(sym, period=period)


# ==================== 行情翻转与多源融合：三档分层实时缓存 ====================

def _interval_ttl(interval: str) -> int:
    """按周期分层 TTL：15m/30m 45s，1h 120s，日线及以上 300s。"""
    iv = (interval or "1d").strip().lower()
    if iv in {"1m", "2m", "5m", "15m", "30m"}:
        return 45
    if iv in {"60m", "90m", "1h"}:
        return 120
    return 300


@st.cache_data(ttl=45, show_spinner=False)
def _cached_directional_fast(ticker: str, interval: str, bust: int) -> Any:
    sym = normalize_ticker(ticker)
    return DirectionalSignalEngine().analyze(sym, interval=interval)


@st.cache_data(ttl=120, show_spinner=False)
def _cached_directional_hourly(ticker: str, interval: str, bust: int) -> Any:
    sym = normalize_ticker(ticker)
    return DirectionalSignalEngine().analyze(sym, interval=interval)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_directional_daily(ticker: str, interval: str, bust: int) -> Any:
    sym = normalize_ticker(ticker)
    return DirectionalSignalEngine().analyze(sym, interval=interval)


def cached_directional(
    ticker: str,
    interval: str = "1h",
    force_refresh: bool = False,
    bust_token: int = 0,
) -> Any:
    if force_refresh:
        _cached_directional_fast.clear()
        _cached_directional_hourly.clear()
        _cached_directional_daily.clear()
    ttl = _interval_ttl(interval)
    if ttl <= 45:
        return _cached_directional_fast(ticker, interval, bust_token)
    if ttl <= 120:
        return _cached_directional_hourly(ticker, interval, bust_token)
    return _cached_directional_daily(ticker, interval, bust_token)


@st.cache_data(ttl=45, show_spinner=False)
def _cached_fusion_fast(ticker: str, intraday_interval: str, base_single_cap_pct: float, bust: int) -> Any:
    sym = normalize_ticker(ticker)
    return FusionSignalEngine().evaluate(
        sym,
        intraday_interval=intraday_interval,
        base_single_cap_pct=base_single_cap_pct,
    )


@st.cache_data(ttl=120, show_spinner=False)
def _cached_fusion_hourly(ticker: str, intraday_interval: str, base_single_cap_pct: float, bust: int) -> Any:
    sym = normalize_ticker(ticker)
    return FusionSignalEngine().evaluate(
        sym,
        intraday_interval=intraday_interval,
        base_single_cap_pct=base_single_cap_pct,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_fusion_daily(ticker: str, intraday_interval: str, base_single_cap_pct: float, bust: int) -> Any:
    sym = normalize_ticker(ticker)
    return FusionSignalEngine().evaluate(
        sym,
        intraday_interval=intraday_interval,
        base_single_cap_pct=base_single_cap_pct,
    )


def cached_fusion_evaluate(
    ticker: str,
    intraday_interval: str = "1h",
    base_single_cap_pct: float = 15.0,
    force_refresh: bool = False,
    bust_token: int = 0,
) -> Any:
    if force_refresh:
        _cached_fusion_fast.clear()
        _cached_fusion_hourly.clear()
        _cached_fusion_daily.clear()
    ttl = _interval_ttl(intraday_interval)
    cap = float(base_single_cap_pct)
    if ttl <= 45:
        return _cached_fusion_fast(ticker, intraday_interval, cap, bust_token)
    if ttl <= 120:
        return _cached_fusion_hourly(ticker, intraday_interval, cap, bust_token)
    return _cached_fusion_daily(ticker, intraday_interval, cap, bust_token)


# ==================== 5日概率锥与低频上下文（支持按需强制刷新） ====================

@st.cache_data(ttl=600, show_spinner=False)
def _cached_five_day_forecast(ticker: str, period: str, bust: int) -> Any:
    sym = normalize_ticker(ticker)
    return forecast_five_day_distribution(sym, period=period)


def cached_five_day_forecast(
    ticker: str,
    period: str = "2y",
    force_refresh: bool = False,
    bust_token: int = 0,
) -> Any:
    if force_refresh:
        _cached_five_day_forecast.clear()
    return _cached_five_day_forecast(ticker, period, bust_token)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_stock_context(ticker: str, bust: int) -> tuple[Any, Any, Any, Any]:
    """低频上下文（SEC / 港股筹码 / 基本面质量 / 舆情），默认长缓存防限流。"""
    sym = normalize_ticker(ticker)
    sec_rep = None
    hk_rep = None
    nw_rep = None
    try:
        if not sym.endswith(".HK"):
            sec_rep = fetch_sec_fundamentals(sym)
    except Exception:
        pass
    try:
        if sym.endswith(".HK"):
            hk_rep = fetch_hk_flow_snapshot(sym)
    except Exception:
        pass
    try:
        nw_rep = fetch_news_sentiment(sym)
    except Exception:
        pass
    fq_rep = evaluate_fundamental_quality(sym, sec_report=sec_rep)
    return sec_rep, hk_rep, fq_rep, nw_rep


def cached_stock_context(
    ticker: str,
    force_refresh: bool = False,
    bust_token: int = 0,
) -> tuple[Any, Any, Any, Any]:
    if force_refresh:
        _cached_stock_context.clear()
    return _cached_stock_context(ticker, bust_token)


def clear_realtime_market_caches() -> None:
    """只清理行情/翻转/融合缓存，保留 SEC/港股筹码/财报低频缓存。"""
    _cached_directional_fast.clear()
    _cached_directional_hourly.clear()
    _cached_directional_daily.clear()
    _cached_fusion_fast.clear()
    _cached_fusion_hourly.clear()
    _cached_fusion_daily.clear()


def current_utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def render_glossary_and_disclaimer() -> None:
    with st.expander("📖 新手使用指南与核心指标词典（首次使用必看）", expanded=False):
        st.markdown(
            "- **翻转状态 / 临界翻转价**：由趋势轨道与缓冲带判定；`15m/30m` 适合盘中预警，建议结合 `1h/1d` 收盘确认防假突破。\n"
            "- **融合总分 / 分歧度**：多源正交加权后按分歧衰减；高分歧或 `hard_veto` 应优先观望。\n"
            "- **分层缓存**：`15m/30m` TTL 45 秒、`1h` 120 秒、日线 300 秒、基本面与筹码 3600 秒；勾选「强制实时拉取」可跳过行情缓存。"
        )
    st.caption(
        "⚠️ 合规免责声明：本平台所有量化模型、评分、概率区间与风控位均基于公开历史数据与统计方法生成，"
        "仅作投研学习与模拟参考，不构成任何证券买卖建议。投资有风险，决策请独立判断。"
    )
