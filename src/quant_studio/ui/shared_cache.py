from __future__ import annotations

import hmac
import os
from datetime import datetime, timezone

import streamlit as st

from quant_studio.analytics.directional_signal import DirectionalSignalEngine
from quant_studio.analytics.forecaster import FiveDayForecaster
from quant_studio.analytics.fundamental_quality import evaluate_fundamental_quality
from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.analytics.hmm_regime import GaussianHMMRegime
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.data.hk_sentiment import load_hk_sentiment
from quant_studio.data.news_events import fetch_news_event_report
from quant_studio.data.sec_edgar import fetch_sec_edgar_profile


def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key, default).strip()


def current_utc_stamp() -> str:
    """用于界面展示与排查缓存是否随每次实时拉取发生变化。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _intraday_ttl(interval: str) -> int:
    iv = (interval or "1h").strip().lower()
    if iv in {"1m", "2m", "5m", "15m", "30m"}:
        return 45
    if iv in {"60m", "90m", "1h"}:
        return 120
    return 300


def _time_bucket(ttl_seconds: int) -> int:
    """按时间桶切分缓存键，保证 TTL 到期后即使参数不变也会重新拉取。"""
    return int(datetime.now(timezone.utc).timestamp()) // max(int(ttl_seconds), 1)


def _logout_admin(sidebar_key: str, auth_key: str) -> None:
    """使用回调清空登录态与密码输入框，避免点击退出后立刻被旧输入值重新登录。"""
    st.session_state[auth_key] = False
    st.session_state[sidebar_key] = ""


def render_admin_gate(
    sidebar_key: str = "global_admin_pwd",
    require_login: bool = True,
    gate_message: str = "🔒 本系统已启用访问密码保护，请输入正确的管理员口令后再进入。",
) -> bool:
    """统一管理员口令校验：未配置 ADMIN_PASSWORD 时默认放行；配置后在 require_login=True 时直接阻断未认证访问。"""
    expected = get_secret("ADMIN_PASSWORD")
    if not expected:
        with st.sidebar:
            st.caption("🔓 未配置 ADMIN_PASSWORD，当前为开放模式")
        return True

    auth_key = "_admin_authenticated"
    if auth_key not in st.session_state:
        st.session_state[auth_key] = False

    with st.sidebar:
        ok = bool(st.session_state[auth_key])
        if ok:
            st.caption("🔓 管理员已认证")
            st.button(
                "退出登录",
                key=f"{sidebar_key}_logout",
                on_click=_logout_admin,
                args=(sidebar_key, auth_key),
                width="stretch",
            )
        else:
            pwd = st.text_input("访问/管理员口令", type="password", key=sidebar_key)
            if pwd:
                if hmac.compare_digest(pwd, expected):
                    st.session_state[auth_key] = True
                    st.rerun()
                else:
                    st.error("❌ 密码错误")
            else:
                st.caption("🔒 请输入管理员口令解锁")

    if require_login and not ok:
        st.warning(gate_message)
        st.stop()

    return ok


# ==================== 宏观、政策面与无前视 HMM 共享缓存 ====================

@st.cache_data(ttl=1800, show_spinner=False)
def _cached_market_regime_impl(bucket: int):
    _ = bucket
    return MarketRegimeAnalyzer().evaluate()


def cached_market_regime(force_refresh: bool = False, bust_token: int = 0):
    bucket = (-int(bust_token) - 1) if force_refresh else _time_bucket(1800)
    return _cached_market_regime_impl(bucket)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_geo_report_impl(bucket: int):
    _ = bucket
    return fetch_geopolitical_report()


def cached_geo_report(force_refresh: bool = False, bust_token: int = 0):
    bucket = (-int(bust_token) - 1) if force_refresh else _time_bucket(3600)
    return _cached_geo_report_impl(bucket)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_hmm_regime_impl(symbol: str, period: str, bucket: int):
    _ = bucket
    return GaussianHMMRegime().fit_predict(symbol, period=period, causal_mode="expanding")


def cached_hmm_regime(symbol: str, period: str = "3y", force_refresh: bool = False, bust_token: int = 0):
    sym = normalize_ticker(symbol)
    bucket = (-int(bust_token) - 1) if force_refresh else _time_bucket(3600)
    return _cached_hmm_regime_impl(sym, period, bucket)


# ==================== 行情翻转、多源融合与 5 日概率锥 ====================

@st.cache_data(ttl=300, show_spinner=False)
def _cached_fusion_evaluate_impl(
    ticker: str,
    intraday_interval: str,
    base_single_cap_pct: float,
    bucket: int,
    bust_token: int,
    regime_bucket: int,
    geo_bucket: int,
):
    _ = (bucket, bust_token)
    regime = _cached_market_regime_impl(regime_bucket)
    geo = _cached_geo_report_impl(geo_bucket)
    return FusionSignalEngine().evaluate(
        ticker,
        intraday_interval=intraday_interval,
        base_single_cap_pct=base_single_cap_pct,
        regime_report=regime,
        geo_report=geo,
    )


def cached_fusion_evaluate(
    ticker: str,
    intraday_interval: str = "1h",
    base_single_cap_pct: float = 15.0,
    force_refresh: bool = False,
    bust_token: int = 0,
):
    sym = normalize_ticker(ticker)
    ttl = _intraday_ttl(intraday_interval)
    b_tok = int(bust_token)
    bucket = (-b_tok - 1) if force_refresh else _time_bucket(ttl)
    regime_bucket = (-b_tok - 1) if force_refresh else _time_bucket(1800)
    geo_bucket = (-b_tok - 1) if force_refresh else _time_bucket(3600)
    return _cached_fusion_evaluate_impl(
        ticker=sym,
        intraday_interval=intraday_interval,
        base_single_cap_pct=float(base_single_cap_pct),
        bucket=bucket,
        bust_token=b_tok,
        regime_bucket=regime_bucket,
        geo_bucket=geo_bucket,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_directional_impl(ticker: str, interval: str, bucket: int, bust_token: int):
    _ = (bucket, bust_token)
    return DirectionalSignalEngine().analyze(ticker, interval=interval)


def cached_directional(
    ticker: str,
    interval: str = "1h",
    force_refresh: bool = False,
    bust_token: int = 0,
):
    sym = normalize_ticker(ticker)
    ttl = _intraday_ttl(interval)
    b_tok = int(bust_token)
    bucket = (-b_tok - 1) if force_refresh else _time_bucket(ttl)
    return _cached_directional_impl(sym, interval, bucket, b_tok)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_five_day_forecast_impl(ticker: str, period: str, bucket: int, bust_token: int):
    _ = (bucket, bust_token)
    return FiveDayForecaster().forecast(ticker, period=period)


def cached_five_day_forecast(
    ticker: str,
    period: str = "2y",
    force_refresh: bool = False,
    bust_token: int = 0,
):
    sym = normalize_ticker(ticker)
    b_tok = int(bust_token)
    bucket = (-b_tok - 1) if force_refresh else _time_bucket(1800)
    return _cached_five_day_forecast_impl(sym, period, bucket, b_tok)


# ==================== 低频上下文（SEC / 港股筹码 / 基本面 / 舆情） ====================

@st.cache_data(ttl=3600, show_spinner=False)
def _cached_stock_context_impl(ticker: str, bucket: int):
    _ = bucket
    sec = fetch_sec_edgar_profile(ticker) if not ticker.endswith(".HK") else None
    hk = load_hk_sentiment(ticker) if ticker.endswith(".HK") else None
    fq = evaluate_fundamental_quality(ticker)
    nw = fetch_news_event_report(ticker, company_name=(sec.company_name if sec else None))
    return sec, hk, fq, nw


def cached_stock_context(ticker: str, force_refresh: bool = False, bust_token: int = 0):
    sym = normalize_ticker(ticker)
    bucket = (-int(bust_token) - 1) if force_refresh else _time_bucket(3600)
    return _cached_stock_context_impl(sym, bucket)


def clear_realtime_market_caches() -> None:
    """主动清理盘中行情、融合评估与 5 日预测缓存（保留宏观/SEC 长缓存）。"""
    for fn in (
        _cached_fusion_evaluate_impl,
        _cached_directional_impl,
        _cached_five_day_forecast_impl,
    ):
        clear_fn = getattr(fn, "clear", None)
        if callable(clear_fn):
            clear_fn()


def render_glossary_and_disclaimer() -> None:
    """面向外部用户的折叠式指标词典与合规免责声明。"""
    with st.expander("📖 新手使用指南与核心指标词典（首次使用必看）", expanded=False):
        st.markdown(
            """
- **融合总分 (-100 ~ +100)**：将多周期趋势、样本外校准 5 日概率、基本面质量、舆情避雷、港股筹码做正交加权后的综合得分；`≥ +42` 为高共振看多，`≤ -42` 为高共振防御/看空。
- **跨源分歧度 (%)**：衡量各维度是否“打架”（例如技术面看多但财报/舆情看空）。分歧越大，系统会自动压低总分与单票仓位上限。
- **避雷熔断 (VETO)**：命中配股、供股、盈警、停牌、SEC 调查等 P1 高危事件（已过滤澄清/辟谣误报），触发后单票建议仓位强制归零。
- **Brier 校准分 / 可靠性**：检验 5 日预测模型在过去 ~125 交易日样本外是否真比“抛硬币 (0.25)”准；若不准，融合引擎会自动将其权重压至 0。
- **2×ATR 止损与临界翻转价**：基于真实波幅 ATR 计算的动态防守位；有效跌破临界价触发多转空，有效突破触发空转多。
            """
        )
    st.caption(
        "⚠️ 合规免责声明：本平台所有量化模型、评分、概率区间与风控位均基于公开历史数据与统计方法生成，"
        "仅作投研学习与模拟参考，不构成任何证券买卖建议。投资有风险，决策请独立判断。"
    )
