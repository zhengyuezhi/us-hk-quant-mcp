from __future__ import annotations

import hmac
import importlib
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import streamlit as st

import quant_studio as _qs_pkg
import quant_studio.data.cn_free_feeds as _qs_cn
import quant_studio.data.geo_politics as _qs_geo
import quant_studio.data.alt_fundamentals as _qs_altf
import quant_studio.data.fundamentals as _qs_fund
import quant_studio.data.news_events as _qs_news
import quant_studio.analytics.fundamental_quality as _qs_fq
import quant_studio.analytics.fusion_engine as _qs_fusion
import quant_studio.analytics.long_short_engine as _qs_ls
import quant_studio.analytics.rebalance_blotter as _qs_blotter
import quant_studio.notify.feishu as _qs_feishu

# v6.2.5 Streamlit Cloud 热重载防陈旧子模块守卫：确保 UI 与 MCP 永远跑在同一份最新引擎代码上
_EXPECTED_APP_VERSION = "6.2.5"
if getattr(_qs_pkg, "APP_VERSION", "") != _EXPECTED_APP_VERSION or getattr(_qs_geo, "_GEO_REV", 0) < 5:
    for _m in (_qs_pkg, _qs_cn, _qs_geo, _qs_altf, _qs_fund, _qs_news, _qs_fq, _qs_fusion, _qs_ls, _qs_blotter, _qs_feishu):
        try:
            importlib.reload(_m)
        except Exception:
            pass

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

_SHARED_CACHE_REV = 21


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


def generate_feishu_otp(ttl_sec: int = 300) -> dict[str, Any]:
    """生成 6 位一次性飞书登录授权码（默认 5 分钟有效，最多 3 次校验尝试）。"""
    code = f"{secrets.randbelow(1_000_000):06d}"
    now = time.time()
    return {
        "code": code,
        "issued_at": now,
        "expires_at": now + max(30, int(ttl_sec)),
        "attempts": 0,
        "max_attempts": 3,
    }


def verify_feishu_otp(challenge: dict[str, Any] | None, user_code: str, *, now: float | None = None) -> tuple[bool, str]:
    """校验 6 位飞书一次性授权码（恒定时间比对 + 过期与防爆破检查）。"""
    if not isinstance(challenge, dict) or not challenge.get("code"):
        return False, "请先发送飞书授权码"
    ts = time.time() if now is None else float(now)
    if ts > float(challenge.get("expires_at", 0.0)):
        return False, "授权码已过期（超过 5 分钟），请点击重新发送"
    max_att = int(challenge.get("max_attempts", 3))
    if int(challenge.get("attempts", 0)) >= max_att:
        return False, "错误次数过多，当前授权码已作废，请重新发送"
    cleaned = (user_code or "").strip()
    if hmac.compare_digest(cleaned, str(challenge["code"])):
        return True, "飞书二次授权通过"
    challenge["attempts"] = int(challenge.get("attempts", 0)) + 1
    left = max(0, max_att - int(challenge["attempts"]))
    return False, f"授权码错误（剩余 {left} 次机会）"


def _send_feishu_otp_card(code: str) -> tuple[bool, str]:
    webhook = get_secret("FEISHU_WEBHOOK_URL")
    if not webhook:
        return False, "未配置 FEISHU_WEBHOOK_URL"
    try:
        import quant_studio.notify.feishu as _feishu_mod

        if not hasattr(_feishu_mod, "send_feishu_structured_card"):
            _feishu_mod = importlib.reload(_feishu_mod)

        now_cst = datetime.now(tz=timezone(timedelta(hours=8))).strftime("%H:%M:%S BJT")
        secret = get_secret("FEISHU_WEBHOOK_SECRET") or None
        # v6.2.0 验证码极简安全卡片：靛蓝工具色，大字 6 位码，无按钮/无KPI/无标签（防误点与防泄露系统信息）
        if hasattr(_feishu_mod, "send_feishu_structured_card"):
            resp = _feishu_mod.send_feishu_structured_card(
                title="🔐 登录一次性授权码",
                template="indigo",
                headline=f"本次登录验证码：**{code}**\n\n有效期 **5 分钟**（生成于 {now_cst}，最多尝试 3 次）",
                minimal_mode=True,
                webhook_url=webhook,
                secret=secret,
            )
        else:
            resp = _feishu_mod.send_feishu_card(
                title="🔐 登录一次性授权码",
                markdown_body=f"本次登录验证码：**{code}**\n\n有效期 **5 分钟**（生成于 {now_cst}，最多尝试 3 次）",
                template="indigo",
                webhook_url=webhook,
                secret=secret,
            )
        ok = isinstance(resp, dict) and (resp.get("code", 0) == 0 and resp.get("StatusCode", 0) == 0)
        return (True, "ok") if ok else (False, f"飞书返回异常：{resp}")
    except Exception as exc:
        return False, str(exc)


def render_admin_gate(
    sidebar_key: str = "global_admin_pwd",
    require_login: bool = True,
    gate_message: str = "🔒 本系统已启用访问密码保护，请输入正确的管理员口令后再进入。",
) -> bool:
    """统一管理员口令校验 + 第二层飞书 6 位动态授权码 2FA（配置 FEISHU_WEBHOOK_URL 后默认启用，可用 ENABLE_FEISHU_2FA=false 关闭）。"""
    expected = get_secret("ADMIN_PASSWORD")
    if not expected:
        with st.sidebar:
            st.caption("🔓 未配置 ADMIN_PASSWORD，当前为开放模式")
        return True

    _raw_2fa = get_secret("ENABLE_FEISHU_2FA", "true").lower()
    _want_2fa = _raw_2fa not in {"0", "false", "no", "off"}
    _has_webhook = bool(get_secret("FEISHU_WEBHOOK_URL"))
    feishu_2fa_enabled = _want_2fa and _has_webhook

    auth_key = "_admin_authenticated"
    pwd_ok_key = "_admin_pwd_passed"
    otp_key = "_admin_feishu_otp"
    otp_err_key = "_admin_feishu_otp_err"
    if auth_key not in st.session_state:
        st.session_state[auth_key] = False
    if pwd_ok_key not in st.session_state:
        st.session_state[pwd_ok_key] = False

    with st.sidebar:
        ok = bool(st.session_state[auth_key])
        if ok:
            if feishu_2fa_enabled:
                st.caption("🔓 管理员已认证 (飞书 2FA 已生效)")
            elif _want_2fa and not _has_webhook:
                st.caption("🔓 管理员已认证")
                st.warning("⚠️ 飞书 2FA 未激活：Streamlit Cloud Secrets 中未检测到 `FEISHU_WEBHOOK_URL`，请在右下角 Manage app → Settings → Secrets 中添加后即可生效。")
            else:
                st.caption("🔓 管理员已认证")
            if st.button("退出登录", key=f"{sidebar_key}_logout", width="stretch"):
                st.session_state[auth_key] = False
                st.session_state[pwd_ok_key] = False
                st.session_state.pop(otp_key, None)
                st.session_state.pop(otp_err_key, None)
                st.session_state[sidebar_key] = ""
                st.rerun()
        elif not st.session_state[pwd_ok_key]:
            pwd = st.text_input("访问/管理员口令", type="password", key=sidebar_key)
            if pwd:
                if hmac.compare_digest(pwd, expected):
                    st.session_state[pwd_ok_key] = True
                    if not feishu_2fa_enabled:
                        st.session_state[auth_key] = True
                    else:
                        ch = generate_feishu_otp()
                        st.session_state[otp_key] = ch
                        sent_ok, sent_msg = _send_feishu_otp_card(ch["code"])
                        st.session_state[otp_err_key] = "" if sent_ok else sent_msg
                    st.rerun()
                else:
                    st.error("❌ 密码错误")
            else:
                if feishu_2fa_enabled:
                    st.caption("🔒 请输入管理员口令解锁（通过后自动发送飞书 6 位授权码）")
                elif _want_2fa and not _has_webhook:
                    st.caption("🔒 请输入管理员口令解锁（⚠️ 尚未在 Streamlit Secrets 配置 FEISHU_WEBHOOK_URL，暂为单层口令）")
                else:
                    st.caption("🔒 请输入管理员口令解锁")
        else:
            # 第二层：飞书 6 位一次性授权码
            if st.session_state.get(otp_err_key):
                st.error(f"⚠️ 飞书授权码发送失败：{st.session_state[otp_err_key]}")
            else:
                st.info("📨 6 位授权码已发送至飞书（5 分钟有效）")
            otp_in = st.text_input("飞书 6 位授权码", max_chars=6, key=f"{sidebar_key}_otp")
            c_v, c_r = st.columns(2)
            if c_v.button("验证登录", key=f"{sidebar_key}_otp_verify", type="primary"):
                passed, msg = verify_feishu_otp(st.session_state.get(otp_key), otp_in)
                if passed:
                    st.session_state[auth_key] = True
                    st.session_state.pop(otp_key, None)
                    st.session_state.pop(otp_err_key, None)
                    st.rerun()
                else:
                    st.error(f"❌ {msg}")
            if c_r.button("重发授权码", key=f"{sidebar_key}_otp_resend"):
                ch = generate_feishu_otp()
                st.session_state[otp_key] = ch
                sent_ok, sent_msg = _send_feishu_otp_card(ch["code"])
                st.session_state[otp_err_key] = "" if sent_ok else sent_msg
                if sent_ok:
                    st.success("已重新发送至飞书")
                else:
                    st.error(f"飞书发送失败：{sent_msg}")
            if st.button("← 返回重新输入口令", key=f"{sidebar_key}_otp_back", width="stretch"):
                st.session_state[pwd_ok_key] = False
                st.session_state.pop(otp_key, None)
                st.session_state.pop(otp_err_key, None)
                st.rerun()

    if require_login and not bool(st.session_state[auth_key]):
        st.warning("🔐 请在左侧栏输入飞书 6 位动态授权码完成二次验证。" if st.session_state[pwd_ok_key] else gate_message)
        st.stop()

    return bool(st.session_state[auth_key])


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


@st.cache_data(ttl=300, show_spinner=False)
def _cached_fail_closed_watchlist_impl(items_tuple: tuple[tuple[str, float], ...], bucket: int) -> list[dict]:
    """用与 Alpha Terminal 同一套 v4.1.1 Fail-Closed 门槛并发过滤精选清单（不过门槛权重归零并标 NO-TRADE）。"""
    _ = bucket
    from concurrent.futures import ThreadPoolExecutor
    from quant_studio.screener.universe import get_ticker_name

    # v6.0.0 精选池强制联动黑天鹅冻结闸门（彻底消灭 Home 10% CORE vs Alpha Terminal 0% FREEZE 口径矛盾）
    _geo_freeze = False
    try:
        _geo_now = fetch_geopolitical_report()
        _geo_freeze = bool(getattr(_geo_now, "freeze_new_entries", False))
    except Exception:
        _geo_freeze = False

    def _eval_one(pair: tuple[str, float]) -> dict:
        tk, raw_w = pair
        row = {
            "ticker": tk,
            "name": get_ticker_name(tk),
            "raw_weight": float(raw_w),
            "weight": 0.0,
            "p_win_pct": None,
            "fusion_score": None,
            "conviction_pct": None,
            "gate_status": "NO-TRADE",
        }
        try:
            f_rep = FusionSignalEngine().evaluate(tk, intraday_interval="1h")
            f_score = float(getattr(f_rep, "fusion_score", 0.0))
            conv = float(getattr(f_rep, "conviction_pct", 0.0))
            veto = bool(getattr(f_rep, "hard_veto", False))
            is_frozen = _geo_freeze or ("冻结" in str(getattr(f_rep, "action", "")))
            p_win = getattr(f_rep, "prob_up_5d_pct", None)
            if p_win is None:
                try:
                    fc5 = cached_five_day_forecast(tk)
                    if fc5 is not None and getattr(fc5, "prob_up_5d_pct", None) is not None:
                        p_win = float(fc5.prob_up_5d_pct)
                except Exception:
                    p_win = None
            passed = (f_score >= 20.0) and (conv >= 55.0) and (not veto) and (not is_frozen)
            row["fusion_score"] = round(f_score, 1)
            row["conviction_pct"] = round(conv, 1)
            row["p_win_pct"] = round(float(p_win), 1) if isinstance(p_win, (int, float)) else None
            row["gate_status"] = "FREEZE" if is_frozen else ("PASS" if passed else "NO-TRADE")
            row["weight"] = float(raw_w) if passed else 0.0
        except Exception:
            row["gate_status"] = "FREEZE" if _geo_freeze else "NO-TRADE"
            row["weight"] = 0.0
        return row

    with ThreadPoolExecutor(max_workers=min(6, max(1, len(items_tuple)))) as ex:
        return list(ex.map(_eval_one, items_tuple))


def cached_fail_closed_watchlist_rows(tw: dict[str, float], limit: int = 8) -> list[dict]:
    items = tuple((str(k), float(v)) for k, v in list(tw.items())[:limit])
    if not items:
        return []
    return _cached_fail_closed_watchlist_impl(items, _time_bucket(300))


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
