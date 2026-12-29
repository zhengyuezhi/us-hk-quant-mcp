import os
import streamlit as st

from quant_studio.analytics.directional_signal import DirectionalSignalEngine
from quant_studio.analytics.forecaster import FiveDayForecaster
from quant_studio.analytics.fundamental_quality import evaluate_fundamental_quality
from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.analytics.hmm_regime import GaussianHMMRegime
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.data.hk_sentiment import load_hk_sentiment
from quant_studio.data.news_events import fetch_news_event_report
from quant_studio.data.sec_edgar import fetch_sec_edgar_profile


def get_secret(key: str, default: str = "") -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        return str(st.secrets.get(key, default)).strip()
    except Exception:
        return default


def render_admin_gate(sidebar_key: str = "global_admin_pwd") -> bool:
    """统一管理员口令校验：未配置 ADMIN_PASSWORD 时默认放行（个人私有模式）；配置后对外自动开启访客隔离。"""
    cfg_pwd = get_secret("ADMIN_PASSWORD")
    if not cfg_pwd:
        return True
    pwd = st.text_input("管理员口令（云端写入/推送需验证）", type="password", key=sidebar_key)
    ok = (pwd == cfg_pwd)
    if not ok:
        st.caption("🔒 当前为访客模式：可完整使用所有分析与试算功能，不会修改云端配置。")
    return ok


@st.cache_data(ttl=1800, show_spinner=False)
def cached_market_regime():
    return MarketRegimeAnalyzer().evaluate()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_geo_report():
    return fetch_geopolitical_report()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_hmm_regime(symbol: str, period: str = "3y"):
    return GaussianHMMRegime().fit_predict(symbol, period=period, causal_mode="expanding")


@st.cache_data(ttl=600, show_spinner=False)
def cached_fusion_evaluate(ticker: str, intraday_interval: str = "1h", base_single_cap_pct: float = 15.0):
    regime = cached_market_regime()
    geo = cached_geo_report()
    return FusionSignalEngine().evaluate(
        ticker,
        intraday_interval=intraday_interval,
        base_single_cap_pct=base_single_cap_pct,
        regime_report=regime,
        geo_report=geo,
    )


@st.cache_data(ttl=300, show_spinner=False)
def cached_directional(ticker: str, interval: str = "1h"):
    return DirectionalSignalEngine().analyze(ticker, interval=interval)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_five_day_forecast(ticker: str, period: str = "2y"):
    return FiveDayForecaster().forecast(ticker, period=period)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_stock_context(ticker: str):
    sec = fetch_sec_edgar_profile(ticker) if not ticker.endswith(".HK") else None
    hk = load_hk_sentiment(ticker) if ticker.endswith(".HK") else None
    fq = evaluate_fundamental_quality(ticker)
    nw = fetch_news_event_report(ticker, company_name=(sec.company_name if sec else None))
    return sec, hk, fq, nw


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
    st.caption("⚠️ 合规免责声明：本平台所有量化模型、评分、概率区间与风控位均基于公开历史数据与统计方法生成，仅作投研学习与模拟参考，不构成任何证券买卖建议。投资有风险，决策请独立判断。")
