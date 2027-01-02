"""v5.6.0 华尔街机构级做多/做空双边选股、存量对冲计算器与同链配对引擎。

严格遵循非对称风控原则：
1. 做空不是做多的镜像：独立 4 因子（趋势破位 / 基本面恶化 / 估值泡沫 / 催化剂）+ 5 条 Fail-Closed 硬门禁；
2. 防逼空硬红线：RSI(14) < 25 或 5 日跌幅 <= -15% 严禁新开空；美股 <$10 / 港股 <HK$5 禁空；7 日内财报禁空；
3. 宏观与黑天鹅净敞口联动：HIGH_ALERT 下做多冻结，方向性空头单票上限再砍半，优先放行「存量对冲」；
4. 空头执行风控：现价上方 1.5×ATR 止损 + 站回 MA20 无条件平空 + 10 交易日时间止损 + 1.5× 跳空缓冲；
5. 中小资金工具分层：默认反向 ETF（强制附每日重置杠杆损耗警告）+ 买 Put 期权方案 + 融券做空（仅权限开启时展示）。
"""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from quant_studio import MODEL_VERSION
from quant_studio.analytics.fundamental_quality import evaluate_fundamental_quality
from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.analytics.v3_portfolio_stress import classify_theme_chain
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.data.fundamentals import fetch_fundamental_profile
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.data.news_events import fetch_news_event_report
from quant_studio.screener.universe import get_ticker_name

logger = logging.getLogger(__name__)
_LONG_SHORT_REV = 1

# v6.0.0 扩充高流动性机构扫描池：美股 30 只（科技/半导体/金融/能源/医疗/消费龙头）+ 港股 25 只（互联网/金融/能源/电信/半导体/消费龙头）
DEFAULT_LS_UNIVERSE_US = [
    "NVDA", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "TSLA", "AMD", "AVGO", "NFLX",
    "PLTR", "CRM", "ORCL", "INTC", "SMCI", "DELL", "MU", "QCOM", "ASML", "TSM",
    "JPM", "GS", "BAC", "XOM", "CVX", "LLY", "UNH", "WMT", "COST", "UBER",
]
DEFAULT_LS_UNIVERSE_HK = [
    "0700.HK", "9988.HK", "1810.HK", "3690.HK", "0941.HK",
    "1211.HK", "0981.HK", "9618.HK", "9888.HK", "2015.HK",
    "9999.HK", "1024.HK", "0005.HK", "0939.HK", "1398.HK",
    "3988.HK", "0883.HK", "0857.HK", "1088.HK", "0002.HK",
    "1299.HK", "0388.HK", "2318.HK", "0175.HK", "9868.HK",
]

INVERSE_ETF_MAP: dict[str, dict[str, Any]] = {
    "AI_HARDWARE_SEMI": {
        "ticker": "SOXS",
        "name": "3倍做空半导体 ETF",
        "leverage": -3.0,
        "market": "US",
        "decay_warning": "⚠️ 杠杆损耗警告：SOXS 为 3 倍日内重置反向 ETF，横盘震荡一周损耗可达 3%~5%，仅限 1~5 个交易日战术对冲，严禁长期持有！",
    },
    "OPTICAL_AI_INFRA": {
        "ticker": "SOXS",
        "name": "3倍做空半导体/算力 ETF",
        "leverage": -3.0,
        "market": "US",
        "decay_warning": "⚠️ 杠杆损耗警告：SOXS 为 3 倍日内重置反向 ETF，横盘震荡一周损耗可达 3%~5%，仅限 1~5 个交易日战术对冲，严禁长期持有！",
    },
    "AI_MODEL_SOFTWARE": {
        "ticker": "SQQQ",
        "name": "3倍做空纳斯达克100 ETF",
        "leverage": -3.0,
        "market": "US",
        "decay_warning": "⚠️ 杠杆损耗警告：SQQQ 为 3 倍日内重置反向 ETF，横盘震荡一周损耗可达 3%~5%，仅限 1~5 个交易日战术对冲，严禁长期持有！",
    },
    "PLATFORM_INTERNET_HK": {
        "ticker": "7552.HK",
        "name": "南方两倍做空恒生科技 ETF",
        "leverage": -2.0,
        "market": "HK",
        "decay_warning": "⚠️ 杠杆损耗警告：7552.HK 为 2 倍日内重置反向 ETF，横盘震荡一周损耗可达 2%~4%，仅限 1~5 个交易日战术对冲，严禁长期持有！",
    },
    "HK_BROAD": {
        "ticker": "7500.HK",
        "name": "南方两倍做空恒生指数 ETF",
        "leverage": -2.0,
        "market": "HK",
        "decay_warning": "⚠️ 杠杆损耗警告：7500.HK 为 2 倍日内重置反向 ETF，横盘震荡一周损耗可达 2%~4%，仅限 1~5 个交易日战术对冲，严禁长期持有！",
    },
    "US_BROAD": {
        "ticker": "SQQQ",
        "name": "3倍做空纳斯达克100 ETF",
        "leverage": -3.0,
        "market": "US",
        "decay_warning": "⚠️ 杠杆损耗警告：SQQQ 为 3 倍日内重置反向 ETF，横盘震荡一周损耗可达 3%~5%，仅限 1~5 个交易日战术对冲，严禁长期持有！",
    },
}


def _pick_inverse_etf(ticker: str, chain_id: str) -> dict[str, Any]:
    is_hk = normalize_ticker(ticker).endswith(".HK")
    if is_hk:
        if chain_id in ("PLATFORM_INTERNET", "AI_MODEL_SOFTWARE", "AI_HARDWARE_SEMI", "EV_AUTO"):
            return dict(INVERSE_ETF_MAP["PLATFORM_INTERNET_HK"])
        return dict(INVERSE_ETF_MAP["HK_BROAD"])
    return dict(INVERSE_ETF_MAP.get(chain_id, INVERSE_ETF_MAP["US_BROAD"]))


def _calc_rsi14(close: pd.Series) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    last_gain = float(gain.iloc[-1]) if len(gain) >= 15 and pd.notna(gain.iloc[-1]) else 0.0
    last_loss = float(loss.iloc[-1]) if len(loss) >= 15 and pd.notna(loss.iloc[-1]) else 0.0
    if last_loss <= 1e-12:
        return 100.0 if last_gain > 0 else 50.0
    rs = last_gain / last_loss
    return round(100.0 - 100.0 / (1.0 + rs), 2)


def _calc_atr14(df: pd.DataFrame) -> float:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_c = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]
    if pd.isna(atr) or atr <= 0:
        return float(close.iloc[-1]) * 0.025
    return float(atr)


def compute_macro_ls_allocation(
    *,
    stress_score: int,
    risk_level: str,
    freeze_new_entries: bool,
    rule_position_mult: float,
    geo_haircut: float,
) -> dict[str, Any]:
    """根据宏观温度计与黑天鹅状态输出多空净敞口目标、做多冻结状态与空头仓位系数。"""
    combined_cap_pct = int(round(max(0.25, min(1.0, float(rule_position_mult) * float(geo_haircut))) * 100))
    is_high = (risk_level == "HIGH_ALERT") or (stress_score >= 70)
    is_elev = (risk_level == "ELEVATED") or (stress_score >= 48)

    if is_high or freeze_new_entries:
        return {
            "regime_band": "HIGH_ALERT" if is_high else "FROZEN_ELEVATED",
            "long_frozen": True,
            "combined_gross_cap_pct": combined_cap_pct,
            "target_net_exposure_range": "-10% ~ +20%" if is_high else "0% ~ +30%",
            "max_portfolio_short_pct": 30.0,
            "base_single_long_cap_pct": 0.0,
            "base_single_directional_short_cap_pct": 2.0,  # HIGH_ALERT 下方向性空头单票上限砍半 (4% -> 2%)
            "base_single_hedge_cap_pct": 8.0,              # 存量对冲放行全额
            "short_priority_mode": "HEDGE_FIRST",
            "guidance": (
                "⛔ 高危/休市未定价黑天鹅状态：冻结一切新做多开仓；优先展示「存量对冲」工具压低组合 Beta（目标净 Beta ≤ 0.30），"
                "独立方向性空头单票上限强制砍半至 ≤2.0% 防恐慌暴力反抽。"
            ),
        }
    if is_elev:
        return {
            "regime_band": "ELEVATED",
            "long_frozen": False,
            "combined_gross_cap_pct": combined_cap_pct,
            "target_net_exposure_range": "+20% ~ +40%",
            "max_portfolio_short_pct": 25.0,
            "base_single_long_cap_pct": round(min(10.0, 12.0 * combined_cap_pct / 100.0), 1),
            "base_single_directional_short_cap_pct": 4.0,
            "base_single_hedge_cap_pct": 8.0,
            "short_priority_mode": "BALANCED_LS",
            "guidance": "⚠️ 波动升温期：净敞口收紧至 +20%~+40%，做空池全面放行（空头上限可达多头 50%）。",
        }
    return {
        "regime_band": "NORMAL",
        "long_frozen": False,
        "combined_gross_cap_pct": combined_cap_pct,
        "target_net_exposure_range": "+50% ~ +80%",
        "max_portfolio_short_pct": 20.0,
        "base_single_long_cap_pct": round(min(15.0, 15.0 * combined_cap_pct / 100.0), 1),
        "base_single_directional_short_cap_pct": 4.0,
        "base_single_hedge_cap_pct": 6.0,
        "short_priority_mode": "LONG_PRIMARY_PAIR_HEDGE",
        "guidance": "🟢 常规风险环境：以优质多头为主（净敞口 +50%~+80%），空头池主要服务于同链配对与局部弱势对冲（≤多头 30%）。",
    }


def audit_short_hard_gates(
    *,
    ticker: str,
    last_price: float,
    adv20_local: float | None,
    market_cap_b: float | None,
    rsi14: float,
    ret_5d_pct: float,
    days_to_earnings: int | None,
    short_interest_pct: float | None = None,
) -> tuple[bool, list[str], str]:
    """
    Fail-Closed 做空 5 条硬门禁（任一不过或关键数据缺失一律 NO-TRADE）：
    返回: (passed, block_reasons, borrow_status)
    """
    sym = normalize_ticker(ticker)
    is_hk = sym.endswith(".HK")
    reasons: list[str] = []

    # 1. 流动性与市值门槛（Fail-Closed：缺失即拦截）
    min_adv = 50_000_000.0 if is_hk else 20_000_000.0
    min_mcap = 30.0 if is_hk else 5.0
    ccy = "HK$" if is_hk else "$"
    if adv20_local is None or adv20_local <= 0:
        reasons.append("FAIL_CLOSED_NO_ADV20: 缺少 20 日均成交额，拒绝做空")
    elif adv20_local < min_adv:
        reasons.append(f"LOW_LIQUIDITY: 20日均成交额 {ccy}{adv20_local/1e6:.1f}M < {ccy}{min_adv/1e6:.0f}M 门槛")

    if market_cap_b is None or market_cap_b <= 0:
        reasons.append("FAIL_CLOSED_NO_MCAP: 缺少总市值数据，拒绝小票盲空")
    elif market_cap_b < min_mcap:
        reasons.append(f"SMALL_CAP_BAN: 市值 {ccy}{market_cap_b:.1f}B < {ccy}{min_mcap:.0f}B 门槛")

    # 2. 低价股过滤
    min_px = 5.0 if is_hk else 10.0
    if last_price < min_px:
        reasons.append(f"LOW_PRICE_BAN: 现价 {ccy}{last_price:.2f} < {ccy}{min_px:.0f}，低价股易暴力逼空")

    # 3. 防逼空超卖过滤
    if rsi14 < 25.0:
        reasons.append(f"OVERSOLD_SQUEEZE_RISK: RSI(14)={rsi14:.1f} < 25，极端超卖严禁追空")
    if ret_5d_pct <= -15.0:
        reasons.append(f"CRASH_REBOUND_RISK: 近5日已暴跌 {ret_5d_pct:.1f}% (≤-15%)，严禁追空防暴力反抽")

    # 4. 财报事件 & 空头拥挤度过滤
    if days_to_earnings is not None and 0 <= days_to_earnings <= 7:
        reasons.append(f"EARNINGS_GAP_RISK: 距离财报仅 {days_to_earnings} 天（≤7天），财报跳空对空头单向致命")
    if short_interest_pct is not None and short_interest_pct > 20.0:
        reasons.append(f"CROWDED_SHORT_SQUEEZE: 空头占比 {short_interest_pct:.1f}% > 20%，逼空雷区")

    borrow_status = (
        "HKEX_LIQUID_DESIGNATED_EST" if (is_hk and not reasons)
        else ("US_LARGE_CAP_ETB_EST" if (not is_hk and not reasons) else "BLOCKED_OR_UNVERIFIED")
    )
    return (len(reasons) == 0), reasons, borrow_status


def score_short_candidate(
    *,
    ticker: str,
    df: pd.DataFrame,
    bench_df: pd.DataFrame | None,
    fund_profile: Any,
    fq_report: Any,
    news_report: Any,
) -> dict[str, Any]:
    """独立 4 因子空头打分（总分 0~100，各 25 分；严禁直接取反做多融合分）。"""
    close = df["Close"].astype(float)
    last_px = float(close.iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else last_px
    ma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else last_px
    ma50_prev = float(close.rolling(50).mean().iloc[-11]) if len(close) >= 61 else ma50
    ma50_slope = (ma50 / max(ma50_prev, 1e-6) - 1.0) * 100.0
    ret_5d = (last_px / float(close.iloc[-6]) - 1.0) * 100.0 if len(close) >= 6 else 0.0
    ret_20d = (last_px / float(close.iloc[-21]) - 1.0) * 100.0 if len(close) >= 21 else 0.0

    bench_ret_20d = 0.0
    if bench_df is not None and len(bench_df) >= 21:
        bc = bench_df["Close"].astype(float)
        bench_ret_20d = (float(bc.iloc[-1]) / float(bc.iloc[-21]) - 1.0) * 100.0
    rel_20d = ret_20d - bench_ret_20d

    # 1) 趋势破位因子 (0 ~ 25)
    f_trend = 0.0
    if last_px < ma50:
        f_trend += min(10.0, 4.0 + (ma50 - last_px) / max(ma50, 1e-6) * 60.0)
    if last_px < ma20:
        f_trend += 3.0
    if ma50_slope < 0:
        f_trend += min(5.0, abs(ma50_slope) * 1.5)
    if rel_20d < 0:
        f_trend += min(7.0, abs(rel_20d) * 0.5)
    f_trend = round(min(25.0, f_trend), 1)

    # 2) 基本面恶化因子 (0 ~ 25)
    f_fund = 0.0
    rev_g = getattr(fund_profile, "revenue_growth_pct", None)
    roe = getattr(fund_profile, "roe_pct", None)
    pe = getattr(fund_profile, "pe_ttm", None)
    fq_score = float(getattr(fq_report, "quality_score", 50.0) or 50.0)
    if rev_g is not None and rev_g < 5.0:
        f_fund += min(10.0, (5.0 - float(rev_g)) * 0.5)
    if roe is not None and roe < 10.0:
        f_fund += min(8.0, (10.0 - float(roe)) * 0.45)
    if pe is not None and pe <= 0:
        f_fund += 5.0
    if fq_score < 50.0:
        f_fund += min(7.0, (50.0 - fq_score) * 0.25)
    f_fund = round(min(25.0, f_fund), 1)

    # 3) 估值泡沫 / 戴维斯双杀因子 (0 ~ 25)
    f_val = 0.0
    pb = getattr(fund_profile, "pb", None)
    if pe is not None and pe > 30.0:
        # 高估值叠加速度放缓或趋势破位才给足泡沫分
        growth_slow = (rev_g is None) or (rev_g < 20.0)
        mult = 1.0 if growth_slow else 0.55
        f_val += min(16.0, ((float(pe) - 30.0) / 50.0) * 16.0 * mult)
    if pb is not None and pb > 5.0:
        f_val += min(9.0, ((float(pb) - 5.0) / 10.0) * 9.0)
    f_val = round(min(25.0, f_val), 1)

    # 4) 催化剂 / 负面舆情因子 (0 ~ 25)
    f_cat = 0.0
    if news_report is not None:
        s_nw = float(getattr(news_report, "sentiment_score", 50.0) or 50.0)
        matched = int(getattr(news_report, "matched_count", 0) or 0)
        if getattr(news_report, "hard_veto", False):
            f_cat += 16.0
        elif matched > 0 and s_nw < 48.0:
            f_cat += min(14.0, (50.0 - s_nw) * 0.5)
    if rel_20d <= -8.0 and last_px < ma20:
        f_cat += 6.0  # 资金持续抛压催化
    if getattr(fq_report, "red_flags", None):
        f_cat += min(5.0, 2.5 * len(fq_report.red_flags))
    f_cat = round(min(25.0, f_cat), 1)

    total = round(min(100.0, f_trend + f_fund + f_val + f_cat), 1)
    return {
        "short_score": total,
        "factors": {
            "趋势破位": f_trend,
            "基本面恶化": f_fund,
            "估值泡沫": f_val,
            "负面催化剂": f_cat,
        },
        "ma20": round(ma20, 2),
        "ma50": round(ma50, 2),
        "ret_5d_pct": round(ret_5d, 2),
        "ret_20d_pct": round(ret_20d, 2),
        "rel_20d_pct": round(rel_20d, 2),
        "rsi14": _calc_rsi14(close),
        "atr14": round(_calc_atr14(df), 3),
    }


def compute_portfolio_hedge_plan(
    holdings: list[dict[str, Any]],
    *,
    target_net_beta: float = 0.30,
    hkd_per_usd: float = 7.78,
) -> dict[str, Any]:
    """存量对冲计算器：根据当前持仓计算将组合净 Beta 压至目标值所需的反向 ETF / Put 对冲金额。"""
    if not holdings:
        return {"has_holdings": False, "message": "当前无存量持仓，无需存量对冲。"}

    mds = MarketDataService()
    total_mv_usd = 0.0
    us_semi_mv = 0.0
    us_broad_mv = 0.0
    hk_mv = 0.0
    weighted_beta_num = 0.0
    pos_details: list[dict[str, Any]] = []

    spy_df = None
    try:
        spy_df = mds.get_ohlcv("SPY", period="1y", interval="1d")
    except Exception:
        pass
    spy_ret = spy_df["Close"].pct_change().dropna() if (spy_df is not None and len(spy_df) > 40) else None

    for h in holdings:
        sym = normalize_ticker(str(h.get("ticker") or ""))
        sh = float(h.get("shares") or 0.0)
        if not sym or sh <= 0:
            continue
        is_hk = sym.endswith(".HK")
        px = float(h.get("price") or h.get("entry_price") or h.get("avg_cost") or 0.0)
        beta = 1.35 if not is_hk else 1.05
        try:
            df = mds.get_ohlcv(sym, period="1y", interval="1d")
            if df is not None and len(df) > 40:
                px = float(df["Close"].iloc[-1])
                if spy_ret is not None:
                    r = df["Close"].pct_change().dropna()
                    idx = r.index.tz_localize(None).intersection(spy_ret.index.tz_localize(None))
                    if len(idx) >= 35:
                        r1 = pd.Series(r.values, index=r.index.tz_localize(None)).loc[idx]
                        r2 = pd.Series(spy_ret.values, index=spy_ret.index.tz_localize(None)).loc[idx]
                        var_b = float(np.var(r2, ddof=1))
                        if var_b > 1e-10:
                            beta = round(float(np.clip(np.cov(r1, r2)[0, 1] / var_b, 0.3, 3.0)), 2)
        except Exception:
            pass
        if px <= 0:
            continue
        mv_usd = sh * px / (hkd_per_usd if is_hk else 1.0)
        chain_id, chain_lbl = classify_theme_chain(sym)
        total_mv_usd += mv_usd
        weighted_beta_num += mv_usd * beta
        if is_hk:
            hk_mv += mv_usd
        elif chain_id in ("AI_HARDWARE_SEMI", "OPTICAL_AI_INFRA"):
            us_semi_mv += mv_usd
        else:
            us_broad_mv += mv_usd
        pos_details.append({"ticker": sym, "mv_usd": round(mv_usd, 2), "beta": beta, "chain": chain_lbl})

    if total_mv_usd <= 0:
        return {"has_holdings": False, "message": "持仓市值无法定价，请检查代码与股数。"}

    port_beta = round(weighted_beta_num / total_mv_usd, 2)
    excess_beta = max(0.0, port_beta - float(target_net_beta))
    hedge_beta_notional_usd = round(total_mv_usd * excess_beta, 2)

    # 选择最匹配的战术对冲工具（按主要暴露决定）
    if us_semi_mv >= max(us_broad_mv, hk_mv):
        etf = dict(INVERSE_ETF_MAP["AI_HARDWARE_SEMI"])
    elif hk_mv > (us_semi_mv + us_broad_mv):
        etf = dict(INVERSE_ETF_MAP["HK_BROAD"])
    else:
        etf = dict(INVERSE_ETF_MAP["US_BROAD"])

    abs_lev = abs(float(etf["leverage"]))
    # 反向 ETF 实际需要投入的现金本金 = 等效 1x 对冲名义金额 / |杠杆倍数|
    etf_cash_usd = round(hedge_beta_notional_usd / max(abs_lev, 1.0), 2)
    gap_5pct_loss_usd = round(total_mv_usd * port_beta * 0.05, 2)
    gap_10pct_loss_usd = round(total_mv_usd * port_beta * 0.10, 2)

    return {
        "has_holdings": True,
        "total_mv_usd": round(total_mv_usd, 2),
        "portfolio_beta": port_beta,
        "target_net_beta": target_net_beta,
        "gap_5pct_est_loss_usd": gap_5pct_loss_usd,
        "gap_10pct_est_loss_usd": gap_10pct_loss_usd,
        "hedge_1x_notional_usd": hedge_beta_notional_usd,
        "recommended_inverse_etf": {
            "ticker": etf["ticker"],
            "name": etf["name"],
            "leverage": etf["leverage"],
            "suggested_cash_usd": etf_cash_usd,
            "full_hedge_cash_usd": etf_cash_usd,
            "half_hedge_cash_usd": round(etf_cash_usd * 0.5, 2),
            "full_hedge_pct_of_holdings": round((etf_cash_usd / max(total_mv_usd, 1e-6)) * 100.0, 1),
            "half_hedge_pct_of_holdings": round((etf_cash_usd * 0.5 / max(total_mv_usd, 1e-6)) * 100.0, 1),
            "decay_warning": etf["decay_warning"],
        },
        "recommended_put_option": {
            "underlying": "SMH" if etf["ticker"] == "SOXS" else ("QQQ" if etf["market"] == "US" else "2800.HK"),
            "strike_rule": "虚值 5%~10% Put（到期 3~6 周）",
            "max_premium_budget_usd": round(total_mv_usd * 0.01, 2),
            "note": "买 Put 亏损封顶为权利金，天然防逼空，适合有期权权限的账户。",
        },
        "positions": pos_details,
    }


def compute_market_specific_caps(
    *,
    rule_position_mult: float,
    geo_haircut: float,
    spy_hmm_mult: float | None = None,
    hsi_hmm_mult: float | None = None,
) -> dict[str, Any]:
    """v5.9.0 分市场宏观仓位上限：当 SPY 与 HSI 状态背离时（如美股高波防御 0.82 vs 港股低波多头 1.00），两市场上限自动拉开差距。"""
    s_m = float(spy_hmm_mult) if spy_hmm_mult is not None else 1.0
    h_m = float(hsi_hmm_mult) if hsi_hmm_mult is not None else 1.0
    us_cap_pct = int(round(max(0.20, min(1.0, float(rule_position_mult) * s_m * float(geo_haircut))) * 100))
    hk_cap_pct = int(round(max(0.20, min(1.0, float(rule_position_mult) * h_m * float(geo_haircut))) * 100))
    return {
        "US": {"cap_pct": us_cap_pct, "hmm_multiplier": round(s_m, 2), "currency": "USD", "lot_rule": "支持碎股/1股起买"},
        "HK": {"cap_pct": hk_cap_pct, "hmm_multiplier": round(h_m, 2), "currency": "HKD", "lot_rule": "整手交易约束（每手 100~500 股）"},
    }


def compute_portfolio_hedge_by_market(
    holdings: list[dict[str, Any]],
    *,
    target_net_beta: float = 0.30,
    hkd_per_usd: float = 7.78,
) -> dict[str, dict[str, Any]]:
    """v5.9.0 分市场存量对冲计算器：美股对 SPY 算 Beta（USD / SOXS·SQQQ），港股对 ^HSI 算 Beta（HKD / 7552.HK·7500.HK），绝不串市场。"""
    us_h = [h for h in (holdings or []) if not normalize_ticker(str(h.get("ticker") or "")).endswith(".HK")]
    hk_h = [h for h in (holdings or []) if normalize_ticker(str(h.get("ticker") or "")).endswith(".HK")]

    def _calc_one_market(mkt_holdings: list[dict[str, Any]], market: str) -> dict[str, Any]:
        is_hk = market == "HK"
        ccy = "HKD" if is_hk else "USD"
        bench_sym = "^HSI" if is_hk else "SPY"
        if not mkt_holdings:
            return {
                "has_holdings": False,
                "market": market,
                "currency": ccy,
                "benchmark": bench_sym,
                "message": f"当前无{'港股' if is_hk else '美股'}存量持仓，无需{'港股' if is_hk else '美股'}对冲。",
            }
        mds = MarketDataService()
        bench_df = None
        try:
            bench_df = mds.get_ohlcv(bench_sym, period="1y", interval="1d")
        except Exception:
            pass
        bench_ret = bench_df["Close"].pct_change().dropna() if (bench_df is not None and len(bench_df) > 40) else None

        total_mv_local = 0.0
        semi_or_tech_mv = 0.0
        weighted_beta_num = 0.0
        pos_details: list[dict[str, Any]] = []

        for h in mkt_holdings:
            sym = normalize_ticker(str(h.get("ticker") or ""))
            sh = float(h.get("shares") or 0.0)
            if not sym or sh <= 0:
                continue
            px = float(h.get("price") or h.get("entry_price") or h.get("avg_cost") or 0.0)
            beta = 1.05 if is_hk else 1.35
            try:
                df = mds.get_ohlcv(sym, period="1y", interval="1d")
                if df is not None and len(df) > 40:
                    px = float(df["Close"].iloc[-1])
                    if bench_ret is not None:
                        r = df["Close"].pct_change().dropna()
                        idx = r.index.tz_localize(None).intersection(bench_ret.index.tz_localize(None))
                        if len(idx) >= 35:
                            r1 = pd.Series(r.values, index=r.index.tz_localize(None)).loc[idx]
                            r2 = pd.Series(bench_ret.values, index=bench_ret.index.tz_localize(None)).loc[idx]
                            var_b = float(np.var(r2, ddof=1))
                            if var_b > 1e-10:
                                beta = round(float(np.clip(np.cov(r1, r2)[0, 1] / var_b, 0.3, 3.0)), 2)
            except Exception:
                pass
            if px <= 0:
                continue
            mv_local = sh * px
            chain_id, chain_lbl = classify_theme_chain(sym)
            total_mv_local += mv_local
            weighted_beta_num += mv_local * beta
            if (not is_hk and chain_id in ("AI_HARDWARE_SEMI", "OPTICAL_AI_INFRA")) or (
                is_hk and chain_id in ("PLATFORM_INTERNET", "AI_MODEL_SOFTWARE", "AI_HARDWARE_SEMI", "EV_AUTO")
            ):
                semi_or_tech_mv += mv_local
            pos_details.append({"ticker": sym, "mv_local": round(mv_local, 2), "currency": ccy, "beta": beta, "chain": chain_lbl})

        if total_mv_local <= 0:
            return {"has_holdings": False, "market": market, "currency": ccy, "benchmark": bench_sym, "message": "持仓无法定价。"}

        port_beta = round(weighted_beta_num / total_mv_local, 2)
        excess_beta = max(0.0, port_beta - float(target_net_beta))
        hedge_1x_local = round(total_mv_local * excess_beta, 2)
        if is_hk:
            etf = dict(INVERSE_ETF_MAP["PLATFORM_INTERNET_HK"] if semi_or_tech_mv >= total_mv_local * 0.5 else INVERSE_ETF_MAP["HK_BROAD"])
            put_under = "3033.HK" if etf["ticker"] == "7552.HK" else "2800.HK"
        else:
            etf = dict(INVERSE_ETF_MAP["AI_HARDWARE_SEMI"] if semi_or_tech_mv >= total_mv_local * 0.5 else INVERSE_ETF_MAP["US_BROAD"])
            put_under = "SMH" if etf["ticker"] == "SOXS" else "QQQ"

        abs_lev = abs(float(etf["leverage"]))
        full_cash_local = round(hedge_1x_local / max(abs_lev, 1.0), 2)
        half_cash_local = round(full_cash_local * 0.5, 2)
        return {
            "has_holdings": True,
            "market": market,
            "currency": ccy,
            "benchmark": bench_sym,
            "total_mv_local": round(total_mv_local, 2),
            "total_mv_usd": round(total_mv_local / hkd_per_usd, 2) if is_hk else round(total_mv_local, 2),
            "portfolio_beta": port_beta,
            "target_net_beta": target_net_beta,
            "gap_5pct_est_loss_local": round(total_mv_local * port_beta * 0.05, 2),
            "gap_10pct_est_loss_local": round(total_mv_local * port_beta * 0.10, 2),
            "hedge_1x_notional_local": hedge_1x_local,
            "recommended_inverse_etf": {
                "ticker": etf["ticker"],
                "name": etf["name"],
                "leverage": etf["leverage"],
                "currency": ccy,
                "full_hedge_cash_local": full_cash_local,
                "half_hedge_cash_local": half_cash_local,
                "full_hedge_pct_of_holdings": round((full_cash_local / max(total_mv_local, 1e-6)) * 100.0, 1),
                "half_hedge_pct_of_holdings": round((half_cash_local / max(total_mv_local, 1e-6)) * 100.0, 1),
                "decay_warning": etf["decay_warning"],
            },
            "recommended_put_option": {
                "underlying": put_under,
                "currency": ccy,
                "strike_rule": "虚值 5%~10% Put（到期 3~6 周）",
                "max_premium_budget_local": round(total_mv_local * 0.01, 2),
                "note": "买 Put 亏损封顶为权利金，天然防逼空。",
            },
            "positions": pos_details,
        }

    return {"US": _calc_one_market(us_h, "US"), "HK": _calc_one_market(hk_h, "HK")}


def build_same_chain_pairs(
    long_items: list[dict[str, Any]],
    short_items: list[dict[str, Any]],
    ohlcv_map: dict[str, pd.DataFrame],
    *,
    min_corr: float = 0.50,
    max_pairs: int = 3,
) -> list[dict[str, Any]]:
    """同市场同链多空配对（Beta 中性）：严禁跨市场配对（避免汇率与交易时段错位），要求历史相关性 > 0.50。"""
    pairs: list[dict[str, Any]] = []
    if not long_items or not short_items:
        return pairs

    for l_it in long_items:
        l_sym = l_it["ticker"]
        l_chain = l_it.get("chain_id", "OTHER")
        l_mkt = l_it.get("market") or ("HK" if l_sym.endswith(".HK") else "US")
        if l_chain == "OTHER":
            continue
        df_l = ohlcv_map.get(l_sym)
        if df_l is None or len(df_l) < 60:
            continue
        for s_it in short_items:
            s_sym = s_it["ticker"]
            s_mkt = s_it.get("market") or ("HK" if s_sym.endswith(".HK") else "US")
            # v5.9.0 严禁跨市场配对（如多 NVDA 空剑桥有汇率和时段错位，不是真对冲）
            if s_sym == l_sym or s_mkt != l_mkt or s_it.get("chain_id") != l_chain:
                continue
            df_s = ohlcv_map.get(s_sym)
            if df_s is None or len(df_s) < 60:
                continue
            r_l = df_l["Close"].pct_change().dropna()
            r_s = df_s["Close"].pct_change().dropna()
            idx = r_l.index.tz_localize(None).intersection(r_s.index.tz_localize(None))
            if len(idx) < 50:
                continue
            s1 = pd.Series(r_l.values, index=r_l.index.tz_localize(None)).loc[idx]
            s2 = pd.Series(r_s.values, index=r_s.index.tz_localize(None)).loc[idx]
            corr = float(s1.corr(s2))
            if not math.isfinite(corr) or corr < min_corr:
                continue
            # 计算 1 年对数价差分位与 2σ 价差止损
            c1 = pd.Series(df_l["Close"].values, index=df_l.index.tz_localize(None)).loc[idx]
            c2 = pd.Series(df_s["Close"].values, index=df_s.index.tz_localize(None)).loc[idx]
            spread = np.log(c1 / c2.replace(0, np.nan)).dropna()
            if len(spread) < 40:
                continue
            tail_1y = spread.tail(252)
            cur_sp = float(tail_1y.iloc[-1])
            pct_rank = round(float((tail_1y <= cur_sp).mean() * 100.0), 1)
            sp_std = float(tail_1y.std(ddof=1))
            beta_ratio = round(float(np.clip(s1.std(ddof=1) / max(s2.std(ddof=1), 1e-6), 0.5, 2.0)), 2)
            pairs.append(
                {
                    "chain_label": l_it.get("chain_label", l_chain),
                    "long_ticker": l_sym,
                    "long_name": l_it.get("name", l_sym),
                    "long_fusion_score": l_it.get("fusion_score"),
                    "short_ticker": s_sym,
                    "short_name": s_it.get("name", s_sym),
                    "short_score": s_it.get("short_score"),
                    "correlation": round(corr, 2),
                    "beta_hedge_ratio": beta_ratio,
                    "spread_1y_percentile": pct_rank,
                    "spread_stop_rule": f"价差偏离入场 2σ（当前 1Y 价差波动 σ={sp_std:.3f}）触发双腿同步平仓",
                    "execution_note": f"每做多 $1,000 {l_sym}，配平做空约 ${int(round(1000 * beta_ratio))} {s_sym}（净 Beta ≈ 0）。",
                }
            )
    pairs.sort(key=lambda x: (x["correlation"], float(x["short_score"] or 0.0)), reverse=True)
    return pairs[:max_pairs]


def run_long_short_recommendation(
    *,
    market: str = "ALL",
    tickers: list[str] | None = None,
    top_n: int = 5,
    allow_direct_short: bool = False,
    holdings: list[dict[str, Any]] | None = None,
    target_net_beta: float = 0.30,
) -> dict[str, Any]:
    """
    主入口（MCP recommend_long_short 与 Streamlit UI 100% 共享）：
    同时产出：
    1) 宏观与黑天鹅净敞口指令（含是否冻结新做多）
    2) 做多 Top-N 推荐池（HIGH_ALERT/FREEZE 时权重归零并显式标 FREEZE）
    3) 做空 Top-N 独立推荐池（5 条硬门禁 + 4 因子 ≥60 & 趋势 ≥15 + 3 层实操工具 + 5 问卡片）
    4) 存量对冲计算器（当传入 holdings 或本地存在 desk_state.json 持仓时自动计算）
    5) 同链多空配对（相关性 > 0.50，Beta 配平）
    """
    mkt = (market or "ALL").upper()
    if tickers:
        universe = [normalize_ticker(t) for t in tickers if t]
    elif mkt == "US":
        universe = list(DEFAULT_LS_UNIVERSE_US)
    elif mkt == "HK":
        universe = list(DEFAULT_LS_UNIVERSE_HK)
    else:
        universe = list(DEFAULT_LS_UNIVERSE_US) + list(DEFAULT_LS_UNIVERSE_HK)

    regime = MarketRegimeAnalyzer().evaluate()
    geo = fetch_geopolitical_report()
    alloc = compute_macro_ls_allocation(
        stress_score=int(geo.stress_score),
        risk_level=str(geo.risk_level),
        freeze_new_entries=bool(geo.freeze_new_entries),
        rule_position_mult=float(regime.position_multiplier),
        geo_haircut=float(geo.position_haircut),
    )

    mds = MarketDataService()
    fusion_engine = FusionSignalEngine()
    spy_df = None
    hsi_df = None
    try:
        spy_df = mds.get_ohlcv("SPY", period="1y", interval="1d")
    except Exception:
        pass
    try:
        hsi_df = mds.get_ohlcv("^HSI", period="1y", interval="1d")
    except Exception:
        pass

    long_candidates: list[dict[str, Any]] = []
    long_watch_pool: list[dict[str, Any]] = []
    short_candidates: list[dict[str, Any]] = []
    short_watch_pool: list[dict[str, Any]] = []
    blocked_shorts: list[dict[str, Any]] = []
    ohlcv_map: dict[str, pd.DataFrame] = {}

    for sym in universe:
        try:
            df = mds.get_ohlcv(sym, period="1y", interval="1d")
            if df is None or len(df) < 60:
                continue
            ohlcv_map[sym] = df
            is_hk = sym.endswith(".HK")
            ccy = "HKD" if is_hk else "USD"
            last_px = float(df["Close"].iloc[-1])
            adv20_local = float((df["Close"].astype(float) * df["Volume"].astype(float)).tail(20).mean())
            chain_id, chain_lbl = classify_theme_chain(sym)
            name = get_ticker_name(sym)

            # 1) 做多评估（复用单一 FusionSignalEngine，严格与 MCP diagnose_stock / Alpha Terminal 同口径 intraday_interval="1h"）
            f_rep = fusion_engine.evaluate(
                sym,
                intraday_interval="1h",
                base_single_cap_pct=max(1.0, float(alloc["base_single_long_cap_pct"] or 10.0)),
                regime_report=regime,
                geo_report=geo,
            )
            # 识别融合分第一驱动维度（趋势 / 基本面 / 5日概率 / 港股筹码），便于观察梯队分辨信号质量
            dim_s = getattr(f_rep, "dimension_scores", None) or {}
            primary_driver = max(dim_s.items(), key=lambda kv: abs(float(kv[1])))[0] if dim_s else "趋势"
            if not f_rep.hard_veto:
                gap_txt = (
                    "待黑天鹅解冻(压力<48)且维持融合≥+20转正"
                    if (alloc["long_frozen"] and f_rep.fusion_score >= 20.0)
                    else (
                        f"待解冻且距+20门槛差 {max(0.0, 20.0 - f_rep.fusion_score):.1f} 分"
                        if alloc["long_frozen"]
                        else f"距多头门槛(+20)差 {max(0.0, 20.0 - f_rep.fusion_score):.1f} 分"
                    )
                )
                long_watch_pool.append(
                    {
                        "ticker": sym,
                        "name": name,
                        "market": "HK" if is_hk else "US",
                        "currency": ccy,
                        "last_price": round(last_px, 2),
                        "fusion_score": f_rep.fusion_score,
                        "primary_driver": primary_driver,
                        "qualification_gap": gap_txt,
                        "position_cap_pct": 0.0,
                    }
                )
            if f_rep.fusion_score >= 20.0 and not f_rep.hard_veto:
                long_candidates.append(
                    {
                        "ticker": sym,
                        "name": name,
                        "market": "HK" if is_hk else "US",
                        "currency": ccy,
                        "chain_id": chain_id,
                        "chain_label": chain_lbl,
                        "last_price": round(last_px, 2),
                        "fusion_score": f_rep.fusion_score,
                        "conflict_pct": f_rep.conflict_pct,
                        "data_coverage_pct": f_rep.data_coverage_pct,
                        "action": "⛔ 黑天鹅冻结新开仓 (FREEZE)" if alloc["long_frozen"] else f_rep.action,
                        "suggested_max_weight_pct": 0.0 if alloc["long_frozen"] else f_rep.max_position_pct,
                        "stop_loss": f_rep.stop_loss,
                        "take_profit": f_rep.take_profit,
                        "flags": f_rep.flags[:3],
                    }
                )

            # 2) 做空独立评估（5 条硬门禁 + 独立 4 因子）
            fund_p = fetch_fundamental_profile(sym)
            fq_rep = evaluate_fundamental_quality(sym)
            nw_rep = fetch_news_event_report(sym)
            sc = score_short_candidate(
                ticker=sym,
                df=df,
                bench_df=hsi_df if is_hk else spy_df,
                fund_profile=fund_p,
                fq_report=fq_rep,
                news_report=nw_rep,
            )
            passed, block_reasons, borrow_status = audit_short_hard_gates(
                ticker=sym,
                last_price=last_px,
                adv20_local=adv20_local,
                market_cap_b=fund_p.market_cap_b,
                rsi14=sc["rsi14"],
                ret_5d_pct=sc["ret_5d_pct"],
                days_to_earnings=fund_p.days_to_earnings,
            )

            if not passed:
                # v6.0.1 记录全部被 5 条硬门禁拦截的标的（按空头分降序取 Top-N），确保飞书空池与 UI 均能透明展示防逼空拦截 Top-3
                blocked_shorts.append(
                    {
                        "ticker": sym,
                        "name": name,
                        "short_score": sc["short_score"],
                        "gate_status": "NO-TRADE",
                        "block_reasons": block_reasons,
                    }
                )
                continue

            # 门禁通过但未达 60 分/15 分趋势门槛 -> 进入做空观察梯队（仅观察 0%，不给入场/止损）
            if not (sc["short_score"] >= 60.0 and sc["factors"]["趋势破位"] >= 15.0):
                gap_parts = []
                if sc["short_score"] < 60.0:
                    gap_parts.append(f"空头分差 {60.0 - sc['short_score']:.1f} 分达 60 分线")
                if sc["factors"]["趋势破位"] < 15.0:
                    gap_parts.append(f"趋势破位差 {15.0 - sc['factors']['趋势破位']:.1f} 分达 15 分线")
                short_watch_pool.append(
                    {
                        "ticker": sym,
                        "name": name,
                        "market": "HK" if is_hk else "US",
                        "currency": ccy,
                        "last_price": round(last_px, 2),
                        "short_score": sc["short_score"],
                        "trend_score": sc["factors"]["趋势破位"],
                        "qualification_gap": "；".join(gap_parts),
                        "position_cap_pct": 0.0,
                    }
                )
                continue

            # 门禁通过后，必须满足：独立 4 因子总分 >= 60 且 趋势破位 >= 15
            if sc["short_score"] >= 60.0 and sc["factors"]["趋势破位"] >= 15.0:
                atr = float(sc["atr14"])
                stop_above = round(last_px + 1.5 * atr, 2)
                target_below = round(max(0.01, last_px - 2.5 * atr), 2)
                inv_etf = _pick_inverse_etf(sym, chain_id)
                short_cap = float(alloc["base_single_directional_short_cap_pct"])

                instruments: list[dict[str, Any]] = [
                    {
                        "tier": "1_INVERSE_ETF (中小资金首选)",
                        "ticker": inv_etf["ticker"],
                        "name": inv_etf["name"],
                        "leverage": inv_etf["leverage"],
                        "decay_warning": inv_etf["decay_warning"],
                    },
                    {
                        "tier": "2_LONG_PUT (亏损封顶防逼空)",
                        "strike_ref": round(last_px * 0.93, 2),
                        "expiry_ref": "3~6 周到期（虚值 5%~10% Put）",
                        "max_premium_pct_nav": 1.0,
                    },
                ]
                if allow_direct_short:
                    instruments.append(
                        {
                            "tier": "3_DIRECT_SHORT (需融券权限)",
                            "borrow_status": borrow_status,
                            "note": "直接融券做空，严格遵守上方止损与 10 日时间止损。",
                        }
                    )

                short_candidates.append(
                    {
                        "ticker": sym,
                        "name": name,
                        "market": "HK" if is_hk else "US",
                        "currency": ccy,
                        "chain_id": chain_id,
                        "chain_label": chain_lbl,
                        "short_category": "DIRECTIONAL_SHORT",
                        "last_price": round(last_px, 2),
                        "short_score": sc["short_score"],
                        "factors": sc["factors"],
                        "rsi14": sc["rsi14"],
                        "ret_5d_pct": sc["ret_5d_pct"],
                        "rel_20d_pct": sc["rel_20d_pct"],
                        "borrow_status": borrow_status,
                        "suggested_max_weight_pct": short_cap,
                        "stop_loss_above": stop_above,
                        "ma20_exit_rule": f"收盘站回 MA20 ({sc['ma20']}) 无条件平空",
                        "time_stop_rule": "10 个交易日未下跌/横盘消耗即平空（防借券费/损耗侵蚀）",
                        "gap_buffer_mult": 1.5,
                        "target_price_below": target_below,
                        "execution_instruments": instruments,
                        "five_questions": {
                            "空什么": f"{sym} ({name}) · 独立空头分 {sc['short_score']}/100（趋势破位 {sc['factors']['趋势破位']}/25）",
                            "空多少": f"单票上限 ≤ {short_cap:.1f}% NAV（HIGH_ALERT 方向性空头已砍半）" if alloc["long_frozen"] else f"单票上限 ≤ {short_cap:.1f}% NAV",
                            "什么价空": f"现价 {ccy} {last_px:.2f} 附近逢反抽承压轻仓介入（不追极端超卖）",
                            "止损与止盈在哪": f"上方止损 {stop_above:.2f}（+1.5×ATR）或站回 MA20({sc['ma20']})；下方目标 {target_below:.2f}；10 交易日时间止损",
                            "用什么工具空": f"默认 {inv_etf['ticker']}（{inv_etf['name']}，含每日损耗警告）或买虚值 Put（行权参考 {round(last_px * 0.93, 2)}）",
                        },
                    }
                )
        except Exception as exc:
            logger.debug("Long/Short scan skipped %s: %s", sym, exc)

    long_candidates.sort(key=lambda x: float(x.get("fusion_score") or 0.0), reverse=True)
    long_watch_pool.sort(key=lambda x: float(x.get("fusion_score") or 0.0), reverse=True)
    short_candidates.sort(key=lambda x: float(x.get("short_score") or 0.0), reverse=True)
    short_watch_pool.sort(key=lambda x: float(x.get("short_score") or 0.0), reverse=True)
    blocked_shorts.sort(key=lambda x: float(x.get("short_score") or 0.0), reverse=True)

    # 3) 分市场 HMM 状态与独立仓位上限（SPY vs HSI 状态背离时两市场上限自动拉开差距）
    spy_hmm_mult, hsi_hmm_mult = 1.0, 1.0
    try:
        from quant_studio.analytics.hmm_regime import GaussianHMMRegime

        hmm_eng = GaussianHMMRegime()
        try:
            spy_hmm_mult = float(hmm_eng.fit_predict("SPY", period="3y", causal_mode="expanding").position_multiplier)
        except Exception:
            pass
        try:
            hsi_hmm_mult = float(hmm_eng.fit_predict("^HSI", period="3y", causal_mode="expanding").position_multiplier)
        except Exception:
            pass
    except Exception:
        pass

    mkt_caps = compute_market_specific_caps(
        rule_position_mult=float(regime.position_multiplier),
        geo_haircut=float(geo.position_haircut),
        spy_hmm_mult=spy_hmm_mult,
        hsi_hmm_mult=hsi_hmm_mult,
    )

    # 4) 存量对冲计算器（分市场独立计算 + 保留合并旧字段向后兼容）
    eff_holdings = holdings
    if eff_holdings is None:
        try:
            import json
            from pathlib import Path

            ds_p = Path("data/desk_state.json")
            if ds_p.exists():
                ds = json.loads(ds_p.read_text(encoding="utf-8"))
                eff_holdings = ds.get("holdings") or []
        except Exception:
            eff_holdings = []
    hedge_plan = compute_portfolio_hedge_plan(eff_holdings or [], target_net_beta=target_net_beta)
    hedge_by_market = compute_portfolio_hedge_by_market(eff_holdings or [], target_net_beta=target_net_beta)

    # 5) 严格按市场分池（US 与 HK 独立取 Top-N、独立被拦名单、独立同市场配对，互不挤占名额）
    n_lim = max(1, int(top_n))
    markets_out: dict[str, Any] = {}
    target_markets = ["US", "HK"] if mkt == "ALL" else [mkt]
    for mk in target_markets:
        mk_u = [s for s in universe if (s.endswith(".HK") if mk == "HK" else (not s.endswith(".HK")))]
        mk_long = [x for x in long_candidates if x.get("market") == mk]
        mk_long_watch = [x for x in long_watch_pool if x.get("market") == mk][:5]
        mk_short = [x for x in short_candidates if x.get("market") == mk]
        mk_short_watch = [x for x in short_watch_pool if x.get("market") == mk][:3]
        for idx_l, item_l in enumerate(mk_long, start=1):
            item_l["pool_rank"] = f"第 {idx_l}/{max(len(mk_u), 1)}"
        for idx_s, item_s in enumerate(mk_short, start=1):
            item_s["pool_rank"] = f"第 {idx_s}/{max(len(mk_u), 1)}"
        mk_blocked = [x for x in blocked_shorts if (normalize_ticker(x["ticker"]).endswith(".HK") if mk == "HK" else (not normalize_ticker(x["ticker"]).endswith(".HK")))]
        mk_pairs = build_same_chain_pairs(mk_long[:8], mk_short[:8], ohlcv_map)
        markets_out[mk] = {
            "market": mk,
            "currency": mkt_caps[mk]["currency"],
            "lot_rule": mkt_caps[mk]["lot_rule"],
            "market_cap_pct": mkt_caps[mk]["cap_pct"],
            "hmm_multiplier": mkt_caps[mk]["hmm_multiplier"],
            "universe_scanned": len(mk_u),
            "long_top_n": mk_long[:n_lim],
            "long_watchlist_top5": mk_long_watch,
            "short_top_n": mk_short[:n_lim],
            "short_watchlist_top3": mk_short_watch,
            "blocked_short_candidates": mk_blocked[:10],
            "same_chain_pairs": mk_pairs,
            "hedge_plan": hedge_by_market[mk],
        }

    pairs_all = [p for mk in target_markets for p in markets_out[mk]["same_chain_pairs"]]

    return {
        "model_version": MODEL_VERSION,
        "market": mkt,
        "universe_scanned": len(universe),
        "macro_governance": {
            **alloc,
            "market_caps": mkt_caps,
            "vix_level": regime.vix_level,
            "rule_regime": regime.regime_cn,
            "geo_stress_score": geo.stress_score,
            "geo_risk_level": geo.risk_level,
            "session_state": geo.session_state,
            "unpriced_events_count": geo.unpriced_events_count,
        },
        "markets": markets_out,
        "portfolio_hedge_by_market": hedge_by_market,
        # 以下顶层合并字段仅作 1 个版本向后兼容（deprecated），新调用方请优先读取 markets["US"] / markets["HK"]
        "deprecated_notice": "顶层合并字段已废弃，请读取 markets['US'] 与 markets['HK'] 分市场独立池。",
        "portfolio_hedge_plan": hedge_plan,
        "long_recommendations": long_candidates[:n_lim],
        "short_recommendations": short_candidates[:n_lim],
        "blocked_short_candidates": blocked_shorts[:8],
        "same_chain_pairs": pairs_all,
    }
