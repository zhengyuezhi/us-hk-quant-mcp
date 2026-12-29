import numpy as np
import pandas as pd

from quant_studio.config.markets import get_market_rule, normalize_ticker
from quant_studio.config.settings import get_settings
from quant_studio.data.cache import MarketDataService
from quant_studio.indicators.technical import enrich_full_indicators
from .models import (
    MomentumDiagnosis,
    PositionSizingGuide,
    StockAnalysisReport,
    SubScores,
    SupportResistanceLevels,
    TrendDiagnosis,
    VolatilityRiskProfile,
)


def _sf(val, digits: int = 2) -> float | None:
    if val is None or pd.isna(val) or np.isinf(val):
        return None
    return round(float(val), digits)


class StockAnalyzer:
    """个股多维度量化体检引擎：输出趋势、动量、风险、支撑阻力、ATR 仓位风控与综合评分。"""

    def __init__(self, data_service: MarketDataService | None = None):
        self.data_service = data_service or MarketDataService()
        self.settings = get_settings()

    def analyze(self, ticker: str, period: str = "1y") -> StockAnalysisReport:
        symbol = normalize_ticker(ticker)
        rule = get_market_rule(symbol)
        df = self.data_service.get_ohlcv(symbol, period=period)
        if df.empty or len(df) < 25:
            raise ValueError(f"{symbol} 行情数据不足（当前 {len(df)} 根 K 线），无法完成多维分析。")

        enriched = enrich_full_indicators(df)
        latest = enriched.iloc[-1]
        prev = enriched.iloc[-2]
        last_price = float(latest["Close"])

        # 1. 趋势诊断
        ma20, ma60, ma120, ma200 = (
            _sf(latest.get("ma20")),
            _sf(latest.get("ma60")),
            _sf(latest.get("ma120")),
            _sf(latest.get("ma200")),
        )
        if ma20 and ma60 and ma200:
            if last_price > ma20 > ma60 > ma200:
                regime = "强多头排列"
            elif last_price < ma20 < ma60 < ma200:
                regime = "强空头排列"
            elif last_price > ma60:
                regime = "中期偏多震荡"
            else:
                regime = "中期偏弱震荡"
        elif ma20 and ma60:
            regime = "短期偏多" if last_price > ma20 > ma60 else "短期偏弱"
        else:
            regime = "次新/数据不足"

        adx_val = _sf(latest.get("adx"))
        if adx_val is None:
            trend_strength = "未知"
        elif adx_val >= 35:
            trend_strength = "极强单边趋势"
        elif adx_val >= 25:
            trend_strength = "明确趋势"
        elif adx_val >= 20:
            trend_strength = "弱趋势/过渡"
        else:
            trend_strength = "无趋势震荡市"

        st_dir = int(latest.get("supertrend_dir", 1))
        trend_diag = TrendDiagnosis(
            regime=regime,
            adx=adx_val,
            trend_strength=trend_strength,
            supertrend_signal="多头趋势" if st_dir == 1 else "空头趋势",
            ma20=ma20,
            ma60=ma60,
            ma120=ma120,
            ma200=ma200,
            dist_to_ma20_pct=round((last_price / ma20 - 1) * 100, 2) if ma20 else None,
            dist_to_ma200_pct=round((last_price / ma200 - 1) * 100, 2) if ma200 else None,
        )

        # 2. 动量与震荡指标诊断
        rsi_val = _sf(latest.get("rsi14"))
        if rsi_val is None:
            rsi_state = "未知"
        elif rsi_val >= 70:
            rsi_state = "超买 (>70)"
        elif rsi_val <= 30:
            rsi_state = "超卖 (<30)"
        elif rsi_val >= 55:
            rsi_state = "偏强"
        elif rsi_val <= 45:
            rsi_state = "偏弱"
        else:
            rsi_state = "中性"

        dif, dea, hist = _sf(latest.get("macd_dif"), 3), _sf(latest.get("macd_dea"), 3), _sf(latest.get("macd_hist"), 3)
        prev_dif, prev_dea = float(prev.get("macd_dif", 0)), float(prev.get("macd_dea", 0))
        if dif is not None and dea is not None:
            if prev_dif <= prev_dea and dif > dea:
                macd_state = "刚发生金叉"
            elif prev_dif >= prev_dea and dif < dea:
                macd_state = "刚发生死叉"
            elif dif > dea:
                macd_state = "多头运行 (DIF > DEA)"
            else:
                macd_state = "空头运行 (DIF < DEA)"
        else:
            macd_state = "未知"

        mom_diag = MomentumDiagnosis(
            rsi14=rsi_val,
            rsi_state=rsi_state,
            macd_dif=dif,
            macd_dea=dea,
            macd_hist=hist,
            macd_state=macd_state,
            kdj_k=_sf(latest.get("kdj_k")),
            kdj_d=_sf(latest.get("kdj_d")),
            kdj_j=_sf(latest.get("kdj_j")),
            cci20=_sf(latest.get("cci20")),
            roc20_pct=_sf(latest.get("roc20")),
            vol_ratio20=_sf(latest.get("vol_ratio20")),
        )

        # 3. 风险、收益与 Beta 测算
        daily_ret = enriched["Close"].pct_change().dropna()
        ann_factor = rule.trading_days_per_year
        total_days = max((enriched.index[-1] - enriched.index[0]).days, 1)
        years = total_days / 365.25
        cagr = ((last_price / float(enriched["Close"].iloc[0])) ** (1 / years) - 1) if years > 0 else 0.0

        std = float(daily_ret.std())
        ann_vol = std * np.sqrt(ann_factor)
        rf_daily = self.settings.default_risk_free_rate / ann_factor
        excess = daily_ret - rf_daily
        sharpe = float((excess.mean() / std) * np.sqrt(ann_factor)) if std > 0 else 0.0

        downside = daily_ret[daily_ret < 0]
        down_std = float(downside.std()) if len(downside) > 1 else 0.0
        sortino = float((excess.mean() / down_std) * np.sqrt(ann_factor)) if down_std > 0 else 0.0

        equity = enriched["Close"] / float(enriched["Close"].iloc[0])
        dd_series = equity / equity.cummax() - 1
        max_dd = float(dd_series.min())
        curr_dd = float(dd_series.iloc[-1])

        beta = None
        try:
            bench_df = self.data_service.get_ohlcv(rule.benchmark_symbol, period=period)
            if not bench_df.empty:
                aligned = pd.DataFrame(
                    {"ret": daily_ret, "bench": bench_df["Close"].pct_change()}
                ).dropna()
                if len(aligned) > 15 and float(aligned["bench"].var()) > 0:
                    beta = round(float(aligned["ret"].cov(aligned["bench"]) / aligned["bench"].var()), 2)
        except Exception:
            pass

        atr14 = float(latest["atr14"]) if pd.notna(latest.get("atr14")) else last_price * 0.03
        atr_pct = (atr14 / last_price) * 100

        risk_profile = VolatilityRiskProfile(
            benchmark=rule.benchmark_symbol,
            atr14=round(atr14, 3),
            atr_pct=round(atr_pct, 2),
            hv20_pct=_sf(latest.get("hv20")),
            annualized_volatility_pct=round(ann_vol * 100, 2),
            beta=beta,
            cagr_pct=round(cagr * 100, 2),
            sharpe_ratio=round(sharpe, 2),
            sortino_ratio=round(sortino, 2),
            max_drawdown_pct=round(max_dd * 100, 2),
            current_drawdown_pct=round(curr_dd * 100, 2),
            bollinger_upper=_sf(latest.get("bb_upper")),
            bollinger_mid=_sf(latest.get("bb_mid")),
            bollinger_lower=_sf(latest.get("bb_lower")),
            bollinger_percent_b=_sf(latest.get("bb_percent_b")),
        )

        # 4. 关键支撑与阻力位（含经典 Pivot Points 与 20/60/252 日区间）
        h_prev, l_prev, c_prev = float(latest["High"]), float(latest["Low"]), last_price
        pp = (h_prev + l_prev + c_prev) / 3.0
        r1 = 2 * pp - l_prev
        s1 = 2 * pp - h_prev
        r2 = pp + (h_prev - l_prev)
        s2 = pp - (h_prev - l_prev)

        tail_252 = enriched.tail(252)
        w52_low = float(tail_252["Low"].min())
        w52_high = float(tail_252["High"].max())
        pos_52w = ((last_price - w52_low) / (w52_high - w52_low) * 100) if w52_high > w52_low else 50.0

        levels = SupportResistanceLevels(
            pivot_point=round(pp, 2),
            resistance_r1=round(r1, 2),
            resistance_r2=round(r2, 2),
            support_s1=round(s1, 2),
            support_s2=round(s2, 2),
            support_20d_low=round(float(enriched["Low"].tail(20).min()), 2),
            resistance_20d_high=round(float(enriched["High"].tail(20).max()), 2),
            support_60d_low=round(float(enriched["Low"].tail(60).min()), 2),
            resistance_60d_high=round(float(enriched["High"].tail(60).max()), 2),
            week52_low=round(w52_low, 2),
            week52_high=round(w52_high, 2),
            position_in_52w_range_pct=round(pos_52w, 1),
        )

        # 5. 基于 ATR 的仓位与止损测算
        sl_15 = max(last_price - 1.5 * atr14, 0.01)
        sl_20 = max(last_price - 2.0 * atr14, 0.01)
        sl_20_pct = (2.0 * atr14 / last_price) * 100
        # 单笔风险预算 1% -> 建议最大仓位 = 1% / (2*ATR 止损幅度)
        max_weight = min(1.0 / (sl_20_pct / 100.0), 100.0) if sl_20_pct > 0 else 10.0

        sizing = PositionSizingGuide(
            stop_loss_1_5_atr=round(sl_15, 2),
            stop_loss_2_0_atr=round(sl_20, 2),
            stop_loss_2_0_atr_pct=round(sl_20_pct, 2),
            max_position_weight_for_1pct_risk=round(max_weight, 1),
        )

        # 6. 4 维量化打分 (0 - 100) 与诊断标签
        scores, tags = self._compute_scores_and_tags(
            last_price, trend_diag, mom_diag, risk_profile, levels
        )

        # 策略适配性建议
        if adx_val is not None and adx_val >= 25 and risk_profile.annualized_volatility_pct < 65:
            suitability = "趋势明确，优先适配双均线 / Supertrend 等趋势跟踪策略"
        elif risk_profile.annualized_volatility_pct >= 65 or (adx_val is not None and adx_val < 20):
            suitability = "高波动或无趋势震荡特征明显，优先适配布林带均值回归 / 分批波段策略，慎用窄幅止损"
        else:
            suitability = "趋势与震荡交替，建议结合基本面估值与均线+RSI 过滤策略"

        snapshot = self.data_service.get_snapshot(symbol)

        return StockAnalysisReport(
            ticker=symbol,
            market=rule.market.value,
            as_of_date=enriched.index[-1].strftime("%Y-%m-%d"),
            last_price=round(last_price, 3),
            snapshot=snapshot,
            trend=trend_diag,
            momentum=mom_diag,
            risk=risk_profile,
            levels=levels,
            sizing=sizing,
            scores=scores,
            diagnostic_tags=tags,
            strategy_suitability=suitability,
        )

    def _compute_scores_and_tags(
        self,
        price: float,
        trend: TrendDiagnosis,
        mom: MomentumDiagnosis,
        risk: VolatilityRiskProfile,
        levels: SupportResistanceLevels,
    ) -> tuple[SubScores, list[str]]:
        tags: list[str] = []

        # Trend Score (0-100)
        t_score = 50.0
        if trend.regime == "强多头排列":
            t_score += 35
            tags.append("多头排列")
        elif trend.regime in ("中期偏多震荡", "短期偏多"):
            t_score += 15
        elif trend.regime == "强空头排列":
            t_score -= 35
            tags.append("空头排列")
        else:
            t_score -= 15
        if trend.supertrend_signal == "多头趋势":
            t_score += 15
        else:
            t_score -= 15
        t_score = float(np.clip(t_score, 0, 100))

        # Momentum Score (0-100)
        m_score = 50.0
        if mom.rsi14 is not None:
            if 50 <= mom.rsi14 <= 68:
                m_score += 20
            elif mom.rsi14 > 75:
                m_score -= 10
                tags.append("短线超买")
            elif mom.rsi14 < 30:
                m_score -= 15
                tags.append("短线超卖")
        if "金叉" in mom.macd_state:
            m_score += 20
            tags.append("MACD金叉")
        elif "多头" in mom.macd_state:
            m_score += 10
        elif "死叉" in mom.macd_state:
            m_score -= 20
            tags.append("MACD死叉")
        else:
            m_score -= 10
        if mom.vol_ratio20 is not None and mom.vol_ratio20 >= 1.5:
            tags.append("明显放量")
            m_score += 10 if (mom.roc20_pct or 0) > 0 else -10
        m_score = float(np.clip(m_score, 0, 100))

        # Risk Score (0-100，波动越可控、夏普越高得分越高)
        r_score = 50.0
        r_score += float(np.clip(risk.sharpe_ratio * 20, -30, 30))
        if risk.annualized_volatility_pct > 60:
            r_score -= 20
            tags.append("高波动警示")
        elif risk.annualized_volatility_pct < 25:
            r_score += 15
            tags.append("低波稳健")
        if risk.current_drawdown_pct < -30:
            tags.append("深度回撤区")
        r_score = float(np.clip(r_score, 0, 100))

        # Structure Score (位置与赔率结构)
        s_score = 50.0
        if risk.bollinger_percent_b is not None:
            if risk.bollinger_percent_b <= 0.15:
                s_score += 20
                tags.append("触及布林下轨")
            elif risk.bollinger_percent_b >= 0.90:
                s_score -= 15
                tags.append("触及布林上轨")
        if levels.position_in_52w_range_pct <= 25:
            s_score += 15
        elif levels.position_in_52w_range_pct >= 90:
            s_score -= 10
        s_score = float(np.clip(s_score, 0, 100))

        composite = round(0.35 * t_score + 0.25 * m_score + 0.25 * r_score + 0.15 * s_score, 1)

        return (
            SubScores(
                trend_score=round(t_score, 1),
                momentum_score=round(m_score, 1),
                risk_score=round(r_score, 1),
                structure_score=round(s_score, 1),
                composite_score=composite,
            ),
            tags,
        )
