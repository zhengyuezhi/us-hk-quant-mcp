from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
import logging
import time
from pydantic import BaseModel, Field

from quant_studio.analyzer.models import StockAnalysisReport
from quant_studio.analyzer.profiler import StockAnalyzer
from quant_studio.data.cache import MarketDataService

logger = logging.getLogger(__name__)


class RiskProfile(str, Enum):
    CONSERVATIVE = "conservative"  # 稳健低波：看重低波动、高夏普、低回撤
    BALANCED = "balanced"          # 平衡趋势：趋势、动量、风险、赔率均衡
    AGGRESSIVE = "aggressive"      # 积极波段：看重强趋势、强动量、高赔率空间


# 不同风险偏好下的 4 维打分权重 (trend, momentum, risk, structure) 与波动率上限
PROFILE_RULES: dict[RiskProfile, dict] = {
    RiskProfile.CONSERVATIVE: {
        "label": "稳健低波型（偏好低波动、高夏普、趋势稳健）",
        "weights": (0.25, 0.15, 0.45, 0.15),
        "max_ann_vol": 40.0,
    },
    RiskProfile.BALANCED: {
        "label": "平衡趋势型（趋势强度与风险收益均衡）",
        "weights": (0.35, 0.25, 0.25, 0.15),
        "max_ann_vol": 65.0,
    },
    RiskProfile.AGGRESSIVE: {
        "label": "积极成长/波段型（偏好高动量、主升浪或左侧高赔率）",
        "weights": (0.35, 0.35, 0.10, 0.20),
        "max_ann_vol": 120.0,
    },
}


class StockRecommendation(BaseModel):
    rank: int
    ticker: str
    name: str
    currency: str
    as_of_date: str
    last_price: float
    match_score: float
    rating: str
    trend_regime: str
    sharpe_ratio: float
    ann_volatility_pct: float
    rsi14: float | None = None
    stop_loss_price: float
    target_price_2r: float
    suggested_max_weight_pct: float
    reasons: list[str] = Field(default_factory=list)
    risk_warnings: list[str] = Field(default_factory=list)
    strategy_suitability: str


class RecommendationReport(BaseModel):
    risk_profile: str
    profile_description: str
    universe_size: int
    analyzed_count: int
    recommendations: list[StockRecommendation] = Field(default_factory=list)
    disclaimer: str = "以上结果基于历史量价指标与量化模型自动生成，仅作投研参考，不构成任何投资承诺。"


class StockRecommender:
    """基于多维体检评分与风险偏好匹配的量化智能荐股引擎（低并发防限流版）。"""

    def __init__(
        self,
        data_service: MarketDataService | None = None,
        max_workers: int = 2,
        request_delay: float = 0.25,
    ):
        self.data_service = data_service or MarketDataService()
        self.analyzer = StockAnalyzer(data_service=self.data_service)
        self.max_workers = max_workers
        self.request_delay = request_delay

    def _analyze_one(self, ticker: str, period: str) -> StockAnalysisReport | None:
        try:
            if self.request_delay > 0:
                time.sleep(self.request_delay)
            return self.analyzer.analyze(ticker, period=period)
        except Exception as exc:
            logger.warning("Recommender skipped %s: %s", ticker, exc)
            return None

    def _score_and_build(
        self,
        report: StockAnalysisReport,
        profile: RiskProfile,
    ) -> StockRecommendation:
        rule = PROFILE_RULES[profile]
        wt, wm, wr, ws = rule["weights"]
        s = report.scores

        score = wt * s.trend_score + wm * s.momentum_score + wr * s.risk_score + ws * s.structure_score

        max_vol = rule["max_ann_vol"]
        if report.risk.annualized_volatility_pct > max_vol:
            overflow = report.risk.annualized_volatility_pct - max_vol
            score -= min(overflow * 0.5, 25.0)

        score = round(max(0.0, min(100.0, score)), 1)

        if score >= 75:
            rating = "强烈关注 (Top Pick)"
        elif score >= 62:
            rating = "建议关注 (Buy Watch)"
        elif score >= 50:
            rating = "逢低观察 (Accumulate / Hold)"
        else:
            rating = "暂以观望为主 (Neutral)"

        reasons: list[str] = [
            f"趋势结构：{report.trend.regime}（{report.trend.supertrend_signal}，ADX={report.trend.adx}）",
            f"风险收益：夏普 {report.risk.sharpe_ratio}，年化波动 {report.risk.annualized_volatility_pct}%",
        ]
        if report.momentum.rsi14 is not None:
            reasons.append(f"动量状态：RSI(14)={report.momentum.rsi14}（{report.momentum.rsi_state}），{report.momentum.macd_state}")
        if report.diagnostic_tags:
            reasons.append(f"量化标签：{' / '.join(report.diagnostic_tags)}")

        warnings: list[str] = []
        if report.risk.annualized_volatility_pct > 55:
            warnings.append(f"年化波动率偏高（{report.risk.annualized_volatility_pct}%），需严格控制单票仓位")
        if report.momentum.rsi14 is not None and report.momentum.rsi14 >= 72:
            warnings.append("短线 RSI 进入超买区，不宜盲目追高，建议等待回踩均线")
        if report.levels.position_in_52w_range_pct >= 90:
            warnings.append(f"当前位于 52 周区间 {report.levels.position_in_52w_range_pct}% 高位，注意上方阻力")
        if not warnings:
            warnings.append(f"严格执行 {report.sizing.stop_loss_2_0_atr}（2×ATR）风控止损纪律")

        risk_per_share = max(report.last_price - report.sizing.stop_loss_2_0_atr, report.last_price * 0.02)
        target_2r = round(report.last_price + 2.0 * risk_per_share, 2)

        return StockRecommendation(
            rank=0,
            ticker=report.ticker,
            name=report.snapshot.name or report.ticker,
            currency=report.snapshot.currency or "",
            as_of_date=report.as_of_date,
            last_price=report.last_price,
            match_score=score,
            rating=rating,
            trend_regime=report.trend.regime,
            sharpe_ratio=report.risk.sharpe_ratio,
            ann_volatility_pct=report.risk.annualized_volatility_pct,
            rsi14=report.momentum.rsi14,
            stop_loss_price=report.sizing.stop_loss_2_0_atr,
            target_price_2r=target_2r,
            suggested_max_weight_pct=report.sizing.max_position_weight_for_1pct_risk,
            reasons=reasons,
            risk_warnings=warnings,
            strategy_suitability=report.strategy_suitability,
        )

    def recommend(
        self,
        tickers: list[str],
        risk_profile: RiskProfile = RiskProfile.BALANCED,
        period: str = "1y",
        top_n: int = 5,
    ) -> RecommendationReport:
        reports: list[StockAnalysisReport] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [pool.submit(self._analyze_one, t, period) for t in tickers]
            for fut in as_completed(futures):
                rep = fut.result()
                if rep is not None:
                    reports.append(rep)

        recs = [self._score_and_build(r, risk_profile) for r in reports]
        recs.sort(key=lambda x: (x.match_score, x.sharpe_ratio), reverse=True)

        top_recs = recs[:top_n]
        for idx, item in enumerate(top_recs, start=1):
            item.rank = idx

        return RecommendationReport(
            risk_profile=risk_profile.value,
            profile_description=PROFILE_RULES[risk_profile]["label"],
            universe_size=len(tickers),
            analyzed_count=len(reports),
            recommendations=top_recs,
        )
