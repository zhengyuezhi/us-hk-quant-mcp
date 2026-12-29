from pydantic import BaseModel, Field
from quant_studio.data.base import StockSnapshot


class TrendDiagnosis(BaseModel):
    regime: str
    adx: float | None = None
    trend_strength: str
    supertrend_signal: str
    ma20: float | None = None
    ma60: float | None = None
    ma120: float | None = None
    ma200: float | None = None
    dist_to_ma20_pct: float | None = None
    dist_to_ma200_pct: float | None = None


class MomentumDiagnosis(BaseModel):
    rsi14: float | None = None
    rsi_state: str
    macd_dif: float | None = None
    macd_dea: float | None = None
    macd_hist: float | None = None
    macd_state: str
    kdj_k: float | None = None
    kdj_d: float | None = None
    kdj_j: float | None = None
    cci20: float | None = None
    roc20_pct: float | None = None
    vol_ratio20: float | None = None


class VolatilityRiskProfile(BaseModel):
    benchmark: str
    atr14: float | None = None
    atr_pct: float | None = None
    hv20_pct: float | None = None
    annualized_volatility_pct: float
    beta: float | None = None
    cagr_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    current_drawdown_pct: float
    bollinger_upper: float | None = None
    bollinger_mid: float | None = None
    bollinger_lower: float | None = None
    bollinger_percent_b: float | None = None


class SupportResistanceLevels(BaseModel):
    pivot_point: float
    resistance_r1: float
    resistance_r2: float
    support_s1: float
    support_s2: float
    support_20d_low: float
    resistance_20d_high: float
    support_60d_low: float
    resistance_60d_high: float
    week52_low: float
    week52_high: float
    position_in_52w_range_pct: float


class PositionSizingGuide(BaseModel):
    """基于 ATR 波动率倒数的机构级风控与止损参考（假设单笔交易风险不超过总资金 1%）。"""
    stop_loss_1_5_atr: float
    stop_loss_2_0_atr: float
    stop_loss_2_0_atr_pct: float
    max_position_weight_for_1pct_risk: float


class SubScores(BaseModel):
    trend_score: float = Field(ge=0, le=100)
    momentum_score: float = Field(ge=0, le=100)
    risk_score: float = Field(ge=0, le=100)
    structure_score: float = Field(ge=0, le=100)
    composite_score: float = Field(ge=0, le=100)


class StockAnalysisReport(BaseModel):
    ticker: str
    market: str
    as_of_date: str
    last_price: float
    snapshot: StockSnapshot
    trend: TrendDiagnosis
    momentum: MomentumDiagnosis
    risk: VolatilityRiskProfile
    levels: SupportResistanceLevels
    sizing: PositionSizingGuide
    scores: SubScores
    diagnostic_tags: list[str] = Field(default_factory=list)
    strategy_suitability: str
