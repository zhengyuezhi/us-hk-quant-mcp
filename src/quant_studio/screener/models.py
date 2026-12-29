from enum import Enum
from pydantic import BaseModel, Field


class FilterOp(str, Enum):
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    EQ = "eq"
    BETWEEN = "between"


class FilterCondition(BaseModel):
    """
    硬性筛选条件：
    - 既支持字段与常数比较（如 field="rsi14", op="lt", value=35）
    - 也支持字段与字段比较（如 field="Close", op="gt", compare_field="ma200"）
    """
    field: str
    op: FilterOp
    value: float | None = None
    value_high: float | None = None  # 仅 BETWEEN 使用
    compare_field: str | None = None


class FactorWeight(BaseModel):
    """截面多因子打分权重：higher_is_better=False 表示值越小得分越高（如低波动 hv20、超卖 rsi14）。"""
    field: str
    weight: float = Field(gt=0)
    higher_is_better: bool = True


class ScreenerConfig(BaseModel):
    name: str = "custom_screen"
    period: str = "1y"
    min_bars: int = 60
    filters: list[FilterCondition] = Field(default_factory=list)
    factors: list[FactorWeight] = Field(default_factory=list)
    top_n: int = Field(default=15, ge=1, le=200)


class ScreenResultItem(BaseModel):
    rank: int
    ticker: str
    as_of_date: str
    close: float
    composite_score: float
    trend_regime: str
    rsi14: float | None = None
    adx: float | None = None
    roc20: float | None = None
    hv20: float | None = None
    vol_ratio20: float | None = None
    bb_percent_b: float | None = None
    atr_pct: float | None = None
    factor_scores: dict[str, float] = Field(default_factory=dict)


class ScreenerReport(BaseModel):
    strategy_name: str
    universe_size: int
    scanned_count: int
    passed_count: int
    failed_tickers: list[str] = Field(default_factory=list)
    results: list[ScreenResultItem] = Field(default_factory=list)
