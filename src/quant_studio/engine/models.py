from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import pandas as pd
from pydantic import BaseModel, Field


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Order:
    side: OrderSide
    reason: str = ""
    target_weight: float = 1.0  # 默认全仓，支持仓位控制


@dataclass
class Fill:
    date: pd.Timestamp
    side: OrderSide
    price: float
    shares: int
    commission: float
    stamp_duty: float
    reason: str = ""


@dataclass
class Position:
    shares: int = 0
    entry_price: float = 0.0
    entry_cost: float = 0.0
    entry_date: pd.Timestamp | None = None
    peak_price: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.shares > 0


@dataclass
class TradeRecord:
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: int
    gross_pnl: float
    net_pnl: float
    total_fees: float
    return_pct: float
    holding_days: int
    exit_reason: str


class BacktestConfig(BaseModel):
    initial_capital: float = Field(default=100000.0, gt=0)
    commission_rate: float | None = None     # None 则按市场规则自动取值
    slippage_rate: float | None = None       # None 则按市场规则自动取值
    enable_stamp_duty: bool = True           # 港股自动加收 0.1% 双边印花税
    enforce_lot_size: bool = False           # 是否强制按港股每手 100 股取整
    lot_size: int | None = None
    stop_loss_pct: float = Field(default=0.0, ge=0.0, lt=1.0)  # 盘中移动止损比例
    risk_free_rate: float = 0.04
    impact_coeff: float = Field(default=0.0, ge=0.0)           # Almgren-Chriss 平方根市场冲击系数（如 0.10）
    max_adv_participation: float = Field(default=0.05, gt=0.0, le=1.0)  # 单日最大占 20 日均量比例
    short_borrow_rate_annual: float = Field(default=0.01, ge=0.0)       # 融券年化借券费率


@dataclass
class BacktestResult:
    ticker: str
    strategy_name: str
    params: dict[str, Any]
    equity_curve: pd.DataFrame
    trades: list[TradeRecord]
    metrics: dict[str, float]
    bh_metrics: dict[str, float]
    latest_signal: str
    fee_summary: dict[str, float] = field(default_factory=dict)
