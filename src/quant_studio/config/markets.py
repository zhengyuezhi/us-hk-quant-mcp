from dataclasses import dataclass
from enum import Enum


class Market(str, Enum):
    US = "US"
    HK = "HK"


@dataclass(frozen=True)
class MarketRule:
    market: Market
    currency: str
    benchmark_symbol: str
    trading_days_per_year: int
    default_commission_rate: float
    default_slippage_rate: float
    stamp_duty_rate: float  # 双边印花税（港股 0.1%，美股 0%）
    min_trade_unit: int     # 最小交易单位（美股 1 股，港股默认 100 股，可由个股覆盖）


MARKET_RULES: dict[Market, MarketRule] = {
    Market.US: MarketRule(
        market=Market.US,
        currency="USD",
        benchmark_symbol="SPY",
        trading_days_per_year=252,
        default_commission_rate=0.0005,
        default_slippage_rate=0.0005,
        stamp_duty_rate=0.0,
        min_trade_unit=1,
    ),
    Market.HK: MarketRule(
        market=Market.HK,
        currency="HKD",
        benchmark_symbol="^HSI",
        trading_days_per_year=246,
        default_commission_rate=0.0005,
        default_slippage_rate=0.0005,
        stamp_duty_rate=0.001,
        min_trade_unit=100,
    ),
}


def normalize_ticker(ticker: str) -> str:
    """
    统一股票代码格式：
    - 纯 1~5 位数字（如 700、0700、06166）自动识别为港股并补全 .HK
    - 港股自动规范为 Yahoo Finance 要求的 4 位数字加 .HK（如 700.HK -> 0700.HK，06166.HK -> 6166.HK）
    - 美股统一大写去空格（如 brk.b -> BRK-B）
    """
    t = ticker.strip().upper()
    if t.isdigit() and 1 <= len(t) <= 5:
        return f"{str(int(t)).zfill(4)}.HK"
    if t.endswith(".HK"):
        code = t.split(".")[0]
        if code.isdigit():
            return f"{str(int(code)).zfill(4)}.HK"
        return t
    if "." in t and not t.startswith("^"):
        parts = t.split(".")
        if len(parts) == 2 and len(parts[1]) == 1:
            return f"{parts[0]}-{parts[1]}"
    return t


def detect_market(ticker: str) -> Market:
    normalized = normalize_ticker(ticker)
    return Market.HK if normalized.endswith(".HK") else Market.US


def get_market_rule(ticker: str) -> MarketRule:
    return MARKET_RULES[detect_market(ticker)]
