import pandas as pd
from .models import Fill, OrderSide, Position, TradeRecord


class PortfolioLedger:
    """资金、持仓与逐笔交易账本管理。"""

    def __init__(self, initial_capital: float):
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.position = Position()
        self.trades: list[TradeRecord] = []
        self.total_commission = 0.0
        self.total_stamp_duty = 0.0

    def apply_fill(self, fill: Fill, bar_high: float) -> None:
        fees = fill.commission + fill.stamp_duty
        self.total_commission += fill.commission
        self.total_stamp_duty += fill.stamp_duty

        if fill.side == OrderSide.BUY:
            cost = fill.shares * fill.price + fees
            self.cash -= cost
            self.position = Position(
                shares=fill.shares,
                entry_price=fill.price,
                entry_cost=cost,
                entry_date=fill.date,
                peak_price=max(fill.price, bar_high),
            )
        elif fill.side == OrderSide.SELL and self.position.is_open:
            proceeds = fill.shares * fill.price - fees
            gross_pnl = (fill.price - self.position.entry_price) * fill.shares
            net_pnl = proceeds - self.position.entry_cost
            entry_fees = self.position.entry_cost - (self.position.shares * self.position.entry_price)
            ret_pct = (net_pnl / self.position.entry_cost) * 100.0 if self.position.entry_cost > 0 else 0.0
            holding_days = (fill.date - self.position.entry_date).days if self.position.entry_date else 0

            self.trades.append(
                TradeRecord(
                    entry_date=self.position.entry_date.strftime("%Y-%m-%d") if self.position.entry_date else "",
                    exit_date=fill.date.strftime("%Y-%m-%d"),
                    entry_price=round(self.position.entry_price, 4),
                    exit_price=round(fill.price, 4),
                    shares=fill.shares,
                    gross_pnl=round(gross_pnl, 2),
                    net_pnl=round(net_pnl, 2),
                    total_fees=round(entry_fees + fees, 2),
                    return_pct=round(ret_pct, 2),
                    holding_days=holding_days,
                    exit_reason=fill.reason,
                )
            )
            self.cash += proceeds
            self.position = Position()

    def mark_to_market(self, close_price: float) -> float:
        return self.cash + self.position.shares * close_price
