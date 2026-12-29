from quant_studio.config.markets import MarketRule
from .models import BacktestConfig, Fill, Order, OrderSide, Position
import pandas as pd


class ExecutionEngine:
    """
    模拟撮合引擎：
    - 严格 T+1 开盘价加减滑点成交
    - 盘中 Low 实时触发移动止损（若开盘跳空低开低于止损位，按更真实的开盘价成交）
    - 自动计入佣金与港股双边印花税
    """

    def __init__(self, rule: MarketRule, config: BacktestConfig):
        self.rule = rule
        self.config = config
        self.commission_rate = (
            config.commission_rate
            if config.commission_rate is not None
            else rule.default_commission_rate
        )
        self.slippage_rate = (
            config.slippage_rate
            if config.slippage_rate is not None
            else rule.default_slippage_rate
        )
        self.stamp_duty_rate = rule.stamp_duty_rate if config.enable_stamp_duty else 0.0
        self.lot_size = (
            config.lot_size
            if config.lot_size is not None
            else (rule.min_trade_unit if config.enforce_lot_size else 1)
        )

    @property
    def total_fee_rate(self) -> float:
        return self.commission_rate + self.stamp_duty_rate

    def execute_order_at_open(
        self,
        dt: pd.Timestamp,
        open_price: float,
        order: Order,
        cash: float,
        position: Position,
    ) -> Fill | None:
        if order.side == OrderSide.BUY and not position.is_open:
            exec_price = open_price * (1.0 + self.slippage_rate)
            alloc_cash = cash * min(max(order.target_weight, 0.0), 1.0)
            unit_cost = exec_price * (1.0 + self.total_fee_rate)
            raw_shares = int(alloc_cash // unit_cost)
            shares = (raw_shares // self.lot_size) * self.lot_size
            if shares <= 0:
                return None
            notional = shares * exec_price
            return Fill(
                date=dt,
                side=OrderSide.BUY,
                price=exec_price,
                shares=shares,
                commission=notional * self.commission_rate,
                stamp_duty=notional * self.stamp_duty_rate,
                reason=order.reason,
            )

        if order.side == OrderSide.SELL and position.is_open:
            exec_price = open_price * (1.0 - self.slippage_rate)
            notional = position.shares * exec_price
            return Fill(
                date=dt,
                side=OrderSide.SELL,
                price=exec_price,
                shares=position.shares,
                commission=notional * self.commission_rate,
                stamp_duty=notional * self.stamp_duty_rate,
                reason=order.reason,
            )
        return None

    def check_intraday_trailing_stop(
        self,
        dt: pd.Timestamp,
        open_price: float,
        high_price: float,
        low_price: float,
        position: Position,
    ) -> Fill | None:
        """盘中移动止损检查：先更新盘中最高价，再检验盘中 Low 是否击穿止损线。"""
        if not position.is_open or self.config.stop_loss_pct <= 0:
            return None

        # 若开盘即跳空低于昨日最高点对应的止损位，按开盘价止损
        prev_stop = position.peak_price * (1.0 - self.config.stop_loss_pct)
        if open_price <= prev_stop:
            raw_exit = open_price
        else:
            position.peak_price = max(position.peak_price, high_price)
            curr_stop = position.peak_price * (1.0 - self.config.stop_loss_pct)
            if low_price <= curr_stop:
                raw_exit = curr_stop
            else:
                return None

        exec_price = raw_exit * (1.0 - self.slippage_rate)
        notional = position.shares * exec_price
        return Fill(
            date=dt,
            side=OrderSide.SELL,
            price=exec_price,
            shares=position.shares,
            commission=notional * self.commission_rate,
            stamp_duty=notional * self.stamp_duty_rate,
            reason=f"盘中触发 {self.config.stop_loss_pct * 100:.1f}% 移动止损",
        )
