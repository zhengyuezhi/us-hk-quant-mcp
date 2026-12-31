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

    def compute_effective_slippage(
        self,
        order_shares: int,
        adv_shares: float | None = None,
        daily_vol: float = 0.02,
    ) -> float:
        """
        动态滑点模型 = 基础固定滑点 + Almgren-Chriss 平方根冲击成本：
            slippage = base_slippage + impact_coeff * daily_vol * sqrt(order_shares / adv_shares)
        """
        base = self.slippage_rate
        if (
            self.config.impact_coeff <= 0.0
            or adv_shares is None
            or adv_shares <= 0.0
            or order_shares <= 0
        ):
            return base
        participation = max(float(order_shares) / float(adv_shares), 0.0)
        impact = self.config.impact_coeff * max(float(daily_vol), 0.005) * (participation ** 0.5)
        return base + impact

    def execute_order_at_open(
        self,
        dt: pd.Timestamp,
        open_price: float,
        order: Order,
        cash: float,
        position: Position,
        *,
        adv_shares: float | None = None,
        daily_vol: float = 0.02,
    ) -> Fill | None:
        if order.side == OrderSide.BUY and not position.is_open:
            alloc_cash = cash * min(max(order.target_weight, 0.0), 1.0)
            est_exec = open_price * (1.0 + self.slippage_rate)
            raw_shares = int(alloc_cash // (est_exec * (1.0 + self.total_fee_rate)))
            # 流动性参与率硬上限（防止小盘股/港股回测出现不切实际的吃光全天成交量）
            if adv_shares is not None and adv_shares > 0:
                max_liq_shares = int(adv_shares * self.config.max_adv_participation)
                raw_shares = min(raw_shares, max_liq_shares)
            shares = (raw_shares // self.lot_size) * self.lot_size
            if shares <= 0:
                return None

            eff_slip = self.compute_effective_slippage(shares, adv_shares=adv_shares, daily_vol=daily_vol)
            exec_price = open_price * (1.0 + eff_slip)
            # 若动态冲击抬升成交价导致资金不足，则向下微调股数（仍满足整手约束）
            unit_cost = exec_price * (1.0 + self.total_fee_rate)
            if shares * unit_cost > alloc_cash:
                shares = (int(alloc_cash // unit_cost) // self.lot_size) * self.lot_size
                if shares <= 0:
                    return None
                eff_slip = self.compute_effective_slippage(shares, adv_shares=adv_shares, daily_vol=daily_vol)
                exec_price = open_price * (1.0 + eff_slip)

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
            eff_slip = self.compute_effective_slippage(
                position.shares, adv_shares=adv_shares, daily_vol=daily_vol
            )
            exec_price = open_price * (1.0 - eff_slip)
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
        """
        严格因果的盘中移动止损检查（消除日线内 High/Low 先后顺序假设偏差）：
        1. 若开盘跳空低开低于昨日最高点对应的止损位，按开盘价止损；
        2. 否则先用昨日已确认的 peak_price 止损位检验当日 Low 是否击穿；
        3. 仅当今日未触发止损时，才在收盘后用当日 High 更新 peak_price 供次日使用。
        """
        if not position.is_open or self.config.stop_loss_pct <= 0:
            return None

        prev_stop = position.peak_price * (1.0 - self.config.stop_loss_pct)
        if open_price <= prev_stop:
            raw_exit = open_price
        elif low_price <= prev_stop:
            raw_exit = prev_stop
        else:
            position.peak_price = max(position.peak_price, high_price)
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
