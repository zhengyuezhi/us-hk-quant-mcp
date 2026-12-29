import pandas as pd
from quant_studio.analytics.metrics import compute_performance_metrics
from quant_studio.config.markets import get_market_rule, normalize_ticker
from quant_studio.strategies.base import BaseStrategy
from .execution import ExecutionEngine
from .models import BacktestConfig, BacktestResult, Order, OrderSide
from .portfolio import PortfolioLedger


class BacktestEngine:
    """事件驱动单标的回测主循环（严格 T+1 开盘撮合 + 盘中止损）。"""

    def run(
        self,
        df: pd.DataFrame,
        ticker: str,
        strategy: BaseStrategy,
        config: BacktestConfig | None = None,
    ) -> BacktestResult:
        if df.empty or len(df) < 10:
            raise ValueError(f"{ticker} 行情数据不足，无法运行回测。")

        cfg = config or BacktestConfig()
        symbol = normalize_ticker(ticker)
        rule = get_market_rule(symbol)
        executor = ExecutionEngine(rule=rule, config=cfg)
        ledger = PortfolioLedger(initial_capital=cfg.initial_capital)

        data = strategy.prepare_indicators(df)
        pending_order: Order | None = None

        equities: list[float] = []
        positions: list[int] = []

        dates = data.index
        for i in range(len(data)):
            row = data.iloc[i]
            dt = dates[i]
            o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])

            # 1. 开盘撮合昨日收盘生成的订单
            if pending_order is not None:
                fill = executor.execute_order_at_open(
                    dt=dt,
                    open_price=o,
                    order=pending_order,
                    cash=ledger.cash,
                    position=ledger.position,
                )
                if fill is not None:
                    ledger.apply_fill(fill, bar_high=h)
                pending_order = None

            # 2. 盘中移动止损检测（若今日已触发止损，则当日不再持有）
            stop_fill = executor.check_intraday_trailing_stop(
                dt=dt,
                open_price=o,
                high_price=h,
                low_price=l,
                position=ledger.position,
            )
            if stop_fill is not None:
                ledger.apply_fill(stop_fill, bar_high=h)

            # 3. 收盘盯市记录净值
            equities.append(ledger.mark_to_market(c))
            positions.append(1 if ledger.position.is_open else 0)

            # 4. 收盘后调用策略生成明日开盘指令
            pending_order = strategy.on_bar(i, data, ledger.position)

        data["equity"] = equities
        data["position"] = positions
        data["strat_ret"] = data["equity"].pct_change().fillna(0.0)
        data["bh_equity"] = cfg.initial_capital * (data["Close"] / float(data["Close"].iloc[0]))
        data["bh_ret"] = data["Close"].pct_change().fillna(0.0)

        metrics = compute_performance_metrics(
            equity=data["equity"],
            daily_ret=data["strat_ret"],
            trades=ledger.trades,
            trading_days_per_year=rule.trading_days_per_year,
            risk_free_rate=cfg.risk_free_rate,
        )
        bh_metrics = compute_performance_metrics(
            equity=data["bh_equity"],
            daily_ret=data["bh_ret"],
            trades=[],
            trading_days_per_year=rule.trading_days_per_year,
            risk_free_rate=cfg.risk_free_rate,
        )

        if pending_order is not None:
            action_cn = "买入" if pending_order.side == OrderSide.BUY else "卖出"
            latest_signal = f"触发{action_cn}信号（明日开盘执行：{pending_order.reason}）"
        else:
            latest_signal = "持仓中" if ledger.position.is_open else "空仓观望"

        return BacktestResult(
            ticker=symbol,
            strategy_name=strategy.display_name,
            params=strategy.params,
            equity_curve=data,
            trades=ledger.trades,
            metrics=metrics,
            bh_metrics=bh_metrics,
            latest_signal=latest_signal,
            fee_summary={
                "commission_rate_pct": round(executor.commission_rate * 100, 4),
                "slippage_rate_pct": round(executor.slippage_rate * 100, 4),
                "stamp_duty_rate_pct": round(executor.stamp_duty_rate * 100, 4),
                "total_commission_paid": round(ledger.total_commission, 2),
                "total_stamp_duty_paid": round(ledger.total_stamp_duty, 2),
            },
        )
