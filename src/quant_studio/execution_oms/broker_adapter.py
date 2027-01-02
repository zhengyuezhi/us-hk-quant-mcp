from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from quant_studio.config.markets import get_market_rule, normalize_ticker


@dataclass
class OMSOrder:
    ticker: str
    side: str                       # "BUY" | "SELL"
    shares: int
    ref_price: float
    order_type: str = "MKT"         # "MKT" | "LMT"
    limit_price: float | None = None
    target_weight_pct: float = 0.0
    reason: str = ""
    status: str = "PENDING"         # PENDING | APPROVED | REJECTED | FILLED | DRY_RUN
    risk_note: str = ""


@dataclass
class OMSFill:
    timestamp_utc: str
    ticker: str
    side: str
    shares: int
    fill_price: float
    fees: float
    slippage_bps: float
    broker: str


@dataclass
class OMSAccountState:
    broker: str
    cash: float
    positions: dict[str, int] = field(default_factory=dict)  # {ticker: shares}
    avg_costs: dict[str, float] = field(default_factory=dict)
    updated_at_utc: str = ""


@dataclass(frozen=True)
class OMSPreTradeRiskConfig:
    max_single_weight_pct: float = 20.0      # 单票硬上限 (%)
    max_sector_weight_pct: float = 35.0      # 单行业硬上限 (%)
    min_cash_buffer_pct: float = 2.0         # 最低预留现金缓冲 (%)
    max_order_notional: float = 250_000.0    # 单笔最大下单金额硬上限
    enforce_hk_lot_size: bool = True         # 港股强制按 100 股一手取整


class PreTradeRiskGate:
    """
    OMS 事前硬风控拦截器（机构实盘必备防呆层）：
    在任何订单发往模拟盘或真实券商之前，强制检查并拦截/截断违规仓位：
    1. 港股整手约束；2. 单票仓位上限；3. 行业集中度上限；4. 单笔金额上限；5. 现金安全垫。
    """

    def __init__(self, config: OMSPreTradeRiskConfig | None = None) -> None:
        self.config = config or OMSPreTradeRiskConfig()

    def audit_and_sanitize_weights(
        self,
        target_weights_pct: dict[str, float],
        *,
        sector_map: dict[str, str] | None = None,
    ) -> tuple[dict[str, float], list[str]]:
        warnings: list[str] = []
        clean: dict[str, float] = {}
        raw_vals = [max(0.0, float(w)) for w in target_weights_pct.values()]
        if raw_vals and 0.0 < sum(raw_vals) <= 1.05:
            warnings.append(
                "[格式提示] 检测到目标权重之和 <= 1.0（疑似误传小数格式如 0.5/0.5）；本接口使用百分比口径 0~100（如 50.0 表示 50%），请核对！"
            )
        for raw_tk, w in target_weights_pct.items():
            tk = normalize_ticker(raw_tk)
            val = max(0.0, float(w))
            if val > self.config.max_single_weight_pct:
                warnings.append(
                    f"[风控截断] {tk} 目标权重 {val:.1f}% 超过单票上限 {self.config.max_single_weight_pct:.1f}%，已强制截断。"
                )
                val = self.config.max_single_weight_pct
            if val > 0:
                clean[tk] = val

        # 行业敞口上限检查
        if sector_map:
            sec_totals: dict[str, float] = {}
            for tk, w in clean.items():
                sec = sector_map.get(tk, f"__IND_{tk}")
                sec_totals[sec] = sec_totals.get(sec, 0.0) + w
            for sec, tot in sec_totals.items():
                if tot > self.config.max_sector_weight_pct + 1e-6:
                    scale = self.config.max_sector_weight_pct / tot
                    warnings.append(
                        f"[行业风控] 板块 {sec} 合计权重 {tot:.1f}% 超过上限 {self.config.max_sector_weight_pct:.1f}%，已按比例压缩。"
                    )
                    for tk in list(clean.keys()):
                        if sector_map.get(tk, f"__IND_{tk}") == sec:
                            clean[tk] = round(clean[tk] * scale, 2)

        # 总仓位上限（预留现金安全垫）
        max_invested = max(0.0, 100.0 - self.config.min_cash_buffer_pct)
        tot_w = sum(clean.values())
        if tot_w > max_invested and tot_w > 0:
            scale = max_invested / tot_w
            warnings.append(
                f"[现金缓冲] 总权重 {tot_w:.1f}% 超过可用仓位上限 {max_invested:.1f}%，已整体缩放预留 {self.config.min_cash_buffer_pct:.1f}% 现金。"
            )
            clean = {tk: round(w * scale, 2) for tk, w in clean.items()}

        return clean, warnings

    def validate_order(self, order: OMSOrder, *, hkd_per_usd: float = 7.78) -> OMSOrder:
        rule = get_market_rule(order.ticker)
        fx = max(float(hkd_per_usd), 1e-6) if order.ticker.endswith(".HK") else 1.0
        notional_usd = abs(order.shares * order.ref_price) / fx
        if order.shares <= 0 or order.ref_price <= 0:
            order.status = "REJECTED"
            order.risk_note = "股数或参考价非法"
            return order
        if self.config.enforce_hk_lot_size and rule.min_trade_unit > 1 and (order.shares % rule.min_trade_unit != 0):
            order.status = "REJECTED"
            order.risk_note = f"港股未按 {rule.min_trade_unit} 股整手下单"
            return order
        if notional_usd > self.config.max_order_notional:
            order.status = "REJECTED"
            order.risk_note = f"单笔金额 ${notional_usd:,.0f} USD 超出上限 ${self.config.max_order_notional:,.0f} USD"
            return order
        order.status = "APPROVED"
        order.risk_note = "事前风控通过"
        return order


class BrokerAdapter(ABC):
    """统一券商执行抽象接口（同一套调仓策略可零改动在模拟盘、IBKR、富途之间切换）。"""

    broker_name: str = "abstract"

    def __init__(self, risk_gate: PreTradeRiskGate | None = None) -> None:
        self.risk_gate = risk_gate or PreTradeRiskGate()

    @abstractmethod
    def get_account_state(self) -> OMSAccountState:
        ...

    @abstractmethod
    def submit_orders(self, orders: list[OMSOrder], *, dry_run: bool = True) -> list[OMSFill]:
        ...

    def generate_rebalance_orders(
        self,
        target_weights_pct: dict[str, float],
        prices: dict[str, float],
        *,
        sector_map: dict[str, str] | None = None,
        min_trade_notional: float = 200.0,
        hkd_per_usd: float = 7.78,
        sell_proceeds_haircut: float = 0.95,
        fee_slip_buffer_pct: float = 0.003,
        fx_buffer_pct: float = 0.003,
    ) -> tuple[list[OMSOrder], list[str]]:
        state = self.get_account_state()
        sanitized_w, risk_warnings = self.risk_gate.audit_and_sanitize_weights(
            target_weights_pct, sector_map=sector_map
        )

        fx_hkd = max(float(hkd_per_usd), 1e-6)

        def _to_usd(tk_sym: str, local_amt: float) -> float:
            return (local_amt / fx_hkd) if tk_sym.endswith(".HK") else local_amt

        def _from_usd(tk_sym: str, usd_amt: float) -> float:
            return (usd_amt * fx_hkd) if tk_sym.endswith(".HK") else usd_amt

        # P0: 统一折算为 USD 计算总资产 NAV（杜绝美港混仓未折汇率直接相加）
        pos_val_usd = sum(
            _to_usd(tk, shares * float(prices.get(tk, state.avg_costs.get(tk, 0.0))))
            for tk, shares in state.positions.items()
        )
        total_nav_usd = state.cash + pos_val_usd
        if total_nav_usd <= 0:
            return [], risk_warnings + ["账户净值 <= 0，无法生成调仓单。"]

        all_tickers = sorted(set(state.positions.keys()) | set(sanitized_w.keys()))
        sells: list[OMSOrder] = []
        raw_buys: list[tuple[str, int, float, float, int]] = []

        for tk in all_tickers:
            px = float(prices.get(tk, 0.0))
            if px <= 0:
                risk_warnings.append(f"[缺少报价] {tk} 无法获取有效价格，已跳过。")
                continue
            rule = get_market_rule(tk)
            lot = rule.min_trade_unit if self.risk_gate.config.enforce_hk_lot_size else 1

            cur_sh = int(state.positions.get(tk, 0))
            tgt_w = float(sanitized_w.get(tk, 0.0))
            tgt_val_local = _from_usd(tk, total_nav_usd * (tgt_w / 100.0))
            tgt_sh = (int(tgt_val_local // px) // lot) * lot

            diff_sh = tgt_sh - cur_sh
            if abs(_to_usd(tk, diff_sh * px)) < min_trade_notional or diff_sh == 0:
                continue

            if diff_sh < 0:
                sell_sh = abs(diff_sh)
                if tgt_w <= 0:
                    sell_sh = cur_sh
                else:
                    sell_sh = (sell_sh // lot) * lot
                if sell_sh > 0:
                    ord_s = OMSOrder(
                        ticker=tk,
                        side="SELL",
                        shares=sell_sh,
                        ref_price=round(px, 4),
                        target_weight_pct=tgt_w,
                        reason="调仓减仓/清仓",
                    )
                    sells.append(self.risk_gate.validate_order(ord_s))
            else:
                buy_sh = (diff_sh // lot) * lot
                if buy_sh > 0:
                    raw_buys.append((tk, buy_sh, px, tgt_w, lot))

        # P0: 跨多笔 BUY 挂单累计扣减预留现金（含 95% 卖出回款交收折扣 + 费用/滑点/换汇缓冲，杜绝同一笔现金花两次）
        sell_proceeds_usd = sum(
            _to_usd(o.ticker, o.shares * o.ref_price) * float(sell_proceeds_haircut)
            for o in sells
            if o.status == "APPROVED"
        )
        min_cash_reserve_usd = total_nav_usd * (self.risk_gate.config.min_cash_buffer_pct / 100.0)
        remaining_cash_usd = max(0.0, state.cash + sell_proceeds_usd - min_cash_reserve_usd)

        buys: list[OMSOrder] = []
        for tk, buy_sh, px, tgt_w, lot in raw_buys:
            extra_buf = float(fee_slip_buffer_pct) + (float(fx_buffer_pct) if tk.endswith(".HK") else 0.0)
            unit_cost_usd = _to_usd(tk, px) * (1.0 + extra_buf)
            max_affordable_sh = (int(remaining_cash_usd // max(unit_cost_usd, 1e-9)) // lot) * lot
            final_sh = min(buy_sh, max_affordable_sh)
            if final_sh < buy_sh:
                risk_warnings.append(
                    f"[现金预留截断] {tk} 拟买 {buy_sh} 股超出剩余可用现金（含交收折扣与费用缓冲），已截断为 {final_sh} 股。"
                )
            if final_sh <= 0 or _to_usd(tk, final_sh * px) < min_trade_notional:
                continue
            ord_b = OMSOrder(
                ticker=tk,
                side="BUY",
                shares=final_sh,
                ref_price=round(px, 4),
                target_weight_pct=tgt_w,
                reason="调仓建仓/加仓",
            )
            validated = self.risk_gate.validate_order(ord_b)
            if validated.status == "APPROVED":
                remaining_cash_usd = max(0.0, remaining_cash_usd - final_sh * unit_cost_usd)
            buys.append(validated)

        # 严格先卖后买，释放现金
        return sells + buys, risk_warnings


class PaperBrokerAdapter(BrokerAdapter):
    """本地持久化模拟盘券商：真实计入双边滑点、佣金与港股印花税，用于 Tier-2 前向实盘验证。"""

    broker_name = "paper_broker"

    def __init__(
        self,
        state_path: str | Path = "data/paper_broker_state.json",
        initial_cash: float = 100_000.0,
        risk_gate: PreTradeRiskGate | None = None,
    ) -> None:
        super().__init__(risk_gate=risk_gate)
        self.state_path = Path(state_path)
        self.initial_cash = float(initial_cash)
        self._state = self._load_or_init()

    def _load_or_init(self) -> OMSAccountState:
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                return OMSAccountState(
                    broker=self.broker_name,
                    cash=float(raw.get("cash", self.initial_cash)),
                    positions={normalize_ticker(k): int(v) for k, v in (raw.get("positions") or {}).items() if int(v) > 0},
                    avg_costs={normalize_ticker(k): float(v) for k, v in (raw.get("avg_costs") or {}).items()},
                    updated_at_utc=str(raw.get("updated_at_utc", "")),
                )
            except Exception:
                pass
        return OMSAccountState(
            broker=self.broker_name,
            cash=self.initial_cash,
            updated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        )

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state.updated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        self.state_path.write_text(json.dumps(asdict(self._state), ensure_ascii=False, indent=2), encoding="utf-8")

    def get_account_state(self) -> OMSAccountState:
        return self._state

    def submit_orders(self, orders: list[OMSOrder], *, dry_run: bool = True, hkd_per_usd: float = 7.78) -> list[OMSFill]:
        fills: list[OMSFill] = []
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        fx_hkd = max(float(hkd_per_usd), 1e-6)

        for ord_item in orders:
            if ord_item.status == "PENDING":
                self.risk_gate.validate_order(ord_item, hkd_per_usd=fx_hkd)
            if ord_item.status != "APPROVED":
                continue
            if dry_run:
                ord_item.status = "DRY_RUN"
                continue

            rule = get_market_rule(ord_item.ticker)
            fx = fx_hkd if ord_item.ticker.endswith(".HK") else 1.0
            slip = rule.default_slippage_rate
            fee_rate = rule.default_commission_rate + rule.stamp_duty_rate

            if ord_item.side == "SELL":
                cur_sh = self._state.positions.get(ord_item.ticker, 0)
                exec_sh = min(ord_item.shares, cur_sh)
                if exec_sh <= 0:
                    continue
                fill_px = ord_item.ref_price * (1.0 - slip)
                notional_local = exec_sh * fill_px
                fees_local = notional_local * fee_rate
                self._state.cash += (notional_local - fees_local) / fx
                fees = fees_local / fx
                rem = cur_sh - exec_sh
                if rem <= 0:
                    self._state.positions.pop(ord_item.ticker, None)
                    self._state.avg_costs.pop(ord_item.ticker, None)
                else:
                    self._state.positions[ord_item.ticker] = rem
            else:
                fill_px = ord_item.ref_price * (1.0 + slip)
                unit_cost_usd = (fill_px * (1.0 + fee_rate)) / fx
                max_afford = int(self._state.cash // max(unit_cost_usd, 1e-9))
                lot = rule.min_trade_unit if self.risk_gate.config.enforce_hk_lot_size else 1
                exec_sh = (min(ord_item.shares, max_afford) // lot) * lot
                if exec_sh <= 0:
                    ord_item.status = "REJECTED"
                    ord_item.risk_note = "可用现金不足"
                    continue
                notional_local = exec_sh * fill_px
                fees_local = notional_local * fee_rate
                old_sh = self._state.positions.get(ord_item.ticker, 0)
                old_cost = self._state.avg_costs.get(ord_item.ticker, fill_px)
                new_sh = old_sh + exec_sh
                self._state.avg_costs[ord_item.ticker] = round(
                    (old_sh * old_cost + exec_sh * fill_px) / new_sh, 4
                )
                self._state.positions[ord_item.ticker] = new_sh
                self._state.cash -= (notional_local + fees_local) / fx
                fees = fees_local / fx

            ord_item.status = "FILLED"
            fills.append(
                OMSFill(
                    timestamp_utc=now_utc,
                    ticker=ord_item.ticker,
                    side=ord_item.side,
                    shares=exec_sh,
                    fill_price=round(fill_px, 4),
                    fees=round(fees, 2),
                    slippage_bps=round(slip * 10_000.0, 2),
                    broker=self.broker_name,
                )
            )

        if not dry_run and fills:
            self._save()
        return fills


class IBKRStubAdapter(BrokerAdapter):
    """盈透证券 (IBKR TWS / Gateway) 可插拔实盘适配器占位（默认 dry_run 安全拦截，接入 ib_async 即可实盘）。"""

    broker_name = "ibkr_stub"

    def get_account_state(self) -> OMSAccountState:
        return OMSAccountState(broker=self.broker_name, cash=0.0)

    def submit_orders(self, orders: list[OMSOrder], *, dry_run: bool = True) -> list[OMSFill]:
        if dry_run:
            for o in orders:
                if o.status == "APPROVED":
                    o.status = "DRY_RUN"
            return []
        raise NotImplementedError("IBKR 实盘下单需在本地启动 TWS/IB Gateway 并配置 IBKR_HOST/IBKR_PORT。")


class FutuStubAdapter(BrokerAdapter):
    """富途牛牛 (Futu OpenD) 可插拔实盘适配器占位（默认 dry_run 安全拦截，接入 futu-api 即可港美股实盘）。"""

    broker_name = "futu_stub"

    def get_account_state(self) -> OMSAccountState:
        return OMSAccountState(broker=self.broker_name, cash=0.0)

    def submit_orders(self, orders: list[OMSOrder], *, dry_run: bool = True) -> list[OMSFill]:
        if dry_run:
            for o in orders:
                if o.status == "APPROVED":
                    o.status = "DRY_RUN"
            return []
        raise NotImplementedError("富途实盘下单需启动 Futu OpenD 并配置 FUTU_HOST/FUTU_PORT。")
