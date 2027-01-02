import json
from pathlib import Path
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant_studio.config.markets import get_market_rule, normalize_ticker
from quant_studio.data.cache import MarketDataService


class HoldingItem(BaseModel):
    ticker: str
    shares: float
    avg_cost: float
    note: str = ""


class HoldingValuation(BaseModel):
    ticker: str
    currency: str
    shares: float
    avg_cost: float
    last_price: float
    market_value: float
    cost_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    weight_pct: float
    atr14: float
    stop_loss_2atr: float
    dist_to_stop_pct: float
    alert: str
    note: str = ""


class PortfolioSnapshot(BaseModel):
    cash: float
    total_market_value: float
    total_equity: float
    total_unrealized_pnl: float
    total_unrealized_pnl_pct: float
    holdings: list[HoldingValuation] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)


class PaperPortfolioLedger:
    """个人实盘 / 模拟盘持仓账本与实时 ATR 止损监控器。"""

    def __init__(
        self,
        storage_path: str = "data/paper_portfolio.json",
        data_service: MarketDataService | None = None,
    ):
        self.path = Path(storage_path)
        self.data_service = data_service or MarketDataService()
        self.cash: float = 50000.0
        self.holdings: list[HoldingItem] = []
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.cash = float(raw.get("cash", 50000.0))
                self.holdings = [HoldingItem(**x) for x in raw.get("holdings", [])]
                return
            except Exception:
                pass
        # 首次初始化默认示例持仓，便于开箱即体验
        self.cash = 50000.0
        self.holdings = [
            HoldingItem(ticker="NVDA", shares=100, avg_cost=120.0, note="AI 算力核心"),
            HoldingItem(ticker="0700.HK", shares=200, avg_cost=380.0, note="港股互联网核心"),
        ]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"cash": round(self.cash, 2), "holdings": [h.model_dump() for h in self.holdings]}
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def export_json(self) -> str:
        return json.dumps({"cash": round(self.cash, 2), "holdings": [h.model_dump() for h in self.holdings]}, ensure_ascii=False, indent=2)

    def import_json(self, raw_text: str) -> None:
        data = json.loads(raw_text)
        self.cash = float(data.get("cash", 0.0))
        self.holdings = [HoldingItem(ticker=normalize_ticker(x["ticker"]), shares=float(x["shares"]), avg_cost=float(x["avg_cost"]), note=x.get("note", "")) for x in data.get("holdings", [])]
        self.save()

    def upsert_holding(self, ticker: str, shares: float, avg_cost: float, note: str = "") -> None:
        sym = normalize_ticker(ticker)
        self.holdings = [h for h in self.holdings if h.ticker != sym]
        if shares > 0:
            self.holdings.append(HoldingItem(ticker=sym, shares=shares, avg_cost=avg_cost, note=note))
        self.save()

    def remove_holding(self, ticker: str) -> None:
        sym = normalize_ticker(ticker)
        self.holdings = [h for h in self.holdings if h.ticker != sym]
        self.save()

    @staticmethod
    def _calc_atr14(df: pd.DataFrame) -> float:
        high, low, close = df["High"], df["Low"], df["Close"]
        prev_close = close.shift(1)
        tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        return float(atr) if pd.notna(atr) else float(close.iloc[-1] * 0.03)

    def evaluate(
        self,
        max_single_weight_pct: float = 35.0,
        *,
        base_currency: str = "USD",
        hkd_per_usd: float | None = 7.78,
    ) -> PortfolioSnapshot:
        """
        多币种统一基准货币估值（Fail-Closed）：
        - 美股(USD)与港股(HKD)按 hkd_per_usd 折算为基准货币(默认 USD)后再汇总总市值、总成本与权重，
          杜绝 USD+HKD 直接相加导致的 7.8× 错算；
        - 含港股但汇率缺失/非法时直接抛出 ValueError（Fail-Closed，绝不默认 1.0 蒙混）。
        """
        raw_rows = []
        total_mv_base = 0.0
        total_cost_base = 0.0
        base_ccy = (base_currency or "USD").upper()

        for h in self.holdings:
            sym = normalize_ticker(h.ticker)
            rule = get_market_rule(sym)
            if rule.currency == "HKD" and base_ccy == "USD":
                if hkd_per_usd is None or float(hkd_per_usd) <= 0:
                    raise ValueError(f"Fail-Closed: 组合含港股 {sym} 但缺少有效港币汇率 hkd_per_usd，拒绝汇总。")
                fx_to_base = 1.0 / float(hkd_per_usd)
            elif rule.currency == "USD" and base_ccy == "HKD":
                if hkd_per_usd is None or float(hkd_per_usd) <= 0:
                    raise ValueError(f"Fail-Closed: 组合含美股 {sym} 但缺少有效汇率 hkd_per_usd，拒绝汇总。")
                fx_to_base = float(hkd_per_usd)
            else:
                fx_to_base = 1.0

            df = self.data_service.get_ohlcv(sym, period="3mo")
            if df is None or df.empty:
                last_px = h.avg_cost
                atr14 = round(last_px * 0.03, 3)
            else:
                last_px = round(float(df["Close"].iloc[-1]), 3)
                atr14 = round(self._calc_atr14(df), 3)

            mv_local = last_px * h.shares
            cost_local = h.avg_cost * h.shares
            pnl_local = mv_local - cost_local
            mv_base = mv_local * fx_to_base
            cost_base = cost_local * fx_to_base
            pnl_pct = (pnl_local / cost_local * 100.0) if cost_local > 0 else 0.0
            stop_px = round(max(0.0, last_px - 2.0 * atr14), 3)
            dist_stop = round((last_px - stop_px) / last_px * 100.0, 2) if last_px > 0 else 0.0

            total_mv_base += mv_base
            total_cost_base += cost_base
            raw_rows.append((h, sym, rule.currency, last_px, mv_local, cost_local, pnl_local, mv_base, pnl_pct, atr14, stop_px, dist_stop))

        total_equity = total_mv_base + self.cash
        valuations: list[HoldingValuation] = []
        alerts: list[str] = []

        for h, sym, ccy, last_px, mv_local, cost_local, pnl_local, mv_base, pnl_pct, atr14, stop_px, dist_stop in raw_rows:
            weight = round((mv_base / total_equity * 100.0), 1) if total_equity > 0 else 0.0
            item_alerts = []
            if pnl_pct <= -10.0:
                item_alerts.append("浮亏超10%")
                alerts.append(f"🚨 {sym} 当前浮亏 {pnl_pct:.1f}%，已跌破安全垫，请核查是否触及止损（2×ATR参考 {stop_px}）")
            if weight > max_single_weight_pct:
                item_alerts.append("仓位集中")
                alerts.append(f"⚠️ {sym} 仓位占比达 {weight}%（超过上限 {max_single_weight_pct}%），注意单票集中度风险")
            if pnl_pct >= 25.0:
                item_alerts.append("可移动止盈")

            valuations.append(
                HoldingValuation(
                    ticker=sym,
                    currency=ccy,
                    shares=h.shares,
                    avg_cost=h.avg_cost,
                    last_price=last_px,
                    market_value=round(mv_local, 2),
                    cost_value=round(cost_local, 2),
                    unrealized_pnl=round(pnl_local, 2),
                    unrealized_pnl_pct=round(pnl_pct, 2),
                    weight_pct=weight,
                    atr14=atr14,
                    stop_loss_2atr=stop_px,
                    dist_to_stop_pct=dist_stop,
                    alert=" / ".join(item_alerts) if item_alerts else "正常",
                    note=h.note,
                )
            )

        total_pnl = total_mv_base - total_cost_base
        total_pnl_pct = (total_pnl / total_cost_base * 100.0) if total_cost_base > 0 else 0.0

        return PortfolioSnapshot(
            cash=round(self.cash, 2),
            total_market_value=round(total_mv_base, 2),
            total_equity=round(total_equity, 2),
            total_unrealized_pnl=round(total_pnl, 2),
            total_unrealized_pnl_pct=round(total_pnl_pct, 2),
            holdings=valuations,
            alerts=alerts,
        )
