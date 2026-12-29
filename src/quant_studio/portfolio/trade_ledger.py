from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService

DEFAULT_LEDGER_PATH = Path("data/trade_ledger.jsonl")
DEFAULT_FX_HKD_TO_USD = 1.0 / 7.78


@dataclass
class TradeEvent:
    timestamp_utc: str
    action: str          # "BUY" | "SELL" | "CASH_IN" | "CASH_OUT"
    ticker: str          # 现金流水填 "CASH"
    shares: float
    price: float
    currency: str        # "USD" | "HKD"
    fee: float = 0.0
    note: str = ""


@dataclass
class OpenPosition:
    ticker: str
    currency: str
    shares: float
    avg_cost: float
    realized_pnl: float


class TradeLedger:
    """事件驱动交易账本：自动计提美港股佣金/印花税、还原实时持仓并生成净值曲线与 HWM 回撤。"""

    def __init__(self, path: Path | str = DEFAULT_LEDGER_PATH, fx_hkd_to_usd: float = DEFAULT_FX_HKD_TO_USD) -> None:
        self.path = Path(path)
        self.fx_hkd_to_usd = fx_hkd_to_usd

    @staticmethod
    def estimate_fee(ticker: str, notional: float) -> float:
        """美股按简化佣金/规费 0.03% 估算；港股含 0.1% 印花税 + 交易征费/佣金约 0.15%。"""
        if ticker.upper().endswith(".HK"):
            return round(max(notional * 0.0015, 15.0), 2)
        return round(max(notional * 0.0003, 1.0), 2)

    def append_trade(
        self,
        action: str,
        ticker: str,
        shares: float,
        price: float,
        fee: float | None = None,
        currency: str | None = None,
        note: str = "",
        timestamp_utc: str | None = None,
    ) -> TradeEvent:
        act = action.upper().strip()
        if act not in {"BUY", "SELL", "CASH_IN", "CASH_OUT"}:
            raise ValueError(f"不支持的流水动作: {action}")
        sym = "CASH" if act in {"CASH_IN", "CASH_OUT"} else normalize_ticker(ticker)
        ccy = (currency or ("HKD" if sym.endswith(".HK") else "USD")).upper()
        notional = abs(float(shares) * float(price))
        final_fee = 0.0 if sym == "CASH" else (float(fee) if fee is not None else self.estimate_fee(sym, notional))

        ev = TradeEvent(
            timestamp_utc=timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            action=act,
            ticker=sym,
            shares=float(shares),
            price=float(price),
            currency=ccy,
            fee=final_fee,
            note=note,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(ev), ensure_ascii=False) + "\n")
        return ev

    def load_events(self) -> list[TradeEvent]:
        if not self.path.exists():
            return []
        out: list[TradeEvent] = []
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(TradeEvent(**json.loads(ln)))
            except Exception:
                continue
        return out

    def _to_usd(self, amount: float, currency: str) -> float:
        return amount * self.fx_hkd_to_usd if currency.upper() == "HKD" else amount

    def get_open_positions(self) -> dict[str, OpenPosition]:
        pos_map: dict[str, OpenPosition] = {}
        for ev in self.load_events():
            if ev.action not in {"BUY", "SELL"}:
                continue
            pos = pos_map.get(ev.ticker)
            if pos is None:
                pos = OpenPosition(ticker=ev.ticker, currency=ev.currency, shares=0.0, avg_cost=0.0, realized_pnl=0.0)
                pos_map[ev.ticker] = pos

            if ev.action == "BUY":
                new_shares = pos.shares + ev.shares
                total_cost = pos.shares * pos.avg_cost + ev.shares * ev.price + ev.fee
                pos.shares = new_shares
                pos.avg_cost = total_cost / max(new_shares, 1e-9)
            elif ev.action == "SELL":
                sell_qty = min(ev.shares, pos.shares)
                pos.realized_pnl += sell_qty * (ev.price - pos.avg_cost) - ev.fee
                pos.shares = max(pos.shares - sell_qty, 0.0)
                if pos.shares <= 1e-6:
                    pos.shares = 0.0
                    pos.avg_cost = 0.0

        return {k: v for k, v in pos_map.items() if v.shares > 1e-6}

    def get_cash_usd(self) -> float:
        cash_usd = 0.0
        for ev in self.load_events():
            if ev.action == "CASH_IN":
                cash_usd += self._to_usd(ev.shares * ev.price, ev.currency)
            elif ev.action == "CASH_OUT":
                cash_usd -= self._to_usd(ev.shares * ev.price, ev.currency)
            elif ev.action == "BUY":
                cash_usd -= self._to_usd(ev.shares * ev.price + ev.fee, ev.currency)
            elif ev.action == "SELL":
                cash_usd += self._to_usd(ev.shares * ev.price - ev.fee, ev.currency)
        return round(cash_usd, 2)

    def build_nav_series(self, lookback_period: str = "6mo", benchmark: str = "SPY") -> pd.DataFrame:
        """基于历史流水与日线收盘价重建组合净值、HWM 回撤与基准对比表。"""
        events = self.load_events()
        if not events:
            return pd.DataFrame()

        mds = MarketDataService()
        tickers = sorted({ev.ticker for ev in events if ev.ticker != "CASH"})
        price_cols: dict[str, pd.Series] = {}
        for tk in tickers + [benchmark]:
            df = mds.get_ohlcv(tk, period=lookback_period, interval="1d")
            if not df.empty:
                idx = pd.to_datetime(df.index).tz_localize(None).normalize()
                price_cols[tk] = pd.Series(df["Close"].values, index=idx)

        if benchmark not in price_cols:
            return pd.DataFrame()

        px_df = pd.DataFrame(price_cols).sort_index().ffill()
        ev_by_day: dict[pd.Timestamp, list[TradeEvent]] = {}
        for ev in events:
            day = pd.to_datetime(ev.timestamp_utc.replace(" UTC", "")).normalize()
            ev_by_day.setdefault(day, []).append(ev)

        first_day = min(ev_by_day.keys())
        px_df = px_df[px_df.index >= first_day]
        if px_df.empty:
            return pd.DataFrame()

        holdings: dict[str, tuple[float, str]] = {}
        cash_usd = 0.0
        rows = []

        for dt, row in px_df.iterrows():
            for ev in ev_by_day.get(dt, []):
                if ev.action == "CASH_IN":
                    cash_usd += self._to_usd(ev.shares * ev.price, ev.currency)
                elif ev.action == "CASH_OUT":
                    cash_usd -= self._to_usd(ev.shares * ev.price, ev.currency)
                elif ev.action == "BUY":
                    qty, _ = holdings.get(ev.ticker, (0.0, ev.currency))
                    holdings[ev.ticker] = (qty + ev.shares, ev.currency)
                    cash_usd -= self._to_usd(ev.shares * ev.price + ev.fee, ev.currency)
                elif ev.action == "SELL":
                    qty, _ = holdings.get(ev.ticker, (0.0, ev.currency))
                    holdings[ev.ticker] = (max(qty - ev.shares, 0.0), ev.currency)
                    cash_usd += self._to_usd(ev.shares * ev.price - ev.fee, ev.currency)

            mv_usd = 0.0
            for tk, (qty, ccy) in holdings.items():
                if qty > 0 and tk in row and pd.notna(row[tk]):
                    mv_usd += self._to_usd(qty * float(row[tk]), ccy)

            equity = cash_usd + mv_usd
            rows.append({"date": dt, "equity_usd": equity, "bench_close": float(row[benchmark])})

        nav_df = pd.DataFrame(rows).set_index("date")
        base_eq = float(nav_df["equity_usd"].iloc[0]) or 1.0
        base_bm = float(nav_df["bench_close"].iloc[0]) or 1.0
        nav_df["nav"] = nav_df["equity_usd"] / base_eq
        nav_df["bench_nav"] = nav_df["bench_close"] / base_bm
        nav_df["hwm"] = nav_df["nav"].cummax()
        nav_df["drawdown_pct"] = (nav_df["nav"] / nav_df["hwm"] - 1.0) * 100.0
        return nav_df
