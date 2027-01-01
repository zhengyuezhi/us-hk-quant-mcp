"""官方 FutuOpenD 本地扫码只读账户同步器（严禁解锁交易密码、永不下单）。

使用方式（支持富途牛牛手机扫码登录）：
1. 在本地电脑打开官方 FutuOpenD 桌面客户端，用手机富途牛牛扫码登录（不要解锁交易密码，保持 100% 只读）；
2. 安装官方 SDK：`pip install futu-api`；
3. 运行：`python -m quant_studio.portfolio.futu_readonly_sync`；
4. 同步器会将真实持仓、现金、净值与未成交挂单写入 `data/account_readonly_snapshot.json`（并可选同步至 `data/desk_state.json`），
   此后 MCP `get_account_state_readonly` 与交易台驾驶舱自动切换为 VERIFIED_READONLY 真账状态。
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from quant_studio.config.markets import normalize_ticker

ACCOUNT_SNAPSHOT_PATH = Path("data/account_readonly_snapshot.json")
DESK_STATE_PATH = Path("data/desk_state.json")


def load_readonly_account_snapshot(
    path: Path = ACCOUNT_SNAPSHOT_PATH,
    *,
    max_age_hours: float = 24.0,
) -> tuple[dict[str, Any] | None, str]:
    """读取只读账户快照；缺失或超过 max_age_hours 返回 (None, 原因)，严格 Fail-Closed。"""
    if not path.exists():
        return None, "尚未同步券商只读快照（请在本地打开官方 FutuOpenD 扫码登录后运行 sync 脚本）"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        as_of = str(raw.get("as_of_utc") or "")
        if not as_of:
            return None, "只读账户快照缺少 as_of_utc 时间戳"
        dt = datetime.strptime(as_of, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        age_h = (datetime.now(tz=timezone.utc) - dt).total_seconds() / 3600.0
        if age_h > max_age_hours:
            return None, f"只读账户快照已过期（距今 {age_h:.1f} 小时 > {max_age_hours:.0f} 小时上限），请重新同步 FutuOpenD"
        return raw, "ok"
    except Exception as exc:
        return None, f"只读账户快照读取失败: {exc}"


def save_readonly_account_snapshot(
    *,
    positions: list[dict[str, Any]],
    cash_by_currency: dict[str, float],
    total_equity_usd: float,
    open_orders: list[dict[str, Any]] | None = None,
    broker: str = "FutuOpenD",
    path: Path = ACCOUNT_SNAPSHOT_PATH,
    sync_desk_state: bool = True,
) -> dict[str, Any]:
    """写入标准只读账户快照，并自动滚动更新驾驶舱净值与 HWM。"""
    now_utc = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "as_of_utc": now_utc,
        "connected": True,
        "status": "VERIFIED_READONLY",
        "broker": broker,
        "read_only_scopes": ["position:read", "cash:read", "order:read"],
        "total_equity_usd": round(float(total_equity_usd), 2),
        "cash_by_currency": {str(k).upper(): round(float(v), 2) for k, v in cash_by_currency.items()},
        "positions": positions,
        "open_orders": list(open_orders or []),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if sync_desk_state:
        desk: dict[str, Any] = {}
        if DESK_STATE_PATH.exists():
            try:
                desk = json.loads(DESK_STATE_PATH.read_text(encoding="utf-8"))
            except Exception:
                desk = {}
        prev_hwm = float(desk.get("high_water_mark_usd") or 0.0)
        desk["equity_usd"] = round(float(total_equity_usd), 2)
        desk["high_water_mark_usd"] = round(max(prev_hwm, float(total_equity_usd)), 2)
        desk["available_cash_usd"] = round(float(cash_by_currency.get("USD", 0.0)) + float(cash_by_currency.get("HKD", 0.0)) / 7.78, 2)
        desk["holdings"] = [
            {
                "ticker": normalize_ticker(str(p.get("ticker") or "")),
                "shares": float(p.get("shares") or 0.0),
                "entry_price": float(p.get("entry_price") or p.get("avg_cost") or 0.0),
                "stop_loss": float(p.get("stop_loss") or 0.0),
                "entry_date": str(p.get("entry_date") or datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")),
                "thesis_type": str(p.get("thesis_type") or "swing"),
            }
            for p in positions
            if float(p.get("shares") or 0.0) > 0
        ]
        DESK_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        DESK_STATE_PATH.write_text(json.dumps(desk, ensure_ascii=False, indent=2), encoding="utf-8")

    return payload


def sync_from_local_futu_opend(
    host: str = "127.0.0.1",
    port: int = 11111,
    hkd_per_usd: float = 7.78,
) -> dict[str, Any]:
    """通过官方 futu-api 只读连接本地 FutuOpenD（不解锁交易密码，严禁下单）。"""
    try:
        from futu import OpenSecTradeContext, RET_OK, SecurityFirm, TrdEnv, TrdMarket
    except ImportError as exc:
        raise RuntimeError("未安装官方 futu-api，请先运行 `pip install futu-api`，并在本机打开 FutuOpenD 桌面客户端扫码登录。") from exc

    positions: list[dict[str, Any]] = []
    open_orders: list[dict[str, Any]] = []
    cash_by_ccy: dict[str, float] = {"USD": 0.0, "HKD": 0.0}
    total_equity_usd = 0.0

    for market, ccy in ((TrdMarket.US, "USD"), (TrdMarket.HK, "HKD")):
        ctx = OpenSecTradeContext(filter_trdmarket=market, host=host, port=port, security_firm=SecurityFirm.FUTUSECURITIES)
        try:
            ret_f, df_f = ctx.accinfo_query(trd_env=TrdEnv.REAL)
            if ret_f == RET_OK and df_f is not None and not df_f.empty:
                row = df_f.iloc[0]
                cash_val = float(row.get("cash", 0.0) or 0.0)
                nav_val = float(row.get("total_assets", 0.0) or 0.0)
                cash_by_ccy[ccy] = round(cash_by_ccy.get(ccy, 0.0) + cash_val, 2)
                total_equity_usd += nav_val if ccy == "USD" else (nav_val / hkd_per_usd)

            ret_p, df_p = ctx.position_list_query(trd_env=TrdEnv.REAL)
            if ret_p == RET_OK and df_p is not None and not df_p.empty:
                for _, r in df_p.iterrows():
                    qty = float(r.get("qty", 0.0) or 0.0)
                    if qty <= 0:
                        continue
                    raw_code = str(r.get("code") or "")
                    sym = normalize_ticker(raw_code.replace("US.", "").replace("HK.", "") + (".HK" if raw_code.startswith("HK.") else ""))
                    positions.append({
                        "ticker": sym,
                        "shares": qty,
                        "entry_price": round(float(r.get("cost_price", 0.0) or 0.0), 4),
                        "market_price": round(float(r.get("nominal_price", 0.0) or 0.0), 4),
                        "currency": ccy,
                    })

            ret_o, df_o = ctx.order_list_query(trd_env=TrdEnv.REAL)
            if ret_o == RET_OK and df_o is not None and not df_o.empty:
                for _, r in df_o.iterrows():
                    st_str = str(r.get("order_status") or "")
                    if any(k in st_str.upper() for k in ("SUBMITTED", "WAITING", "PARTIAL")):
                        open_orders.append({
                            "order_id": str(r.get("order_id") or ""),
                            "ticker": str(r.get("code") or ""),
                            "side": str(r.get("trd_side") or ""),
                            "qty": float(r.get("qty", 0.0) or 0.0),
                            "price": float(r.get("price", 0.0) or 0.0),
                            "status": st_str,
                        })
        finally:
            ctx.close()

    return save_readonly_account_snapshot(
        positions=positions,
        cash_by_currency=cash_by_ccy,
        total_equity_usd=total_equity_usd,
        open_orders=open_orders,
        broker="FutuOpenD",
    )


def main() -> None:
    host = os.environ.get("FUTU_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.environ.get("FUTU_PORT", "11111"))
    res = sync_from_local_futu_opend(host=host, port=port)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
