import os
import uvicorn
import yfinance as yf
import pandas as pd
import numpy as np
from fastmcp import FastMCP
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

mcp = FastMCP("US-HK Quant Backtester")


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request):
    return JSONResponse({"status": "ok"})


def _normalize_ticker(ticker: str) -> str:
    """统一股票代码格式，自动补齐港股 4 位代码（如 700.HK -> 0700.HK）。"""
    ticker_clean = ticker.strip().upper()
    if ticker_clean.endswith(".HK"):
        code = ticker_clean.split(".")[0]
        if code.isdigit() and len(code) < 4:
            ticker_clean = f"{code.zfill(4)}.HK"
    return ticker_clean


def _get_close_series(symbol: str, period: str) -> pd.Series:
    df = yf.download(symbol, period=period, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"未能获取到 {symbol} 的数据，请检查代码格式（港股需加 .HK，如 0700.HK）")
    if isinstance(df.columns, pd.MultiIndex):
        return df["Close"].iloc[:, 0].dropna()
    return df["Close"].dropna()


def _calc_metrics(ret_series: pd.Series, equity_series: pd.Series) -> dict:
    days = len(ret_series)
    cagr = float(equity_series.iloc[-1] ** (252 / days) - 1) if days > 0 else 0.0
    std = float(ret_series.std())
    sharpe = float((ret_series.mean() / std) * np.sqrt(252)) if std != 0 else 0.0
    max_dd = float((equity_series / equity_series.cummax() - 1).min())
    return {
        "cagr_pct": round(cagr * 100, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
    }


@mcp.tool()
def backtest_ma_strategy(
    ticker: str,
    period: str = "3y",
    fast_ma: int = 20,
    slow_ma: int = 60,
    fee_rate: float = 0.001,
    benchmark: str = "AUTO",
) -> dict:
    """对任意美股或港股运行双均线量化回测，返回年化收益、夏普比率、最大回撤及基准对比。"""
    ticker_clean = _normalize_ticker(ticker)
    bench_symbol = ("^HSI" if ticker_clean.endswith(".HK") else "SPY") if benchmark == "AUTO" else benchmark

    price = _get_close_series(ticker_clean, period)
    bench = _get_close_series(bench_symbol, period)
    data = pd.DataFrame({"price": price, "bench": bench}).dropna()

    data["fast_ma"] = data["price"].rolling(fast_ma).mean()
    data["slow_ma"] = data["price"].rolling(slow_ma).mean()
    data["signal"] = np.where(data["fast_ma"] > data["slow_ma"], 1, 0)
    data["pos"] = data["signal"].shift(1).fillna(0)

    data["ret"] = data["price"].pct_change().fillna(0)
    data["bench_ret"] = data["bench"].pct_change().fillna(0)
    data["trades"] = data["pos"].diff().abs().fillna(0)
    data["strat_ret"] = data["pos"] * data["ret"] - data["trades"] * fee_rate

    data["strat_equity"] = (1 + data["strat_ret"]).cumprod()
    data["bh_equity"] = (1 + data["ret"]).cumprod()
    data["bench_equity"] = (1 + data["bench_ret"]).cumprod()

    return {
        "ticker": ticker_clean,
        "benchmark": bench_symbol,
        "period": period,
        "date_range": f"{data.index[0].strftime('%Y-%m-%d')} to {data.index[-1].strftime('%Y-%m-%d')}",
        "params": {"fast_ma": fast_ma, "slow_ma": slow_ma, "fee_rate": fee_rate},
        "trade_count": int(data["trades"].sum()),
        "latest_signal": "持仓 (多头)" if int(data["signal"].iloc[-1]) == 1 else "空仓 (观望)",
        "strategy_metrics": _calc_metrics(data["strat_ret"], data["strat_equity"]),
        "buy_and_hold_metrics": _calc_metrics(data["ret"], data["bh_equity"]),
        "benchmark_metrics": _calc_metrics(data["bench_ret"], data["bench_equity"]),
    }


@mcp.tool()
def get_stock_snapshot(ticker: str) -> dict:
    """获取任意美股或港股的最新行情快照与核心估值指标（如 NVDA、0700.HK）。"""
    ticker_clean = _normalize_ticker(ticker)
    t = yf.Ticker(ticker_clean)

    # 1. 优先读 fast_info（Render 云端 IP 最稳）
    fi = {}
    try:
        fast = t.fast_info
        fi = {
            "currency": fast.get("currency"),
            "current_price": fast.get("lastPrice"),
            "market_cap": fast.get("marketCap"),
            "52w_high": fast.get("yearHigh"),
            "52w_low": fast.get("yearLow"),
        }
    except Exception:
        pass

    # 2. 如果 fast_info 没拿到价格，用最近 5 天 K 线兜底
    if not fi.get("current_price"):
        try:
            hist = t.history(period="5d")
            if not hist.empty:
                fi["current_price"] = round(float(hist["Close"].iloc[-1]), 2)
        except Exception:
            pass

    # 3. 尝试补齐 PE、名称、股息率（被 Yahoo 限流时不报错，返回 None）
    info = {}
    try:
        info = t.info or {}
    except Exception:
        pass

    return {
        "ticker": ticker_clean,
        "name": info.get("shortName") or ticker_clean,
        "currency": fi.get("currency") or info.get("currency"),
        "current_price": fi.get("current_price") or info.get("currentPrice") or info.get("regularMarketPrice"),
        "market_cap": fi.get("market_cap") or info.get("marketCap"),
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "52w_high": fi.get("52w_high") or info.get("fiftyTwoWeekHigh"),
        "52w_low": fi.get("52w_low") or info.get("fiftyTwoWeekLow"),
        "dividend_yield": info.get("dividendYield"),
    }


class APIKeyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.url.path == "/health":
            return await call_next(request)

        expected_key = os.environ.get("MCP_API_KEY", "").strip()
        if expected_key:
            auth_header = request.headers.get("authorization", "")
            api_key_header = request.headers.get("x-api-key", "")
            token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
            if token != expected_key and api_key_header.strip() != expected_key:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)

        return await call_next(request)


if __name__ == "__main__":
    app = mcp.http_app(path="/mcp")
    app.add_middleware(APIKeyMiddleware)
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
