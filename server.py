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


def _get_ohlcv(symbol: str, period: str) -> pd.DataFrame:
    """获取标准 OHLCV 数据，兼容新版 yfinance 多层表头。"""
    df = yf.download(symbol, period=period, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"未能获取到 {symbol} 的数据，请检查代码格式（港股需加 .HK，如 0700.HK）")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    return df.dropna()


def _get_close_series(symbol: str, period: str) -> pd.Series:
    return _get_ohlcv(symbol, period)["Close"].dropna()


def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _calc_metrics(ret_series: pd.Series, equity_series: pd.Series) -> dict:
    days = len(ret_series)
    cagr = float(equity_series.iloc[-1] ** (252 / days) - 1) if days > 0 else 0.0
    std = float(ret_series.std())
    sharpe = float((ret_series.mean() / std) * np.sqrt(252)) if std != 0 else 0.0
    downside = ret_series[ret_series < 0]
    down_std = float(downside.std()) if len(downside) > 1 else 0.0
    sortino = float((ret_series.mean() / down_std) * np.sqrt(252)) if down_std != 0 else 0.0
    max_dd = float((equity_series / equity_series.cummax() - 1).min())
    return {
        "cagr_pct": round(cagr * 100, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
    }


@mcp.tool()
def get_stock_snapshot(ticker: str) -> dict:
    """获取任意美股或港股的最新行情快照与核心估值指标（如 NVDA、0700.HK）。"""
    ticker_clean = _normalize_ticker(ticker)
    t = yf.Ticker(ticker_clean)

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

    if not fi.get("current_price"):
        try:
            hist = t.history(period="5d")
            if not hist.empty:
                fi["current_price"] = round(float(hist["Close"].iloc[-1]), 2)
        except Exception:
            pass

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


@mcp.tool()
def get_technical_and_risk_profile(ticker: str, period: str = "1y") -> dict:
    """
    获取标的的机构级技术面与风险体检报告：均线趋势、RSI(14)、MACD、布林带位置、
    ATR 波动与止损参考、Beta、年化波动率、最大回撤及关键支撑/阻力位。
    """
    ticker_clean = _normalize_ticker(ticker)
    bench_symbol = "^HSI" if ticker_clean.endswith(".HK") else "SPY"

    df = _get_ohlcv(ticker_clean, period)
    bench_close = _get_close_series(bench_symbol, period)

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    last_price = float(close.iloc[-1])

    # 1. 均线系统
    ma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else None
    ma60 = float(close.rolling(60).mean().iloc[-1]) if len(close) >= 60 else None
    ma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

    if ma20 and ma60 and ma200:
        if last_price > ma20 > ma60 > ma200:
            trend = "强多头排列"
        elif last_price < ma20 < ma60 < ma200:
            trend = "强空头排列"
        elif last_price > ma60:
            trend = "中期偏多震荡"
        else:
            trend = "中期偏弱震荡"
    else:
        trend = "数据不足以判断完整长短期排列"

    # 2. RSI(14)
    rsi_val = float(_calc_rsi(close, 14).iloc[-1])
    rsi_state = "超买 (>70)" if rsi_val > 70 else ("超卖 (<30)" if rsi_val < 30 else "中性区间")

    # 3. MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = (dif - dea) * 2
    macd_state = "多头 (DIF > DEA)" if float(dif.iloc[-1]) > float(dea.iloc[-1]) else "空头 (DIF < DEA)"

    # 4. 布林带 (20, 2)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = float((bb_mid + 2 * bb_std).iloc[-1])
    bb_lower = float((bb_mid - 2 * bb_std).iloc[-1])
    bb_pos = (last_price - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) != 0 else 0.5

    # 5. ATR(14) 与止损参考
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])
    atr_pct = (atr14 / last_price) * 100

    # 6. 风险与 Beta
    aligned = pd.DataFrame({"ret": close.pct_change(), "bench": bench_close.pct_change()}).dropna()
    ann_vol = float(aligned["ret"].std() * np.sqrt(252) * 100)
    cov = float(aligned["ret"].cov(aligned["bench"]))
    var = float(aligned["bench"].var())
    beta = round(cov / var, 2) if var != 0 else None
    equity = (1 + aligned["ret"]).cumprod()
    risk_metrics = _calc_metrics(aligned["ret"], equity)

    return {
        "ticker": ticker_clean,
        "as_of_date": close.index[-1].strftime("%Y-%m-%d"),
        "last_price": round(last_price, 2),
        "trend_structure": {
            "summary": trend,
            "ma20": round(ma20, 2) if ma20 else None,
            "ma60": round(ma60, 2) if ma60 else None,
            "ma200": round(ma200, 2) if ma200 else None,
        },
        "momentum_and_oscillators": {
            "rsi_14": round(rsi_val, 2),
            "rsi_state": rsi_state,
            "macd_dif": round(float(dif.iloc[-1]), 3),
            "macd_dea": round(float(dea.iloc[-1]), 3),
            "macd_hist": round(float(hist.iloc[-1]), 3),
            "macd_state": macd_state,
        },
        "bollinger_20_2": {
            "upper": round(bb_upper, 2),
            "mid": round(float(bb_mid.iloc[-1]), 2),
            "lower": round(bb_lower, 2),
            "percent_b": round(bb_pos, 2),
        },
        "volatility_and_risk": {
            "atr_14": round(atr14, 2),
            "atr_pct": round(atr_pct, 2),
            "suggested_2atr_stop_loss_price": round(last_price - 2 * atr14, 2),
            "annualized_volatility_pct": round(ann_vol, 2),
            "beta_vs_benchmark": beta,
            "benchmark": bench_symbol,
            **risk_metrics,
        },
        "key_levels": {
            "support_20d_low": round(float(low.tail(20).min()), 2),
            "resistance_20d_high": round(float(high.tail(20).max()), 2),
            "support_60d_low": round(float(low.tail(60).min()), 2),
            "resistance_60d_high": round(float(high.tail(60).max()), 2),
        },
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
    """对任意美股或港股运行经典双均线量化回测，返回年化收益、夏普/索提诺比率、最大回撤及基准对比。"""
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
def backtest_ma_rsi_strategy(
    ticker: str,
    period: str = "3y",
    fast_ma: int = 20,
    slow_ma: int = 60,
    rsi_period: int = 14,
    rsi_buy_max: float = 70.0,
    stop_loss_pct: float = 0.08,
    fee_rate: float = 0.001,
    benchmark: str = "AUTO",
) -> dict:
    """
    均线趋势 + RSI 过滤 + 移动止损回测。
    开仓条件：快线 > 慢线 且 RSI < rsi_buy_max（避免严重超买追高）；
    平仓条件：快线 < 慢线 或 从持仓最高点回撤超过 stop_loss_pct（设为 0 则关闭止损）。
    """
    ticker_clean = _normalize_ticker(ticker)
    bench_symbol = ("^HSI" if ticker_clean.endswith(".HK") else "SPY") if benchmark == "AUTO" else benchmark

    price = _get_close_series(ticker_clean, period)
    bench = _get_close_series(bench_symbol, period)
    data = pd.DataFrame({"price": price, "bench": bench}).dropna()

    data["fast_ma"] = data["price"].rolling(fast_ma).mean()
    data["slow_ma"] = data["price"].rolling(slow_ma).mean()
    data["rsi"] = _calc_rsi(data["price"], rsi_period)

    signals = []
    in_pos = 0
    peak_price = 0.0

    for _, row in data.iterrows():
        p = row["price"]
        if pd.isna(row["slow_ma"]) or pd.isna(row["rsi"]):
            signals.append(0)
            continue

        if in_pos == 0:
            if row["fast_ma"] > row["slow_ma"] and row["rsi"] < rsi_buy_max:
                in_pos = 1
                peak_price = p
        else:
            peak_price = max(peak_price, p)
            hit_stop = stop_loss_pct > 0 and (p <= peak_price * (1 - stop_loss_pct))
            if row["fast_ma"] < row["slow_ma"] or hit_stop:
                in_pos = 0
                peak_price = 0.0
        signals.append(in_pos)

    data["signal"] = signals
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
        "params": {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "rsi_period": rsi_period,
            "rsi_buy_max": rsi_buy_max,
            "stop_loss_pct": stop_loss_pct,
        },
        "trade_count": int(data["trades"].sum()),
        "latest_signal": "持仓 (多头)" if int(data["signal"].iloc[-1]) == 1 else "空仓 (观望)",
        "strategy_metrics": _calc_metrics(data["strat_ret"], data["strat_equity"]),
        "buy_and_hold_metrics": _calc_metrics(data["ret"], data["bh_equity"]),
        "benchmark_metrics": _calc_metrics(data["bench_ret"], data["bench_equity"]),
    }


@mcp.tool()
def backtest_bollinger_strategy(
    ticker: str,
    period: str = "3y",
    window: int = 20,
    num_std: float = 2.0,
    fee_rate: float = 0.001,
    benchmark: str = "AUTO",
) -> dict:
    """
    布林带均值回归回测（适合震荡市或高波动波段标的）。
    规则：收盘价跌破下轨时买入，反弹站上上轨时卖出。
    """
    ticker_clean = _normalize_ticker(ticker)
    bench_symbol = ("^HSI" if ticker_clean.endswith(".HK") else "SPY") if benchmark == "AUTO" else benchmark

    price = _get_close_series(ticker_clean, period)
    bench = _get_close_series(bench_symbol, period)
    data = pd.DataFrame({"price": price, "bench": bench}).dropna()

    mid = data["price"].rolling(window).mean()
    std = data["price"].rolling(window).std()
    data["upper"] = mid + num_std * std
    data["lower"] = mid - num_std * std

    signals = []
    in_pos = 0
    for _, row in data.iterrows():
        if pd.isna(row["lower"]):
            signals.append(0)
            continue
        if in_pos == 0 and row["price"] < row["lower"]:
            in_pos = 1
        elif in_pos == 1 and row["price"] > row["upper"]:
            in_pos = 0
        signals.append(in_pos)

    data["signal"] = signals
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
        "params": {"window": window, "num_std": num_std, "fee_rate": fee_rate},
        "trade_count": int(data["trades"].sum()),
        "latest_signal": "持仓 (等待反弹至上轨)" if int(data["signal"].iloc[-1]) == 1 else "空仓 (等待跌破下轨)",
        "strategy_metrics": _calc_metrics(data["strat_ret"], data["strat_equity"]),
        "buy_and_hold_metrics": _calc_metrics(data["ret"], data["bh_equity"]),
        "benchmark_metrics": _calc_metrics(data["bench_ret"], data["bench_equity"]),
    }


@mcp.tool()
def optimize_ma_grid(
    ticker: str,
    period: str = "3y",
    fast_list: str = "5,10,15,20,30",
    slow_list: str = "30,50,60,90,120",
    fee_rate: float = 0.001,
) -> dict:
    """
    多参数网格寻优：批量测试快慢均线组合，按夏普比率返回 Top 5 组合与整体中位数（用于评估过拟合风险）。
    """
    ticker_clean = _normalize_ticker(ticker)
    price = _get_close_series(ticker_clean, period)
    ret = price.pct_change().fillna(0)

    fast_vals = [int(x.strip()) for x in fast_list.split(",") if x.strip().isdigit()]
    slow_vals = [int(x.strip()) for x in slow_list.split(",") if x.strip().isdigit()]

    results = []
    for f in fast_vals:
        f_ma = price.rolling(f).mean()
        for s in slow_vals:
            if f >= s:
                continue
            s_ma = price.rolling(s).mean()
            sig = np.where(f_ma > s_ma, 1, 0)
            pos = pd.Series(sig, index=price.index).shift(1).fillna(0)
            trades = pos.diff().abs().fillna(0)
            strat_ret = pos * ret - trades * fee_rate
            equity = (1 + strat_ret).cumprod()
            m = _calc_metrics(strat_ret, equity)
            results.append({
                "fast_ma": f,
                "slow_ma": s,
                "trade_count": int(trades.sum()),
                **m,
            })

    if not results:
        raise ValueError("没有有效的快慢均线组合（需满足 fast_ma < slow_ma）。")

    results.sort(key=lambda x: x["sharpe_ratio"], reverse=True)
    sharpes = [r["sharpe_ratio"] for r in results]
    bh_metrics = _calc_metrics(ret, (1 + ret).cumprod())

    return {
        "ticker": ticker_clean,
        "period": period,
        "tested_combinations": len(results),
        "buy_and_hold_metrics": bh_metrics,
        "grid_median_sharpe": round(float(np.median(sharpes)), 2),
        "top_5_combinations": results[:5],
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
