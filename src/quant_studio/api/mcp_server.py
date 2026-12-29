from dataclasses import asdict
import json
import os
import uvicorn
from fastmcp import FastMCP
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from quant_studio.analyzer.profiler import StockAnalyzer
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.analytics.directional_signal import DirectionalSignalEngine
from quant_studio.analytics.factor_research import FactorResearchEngine
from quant_studio.analytics.forecaster import FiveDayForecaster
from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.analytics.hmm_regime import GaussianHMMRegime
from quant_studio.analytics.hrp import HRPOptimizer
from quant_studio.analytics.institutional_sizing import (
    compute_institutional_position_size,
    fetch_upcoming_earnings_days,
)
from quant_studio.analytics.optimizer import StrategyOptimizer
from quant_studio.analytics.risk import PortfolioRiskAnalyzer
from quant_studio.api.mcp_v2_tools import register_institutional_v2_tools
from quant_studio.config.markets import normalize_ticker
from quant_studio.config.settings import get_settings
from quant_studio.data.cache import MarketDataService
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.data.watchlist import load_hk_watchlist
from quant_studio.engine.backtester import BacktestEngine
from quant_studio.engine.models import BacktestConfig
from quant_studio.engine.portfolio_backtester import PortfolioRotationBacktester, RotationConfig
from quant_studio.recommender.engine import RiskProfile, StockRecommender
from quant_studio.screener.engine import PRESET_SCREENER_CONFIGS, ScreenerEngine
from quant_studio.screener.universe import UniverseManager
from quant_studio.strategies.base import StrategyRegistry

mcp = FastMCP("US-HK Quant Studio Pro")
data_service = MarketDataService()
analyzer = StockAnalyzer(data_service=data_service)
screener = ScreenerEngine(data_service=data_service)
backtester = BacktestEngine()
optimizer = StrategyOptimizer(backtester=backtester)
risk_analyzer = PortfolioRiskAnalyzer(data_service=data_service)
recommender = StockRecommender(data_service=data_service)

# 无损挂载 4 个机构级 v2 工具：
# run_fusion_diagnose / run_macro_hmm_regime / run_portfolio_institutional_audit / run_signal_ledger_audit
register_institutional_v2_tools(mcp)


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request):
    return JSONResponse({"status": "ok", "version": "2.0.0"})


# ==================== 原有 12 个核心工具（完整保留，兼容旧版 Muse 指令） ====================

@mcp.tool()
def get_stock_snapshot(ticker: str) -> dict:
    """获取美股/港股实时行情与基础估值快照（自动规范 5 位港股代码如 06166.HK -> 6166.HK）。"""
    return data_service.get_snapshot(ticker).model_dump()


@mcp.tool()
def get_technical_and_risk_profile(ticker: str, period: str = "1y") -> dict:
    """个股多维度机构级体检：趋势、动量(RSI/MACD/KDJ/CCI)、波动率、Beta、关键支撑阻力、ATR 仓位风控与综合评分。"""
    return analyzer.analyze(ticker, period=period).model_dump()


@mcp.tool()
def screen_stocks(
    universe: str = "HK_HSTECH_CORE",
    preset: str = "trend_momentum",
    custom_tickers: str = "",
    top_n: int = 10,
) -> dict:
    """
    量化多因子选股工具。
    universe 可选: US_TECH_CORE, US_SEMICONDUCTORS, HK_HSTECH_CORE, HK_HIGH_DIVIDEND, ALL_US, ALL_HK
    preset 可选: trend_momentum (趋势动量), oversold_rebound (超卖回归), low_vol_steady (低波稳健)
    """
    if preset not in PRESET_SCREENER_CONFIGS:
        raise ValueError(f"未知选股预设 '{preset}'，可选: {list(PRESET_SCREENER_CONFIGS.keys())}")
    custom_list = [x.strip() for x in custom_tickers.split(",") if x.strip()] if custom_tickers else None
    tickers = UniverseManager.resolve(universe_name=universe if universe else None, custom_tickers=custom_list)
    cfg = PRESET_SCREENER_CONFIGS[preset].model_copy(update={"top_n": top_n})
    return screener.run(tickers, cfg).model_dump()


@mcp.tool()
def run_strategy_backtest(
    ticker: str,
    strategy_name: str = "ma_cross",
    period: str = "3y",
    fast_ma: int = 20,
    slow_ma: int = 60,
    rsi_buy_max: float = 70.0,
    stop_loss_pct: float = 0.0,
    bb_window: int = 20,
    bb_std: float = 2.0,
    use_trend_filter: bool = False,
) -> dict:
    """
    高精度事件驱动回测（T+1 开盘撮合、盘中 Low 止损、含滑点与港股印花税）。
    strategy_name 可选: ma_cross, ma_rsi_stop, bollinger_reversion, supertrend
    """
    symbol = normalize_ticker(ticker)
    df = data_service.get_ohlcv(symbol, period=period)
    params = {
        "fast_ma": fast_ma,
        "slow_ma": slow_ma,
        "rsi_buy_max": rsi_buy_max,
        "window": bb_window,
        "num_std": bb_std,
        "use_trend_filter": use_trend_filter,
    }
    strat = StrategyRegistry.create(strategy_name, params=params)
    cfg = BacktestConfig(stop_loss_pct=stop_loss_pct)
    res = backtester.run(df, symbol, strat, config=cfg)

    return {
        "ticker": res.ticker,
        "strategy_name": res.strategy_name,
        "date_range": f"{df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}",
        "params": res.params,
        "fee_summary": res.fee_summary,
        "latest_signal": res.latest_signal,
        "strategy_metrics": res.metrics,
        "buy_and_hold_metrics": res.bh_metrics,
        "recent_5_trades": [asdict(t) for t in res.trades[-5:]],
    }


@mcp.tool()
def optimize_and_validate_wfa(
    ticker: str,
    strategy_name: str = "ma_cross",
    period: str = "3y",
    fast_list: str = "5,10,15,20,30",
    slow_list: str = "30,50,60,90,120",
    n_splits: int = 3,
) -> dict:
    """运行高精度网格寻优 + Walk-Forward 滚动样本外防过拟合验证。"""
    symbol = normalize_ticker(ticker)
    df = data_service.get_ohlcv(symbol, period=period)
    fast_vals = [int(x.strip()) for x in fast_list.split(",") if x.strip().isdigit()]
    slow_vals = [int(x.strip()) for x in slow_list.split(",") if x.strip().isdigit()]

    grid_df = optimizer.grid_search(df, symbol, strategy_name, {"fast_ma": fast_vals, "slow_ma": slow_vals})
    wfa = optimizer.walk_forward_analysis(
        df, symbol, strategy_name, {"fast_ma": fast_vals, "slow_ma": slow_vals}, n_splits=n_splits
    )
    return {
        "ticker": symbol,
        "tested_combinations": len(grid_df),
        "grid_median_sharpe": round(float(grid_df["sharpe"].median()), 2) if not grid_df.empty else 0.0,
        "top_5_combinations": grid_df.head(5).to_dict(orient="records"),
        "walk_forward": {
            "avg_is_sharpe": wfa.avg_is_sharpe,
            "avg_oos_sharpe": wfa.avg_oos_sharpe,
            "oos_degradation_ratio": wfa.oos_degradation_ratio,
            "overfit_verdict": wfa.overfit_verdict,
            "folds": [asdict(f) for f in wfa.folds],
        },
    }


@mcp.tool()
def analyze_portfolio_risk(tickers: str, period: str = "2y") -> dict:
    """多标的组合相关性矩阵与波动率倒数配权分析（tickers 用逗号分隔，如 NVDA,AAPL,0700.HK）。"""
    ticker_list = [normalize_ticker(x) for x in tickers.split(",") if x.strip()]
    res = risk_analyzer.analyze_portfolio(ticker_list, period=period)
    return {
        "tickers": res["tickers"],
        "date_range": res["date_range"],
        "correlation_matrix": res["correlation_matrix"].to_dict(),
        "inverse_vol_weights_pct": res["inverse_vol_weights_pct"],
        "ann_volatility_pct": res["ann_volatility_pct"],
        "portfolio_inv_vol_ann_vol_pct": res["portfolio_inv_vol_ann_vol_pct"],
        "portfolio_eq_weight_ann_vol_pct": res["portfolio_eq_weight_ann_vol_pct"],
    }


@mcp.tool()
def recommend_stocks(
    universe: str = "ALL_US",
    risk_profile: str = "balanced",
    custom_tickers: str = "",
    top_n: int = 5,
) -> dict:
    """
    量化智能荐股与交易计划工具：按风险偏好对股票池并发体检打分，输出 Top N 推荐理由、2xATR 止损位、2R 目标价与仓位上限。
    universe 可选: US_TECH_CORE, US_SEMICONDUCTORS, HK_HSTECH_CORE, HK_HIGH_DIVIDEND, ALL_US, ALL_HK
    risk_profile 可选: conservative (稳健低波), balanced (平衡趋势), aggressive (积极波段)
    """
    profile = RiskProfile(risk_profile.strip().lower())
    custom_list = [x.strip() for x in custom_tickers.split(",") if x.strip()] if custom_tickers else None
    tickers = UniverseManager.resolve(universe_name=universe if universe else None, custom_tickers=custom_list)
    return recommender.recommend(tickers, risk_profile=profile, period="1y", top_n=top_n).model_dump()


@mcp.tool()
def run_portfolio_rotation_backtest(
    universe: str = "US_TECH_CORE",
    factor_field: str = "roc20",
    higher_is_better: bool = True,
    top_n: int = 4,
    rebalance_days: int = 20,
    weighting: str = "inv_vol",
    period: str = "3y",
) -> dict:
    """多标的截面轮动组合回测（共享资金池、定期调仓、T+1 开盘撮合、含换手费与基准对比）。"""
    tickers = UniverseManager.resolve(universe_name=universe)
    bm = "^HSI" if "HK" in universe else "SPY"
    cfg = RotationConfig(
        factor_field=factor_field,
        higher_is_better=higher_is_better,
        top_n=top_n,
        rebalance_days=rebalance_days,
        weighting=weighting,
        benchmark=bm,
    )
    res = PortfolioRotationBacktester(data_service=data_service).run(tickers, cfg, period=period)
    return {
        "date_range": res.date_range,
        "valid_tickers_count": len(res.valid_tickers),
        "portfolio_metrics": res.metrics,
        "benchmark_metrics": res.benchmark_metrics,
        "recent_5_rebalances": res.rebalance_log[-5:],
    }


@mcp.tool()
def evaluate_factor_ic(
    universe: str = "ALL_US",
    factor_field: str = "roc20",
    forward_days: int = 10,
    n_quantiles: int = 3,
) -> dict:
    """截面因子统计学检验（IC / RankIC / ICIR / t值与分组年化收益单调性）。"""
    tickers = UniverseManager.resolve(universe_name=universe)
    rep = FactorResearchEngine(data_service=data_service).evaluate_factor(
        tickers, factor_field=factor_field, period="2y", forward_days=forward_days, n_quantiles=n_quantiles
    )
    return {
        "factor": rep.factor_name,
        "forward_days": rep.forward_days,
        "valid_tickers": rep.valid_tickers,
        "sample_dates": rep.sample_dates,
        "ic_mean": rep.ic_mean,
        "rank_ic_mean": rep.rank_ic_mean,
        "icir": rep.icir,
        "win_rate_pct": rep.rank_ic_win_rate_pct,
        "t_stat": rep.t_stat,
        "verdict": rep.verdict,
        "quantile_ann_returns_pct": rep.quantile_ann_returns_pct,
    }


@mcp.tool()
def forecast_next_5_days(ticker: str, period: str = "2y") -> dict:
    """基于 Purged CV 岭回归与残差 Bootstrap 厚尾概率锥，预测个股未来 5 个交易日上涨概率、P10/P50/P90 价格区间及样本外校准胜率。"""
    rep = FiveDayForecaster(data_service=data_service).forecast(ticker, period=period)
    return {
        "ticker": rep.ticker,
        "as_of_date": rep.as_of_date,
        "last_price": rep.last_price,
        "prob_up_5d_pct": rep.prob_up_5d_pct,
        "expected_5d_return_pct": rep.expected_5d_return_pct,
        "p10_p50_p90_5d": [rep.p10_5d_price, rep.p50_5d_price, rep.p90_5d_price],
        "oos_directional_accuracy_pct": rep.oos_directional_accuracy_pct,
        "brier_score": getattr(rep, "brier_score", None),
        "reliability_weight": getattr(rep, "reliability_weight", None),
        "signal_summary": rep.signal_summary,
        "daily_forecast": rep.forecast_table.to_dict(orient="records"),
    }


@mcp.tool()
def optimize_portfolio_hrp(tickers: str, period: str = "2y") -> dict:
    """HRP 分层风险平价组合配权（防同板块扎堆暴跌，tickers 逗号分隔，至少 3 只）。"""
    t_list = [x.strip() for x in tickers.split(",") if x.strip()]
    res = HRPOptimizer(data_service=data_service).optimize(t_list, period=period)
    return {
        "tickers": res["tickers"],
        "date_range": res["date_range"],
        "hrp_weights_pct": res["hrp_weights_pct"],
        "inv_vol_weights_pct": res["inv_vol_weights_pct"],
        "comparison": res["comparison"],
    }


@mcp.tool()
def check_long_short_flip(ticker: str, interval: str = "15m") -> dict:
    """准实时判定个股建议做多还是做空、是否触发空转多/多转空（含 0.25xATR 缓冲防打脸）、精确翻转临界价及动态调策建议。"""
    rep = DirectionalSignalEngine().analyze(ticker, interval=interval)
    return {
        "ticker": rep.ticker,
        "interval": rep.interval,
        "as_of_time": rep.as_of_time,
        "last_price": rep.last_price,
        "direction_score": rep.direction_score,
        "action": rep.action,
        "flip_status": rep.flip_status,
        "flip_trigger_price": rep.flip_trigger_price,
        "dist_to_flip_pct": rep.dist_to_flip_pct,
        "stop_loss": rep.stop_loss,
        "take_profit_2r": rep.take_profit_2r,
        "strategy_adjustment": rep.strategy_adjustment,
        "reasons": rep.reasons,
    }


# ==================== 新增 v2 批量融合扫描 + 买方等风险定仓计算器 ====================

@mcp.tool()
def batch_fusion_scan(
    tickers_csv: str = "",
    intraday_interval: str = "1d",
    base_cap_pct: float = 15.0,
) -> dict:
    """批量运行多源正交融合扫描并按融合总分降序排行（最多 10 只；留空则扫描默认核心自选 + 港股自选池）。"""
    if tickers_csv.strip():
        targets = [x.strip() for x in tickers_csv.split(",") if x.strip()][:10]
    else:
        targets = list(dict.fromkeys(["NVDA", "AAPL", "MSFT", "TSLA", "0700.HK"] + load_hk_watchlist()[:5]))[:10]

    regime = MarketRegimeAnalyzer().evaluate()
    geo = fetch_geopolitical_report()
    engine = FusionSignalEngine()

    ranked = []
    errors = []
    for raw_t in targets:
        try:
            rep = engine.evaluate(
                raw_t,
                intraday_interval=intraday_interval,
                base_single_cap_pct=base_cap_pct,
                regime_report=regime,
                geo_report=geo,
            )
            ranked.append(
                {
                    "ticker": rep.ticker,
                    "last_price": rep.last_price,
                    "fusion_score": rep.fusion_score,
                    "conviction_pct": rep.conviction_pct,
                    "conflict_pct": rep.conflict_pct,
                    "action": rep.action,
                    "hard_veto": rep.hard_veto,
                    "max_position_pct": rep.max_position_pct,
                    "flip_status": rep.flip_status,
                    "flip_trigger_price": rep.flip_trigger_price,
                    "stop_loss": rep.stop_loss,
                }
            )
        except Exception as exc:
            errors.append({"ticker": raw_t, "error": str(exc)})

    ranked.sort(key=lambda x: x["fusion_score"], reverse=True)
    return {
        "macro_regime": regime.regime_cn,
        "macro_position_cap_pct": int(round(max(0.25, min(1.0, regime.position_multiplier * geo.position_haircut)) * 100)),
        "ranked_signals": ranked,
        "errors": errors,
    }


@mcp.tool()
def calculate_position_size(
    ticker: str,
    entry_price: float,
    stop_loss_price: float,
    account_equity_usd: float,
    stock_ann_vol: float = 0.38,
    risk_per_trade_pct: float = 0.01,
    drawdown_from_hwm_pct: float = 0.0,
    hk_lot_size: int = 100,
    hkd_per_usd: float = 7.78,
) -> dict:
    """买方等风险定仓计算器：综合 1R 止损预算、波动率目标、回撤降杠杆、7日财报门禁与港股整手取整。"""
    sym = normalize_ticker(ticker)
    earn_days, earn_date = fetch_upcoming_earnings_days(sym)
    ticket = compute_institutional_position_size(
        ticker=sym,
        entry_price=entry_price,
        stop_loss_price=stop_loss_price,
        account_equity_usd=account_equity_usd,
        stock_ann_vol=stock_ann_vol,
        hkd_per_usd=hkd_per_usd,
        risk_per_trade_pct=risk_per_trade_pct,
        drawdown_from_hwm_pct=drawdown_from_hwm_pct,
        earnings_days=earn_days,
        hk_lot_size=hk_lot_size,
    )
    return {
        "ticker": ticket.ticker,
        "recommended_shares": ticket.recommended_shares,
        "actual_notional_usd": ticket.actual_notional_usd,
        "actual_weight_pct": ticket.actual_weight_pct,
        "max_stop_loss_usd": ticket.max_stop_loss_usd,
        "stop_loss_pct_of_equity": ticket.stop_loss_pct_of_equity,
        "binding_constraint": ticket.binding_constraint,
        "drawdown_throttle": ticket.drawdown_throttle,
        "earnings_haircut": ticket.earnings_haircut,
        "upcoming_earnings": {"days_left": earn_days, "date": earn_date},
        "notes": ticket.notes,
    }


class APIKeyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.url.path == "/health":
            return await call_next(request)
        expected_key = get_settings().mcp_api_key.strip() or os.environ.get("MCP_API_KEY", "").strip()
        if expected_key:
            auth = request.headers.get("authorization", "")
            x_key = request.headers.get("x-api-key", "")
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if token != expected_key and x_key.strip() != expected_key:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return await call_next(request)


def main():
    app = mcp.http_app(path="/mcp")
    app.add_middleware(APIKeyMiddleware)
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
