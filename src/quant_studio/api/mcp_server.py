from dataclasses import asdict
import json
import os
import uvicorn
from fastmcp import FastMCP
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from quant_studio import APP_VERSION, MODEL_VERSION
from quant_studio.analyzer.profiler import StockAnalyzer
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.analytics.directional_signal import DirectionalSignalEngine
from quant_studio.analytics.cross_sectional_alpha import (
    audit_subfactors_monotonicity,
    run_market_split_dual_factor_rotation,
)
from quant_studio.analytics.evidence_forecaster import EvidenceBasedForecaster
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
from quant_studio.api.mcp_v3_tools import register_v3_tools
from quant_studio.api.mcp_v4_tools import register_v4_tools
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

# 无损挂载 4 个机构级 v2 工具 + 10 个 v3.1 决策闭环工具 + 5 个 v4.0 交易台生命周期/PIT/传导工具
register_institutional_v2_tools(mcp)
register_v3_tools(mcp)
register_v4_tools(mcp)


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request):
    rss_mb = 0.0
    try:
        # Linux 容器精确读取当前进程物理内存 VmRSS (kB)
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_mb = round(float(line.split()[1]) / 1024.0, 1)
                    break
    except Exception:
        try:
            import resource, sys
            r_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rss_mb = round(r_max / (1024.0 * 1024.0) if sys.platform == "darwin" else r_max / 1024.0, 1)
        except Exception:
            rss_mb = 0.0

    load_1m = 0.0
    try:
        load_1m = round(float(os.getloadavg()[0]), 2)
    except Exception:
        load_1m = 0.0

    mem_limit_mb = float(os.environ.get("RENDER_MEM_LIMIT_MB", "512"))
    mem_pct = round((rss_mb / mem_limit_mb) * 100.0, 1) if mem_limit_mb > 0 else 0.0
    patrol_hb = {}
    try:
        from quant_studio.ops.realtime_alert_engine import get_realtime_alert_engine

        patrol_hb = get_realtime_alert_engine().get_heartbeat_status()
    except Exception:
        pass
    return JSONResponse(
        {
            "status": "ok",
            "version": APP_VERSION,
            "rss_mb": rss_mb,
            "mem_limit_mb": mem_limit_mb,
            "mem_pct": mem_pct,
            "cpu_load_1m": load_1m,
            "black_swan_patrol": patrol_hb,
        }
    )


# ==================== 原有 12 个核心工具（完整保留，兼容旧版 Muse 指令） ====================

@mcp.tool()
def get_stock_snapshot(ticker: str) -> dict:
    """获取美股/港股实时行情与基础估值快照（自动规范 5 位港股代码如 06166.HK -> 6166.HK，顶层透传 pe_ratio 与 change_pct）。"""
    payload = data_service.get_snapshot(ticker).model_dump()
    payload["pe_ratio"] = payload.get("trailing_pe")
    payload["model_version"] = MODEL_VERSION
    return payload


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
    intraday_interval: str = "1h",
    base_cap_pct: float = 15.0,
    custom_tickers: str = "",
    max_tickers: int = 100,
) -> dict:
    """批量运行多源正交融合扫描并按融合总分降序排行（支持最多 100 只自定义美港股，与 run_fusion_diagnose 统一 1h 口径）。"""
    from concurrent.futures import ThreadPoolExecutor

    raw_csv = tickers_csv.strip() or custom_tickers.strip()
    limit = max(1, min(int(max_tickers), 100))
    if raw_csv:
        all_req = list(dict.fromkeys(x.strip() for x in raw_csv.split(",") if x.strip()))
        targets = all_req[:limit]
        requested_count = len(all_req)
    else:
        targets = list(dict.fromkeys(["NVDA", "AAPL", "MSFT", "TSLA", "0700.HK"] + load_hk_watchlist()[:5]))[:limit]
        requested_count = len(targets)

    regime = MarketRegimeAnalyzer().evaluate()
    geo = fetch_geopolitical_report()
    engine = FusionSignalEngine()

    def _eval_one(raw_t: str) -> tuple[dict | None, dict | None]:
        try:
            rep = engine.evaluate(
                raw_t,
                intraday_interval=intraday_interval,
                base_single_cap_pct=base_cap_pct,
                regime_report=regime,
                geo_report=geo,
            )
            return (
                {
                    "ticker": rep.ticker,
                    "last_price": rep.last_price,
                    "fusion_score": rep.fusion_score,
                    "conviction_pct": rep.conviction_pct,
                    "conflict_pct": rep.conflict_pct,
                    "data_coverage_pct": rep.data_coverage_pct,
                    "action": rep.action,
                    "hard_veto": rep.hard_veto,
                    "max_position_pct": rep.max_position_pct,
                    "flip_status": rep.flip_status,
                    "flip_trigger_price": rep.flip_trigger_price,
                    "stop_loss": rep.stop_loss,
                    "dimension_scores": rep.dimension_scores,
                },
                None,
            )
        except Exception as exc:
            return None, {"ticker": raw_t, "error": str(exc)}

    ranked = []
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for ok_item, err_item in pool.map(_eval_one, targets):
            if ok_item is not None:
                ranked.append(ok_item)
            elif err_item is not None:
                errors.append(err_item)

    ranked.sort(key=lambda x: x["fusion_score"], reverse=True)
    return {
        "model_version": MODEL_VERSION,
        "intraday_interval": intraday_interval,
        "requested_count": requested_count,
        "scanned_count": len(ranked),
        "truncated": requested_count > len(targets),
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


@mcp.tool()
def run_institutional_dual_factor_rotation(
    market: str = "BOTH",
    w_mom120: float = 0.70,
    w_lowvol60: float = 0.30,
    top_k: int = 6,
    keep_k: int = 12,
    rebalance_days: int = 20,
    oos_days: int = 500,
    use_precomputed_cache: bool = True,
) -> dict:
    """
    机构级美港分市场双因子截面轮动 + 树状分叉 HERC 配权（严格无前视 T+1 + 实盘费率）：
    - market: "US"（美股核心+半导体池对标 SPY）| "HK"（恒科+港股红利池对标 HSI）| "BOTH"（60%美股 + 40%港股联合对标 60/40 基准）
    - use_precomputed_cache=True 且使用默认参数时，优先秒读 GitHub Actions 离线预计算快照（保护 Render Free 512MB 内存不超时）。
    - 返回最新目标持仓权重、基准相对超额收益/信息比率 IR/Jensen Alpha 及 4 因子截面 Rank IC 审计。
    """
    from dataclasses import asdict as _asdict
    from pathlib import Path as _Path
    from quant_studio.analytics.metrics import compute_performance_metrics
    from quant_studio.analytics.oos_validator import _strip_tz_index

    mkt_key = market.strip().upper()
    if mkt_key not in ("US", "HK", "BOTH"):
        raise ValueError("market 参数仅支持 'US'、'HK' 或 'BOTH'")

    is_default = (
        abs(w_mom120 - 0.70) < 1e-6
        and abs(w_lowvol60 - 0.30) < 1e-6
        and top_k == 6
        and keep_k == 12
        and rebalance_days == 20
        and oos_days == 500
    )
    snap_path = _Path("data/institutional_snapshot.json")
    if use_precomputed_cache and is_default and snap_path.exists():
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            if mkt_key == "BOTH":
                return {"source": "precomputed_snapshot", **snap}
            if mkt_key == "US" and "us_leg" in snap:
                return {"source": "precomputed_snapshot", "market": "US", **snap["us_leg"]}
            if mkt_key == "HK" and "hk_leg" in snap:
                return {"source": "precomputed_snapshot", "market": "HK", **snap["hk_leg"]}
        except Exception:
            pass

    def _run_one(universe_name: str, bench_sym: str) -> dict:
        tks = UniverseManager.resolve(universe_name)
        ohlcv_map = {}
        for tk in tks:
            try:
                df = data_service.get_ohlcv(tk, period="3y")
                if df is not None and len(df) >= 200:
                    ohlcv_map[tk] = df
            except Exception:
                continue
        bm_df = data_service.get_ohlcv(bench_sym, period="3y")
        bm_close = _strip_tz_index(bm_df)["Close"]
        bm_ret = bm_close.pct_change().fillna(0.0)

        res = run_market_split_dual_factor_rotation(
            ohlcv_map,
            bm_ret,
            w_mom120=w_mom120,
            w_lowvol60=w_lowvol60,
            top_k=top_k,
            keep_k=keep_k,
            rebalance_days=rebalance_days,
            oos_days=oos_days,
        )
        audits = audit_subfactors_monotonicity(ohlcv_map, forward_days=20, n_quantiles=5, min_icir=0.10)
        return {
            "valid_tickers": len(ohlcv_map),
            "benchmark": bench_sym,
            "strategy_metrics": res["strategy_metrics"],
            "benchmark_metrics": res["benchmark_metrics"],
            "avg_oneway_turnover_pct": res["avg_oneway_turnover_pct"],
            "latest_target_weights_pct": res["latest_weights"],
            "subfactor_ic_audit": {k: _asdict(v) for k, v in audits.items()},
            "_daily_returns": res["daily_returns"],
            "_bench_returns": bm_ret,
        }

    if mkt_key == "US":
        r = _run_one("ALL_US", "SPY")
        r.pop("_daily_returns", None)
        r.pop("_bench_returns", None)
        return {"market": "US", **r}

    if mkt_key == "HK":
        r = _run_one("ALL_HK", "^HSI")
        r.pop("_daily_returns", None)
        r.pop("_bench_returns", None)
        return {"market": "HK", **r}

    us_r = _run_one("ALL_US", "SPY")
    hk_r = _run_one("ALL_HK", "^HSI")

    idx = us_r["_daily_returns"].index.union(hk_r["_daily_returns"].index).sort_values()
    s_us = us_r["_daily_returns"].reindex(idx).fillna(0.0)
    s_hk = hk_r["_daily_returns"].reindex(idx).fillna(0.0)
    b_us = us_r["_bench_returns"].reindex(idx).fillna(0.0)
    b_hk = hk_r["_bench_returns"].reindex(idx).fillna(0.0)

    comb_ret = 0.60 * s_us + 0.40 * s_hk
    comb_bm = 0.60 * b_us + 0.40 * b_hk
    comb_eq = 100_000.0 * (1.0 + comb_ret).cumprod()
    comb_bm_eq = 100_000.0 * (1.0 + comb_bm).cumprod()

    combined_weights: dict[str, float] = {}
    for tk, w in us_r["latest_target_weights_pct"].items():
        combined_weights[tk] = round(w * 0.60, 2)
    for tk, w in hk_r["latest_target_weights_pct"].items():
        combined_weights[tk] = round(w * 0.40, 2)

    for leg in (us_r, hk_r):
        leg.pop("_daily_returns", None)
        leg.pop("_bench_returns", None)

    return {
        "market": "BOTH (60% US / 40% HK)",
        "combined_metrics": compute_performance_metrics(comb_eq, comb_ret, [], benchmark_ret=comb_bm),
        "combined_benchmark_metrics": compute_performance_metrics(comb_bm_eq, comb_bm, []),
        "combined_target_weights_pct": dict(sorted(combined_weights.items(), key=lambda x: x[1], reverse=True)),
        "us_leg": us_r,
        "hk_leg": hk_r,
    }


@mcp.tool()
def forecast_stock_with_evidence(
    ticker: str,
    horizon_days: int = 20,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.5,
) -> dict:
    """
    有据可查、绑定策略的机构级股票预测工具（Triple-Barrier 三重障碍胜率 + 残差动量 + Conformal 价格带）：
    - 使用所属市场全池（ALL_US 或 ALL_HK）做严格无前视截面联合训练，显著降低单票过拟合；
    - 输出在 (+tp_atr_mult*ATR 止盈 / -sl_atr_mult*ATR 止损 / horizon_days 日) 策略下的真实胜率、策略期望值 R、
      [P10, P50, P90] 价格带、具体止损/止盈价位，以及精确的特征归因依据（Top 支撑依据 + Top 风险反证）。
    """
    from dataclasses import asdict as _asdict
    from quant_studio.config.markets import get_market_rule

    sym = normalize_ticker(ticker)
    rule = get_market_rule(sym)
    uni_name = "ALL_HK" if sym.endswith(".HK") else "ALL_US"
    pool_tks = list(dict.fromkeys([sym] + UniverseManager.resolve(uni_name)))

    stock_map = {}
    for tk in pool_tks:
        try:
            df = data_service.get_ohlcv(tk, period="3y")
            if df is not None and len(df) >= 160:
                stock_map[tk] = df
        except Exception:
            continue

    bm_df = data_service.get_ohlcv(rule.benchmark_symbol, period="3y")
    forecaster = EvidenceBasedForecaster(
        horizon_days=horizon_days,
        tp_atr_mult=tp_atr_mult,
        sl_atr_mult=sl_atr_mult,
    )
    rep = forecaster.forecast_from_frames(sym, stock_map, bm_df, benchmark_symbol=rule.benchmark_symbol)
    out = _asdict(rep)
    p_win = float(out.get("win_prob_pct") or 0.0)
    ev_r = float(out.get("expected_value_r") or 0.0)
    out["p_win_pct"] = p_win
    out["traffic_light"] = (
        "GREEN" if (p_win >= 55.0 and ev_r >= 0.25)
        else ("YELLOW" if (p_win >= 48.0 and ev_r > 0.0) else "RED")
    )
    out["model_version"] = MODEL_VERSION
    return out


@mcp.tool()
def generate_rebalance_orders_oms(
    target_weights_json: str,
    account_cash: float = 100_000.0,
    max_single_weight_pct: float = 20.0,
    dry_run: bool = True,
) -> dict:
    """
    统一 OMS 调仓指令生成与事前硬风控检查（支持 Dry-Run 预演或写入本地模拟盘账本）：
    - target_weights_json: 目标持仓权重 JSON，如 '{"NVDA": 15.0, "0700.HK": 12.0}'
    - 自动执行事前硬风控（单票上限、现金安全垫、港股 100 股一手取整、先卖后买），返回可直接核对的指令列表。
    """
    from dataclasses import asdict as _asdict
    from quant_studio.execution_oms import (
        OMSPreTradeRiskConfig,
        PaperBrokerAdapter,
        PreTradeRiskGate,
    )

    raw_w = json.loads(target_weights_json)
    if not isinstance(raw_w, dict) or not raw_w:
        raise ValueError("target_weights_json 必须为非空 JSON 字典，如 '{\"NVDA\": 15.0}'")

    gate = PreTradeRiskGate(OMSPreTradeRiskConfig(max_single_weight_pct=max_single_weight_pct))
    broker = PaperBrokerAdapter(initial_cash=account_cash, risk_gate=gate)
    state = broker.get_account_state()

    all_tks = sorted(set(state.positions.keys()) | {normalize_ticker(k) for k in raw_w.keys()})
    prices: dict[str, float] = {}
    for tk in all_tks:
        try:
            snap = data_service.get_snapshot(tk)
            if snap.current_price:
                prices[tk] = float(snap.current_price)
        except Exception:
            continue

    orders, warnings = broker.generate_rebalance_orders(raw_w, prices)
    fills = broker.submit_orders(orders, dry_run=dry_run)
    return {
        "mode": "DRY_RUN" if dry_run else "PAPER_EXECUTED",
        "account_cash_after": round(broker.get_account_state().cash, 2),
        "risk_warnings": warnings,
        "orders": [_asdict(o) for o in orders],
        "fills": [_asdict(f) for f in fills],
    }


@mcp.tool()
def get_tier2_forward_readiness_audit() -> dict:
    """查看 Tier-2 前向模拟盘实盘准入进度（交易日数、前向超额、实盘滑点 bps、风控零违规）与多数据源路由状态。"""
    from dataclasses import asdict as _asdict
    from quant_studio.data.provider_registry import MarketDataProviderRouter
    from quant_studio.execution_oms import ForwardPaperTracker

    tracker = ForwardPaperTracker()
    readiness = tracker.evaluate_readiness()
    router_status = MarketDataProviderRouter().status()
    return {
        "tier2_readiness": _asdict(readiness),
        "data_provider_router": _asdict(router_status),
    }


@mcp.tool()
def get_daily_market_review(use_precomputed_cache: bool = True) -> dict:
    """
    获取美港股《每日正式收复盘》结构化战报：
    含一句话总收口、SPY/QQQ/HSI 盘型与市场广度、板块与个股 TOP5、主线/次主线/观察/风险方向裁定、
    次日三大观察与证伪预警条件、股票池三色更新（新补入/保留观察/降级风险）及参与边界。
    """
    from pathlib import Path as _Path
    from quant_studio.analytics.daily_review_engine import (
        build_daily_market_review,
        save_daily_review_snapshot,
    )

    rev_path = _Path("data/daily_market_review.json")
    if use_precomputed_cache:
        try:
            from quant_studio.data.snapshot_loader import load_json_snapshot

            snap = load_json_snapshot("daily_market_review.json", local_path=rev_path)
            if snap:
                return {"source": "precomputed_snapshot", **snap}
        except Exception:
            pass
        if rev_path.exists():
            try:
                return {"source": "precomputed_snapshot", **json.loads(rev_path.read_text(encoding="utf-8"))}
            except Exception:
                pass

    all_tks = list(dict.fromkeys(UniverseManager.resolve("ALL_US") + UniverseManager.resolve("ALL_HK")))
    ohlcv_map = {}
    for tk in all_tks:
        try:
            df = data_service.get_ohlcv(tk, period="6mo")
            if df is not None and len(df) >= 25:
                ohlcv_map[tk] = df
        except Exception:
            continue
    idx_map = {}
    for bm in ("SPY", "QQQ", "^HSI"):
        try:
            df = data_service.get_ohlcv(bm, period="6mo")
            if df is not None and len(df) >= 10:
                idx_map[bm] = df
        except Exception:
            continue
    payload = build_daily_market_review(ohlcv_map, idx_map)
    save_daily_review_snapshot(payload, rev_path)
    return {"source": "live_computed", **payload}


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
    # v5.7.0 启动 Render 进程内常驻黑天鹅实时巡检线程（5m/2m/1m 分级，周末不降频）
    if os.environ.get("ENABLE_REALTIME_BLACK_SWAN_PATROL", "true").strip().lower() not in ("0", "false", "no"):
        try:
            from quant_studio.ops.realtime_alert_engine import get_realtime_alert_engine

            get_realtime_alert_engine().start_background_patrol()
        except Exception:
            pass
    port = int(os.environ.get("PORT", 8000))
    # 云端容器（Render / HF Spaces 等）默认监听 0.0.0.0，本地自托管默认仅绑定 127.0.0.1 防误暴露
    in_cloud = any(os.environ.get(k) for k in ("RENDER", "SPACE_ID", "K_SERVICE", "FLY_APP_NAME"))
    default_host = "0.0.0.0" if in_cloud else "127.0.0.1"
    host = os.environ.get("HOST", default_host).strip() or default_host
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
