from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import time

_FUSION_CACHE: dict[tuple[str, str, float, str], tuple[float, dict]] = {}
_FUSION_CACHE_TTL_SEC = 900.0  # 15 分钟确定性缓存（按 UTC 日期+收盘时段分桶，收盘后自动失效防旧缓存当实时）
_MACRO_REGIME_CACHE: tuple[float, str] | None = None
_MACRO_REGIME_CACHE_TTL_SEC = 180.0  # 3 分钟进程级宏观/HMM 缓存，避免 Render 单核反复重算 3y 扩展窗口 HMM 导致 100s 超时

from quant_studio import MODEL_VERSION
from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.analytics.hmm_regime import GaussianHMMRegime
from quant_studio.analytics.institutional_sizing import (
    decompose_risk_and_hedges,
    fetch_upcoming_earnings_days,
)
from quant_studio.analytics.portfolio_risk import evaluate_portfolio_risk
from quant_studio.analytics.rebalance_blotter import audit_sector_concentration
from quant_studio.analytics.signal_audit import calibrate_dimension_weights, evaluate_signal_ledger
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.data.geo_politics import fetch_geopolitical_report


def _sanitize_json(obj):
    """递归清理 NaN / Inf，确保输出严格符合 RFC 8259，防止 MCP 客户端解析失败。"""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _to_json(payload: dict) -> str:
    return json.dumps(_sanitize_json(payload), ensure_ascii=False, indent=2, allow_nan=False)


def run_fusion_diagnose(ticker: str, intraday_interval: str = "1h", base_cap_pct: float = 15.0) -> str:
    """运行多源正交融合诊断 + 7日财报静默门禁（带 15 分钟确定性缓存），返回 JSON 字符串。"""
    try:
        sym = normalize_ticker(ticker)
        now_dt = datetime.now(tz=timezone.utc)
        # 按交易日+盘前/盘中/盘后 3 段分桶，收盘后自动切换新桶失效旧缓存
        session_bucket = f"{now_dt.strftime('%Y-%m-%d')}-{'pre' if now_dt.hour < 14 else ('intraday' if now_dt.hour < 21 else 'post')}"
        cache_key = (sym, str(intraday_interval), round(float(base_cap_pct), 2), session_bucket)
        now = time.time()
        cached = _FUSION_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _FUSION_CACHE_TTL_SEC:
            out_hit = dict(cached[1])
            out_hit["cache_hit"] = True
            return _to_json(out_hit)

        rep = FusionSignalEngine().evaluate(sym, intraday_interval=intraday_interval, base_single_cap_pct=base_cap_pct)
        earn_days, earn_date = fetch_upcoming_earnings_days(sym)
        out = {
            "model_version": MODEL_VERSION,
            "cache_bucket": session_bucket,
            "cache_hit": False,
            "ticker": rep.ticker,
            "as_of_time": rep.as_of_time,
            "last_price": rep.last_price,
            "fusion_score": rep.fusion_score,
            "conviction_pct": rep.conviction_pct,
            "conflict_pct": rep.conflict_pct,
            "data_coverage_pct": rep.data_coverage_pct,
            "mtf_aligned": rep.mtf_aligned,
            "hard_veto": rep.hard_veto,
            "action": rep.action,
            "max_position_pct": rep.max_position_pct,
            "flip_status": rep.flip_status,
            "flip_trigger_price": rep.flip_trigger_price,
            "stop_loss": rep.stop_loss,
            "take_profit_2r": rep.take_profit_2r,
            "upcoming_earnings": {"days_left": earn_days, "date": earn_date},
            "dimension_scores": rep.dimension_scores,
            "active_weights": rep.active_weights,
            "flags": rep.flags,
            "summary": rep.summary,
        }
        _FUSION_CACHE[cache_key] = (now, out)
        return _to_json(out)
    except Exception as exc:
        return _to_json({"error": f"融合诊断失败 ({ticker}): {exc}"})


def run_macro_hmm_regime() -> str:
    """融合规则温度计、无前视扩展窗口 HMM (SPY/HSI)、FRED 美债利率与 EPU 政治面。"""
    global _MACRO_REGIME_CACHE
    now_mono = time.monotonic()
    if _MACRO_REGIME_CACHE is not None and (now_mono - _MACRO_REGIME_CACHE[0]) <= _MACRO_REGIME_CACHE_TTL_SEC:
        return _MACRO_REGIME_CACHE[1]

    try:
        def _fit_hmm(sym: str):
            res = GaussianHMMRegime().fit_predict(sym, period="3y", causal_mode="expanding")
            return sym, {
                "state": res.current_state,
                "probs": res.probs,
                "position_multiplier": res.position_multiplier,
            }, res.position_multiplier

        # 3 路并发：规则温度计 + SPY HMM + HSI HMM，叠加地缘 120s SSoT 快照，显著降低 Render 单核冷调用耗时
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_reg = pool.submit(MarketRegimeAnalyzer().evaluate)
            f_geo = pool.submit(fetch_geopolitical_report)
            f_hmm = {sym: pool.submit(_fit_hmm, sym) for sym in ("SPY", "^HSI")}

            regime = f_reg.result()
            geo = f_geo.result()
            hmm_info = {}
            hmm_mults = []
            for sym, fut in f_hmm.items():
                try:
                    _, info, mult = fut.result()
                    hmm_info[sym] = info
                    hmm_mults.append(mult)
                except Exception as exc:
                    hmm_info[sym] = {"error": str(exc)}

        hmm_avg = (sum(hmm_mults) / len(hmm_mults)) if hmm_mults else regime.position_multiplier
        rule_cap = round(max(0.25, min(1.0, regime.position_multiplier * geo.position_haircut)), 2)
        hmm_blended = round(
            max(0.25, min(1.0, (0.55 * regime.position_multiplier + 0.45 * hmm_avg) * geo.position_haircut)),
            2,
        )
        # v5.4.2 宏观仓位上限单一事实源（保守取 min）：避免 HMM 乐观时给出高于规则温度计/融合引擎的仓位上限
        final_mult = min(rule_cap, hmm_blended)

        out = {
            "final_position_cap_pct": int(round(final_mult * 100)),
            "rule_position_cap_pct": int(round(rule_cap * 100)),
            "hmm_reference_cap_pct": int(round(hmm_blended * 100)),
            "freeze_new_entries": bool(geo.freeze_new_entries),
            "existing_position_audit_required": bool(geo.existing_position_audit_required),
            "rule_regime": regime.regime_cn,
            "vix_level": regime.vix_level,
            "hmm": hmm_info,
            "geopolitical": {
                "stress_score": geo.stress_score,
                "risk_level": geo.risk_level,
                "position_haircut": geo.position_haircut,
                "session_state": geo.session_state,
                "freeze_new_entries": geo.freeze_new_entries,
                "existing_position_audit_required": geo.existing_position_audit_required,
                "unpriced_events_count": geo.unpriced_events_count,
                "black_swan_alerts_count": len(geo.black_swan_alerts),
                "top_black_swan_alerts": [a.get("title", "") for a in geo.black_swan_alerts[:3]],
                "data_freshness": geo.data_freshness,
                "us_epu_30d": geo.us_epu_30d_avg,
                "summary": geo.summary,
            },
            "summary": regime.summary,
        }
        payload = _to_json(out)
        _MACRO_REGIME_CACHE = (time.monotonic(), payload)
        return payload
    except Exception as exc:
        return _to_json({"error": f"宏观与 HMM 评估失败: {exc}"})


def run_portfolio_institutional_audit(holdings_json: str, hkd_per_usd: float = 7.78) -> str:
    """对输入持仓 JSON 执行机构级 VaR/CVaR、MCTR 欧拉风险分解、Beta 对冲单与行业集中度审计。
    holdings_json 示例: '[{"ticker": "NVDA", "shares": 20}, {"ticker": "0700.HK", "shares": 100}]'
    """
    try:
        holdings = json.loads(holdings_json)
        if not isinstance(holdings, list) or not holdings:
            return _to_json({"error": "holdings_json 必须为非空 JSON 数组"})
    except Exception as exc:
        return _to_json({"error": f"holdings_json 解析失败: {exc}"})

    try:
        svc = MarketDataService()
        ohlcv_map = {}
        mv_usd_map: dict[str, float] = {}
        skipped = []

        for h in holdings:
            if not isinstance(h, dict) or "ticker" not in h or "shares" not in h:
                continue
            sym = normalize_ticker(str(h["ticker"]))
            sh = float(h["shares"])
            if sh <= 0:
                continue
            try:
                df = ohlcv_map.get(sym)
                if df is None:
                    df = svc.get_ohlcv(sym, period="1y")
                if df is None or len(df) < 30:
                    skipped.append(sym)
                    continue
                last_px = float(df["Close"].iloc[-1])
                to_usd = (1.0 / hkd_per_usd) if sym.endswith(".HK") else 1.0
                ohlcv_map[sym] = df
                # 同标的多次传入自动累加，避免覆盖
                mv_usd_map[sym] = mv_usd_map.get(sym, 0.0) + sh * last_px * to_usd
            except Exception:
                skipped.append(sym)

        tot_mv = sum(mv_usd_map.values())
        if tot_mv <= 0:
            return _to_json({"error": "无有效持仓行情", "skipped": skipped})

        w_map = {k: v / tot_mv for k, v in mv_usd_map.items()}
        risk_rep = evaluate_portfolio_risk(ohlcv_map, w_map, total_mv_usd=tot_mv, hkd_per_usd=hkd_per_usd)

        # 基准行情独立容错，避免单边超时拖垮整次组合审计
        spy_df, hsi_df = None, None
        try:
            spy_df = svc.get_ohlcv("SPY", period="1y")
        except Exception:
            pass
        try:
            hsi_df = svc.get_ohlcv("^HSI", period="1y")
        except Exception:
            pass

        euler_rep = decompose_risk_and_hedges(
            ohlcv_map, mv_usd_map, spy_df=spy_df, hsi_df=hsi_df, hkd_per_usd=hkd_per_usd
        )
        sec_rep = audit_sector_concentration(w_map)

        out = {
            "total_mv_usd": round(tot_mv, 2),
            "skipped_tickers": skipped,
            "tail_risk": {
                "ann_vol_pct": risk_rep.ann_vol_pct,
                "var_95_1d_pct": risk_rep.var_95_1d_pct,
                "cvar_95_1d_pct": risk_rep.cvar_95_1d_pct,
                "effective_n_bets": risk_rep.effective_n_bets,
                "diversification_ratio": risk_rep.diversification_ratio,
                "warnings": risk_rep.data_health_warnings + risk_rep.liquidity_warnings + risk_rep.high_corr_pairs,
            } if risk_rep else None,
            "euler_risk_contributions": euler_rep.risk_contribution_table.to_dict(orient="records") if euler_rep else [],
            "beta_hedges": euler_rep.hedge_notes if euler_rep else [],
            "sector_concentration": {"weights_pct": sec_rep.sector_weights, "warnings": sec_rep.warnings},
        }
        return _to_json(out)
    except Exception as exc:
        return _to_json({"error": f"组合审计执行失败: {exc}"})


def run_signal_ledger_audit(recalibrate: bool = False) -> str:
    """查询历史实盘信号台账胜率与各维度 RankIC 校准状态。"""
    try:
        stats, _ = evaluate_signal_ledger()
        cal = calibrate_dimension_weights(save=recalibrate)
        return _to_json({"ledger_stats": stats, "dimension_calibration": cal})
    except Exception as exc:
        return _to_json({"error": f"台账审计失败: {exc}"})


def register_institutional_v2_tools(mcp) -> None:
    """在你的 FastMCP mcp_server.py 中调用即可一次性暴露全部 v2 机构工具。"""
    mcp.tool()(run_fusion_diagnose)
    mcp.tool()(run_macro_hmm_regime)
    mcp.tool()(run_portfolio_institutional_audit)
    mcp.tool()(run_signal_ledger_audit)
