"""US-HK Quant Studio Pro v4.0 交易台级 MCP 工具集（无损追加至现有 33 工具）。

新增 5 个「状态进 -> 动作出」专业交易台工具：
1. get_position_lifecycle        — 持仓 6 状态机与移动止盈/论点保质期只读评估
2. evaluate_position_actions     — 交易员每日开盘前唯一动作清单（EXIT / TRIM / RAISE_STOP + 同链 RS 换强去弱）
3. get_risk_budget               — 组合资金曲线三档回撤治理与新开仓许可（组合层 Fail-Closed 入口）
4. get_chain_lead_lag_signals    — 美港股跨市场产业链领先-滞后传导缺口扫描
5. get_pit_alpha_snapshot        — 读取自建 PIT 预期/期权/港股供给历史快照与衍生分位信号
"""
from __future__ import annotations

import json
import math
import time
from typing import Any

from quant_studio import MODEL_VERSION
from quant_studio.analytics.v3_quality import build_v3_envelope
from quant_studio.analytics.v4_chain_graph import compute_chain_lead_lag_signals
from quant_studio.analytics.v4_lifecycle import (
    get_risk_budget as _compute_risk_budget,
    run_position_lifecycle_report,
)
from quant_studio.jobs.sync_v4_pit_snapshots import read_pit_alpha_history


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


def _wrap_v4(
    data: dict[str, Any],
    *,
    source: str,
    started_ts: float,
    coverage: float = 100.0,
    missing_fields: list[str] | None = None,
    stale: bool = False,
    warnings: list[str] | None = None,
    error_code: str | None = None,
) -> str:
    env = build_v3_envelope(
        data,
        source=source,
        started_ts=started_ts,
        coverage=coverage,
        missing_fields=missing_fields,
        stale=stale,
        warnings=warnings,
        error_code=error_code,
    )
    env["model_version"] = MODEL_VERSION
    return json.dumps(_sanitize(env), ensure_ascii=False, indent=2)


def get_position_lifecycle(
    holdings_json: str,
    hkd_per_usd: float = 7.78,
) -> str:
    """
    v4.0 持仓 6 状态机评估（WATCH/PROBE/CONFIRMED/HOLD/TRIM/EXIT）。
    holdings_json 每项标准字段：
    {"ticker": "CBRS", "shares": 5, "entry_price": 120.0, "stop_loss": 100.0,
     "entry_date": "2026-12-15", "thesis_type": "swing", "hk_lot_size": 100}
    兼容别名：avg_cost / cost_price、initial_stop_loss / stop_loss_price、thesis_expiry_days。
    若 shares > 0 且缺少成本价，将按 fail-closed 降级并输出警告（绝不用现价冒充成本）。
    """
    t0 = time.perf_counter()
    try:
        holdings = json.loads(holdings_json) if holdings_json else []
        res = run_position_lifecycle_report(holdings, hkd_per_usd=hkd_per_usd)
        warns = list(res.get("input_warnings") or [])
        pos_list = res.get("positions") or []
        miss_cost = [p["ticker"] for p in pos_list if p.get("cost_missing")]
        cov = round(((len(pos_list) - len(miss_cost)) / max(len(pos_list), 1)) * 100.0, 1) if pos_list else 100.0
        return _wrap_v4(
            res,
            source="v4_position_lifecycle",
            started_ts=t0,
            coverage=cov,
            missing_fields=[f"{tk}:entry_price" for tk in miss_cost],
            warnings=warns,
        )
    except Exception as exc:
        return _wrap_v4({}, source="v4_position_lifecycle", started_ts=t0, coverage=0.0, error_code="LIFECYCLE_ERROR", warnings=[str(exc)])


def evaluate_position_actions(
    holdings_json: str,
    total_equity_usd: float,
    high_water_mark_usd: float,
    available_cash_usd: float | None = None,
    available_cash_hkd: float = 0.0,
    max_chain_weight_pct: float = 30.0,
    prev_drawdown_tier: str = "NORMAL",
    hkd_per_usd: float = 7.78,
) -> str:
    """
    v5.0 交易员每日动作清单：结合组合回撤档位、2×ATR 追踪止损 + -15% 深度浮亏硬底线、同链集中度硬上限（默认 <= 30%）、USD/HKD 双币种合并账目硬校验、论点过期、7日事件红线与同链 RS 排名，输出按优先级排序的 EXIT/TRIM/RAISE_STOP 动作与同链换仓审计。
    holdings_json 每项标准字段同 get_position_lifecycle（ticker, shares, entry_price/avg_cost/cost_price, stop_loss/initial_stop_loss/stop_loss_price, entry_date, thesis_type）。
    """
    t0 = time.perf_counter()
    try:
        holdings = json.loads(holdings_json) if holdings_json else []
        res = run_position_lifecycle_report(
            holdings,
            total_equity_usd=total_equity_usd,
            high_water_mark_usd=high_water_mark_usd,
            available_cash_usd=available_cash_usd,
            available_cash_hkd=available_cash_hkd,
            max_chain_weight_pct=max_chain_weight_pct,
            prev_drawdown_tier=prev_drawdown_tier,
            hkd_per_usd=hkd_per_usd,
        )
        warns = list(res.get("input_warnings") or [])
        pos_list = res.get("positions") or []
        miss_cost = [p["ticker"] for p in pos_list if p.get("cost_missing")]
        cov = round(((len(pos_list) - len(miss_cost)) / max(len(pos_list), 1)) * 100.0, 1) if pos_list else 100.0
        return _wrap_v4(
            res,
            source="v4_position_actions",
            started_ts=t0,
            coverage=cov,
            missing_fields=[f"{tk}:entry_price" for tk in miss_cost],
            warnings=warns,
        )
    except Exception as exc:
        return _wrap_v4({}, source="v4_position_actions", started_ts=t0, coverage=0.0, error_code="ACTIONS_ERROR", warnings=[str(exc)])


def get_risk_budget(
    equity_usd: float,
    high_water_mark_usd: float,
    base_risk_per_trade_pct: float = 1.5,
    prev_tier: str = "NORMAL",
) -> str:
    """v4.0 组合资金曲线回撤治理与风险预算（组合层 Fail-Closed 入口）：-5% 降预算禁新试仓，-10% 锁仓强制减仓评估，修复至 -3% 内才恢复。"""
    t0 = time.perf_counter()
    try:
        res = _compute_risk_budget(
            equity_usd,
            high_water_mark_usd,
            base_risk_per_trade_pct=base_risk_per_trade_pct,
            prev_tier=prev_tier,
        )
        return _wrap_v4(res, source="v4_risk_budget", started_ts=t0)
    except Exception as exc:
        return _wrap_v4({}, source="v4_risk_budget", started_ts=t0, error_code="RISK_BUDGET_ERROR", warnings=[str(exc)])


def get_chain_lead_lag_signals(
    chain_id: str = "ALL",
    lookback_days: int = 5,
    impulse_z_threshold: float = 1.5,
) -> str:
    """v4.0 美港股跨市场产业链领先-滞后传导扫描：识别龙头显著异动后下游的补涨缺口（CATCH_UP_LONG）与传染补跌风险（CONTAGION_RISK）。"""
    t0 = time.perf_counter()
    try:
        res = compute_chain_lead_lag_signals(
            chain_id=chain_id,
            lookback_days=lookback_days,
            impulse_z_threshold=impulse_z_threshold,
        )
        return _wrap_v4(res, source="v4_chain_lead_lag", started_ts=t0)
    except Exception as exc:
        return _wrap_v4({}, source="v4_chain_lead_lag", started_ts=t0, error_code="CHAIN_GRAPH_ERROR", warnings=[str(exc)])


def get_pit_alpha_snapshot(ticker: str, live_fallback: bool = True) -> str:
    """v4.0 PIT 数据资产查询：读取每日落盘的预期修正/期权定位或港股供给席位快照，输出样本成熟度、预期修正动量、IV 分位与供给脆弱性评分（缺失字段如实扣减 coverage）。"""
    t0 = time.perf_counter()
    try:
        res = read_pit_alpha_history(ticker, live_fallback=live_fallback)
        cov = float(res.get("field_coverage_pct", 0.0))
        miss = list(res.get("missing_fields") or [])
        warns = list(res.get("warnings") or [])
        is_stale = (res.get("history_days", 0) == 0) and (cov < 50.0)
        return _wrap_v4(
            res,
            source="v4_pit_alpha_store",
            started_ts=t0,
            coverage=cov,
            missing_fields=miss,
            stale=is_stale,
            warnings=warns,
        )
    except Exception as exc:
        return _wrap_v4({"ticker": ticker}, source="v4_pit_alpha_store", started_ts=t0, coverage=0.0, stale=True, error_code="PIT_SNAPSHOT_ERROR", warnings=[str(exc)])


def recommend_long_short(
    market: str = "ALL",
    tickers_csv: str = "",
    top_n: int = 5,
    allow_direct_short: bool = False,
    holdings_json: str = "",
    target_net_beta: float = 0.30,
) -> str:
    """v5.6.0 华尔街机构级做多/做空双边选股、存量对冲计算器与同链配对引擎（Fail-Closed）。
    - market: "ALL" | "US" | "HK"
    - tickers_csv: 可选，逗号分隔的自定义扫描池（留空使用高流动性美港股默认池）
    - top_n: 做多与做空各返回前 N 只
    - allow_direct_short: 是否展示直接融券做空（默认 False，优先推荐中小资金反向 ETF + Put 期权）
    - holdings_json: 可选持仓 JSON（留空自动读取 data/desk_state.json 计算存量对冲方案）
    - target_net_beta: 存量对冲目标净 Beta（默认 0.30）
    """
    t0 = time.perf_counter()
    try:
        from quant_studio.analytics.long_short_engine import run_long_short_recommendation

        tks = [t.strip() for t in (tickers_csv or "").split(",") if t.strip()] or None
        h_list = None
        if (holdings_json or "").strip():
            h_list = json.loads(holdings_json)
        res = run_long_short_recommendation(
            market=market,
            tickers=tks,
            top_n=top_n,
            allow_direct_short=allow_direct_short,
            holdings=h_list,
            target_net_beta=target_net_beta,
        )
        return _wrap_v4(res, source="v5_long_short_engine", started_ts=t0)
    except Exception as exc:
        return _wrap_v4({}, source="v5_long_short_engine", started_ts=t0, error_code="LONG_SHORT_ERROR", warnings=[str(exc)])


def push_feishu_risk_alert(
    event_category: str,
    severity: str,
    relation: str,
    headline: str,
    source_url: str,
    event_cluster_id: str = "",
    dry_run: bool = False,
) -> str:
    """v5.7.0 四道锁飞书突发首报工具（仅供 Muse 在核实重大官方/双源突发事件时调用）：
    - event_category: GEOPOLITICAL_WAR | ENERGY_STRAIT_SHOCK | US_POLICY_TARIFF | CENTRAL_BANK_MACRO | SYSTEMIC_CREDIT_LIQUIDITY | MARKET_CRASH_CIRCUIT
    - severity: ELEVATED | HIGH | CRITICAL | RESOLVED
    - relation: NEW_EVENT | ESCALATION | DEESCALATION
    - headline: 8~180 字客观事实摘要（严禁传闻/单源猜测）
    - source_url: 必须为 http/https 主流媒体或官方一手链接
    - event_cluster_id: 可选事件聚类 ID，与系统巡检共享去重指纹
    - dry_run: True 时仅演练校验与审计不实际发群（默认 False）
    """
    t0 = time.perf_counter()
    try:
        from quant_studio.ops.realtime_alert_engine import get_realtime_alert_engine

        res = get_realtime_alert_engine().push_muse_first_report(
            event_category=event_category,
            severity=severity,
            relation=relation,
            headline=headline,
            source_url=source_url,
            event_cluster_id=event_cluster_id,
            dry_run=dry_run,
        )
        return _wrap_v4(res, source="v5_realtime_feishu_alert", started_ts=t0)
    except Exception as exc:
        return _wrap_v4({}, source="v5_realtime_feishu_alert", started_ts=t0, error_code="FEISHU_ALERT_ERROR", warnings=[str(exc)])


def register_v4_tools(mcp) -> None:
    """将交易台级工具（含 v5.6.0 做多/做空双边推荐 + v5.7.0 四道锁实时飞书首报）无损注册到 FastMCP 实例。"""
    mcp.tool()(get_position_lifecycle)
    mcp.tool()(evaluate_position_actions)
    mcp.tool()(get_risk_budget)
    mcp.tool()(get_chain_lead_lag_signals)
    mcp.tool()(get_pit_alpha_snapshot)
    mcp.tool()(recommend_long_short)
    mcp.tool()(push_feishu_risk_alert)
