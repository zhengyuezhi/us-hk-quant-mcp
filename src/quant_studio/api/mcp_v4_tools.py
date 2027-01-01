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


def _wrap_v4(data: dict[str, Any], *, source: str, started_ts: float, warnings: list[str] | None = None, error_code: str | None = None) -> str:
    env = build_v3_envelope(
        data,
        source=source,
        started_ts=started_ts,
        warnings=warnings,
        error_code=error_code,
    )
    env["model_version"] = "quant-studio-v4.0"
    return json.dumps(_sanitize(env), ensure_ascii=False, indent=2)


def get_position_lifecycle(
    holdings_json: str,
    hkd_per_usd: float = 7.78,
) -> str:
    """v4.0 持仓 6 状态机评估（WATCH/PROBE/CONFIRMED/HOLD/TRIM/EXIT）：输出浮盈 R 倍数、止损/移动止盈位、论点剩余保质期与下一迁移条件。"""
    t0 = time.perf_counter()
    try:
        holdings = json.loads(holdings_json) if holdings_json else []
        res = run_position_lifecycle_report(holdings, hkd_per_usd=hkd_per_usd)
        return _wrap_v4(res, source="v4_position_lifecycle", started_ts=t0)
    except Exception as exc:
        return _wrap_v4({}, source="v4_position_lifecycle", started_ts=t0, error_code="LIFECYCLE_ERROR", warnings=[str(exc)])


def evaluate_position_actions(
    holdings_json: str,
    total_equity_usd: float,
    high_water_mark_usd: float,
    prev_drawdown_tier: str = "NORMAL",
    hkd_per_usd: float = 7.78,
) -> str:
    """v4.0 交易员每日动作清单：结合组合回撤档位、论点过期、7日事件红线与同链 RS 排名，输出按优先级排序的 EXIT/TRIM/RAISE_STOP 动作与同链换仓建议。"""
    t0 = time.perf_counter()
    try:
        holdings = json.loads(holdings_json) if holdings_json else []
        res = run_position_lifecycle_report(
            holdings,
            total_equity_usd=total_equity_usd,
            high_water_mark_usd=high_water_mark_usd,
            prev_drawdown_tier=prev_drawdown_tier,
            hkd_per_usd=hkd_per_usd,
        )
        return _wrap_v4(res, source="v4_position_actions", started_ts=t0)
    except Exception as exc:
        return _wrap_v4({}, source="v4_position_actions", started_ts=t0, error_code="ACTIONS_ERROR", warnings=[str(exc)])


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
    """v4.0 PIT 数据资产查询：读取每日落盘的预期修正/期权定位或港股供给席位快照，输出样本成熟度、预期修正动量、IV 分位与供给脆弱性评分。"""
    t0 = time.perf_counter()
    try:
        res = read_pit_alpha_history(ticker, live_fallback=live_fallback)
        return _wrap_v4(res, source="v4_pit_alpha_store", started_ts=t0)
    except Exception as exc:
        return _wrap_v4({"ticker": ticker}, source="v4_pit_alpha_store", started_ts=t0, error_code="PIT_SNAPSHOT_ERROR", warnings=[str(exc)])


def register_v4_tools(mcp) -> None:
    """将全部 5 个 v4.0 交易台级工具无损注册到 FastMCP 实例。"""
    mcp.tool()(get_position_lifecycle)
    mcp.tool()(evaluate_position_actions)
    mcp.tool()(get_risk_budget)
    mcp.tool()(get_chain_lead_lag_signals)
    mcp.tool()(get_pit_alpha_snapshot)
