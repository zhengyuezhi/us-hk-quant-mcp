"""v3.1 数据可信度 A/B/C 闸门与统一 MCP 契约包装器。

严格落实 us-hk-stock-analyst v3.1 规格第 4.1 / 4.2 / 5.3 节：
- A 级（可执行，仓位系数 1.0）：价格新鲜、forecast 与 fusion 不冲突、关键字段完整、无 7 日内硬事件冲突
- B 级（打折执行，仓位系数 0.5）：非关键字段缺失、分歧偏高（35%~55%）、或 7 日内财报 / 30 日内解禁临近
- C 级（只观察 / NO-TRADE，仓位系数 0.0）：模型方向打架、高分歧（>=55%）、低覆盖（<55%）、硬避雷熔断、解禁前 7 天内禁止左侧接飞刀
"""
from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any

from quant_studio.config.markets import normalize_ticker
from quant_studio.screener.universe import get_ticker_name

from quant_studio import MODEL_VERSION as MODEL_VERSION_V3


def build_v3_envelope(
    data: dict[str, Any],
    *,
    source: str,
    started_ts: float | None = None,
    coverage: float = 100.0,
    missing_fields: list[str] | None = None,
    stale: bool = False,
    warnings: list[str] | None = None,
    error_code: str | None = None,
    no_lookahead_verified: bool = True,
) -> dict[str, Any]:
    """统一 v3.1 MCP 工具返回契约：as_of / source / model_version / coverage / missing_fields / stale / latency_ms / warnings / error_code。"""
    latency_ms = int(round((time.perf_counter() - started_ts) * 1000.0)) if started_ts is not None else 0
    return {
        "as_of": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "model_version": MODEL_VERSION_V3,
        "coverage": round(float(coverage), 1),
        "missing_fields": list(missing_fields or []),
        "stale": bool(stale),
        "latency_ms": max(0, latency_ms),
        "warnings": list(warnings or []),
        "error_code": error_code,
        "no_lookahead_verified": bool(no_lookahead_verified),
        "data": data,
    }


def evaluate_data_quality(
    ticker: str,
    *,
    fusion_score: float | None = None,
    conviction_pct: float | None = None,
    conflict_pct: float | None = None,
    coverage_pct: float | None = None,
    hard_veto: bool = False,
    forecast_prob_up_pct: float | None = None,
    event_cal: dict[str, Any] | None = None,
    missing_fields: list[str] | None = None,
    price_age_sec: float | None = None,
    account_state_known: bool = False,
) -> dict[str, Any]:
    """计算单票 v3.1 数据可信度等级（A / B / C）与仓位折算系数（1.0 / 0.5 / 0.0）。"""
    sym = normalize_ticker(ticker)
    cn_name = get_ticker_name(sym)
    c_reasons: list[str] = []
    b_reasons: list[str] = []
    miss = list(missing_fields or [])
    event_guard_triggered = False
    event_guard_notes: list[str] = []

    # 1. 模型方向冲突检验（forecast vs fusion）
    if fusion_score is not None and forecast_prob_up_pct is not None:
        if fusion_score >= 15.0 and forecast_prob_up_pct < 45.0:
            c_reasons.append(
                f"模型方向打架：融合分看多 ({fusion_score:+.1f}) 但 5 日概率偏空 ({forecast_prob_up_pct:.1f}%)"
            )
        elif fusion_score <= -15.0 and forecast_prob_up_pct > 55.0:
            c_reasons.append(
                f"模型方向打架：融合分看空 ({fusion_score:+.1f}) 但 5 日概率偏多 ({forecast_prob_up_pct:.1f}%)"
            )

    # 2. 分歧度与覆盖率闸门
    if conflict_pct is not None:
        if conflict_pct >= 55.0:
            c_reasons.append(f"跨源分歧度过高 ({conflict_pct:.1f}% ≥ 55%)")
        elif conflict_pct >= 35.0:
            b_reasons.append(f"跨源分歧偏高 ({conflict_pct:.1f}%，建议半仓)")

    if coverage_pct is not None:
        if coverage_pct < 55.0:
            c_reasons.append(f"因子覆盖率不足 ({coverage_pct:.1f}% < 55%)")
        elif coverage_pct < 75.0:
            b_reasons.append(f"因子覆盖率偏低 ({coverage_pct:.1f}% < 75%)")

    # 3. 避雷熔断与价格时效
    if hard_veto:
        c_reasons.append("触发重大舆情/基本面硬避雷熔断 (HARD VETO)")

    if price_age_sec is not None and price_age_sec > 86400.0 * 4:
        c_reasons.append(f"行情数据疑似过期（距今 {price_age_sec / 3600:.1f} 小时）")

    # 4. v3.1 事件硬规则：解禁前 7 天内禁止左侧接飞刀（C 级）；财报 7 天内或解禁 30 天内降仓（B 级）
    if isinstance(event_cal, dict):
        crit_flags = event_cal.get("critical_blowup_flags") or []
        if crit_flags:
            c_reasons.append(f"命中高危暴雷公告（{len(crit_flags)} 条）")

        lu_days = event_cal.get("next_lockup_days")
        lu_date = event_cal.get("next_lockup_date")
        lu_lbl = event_cal.get("next_lockup_label") or "IPO解禁"
        if lu_days is not None:
            if 0 <= int(lu_days) <= 7:
                event_guard_triggered = True
                msg = f"解禁前 7 天红线：{lu_date}（距今 {lu_days} 天，{lu_lbl}），严禁左侧接飞刀"
                c_reasons.append(msg)
                event_guard_notes.append(msg)
            elif 8 <= int(lu_days) <= 30:
                event_guard_triggered = True
                msg = f"30 天内临近解禁：{lu_date}（距今 {lu_days} 天，{lu_lbl}），仓位强制减半"
                b_reasons.append(msg)
                event_guard_notes.append(msg)

        e_days = event_cal.get("earnings_days")
        e_date = event_cal.get("earnings_date")
        e_conf = str(event_cal.get("earnings_confidence") or "UNKNOWN")
        e_win = event_cal.get("earnings_window")
        if e_days is not None and 0 <= int(e_days) <= 7:
            event_guard_triggered = True
            msg = f"财报前 7 天窗口（{e_conf} 档）：{e_date}（距今 {e_days} 天），默认降仓防跳空"
            b_reasons.append(msg)
            event_guard_notes.append(msg)
        elif e_conf == "C" and event_cal.get("earnings_window_overlaps_7d") and e_win:
            event_guard_triggered = True
            msg = f"财报 C 档推算窗口重叠未来 7 天（{e_win[0]} ~ {e_win[1]}）：仓位减半并明示跳空风险（不误杀禁开仓）"
            b_reasons.append(msg)
            event_guard_notes.append(msg)

        if e_date is None and e_conf == "UNKNOWN" and "earnings_date" not in miss:
            miss.append("earnings_date")

    if len(miss) >= 3:
        b_reasons.append(f"存在 {len(miss)} 项非关键字段缺失 ({', '.join(miss[:4])})")

    # 综合定级（Scheme B+：拆分 DATA_C 数据缺陷 vs SIGNAL_CONFLICT_HIGH 信号方向冲突，不混淆数据管道归因）
    data_c_reasons = [r for r in c_reasons if ("分歧度" not in r and "方向打架" not in r)]
    signal_c_reasons = [r for r in c_reasons if ("分歧度" in r or "方向打架" in r)]
    if data_c_reasons:
        grade = "C"
        gate_category = "DATA_C"
        grade_label = "🔴 数据可信度 C 级（NO-TRADE · 数据/事件红线）"
        mult = 0.0
        executable = False
        summary_reason = data_c_reasons[0]
    elif signal_c_reasons:
        grade = "C"
        gate_category = "SIGNAL_CONFLICT_HIGH"
        grade_label = "🟠 信号方向分歧拦截（SIGNAL_CONFLICT_HIGH · 数据正常但多空打架）"
        mult = 0.0
        executable = False
        summary_reason = signal_c_reasons[0]
    elif b_reasons:
        grade = "B"
        gate_category = "B_DISCOUNT"
        grade_label = "🟡 B 级（打折执行 · 仓位减半）"
        mult = 0.5
        executable = True
        summary_reason = b_reasons[0]
    else:
        grade = "A"
        gate_category = "OK"
        grade_label = "🟢 A 级（数据完备 · 方向一致可执行）"
        mult = 1.0
        executable = True
        summary_reason = "价格、模型方向、覆盖率与事件日历校验全部通过"

    # 全局 Fail-Closed 统一门禁：与后端单票仓位上限严格对齐（融合分 < +20、置信度 < 55% 均拦截）
    direction_override_reasons: list[str] = []
    if fusion_score is not None and fusion_score < 20.0:
        direction_override_reasons.append(f"融合分未达入场门槛 ({fusion_score:+.1f} < +20.0)")
    if conviction_pct is not None and conviction_pct < 55.0:
        direction_override_reasons.append(f"置信度低于硬门槛 ({conviction_pct:.1f}% < 55.0%)")
    direction_override_note = (
        f"注意：触发全局 Fail-Closed 拦截（{'；'.join(direction_override_reasons)}），数据质量 {grade} 级仅代表数据可用，不可覆盖 NO-TRADE 纪律（建议 0 股）。"
        if direction_override_reasons
        else None
    )

    return {
        "ticker": sym,
        "name": cn_name,
        "grade": grade,
        "gate_category": gate_category,
        "grade_label": grade_label,
        "position_multiplier": mult,
        "executable": executable and (direction_override_note is None),
        "summary_reason": summary_reason,
        "direction_override_note": direction_override_note,
        "c_blockers": c_reasons,
        "b_discounts": b_reasons,
        "missing_fields": miss,
        "event_guard_triggered": event_guard_triggered,
        "event_guard_notes": event_guard_notes,
        "account_state_status": "VERIFIED" if account_state_known else "UNKNOWN (未接通券商只读，按假设参数试算)",
    }
