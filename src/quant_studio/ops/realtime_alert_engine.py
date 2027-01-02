"""v5.7.0 黑天鹅 1~5 分钟级实时飞书告警引擎（方案 A 常驻状态机巡检 + 方案 B Muse 四道锁快通道）。

核心设计：
1. 状态迁移推送（而非阈值轰炸）：升级/降级解除、冻结翻转、新增独立事件聚类、分数跳变 >=8、跨资产急变；
2. 防抖三件套：
   - 共享事件指纹去重（系统巡检与 Muse 通道共用指纹，谁先推另一个不重复推）；
   - 迟滞带（HIGH_ALERT 升 70 / 降 62；ELEVATED 升 48 / 降 42，防止临界点反复横跳）；
   - 令牌桶限流（全群 <= 4 条/小时、<= 12 条/天；Muse 通道 <= 3 条/小时；超限合并摘要）；
3. 分级巡检频率（周末/夜间不降频）：NORMAL 300s / ELEVATED 120s / HIGH_ALERT 60s；
4. 方案 B 四道锁（push_muse_risk_alert）：结构化入参校验 + 共享去重与限流 + 「首报事实与定量指令分离」 + 审计日志落盘。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.notify.feishu import (
    DEFAULT_APP_BASE_URL,
    send_feishu_structured_card,
)

logger = logging.getLogger(__name__)

_AUDIT_LOG_PATH = Path("data/alert_audit_log.jsonl")
_RISK_RANK = {"NORMAL": 0, "ELEVATED": 1, "HIGH_ALERT": 2}
_ALLOWED_CATEGORIES = {
    "GEOPOLITICAL_WAR",
    "ENERGY_STRAIT_SHOCK",
    "US_POLICY_TARIFF",
    "CENTRAL_BANK_MACRO",
    "SYSTEMIC_CREDIT_LIQUIDITY",
    "MARKET_CRASH_CIRCUIT",
}
_ALLOWED_SEVERITIES = {"ELEVATED", "HIGH", "CRITICAL", "RESOLVED"}
_ALLOWED_RELATIONS = {"NEW_EVENT", "ESCALATION", "DEESCALATION"}


def apply_hysteresis_level(
    *,
    raw_level: str,
    stress_score: int,
    prev_level: str,
    unpriced_events_count: int = 0,
) -> str:
    """迟滞带状态机：升级线 70 / 48，降级线 62 / 42，避免分数在 68~72 之间抖动反复推送。"""
    if prev_level == "HIGH_ALERT":
        if stress_score <= 42 and unpriced_events_count == 0 and raw_level == "NORMAL":
            return "NORMAL"
        if stress_score <= 62 and raw_level != "HIGH_ALERT":
            return "ELEVATED"
        return "HIGH_ALERT"

    if prev_level == "ELEVATED":
        if stress_score >= 70 or raw_level == "HIGH_ALERT":
            return "HIGH_ALERT"
        if stress_score <= 42 and unpriced_events_count == 0 and raw_level == "NORMAL":
            return "NORMAL"
        return "ELEVATED"

    # prev_level == "NORMAL"
    if stress_score >= 70 or raw_level == "HIGH_ALERT":
        return "HIGH_ALERT"
    if stress_score >= 48 or raw_level == "ELEVATED" or unpriced_events_count > 0:
        return "ELEVATED"
    return "NORMAL"


def next_patrol_interval_sec(effective_level: str) -> int:
    """v6.2.1 降噪巡检频率：NORMAL 15m / ELEVATED 10m / HIGH_ALERT 5m（兼顾及时性与低噪音）。"""
    if effective_level == "HIGH_ALERT":
        return 300
    if effective_level == "ELEVATED":
        return 600
    return 900


@dataclass
class AlertEngineState:
    initialized: bool = False
    effective_level: str = "NORMAL"
    stress_score: int = 25
    freeze_new_entries: bool = False
    unpriced_events_count: int = 0
    last_brent_chg: float | None = None
    last_btc_chg: float | None = None
    last_check_ts: float = 0.0
    last_push_ts: float = 0.0
    # 共享事件指纹去重表: {fingerprint: expire_ts}
    seen_fingerprints: dict[str, float] = field(default_factory=dict)
    # 令牌桶滚动时间戳
    global_push_ts: deque[float] = field(default_factory=deque)
    muse_push_ts: deque[float] = field(default_factory=deque)
    # 1 小时分数历史 [(ts, score)]
    score_history: deque[tuple[float, int]] = field(default_factory=deque)
    # 被限流暂存的变化描述
    suppressed_changes: list[str] = field(default_factory=list)


class RealtimeBlackSwanAlertEngine:
    """线程安全的实时黑天鹅状态机与双通道推送调度器。"""

    def __init__(
        self,
        *,
        max_global_per_hour: int = 2,
        max_global_per_day: int = 6,
        max_muse_per_hour: int = 2,
        min_push_gap_sec: float = 3600.0,
        dedupe_ttl_sec: float = 7200.0,
        audit_log_path: Path = _AUDIT_LOG_PATH,
    ):
        self.max_global_per_hour = max_global_per_hour
        self.max_global_per_day = max_global_per_day
        self.max_muse_per_hour = max_muse_per_hour
        self.min_push_gap_sec = min_push_gap_sec
        self.dedupe_ttl_sec = dedupe_ttl_sec
        self.audit_log_path = audit_log_path
        self.state = AlertEngineState()
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()

    def _prune_windows(self, now: float) -> None:
        st = self.state
        while st.global_push_ts and (now - st.global_push_ts[0]) > 86400.0:
            st.global_push_ts.popleft()
        while st.muse_push_ts and (now - st.muse_push_ts[0]) > 3600.0:
            st.muse_push_ts.popleft()
        while st.score_history and (now - st.score_history[0][0]) > 3600.0:
            st.score_history.popleft()
        expired = [k for k, exp in st.seen_fingerprints.items() if exp <= now]
        for k in expired:
            st.seen_fingerprints.pop(k, None)

    def _can_push(self, now: float, *, channel: str) -> tuple[bool, str]:
        self._prune_windows(now)
        st = self.state
        hr_cnt = sum(1 for t in st.global_push_ts if (now - t) <= 3600.0)
        day_cnt = len(st.global_push_ts)
        if hr_cnt >= self.max_global_per_hour:
            return False, f"RATE_LIMITED_HOUR ({hr_cnt}/{self.max_global_per_hour})"
        if day_cnt >= self.max_global_per_day:
            return False, f"RATE_LIMITED_DAY ({day_cnt}/{self.max_global_per_day})"
        if channel == "muse_first_report" and len(st.muse_push_ts) >= self.max_muse_per_hour:
            return False, f"MUSE_RATE_LIMITED_HOUR ({len(st.muse_push_ts)}/{self.max_muse_per_hour})"
        return True, "OK"

    def _record_push(self, now: float, *, channel: str, fingerprint: str) -> None:
        st = self.state
        st.global_push_ts.append(now)
        if channel == "muse_first_report":
            st.muse_push_ts.append(now)
        st.last_push_ts = now
        # 推送后重置 1 小时累计变化基线为当前已推送分数，防止单次大跳变后 1 小时内微小波动反复触发 SCORE_1H_DRIFT
        st.score_history.clear()
        st.score_history.append((now, st.stress_score))
        if fingerprint:
            st.seen_fingerprints[fingerprint] = now + self.dedupe_ttl_sec

    def _write_audit(self, entry: dict[str, Any]) -> None:
        try:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.debug("Alert audit log write failed: %s", exc)

    def _make_fingerprint(self, *parts: str) -> str:
        raw = "|".join(str(p).strip().lower() for p in parts if p)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def evaluate_snapshot(
        self,
        rep: Any,
        *,
        now: float | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """核心状态迁移评估（可纯函数单测，也可由后台巡检线程实时调用）。"""
        ts = float(now if now is not None else time.time())
        with self._lock:
            self._prune_windows(ts)
            st = self.state
            score = int(getattr(rep, "stress_score", 25))
            raw_lvl = str(getattr(rep, "risk_level", "NORMAL"))
            freeze_new = bool(getattr(rep, "freeze_new_entries", False))
            audit_req = bool(getattr(rep, "existing_position_audit_required", False))
            unpriced = int(getattr(rep, "unpriced_events_count", 0) or 0)
            haircut = float(getattr(rep, "position_haircut", 1.0))
            session_state = str(getattr(rep, "session_state", "US_OPEN"))
            dfresh = getattr(rep, "data_freshness", None) or {}
            brent_chg = dfresh.get("brent_chg_pct")
            btc_chg = dfresh.get("btc_24h_chg_pct")

            eff_lvl = (
                raw_lvl
                if not st.initialized
                else apply_hysteresis_level(
                    raw_level=raw_lvl,
                    stress_score=score,
                    prev_level=st.effective_level,
                    unpriced_events_count=unpriced,
                )
            )

            changes: list[str] = []
            transition_kind = "NONE"

            if not st.initialized:
                # v6.2.1 冷启动/发版重启只静默建立基线，不再推送「上线首报」，彻底消灭每次发版刷屏！
                st.initialized = True
                st.effective_level = eff_lvl
                st.stress_score = score
                st.freeze_new_entries = freeze_new
                st.unpriced_events_count = unpriced
                if brent_chg is not None:
                    st.last_brent_chg = float(brent_chg)
                if btc_chg is not None:
                    st.last_btc_chg = float(btc_chg)
                st.last_check_ts = ts
                st.score_history.append((ts, score))
                return {
                    "pushed": False,
                    "reason": "BASELINE_INITIALIZED",
                    "effective_level": eff_lvl,
                    "stress_score": score,
                    "next_interval_sec": next_patrol_interval_sec(eff_lvl),
                }
            else:
                prev_rank = _RISK_RANK.get(st.effective_level, 0)
                cur_rank = _RISK_RANK.get(eff_lvl, 0)
                # 仅重大状态迁移才推送：等级升级/降级解除、冻结状态翻转、单次跳变 >=15 分、或跨资产极端异动
                if cur_rank > prev_rank:
                    changes.append(f"重大风险升级：{st.effective_level} → {eff_lvl}（压力 {st.stress_score} → {score}/100）")
                    transition_kind = "LEVEL_UPGRADE"
                elif cur_rank < prev_rank:
                    changes.append(f"风险等级降级/警报缓和：{st.effective_level} → {eff_lvl}（压力 {st.stress_score} → {score}/100）")
                    transition_kind = "LEVEL_DEESCALATE"

                if freeze_new != st.freeze_new_entries:
                    if freeze_new:
                        changes.append("新开仓权限翻转：正常 → ⛔ 强制冻结新开仓")
                        transition_kind = "FREEZE_ON"
                    else:
                        changes.append("新开仓权限翻转：⛔ 冻结 → ✅ 解除冻结，恢复按上限开仓")
                        transition_kind = "FREEZE_OFF"

                delta_1 = score - st.stress_score
                if abs(delta_1) >= 15:
                    changes.append(f"压力分剧烈跳变：{st.stress_score} → {score}（{delta_1:+d} 分）")
                    if transition_kind == "NONE":
                        transition_kind = "SCORE_JUMP"
                elif st.score_history:
                    delta_1h = score - st.score_history[0][1]
                    if abs(delta_1h) >= 18:
                        changes.append(f"1 小时累计压力剧变：{st.score_history[0][1]} → {score}（{delta_1h:+d} 分）")
                        if transition_kind == "NONE":
                            transition_kind = "SCORE_1H_DRIFT"

                if brent_chg is not None and st.last_brent_chg is not None and abs(float(brent_chg) - st.last_brent_chg) >= 3.5:
                    changes.append(f"布伦特原油极端急变：{st.last_brent_chg:+.2f}% → {float(brent_chg):+.2f}%")
                    if transition_kind == "NONE":
                        transition_kind = "CROSS_ASSET_SPIKE"
                btc_thresh = 3.0 if session_state in ("WEEKEND_CLOSED", "OVERNIGHT_CLOSED") else 5.0
                if btc_chg is not None and st.last_btc_chg is not None and abs(float(btc_chg) - st.last_btc_chg) >= btc_thresh:
                    changes.append(f"BTC 24/7 风险代理极端急变（阈值 {btc_thresh:.0f}%）：{st.last_btc_chg:+.2f}% → {float(btc_chg):+.2f}%")
                    if transition_kind == "NONE":
                        transition_kind = "CROSS_ASSET_SPIKE"

            # 非紧急状态迁移（如纯分数跳变）受 60 分钟最小推送间隔约束，避免连续打扰
            is_critical_transition = transition_kind in ("LEVEL_UPGRADE", "LEVEL_DEESCALATE", "FREEZE_ON", "FREEZE_OFF")
            if changes and (not is_critical_transition) and st.last_push_ts > 0 and (ts - st.last_push_ts) < self.min_push_gap_sec:
                changes.clear()

            # 更新基线状态
            st.initialized = True
            st.effective_level = eff_lvl
            st.stress_score = score
            st.freeze_new_entries = freeze_new
            st.unpriced_events_count = unpriced
            if brent_chg is not None:
                st.last_brent_chg = float(brent_chg)
            if btc_chg is not None:
                st.last_btc_chg = float(btc_chg)
            st.last_check_ts = ts
            st.score_history.append((ts, score))

            if not changes:
                return {
                    "pushed": False,
                    "reason": "NO_MATERIAL_CHANGE",
                    "effective_level": eff_lvl,
                    "stress_score": score,
                    "next_interval_sec": next_patrol_interval_sec(eff_lvl),
                }

            top_alert = ""
            swans = getattr(rep, "black_swan_alerts", None) or []
            if swans:
                top_alert = str(swans[0].get("title") or "")[:60]
            fp = self._make_fingerprint(transition_kind, eff_lvl, str(freeze_new), str(unpriced), top_alert[:24])

            if fp in st.seen_fingerprints:
                return {
                    "pushed": False,
                    "reason": f"DEDUPE_FINGERPRINT ({fp})",
                    "effective_level": eff_lvl,
                    "stress_score": score,
                    "changes": changes,
                    "next_interval_sec": next_patrol_interval_sec(eff_lvl),
                }

            can_send, rate_reason = self._can_push(ts, channel="system_patrol")
            if not can_send:
                st.suppressed_changes.extend(changes)
                self._write_audit(
                    {
                        "ts_utc": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                        "channel": "system_patrol",
                        "transition": transition_kind,
                        "stress_score": score,
                        "effective_level": eff_lvl,
                        "pushed": False,
                        "reason": rate_reason,
                        "changes": changes,
                    }
                )
                return {
                    "pushed": False,
                    "reason": rate_reason,
                    "effective_level": eff_lvl,
                    "stress_score": score,
                    "changes": changes,
                    "next_interval_sec": next_patrol_interval_sec(eff_lvl),
                }

            # 合并之前被限流暂存的变化（如有）
            merged_note = ""
            if st.suppressed_changes:
                merged_note = f"（合并此前限流暂存的 {len(st.suppressed_changes)} 条状态变化）"
                st.suppressed_changes.clear()

            next_sec = next_patrol_interval_sec(eff_lvl)
            is_deesc = transition_kind in ("LEVEL_DEESCALATE", "FREEZE_OFF")
            template = "green" if is_deesc else ("red" if (eff_lvl == "HIGH_ALERT" or freeze_new) else "orange")
            title_prefix = "✅ Quant Studio 风险缓和/解除通知" if is_deesc else "🚨 Quant Studio 黑天鹅实时状态变化预警"

            # v5.8.0 与首页/MCP 统一口径：展示「综合仓位上限 X%（宏观 Y% × 地缘 Z%）」避免误读地缘单腿折算系数
            rule_mult = 1.0
            try:
                from quant_studio.analyzer.regime import MarketRegimeAnalyzer

                reg = MarketRegimeAnalyzer().evaluate()
                if reg is not None:
                    rule_mult = float(reg.position_multiplier)
            except Exception:
                pass
            combined_cap_pct = int(round(max(0.25, min(1.0, rule_mult * haircut)) * 100))
            rule_pct = int(round(rule_mult * 100))
            haircut_pct = int(round(haircut * 100))
            as_of_utc = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

            lines = [
                f"**⚡ 什么变了{merged_note}：** {changes[0]}",
                *[f"- {c}" for c in changes[1:4]],
                "",
                f"**📊 当前状态（{as_of_utc}）：** **{eff_lvl}** ｜ 综合压力 **{score}/100** ｜ 时段 {session_state} ｜ 休市未定价事件 **{unpriced}** 类",
                f"**🛡️ 动作指令：** **综合仓位上限 {combined_cap_pct}%**（宏观 {rule_pct}% × 地缘 {haircut_pct}%）｜ {'⛔ 强制冻结新开仓' if freeze_new else '✅ 允许按上限开仓'} ｜ {'⚠️ 必须执行存量持仓跳空/对冲体检' if audit_req else '存量常规跟踪'}",
                f"**🕒 下次巡检：** **{next_sec // 60}** 分钟后自动复核（周末/夜间不降频）",
            ]
            if top_alert:
                lines.extend(["", f"**📢 核心触发事件：** {top_alert}"])

            pushed_ok = True
            resp: Any = {"dry_run": True}
            if not dry_run:
                webhook = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
                secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip()
                if not webhook:
                    pushed_ok = False
                    resp = {"error": "FEISHU_WEBHOOK_URL not configured"}
                else:
                    tags = [(eff_lvl, "red" if eff_lvl == "HIGH_ALERT" else ("orange" if eff_lvl == "ELEVATED" else "green"))]
                    if freeze_new:
                        tags.append(("FREEZE", "red"))
                    tags.append((session_state.replace("_CLOSED", ""), "neutral"))
                    detail_lines = [f"- {c}" for c in changes[1:4]]
                    if top_alert:
                        detail_lines.append(f"- 核心触发：{top_alert}")
                    detail_lines.append(f"- 口径分解：宏观 {rule_pct}% × 地缘 {haircut_pct}% ＝ 综合上限 {combined_cap_pct}%（未定价事件 {unpriced} 类，{next_sec // 60} 分钟后复核）")
                    if audit_req:
                        detail_lines.append("- ⚠️ **存量指令**：立即执行存量持仓跳空/对冲体检")
                    resp = send_feishu_structured_card(
                        title=f"{title_prefix}",
                        template=template,
                        tags=tags,
                        headline=f"**⚡ {changes[0]}{merged_note}**",
                        kpis=[
                            (f"{score}/100", "压力指数"),
                            (f"{combined_cap_pct}%", "综合上限"),
                            ("⛔ 冻结" if freeze_new else "✅ 放行", "新开仓"),
                        ],
                        sections=[{"title": "变化明细与动作指令", "body": "\n".join(detail_lines)}],
                        buttons=[("打开网页端雷达", DEFAULT_APP_BASE_URL, "primary")],
                        secret=secret,
                    )
                    pushed_ok = bool(resp)

            if pushed_ok:
                self._record_push(ts, channel="system_patrol", fingerprint=fp)

            self._write_audit(
                {
                    "ts_utc": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                    "channel": "system_patrol",
                    "transition": transition_kind,
                    "fingerprint": fp,
                    "stress_score": score,
                    "effective_level": eff_lvl,
                    "pushed": pushed_ok,
                    "changes": changes,
                }
            )
            return {
                "pushed": pushed_ok,
                "reason": "SENT" if pushed_ok else str(resp),
                "transition": transition_kind,
                "fingerprint": fp,
                "effective_level": eff_lvl,
                "stress_score": score,
                "changes": changes,
                "next_interval_sec": next_sec,
            }

    def push_muse_first_report(
        self,
        *,
        event_category: str,
        severity: str,
        relation: str,
        headline: str,
        source_url: str,
        event_cluster_id: str = "",
        now: float | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """
        方案 B（四道锁）：给 Muse 开放的突发事件首报通道。
        锁 1：结构化入参严校验（拒绝无来源链接/非法类别/自由文本）；
        锁 2：共享去重指纹 + 令牌桶限流（Muse <= 3/hr，全局 <= 4/hr）；
        锁 3：首报事实与定量指令分离（强制标注「Muse 突发首报 · 待系统定量确认」，动作指令仍读定量引擎）；
        锁 4：审计日志全量落盘。
        """
        ts = float(now if now is not None else time.time())
        cat = (event_category or "").strip().upper()
        sev = (severity or "").strip().upper()
        rel = (relation or "").strip().upper()
        hl = (headline or "").strip()
        url = (source_url or "").strip()

        # 锁 1：结构化入参校验
        if cat not in _ALLOWED_CATEGORIES:
            return {"pushed": False, "error": f"INVALID_CATEGORY: 允许值 {sorted(_ALLOWED_CATEGORIES)}"}
        if sev not in _ALLOWED_SEVERITIES:
            return {"pushed": False, "error": f"INVALID_SEVERITY: 允许值 {sorted(_ALLOWED_SEVERITIES)}"}
        if rel not in _ALLOWED_RELATIONS:
            return {"pushed": False, "error": f"INVALID_RELATION: 允许值 {sorted(_ALLOWED_RELATIONS)}"}
        if len(hl) < 8 or len(hl) > 180:
            return {"pushed": False, "error": "INVALID_HEADLINE: 标题长度须在 8~180 字符之间"}
        if not (url.startswith("http://") or url.startswith("https://")):
            return {"pushed": False, "error": "MISSING_SOURCE_URL: 必须提供 http/https 主流媒体或官方来源链接"}

        with self._lock:
            self._prune_windows(ts)
            fp = self._make_fingerprint("muse", cat, rel, event_cluster_id or hl[:24])
            if fp in self.state.seen_fingerprints:
                return {"pushed": False, "reason": f"DEDUPE_SHARED_FINGERPRINT ({fp})"}

            can_send, rate_reason = self._can_push(ts, channel="muse_first_report")
            if not can_send:
                self._write_audit(
                    {
                        "ts_utc": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                        "channel": "muse_first_report",
                        "category": cat,
                        "severity": sev,
                        "relation": rel,
                        "headline": hl,
                        "pushed": False,
                        "reason": rate_reason,
                    }
                )
                return {"pushed": False, "reason": rate_reason}

            # 锁 3：定量指令仍严格读取黑天鹅定量引擎状态，首报不越权改指令
            st = self.state
            quant_status = (
                f"定量引擎当前基线：`{st.effective_level}`（压力 `{st.stress_score}/100` · "
                f"{'⛔ 冻结新开仓' if st.freeze_new_entries else '允许按上限开仓'}），"
                "系统巡检将在 1~2 分钟内自动完成定量重算确认。"
            )
            template = "green" if rel == "DEESCALATION" or sev == "RESOLVED" else ("red" if sev in ("CRITICAL", "HIGH") else "orange")
            lines = [
                f"**⚡ 突发首报（`{cat}` · `{rel}` · `{sev}`）：** {hl}",
                f"**🔗 一手来源：** {url}",
                "",
                "**📌 权威声明：** 本条为 **Muse 突发首报（待系统定量确认）**，仅通报经核实事实，不直接修改仓位指令。",
                f"**🛡️ 当前定量风控基线：** {quant_status}",
            ]

            if dry_run:
                # 演练模式：记录去重指纹验证去重逻辑，但不消耗真实 1h/24h 推送令牌、明确返回 pushed=False + DRY_RUN_OK
                self.state.seen_fingerprints[fp] = ts + self.dedupe_ttl_sec
                self._write_audit(
                    {
                        "ts_utc": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                        "channel": "muse_first_report",
                        "dry_run": True,
                        "fingerprint": fp,
                        "category": cat,
                        "severity": sev,
                        "relation": rel,
                        "headline": hl,
                        "source_url": url,
                        "quant_stress_score": st.stress_score,
                        "pushed": False,
                        "reason": "DRY_RUN_OK",
                    }
                )
                return {
                    "pushed": False,
                    "dry_run": True,
                    "reason": "DRY_RUN_OK",
                    "fingerprint": fp,
                    "quant_baseline": {
                        "effective_level": st.effective_level,
                        "stress_score": st.stress_score,
                        "freeze_new_entries": st.freeze_new_entries,
                    },
                }

            webhook = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
            secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip()
            if not webhook:
                pushed_ok = False
                resp = {"error": "FEISHU_WEBHOOK_URL not configured in Render environment"}
            else:
                resp = send_feishu_structured_card(
                    title=f"📡 Muse 突发首报 · {sev}",
                    template=template,
                    tags=[("MUSE首报", "orange"), (rel, "red" if sev in ("CRITICAL", "HIGH") else "neutral")],
                    headline=f"**⚡ {hl}**",
                    kpis=[
                        (f"{st.stress_score}/100", "定量基线"),
                        (st.effective_level, "当前等级"),
                        ("⛔ 冻结" if st.freeze_new_entries else "✅ 放行", "新开仓"),
                    ],
                    sections=[
                        {"title": "权威声明（事实与指令分离）", "body": f"类别：{cat} ｜ 本条为 **Muse 突发首报（待系统定量确认）**，仓位与冻结指令仍由定量引擎裁决。"},
                    ],
                    buttons=[
                        ("查看一手来源", url, "default"),
                        ("打开网页端终端", DEFAULT_APP_BASE_URL, "primary"),
                    ],
                    secret=secret,
                )
                pushed_ok = bool(resp)

            if pushed_ok:
                self._record_push(ts, channel="muse_first_report", fingerprint=fp)

            self._write_audit(
                {
                    "ts_utc": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                    "channel": "muse_first_report",
                    "dry_run": False,
                    "fingerprint": fp,
                    "category": cat,
                    "severity": sev,
                    "relation": rel,
                    "headline": hl,
                    "source_url": url,
                    "quant_stress_score": st.stress_score,
                    "pushed": pushed_ok,
                }
            )
            return {
                "pushed": pushed_ok,
                "dry_run": False,
                "reason": "SENT" if pushed_ok else str(resp),
                "fingerprint": fp,
                "quant_baseline": {
                    "effective_level": st.effective_level,
                    "stress_score": st.stress_score,
                    "freeze_new_entries": st.freeze_new_entries,
                },
            }

    def get_heartbeat_status(self) -> dict[str, Any]:
        """供 /health 死人开关使用：暴露巡检线程存活状态、上次巡检距今秒数与今日推送计数。"""
        now = time.time()
        with self._lock:
            self._prune_windows(now)
            st = self.state
            alive = bool(self._thread is not None and self._thread.is_alive())
            age_sec = round(now - st.last_check_ts, 1) if st.last_check_ts > 0 else None
            interval = next_patrol_interval_sec(st.effective_level)
            stale = bool(alive and age_sec is not None and age_sec > max(interval * 3, 600))
            return {
                "patrol_alive": alive,
                "patrol_stale": stale,
                "patrol_last_check_age_sec": age_sec,
                "patrol_interval_sec": interval,
                "patrol_effective_level": st.effective_level,
                "patrol_stress_score": st.stress_score,
                "patrol_freeze_new_entries": st.freeze_new_entries,
                "pushes_last_1h": sum(1 for t in st.global_push_ts if (now - t) <= 3600.0),
                "pushes_last_24h": len(st.global_push_ts),
                "feishu_webhook_configured": bool(os.getenv("FEISHU_WEBHOOK_URL", "").strip()),
            }

    def run_once(self) -> dict[str, Any]:
        # 与全站工具共享同一份含 FRED EPU 的单一事实源快照（强制刷新后同步更新全局快照）
        rep = fetch_geopolitical_report(force_refresh=True, include_fred=True)
        return self.evaluate_snapshot(rep, dry_run=False)

    def start_background_patrol(self) -> None:
        """在 Render MCP 进程启动时拉起常驻巡检后台线程（5m/2m/1m 分级，周末不降频）。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()

        def _loop() -> None:
            # 启动后延迟 12 秒避开冷启动端口绑定
            if self._stop_evt.wait(12.0):
                return
            while not self._stop_evt.is_set():
                interval = 300
                try:
                    res = self.run_once()
                    interval = int(res.get("next_interval_sec") or 300)
                    logger.info(
                        "BlackSwanPatrol: level=%s score=%s pushed=%s reason=%s next=%ss",
                        res.get("effective_level"),
                        res.get("stress_score"),
                        res.get("pushed"),
                        res.get("reason"),
                        interval,
                    )
                except Exception as exc:
                    logger.warning("BlackSwanPatrol iteration error: %s", exc)
                    interval = 120
                if self._stop_evt.wait(float(interval)):
                    break

        self._thread = threading.Thread(target=_loop, name="black-swan-patrol", daemon=True)
        self._thread.start()


_GLOBAL_ALERT_ENGINE = RealtimeBlackSwanAlertEngine()


def get_realtime_alert_engine() -> RealtimeBlackSwanAlertEngine:
    return _GLOBAL_ALERT_ENGINE
