from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

_FUSION_ENGINE_REV = 3

from quant_studio.analytics.directional_signal import DirectionalReport, DirectionalSignalEngine
from quant_studio.analytics.forecaster import FiveDayForecaster
from quant_studio.analytics.fundamental_quality import evaluate_fundamental_quality
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.data.hk_sentiment import load_hk_sentiment
from quant_studio.data.news_events import fetch_news_event_report
from quant_studio.data.sec_edgar import fetch_sec_edgar_profile

try:
    from quant_studio.data.cn_free_feeds import fetch_jin10_macro_flash
except Exception:
    fetch_jin10_macro_flash = None  # type: ignore

logger = logging.getLogger(__name__)

_FALLBACK_WEIGHTS: dict[str, float] = {
    "趋势与多周期": 0.40,
    "5日概率漂移": 0.22,
    "基本面质量": 0.20,
    "新闻舆情": 0.12,
    "港股筹码": 0.15,
}
_DEFAULT_CALIBRATED_PATH = Path("data/calibrated_weights.json")

# 金十宏观快讯风控缓存（5 分钟 TTL，避免批量扫描重复请求）
_JIN10_RISK_CACHE: tuple[float, float, str | None] = (0.0, 1.0, None)
_JIN10_RISK_KEYWORDS = (
    "熔断", "战争", "空袭", "导弹", "制裁", "关税升级", "加征关税",
    "大幅加息", "衰退", "违约", "流动性危机", "银行倒闭", "崩盘", "停摆",
)
_JIN10_CALM_KEYWORDS = ("降息", "降准", "停火", "协议达成", "刺激计划", "宽松")


def _evaluate_jin10_macro_risk() -> tuple[float, str | None]:
    """第三梯队：将金十宏观快讯纳入风控仓位折减（返回 haircut 0.75~1.0 与提示文案）。"""
    global _JIN10_RISK_CACHE
    now = time.time()
    if (now - _JIN10_RISK_CACHE[0]) <= 300.0:
        return _JIN10_RISK_CACHE[1], _JIN10_RISK_CACHE[2]

    if fetch_jin10_macro_flash is None:
        return 1.0, None

    try:
        items = fetch_jin10_macro_flash(limit=12) or []
        risk_hits = 0
        calm_hits = 0
        sample_hit = ""
        for it in items:
            if isinstance(it, dict):
                txt = f"{it.get('title', '')} {it.get('content', '')}"
            else:
                txt = str(getattr(it, "content", None) or getattr(it, "title", None) or it)
            if any(k in txt for k in _JIN10_RISK_KEYWORDS):
                risk_hits += 1
                if not sample_hit:
                    sample_hit = txt.strip()[:42]
            if any(k in txt for k in _JIN10_CALM_KEYWORDS):
                calm_hits += 1

        net_risk = max(0, risk_hits - (calm_hits // 2))
        if net_risk >= 3:
            haircut = 0.75
            note = f"📰 金十宏观快讯预警：近期出现 {risk_hits} 条高危宏观风险（如“{sample_hit}...”），仓位上限已折减至 75%"
        elif net_risk >= 1:
            haircut = 0.88
            note = f"📰 金十宏观快讯提示：监测到 {risk_hits} 条偏空宏观事件（如“{sample_hit}...”），仓位上限温和折减至 88%"
        else:
            haircut = 1.0
            note = None

        _JIN10_RISK_CACHE = (now, haircut, note)
        return haircut, note
    except Exception as exc:
        logger.debug("Jin10 macro risk scoring skipped: %s", exc)
        return 1.0, None


def _get_calibrated_base_weights() -> tuple[dict[str, float], bool]:
    """延迟读取实盘校准权重，彻底规避与 signal_audit.py 的循环导入。"""
    try:
        from quant_studio.analytics.signal_audit import CALIBRATED_WEIGHTS_PATH, load_calibrated_weights

        is_calibrated = CALIBRATED_WEIGHTS_PATH.exists()
        return load_calibrated_weights(), is_calibrated
    except Exception as exc:
        logger.warning("Fallback to default fusion weights: %s", exc)
        return dict(_FALLBACK_WEIGHTS), False


def _load_forecaster_calibration() -> dict[str, Any]:
    """读取大样本 OOS 审计写回的 5 日预测校准配置。"""
    path = _DEFAULT_CALIBRATED_PATH
    try:
        from quant_studio.analytics.signal_audit import CALIBRATED_WEIGHTS_PATH

        path = CALIBRATED_WEIGHTS_PATH
    except Exception:
        pass

    if not path.exists():
        return {"enable_in_fusion": True, "brier_zero_weight_cutoff": 0.245}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        fc = raw.get("forecaster_calibration") or {}
        return {
            "enable_in_fusion": bool(fc.get("enable_in_fusion", True)),
            "brier_zero_weight_cutoff": float(fc.get("brier_zero_weight_cutoff", 0.245)),
        }
    except Exception:
        return {"enable_in_fusion": True, "brier_zero_weight_cutoff": 0.245}


@dataclass
class FusedDecisionReport:
    ticker: str
    as_of_time: str
    last_price: float
    fusion_score: float                  # -100 ~ +100
    conviction_pct: float                # 综合置信度 0 ~ 100%
    conflict_pct: float                  # 跨源分歧度 0 ~ 100%
    data_coverage_pct: float             # 有效数据源权重覆盖率 0 ~ 100%
    mtf_aligned: bool                    # 日线与盘中周期是否共振
    hard_veto: bool                      # 是否触发重大事件避雷熔断
    action: str
    max_position_pct: float              # 结合宏观、金十快讯、置信度与避雷后的单票仓位上限 (%)
    flip_status: str
    flip_trigger_price: float
    stop_loss: float
    take_profit_2r: float
    dimension_scores: dict[str, float] = field(default_factory=dict)
    active_weights: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    summary: str = ""


class FusionSignalEngine:
    """美港股多源正交融合引擎：自动加载 OOS 治理开关与金十宏观快讯风控折减。"""

    def __init__(self) -> None:
        self.dir_engine = DirectionalSignalEngine()
        self.forecaster = FiveDayForecaster()

    def _score_hk_chip(self, hk_rep) -> float | None:
        if hk_rep is None:
            return None
        preset = getattr(hk_rep, "sentiment_score", None)
        if isinstance(preset, (int, float)) and np.isfinite(preset):
            return round(float(np.clip(preset, -100.0, 100.0)), 1)

        score = 0.0
        has_signal = False
        sb_5d = getattr(hk_rep, "southbound_5d_chg_pct", None)
        if isinstance(sb_5d, (int, float)) and np.isfinite(sb_5d):
            score += float(np.clip(sb_5d * 80.0, -70.0, 70.0))
            has_signal = True

        short_m = getattr(hk_rep, "short_sell_turnover_hkd_m", None)
        if isinstance(short_m, (int, float)) and np.isfinite(short_m) and short_m > 0:
            if short_m >= 800.0:
                score -= 25.0
            elif short_m >= 300.0:
                score -= 12.0
            has_signal = True

        return round(float(np.clip(score, -100.0, 100.0)), 1) if has_signal else None

    def evaluate(
        self,
        ticker: str,
        intraday_interval: str = "1h",
        base_single_cap_pct: float = 15.0,
        regime_report=None,
        geo_report=None,
    ) -> FusedDecisionReport:
        sym = normalize_ticker(ticker)
        is_hk = sym.endswith(".HK")
        cal_w, using_calibrated = _get_calibrated_base_weights()
        fc_cal = _load_forecaster_calibration()
        fc_enabled = bool(fc_cal.get("enable_in_fusion", True))
        brier_cutoff = float(fc_cal.get("brier_zero_weight_cutoff", 0.245))

        flags: list[str] = []
        if using_calibrated:
            flags.append("🎯 已加载实盘校准与 OOS 治理配置")

        # 0. 宏观、地缘与金十快讯风控折减
        regime = regime_report if regime_report is not None else MarketRegimeAnalyzer().evaluate()
        geo = geo_report if geo_report is not None else fetch_geopolitical_report()
        jin10_haircut, jin10_note = _evaluate_jin10_macro_risk()
        if jin10_note:
            flags.append(jin10_note)

        # 1. 维度一：多周期趋势共振（日线 + 盘中，带降级容错）
        daily_rep: DirectionalReport | None = None
        daily_fallback_used = False
        try:
            daily_rep = self.dir_engine.analyze(sym, interval="1d")
        except Exception as exc:
            logger.warning("Daily 1d unavailable for %s, trying intraday fallback: %s", sym, exc)
            for fb_iv in ([intraday_interval, "1h", "30m"] if intraday_interval != "1d" else ["1h", "30m"]):
                try:
                    daily_rep = self.dir_engine.analyze(sym, interval=fb_iv)
                    daily_fallback_used = True
                    flags.append(f"日线 1d 数据不足，已降级使用 {fb_iv} 作为基准趋势腿")
                    break
                except Exception:
                    continue
            if daily_rep is None:
                raise ValueError(f"{sym} 在 1d 及备选周期下均无足够有效 K 线，无法完成融合评估。") from exc

        exec_rep = daily_rep
        mtf_aligned = True

        if intraday_interval != "1d":
            try:
                intra_rep = self.dir_engine.analyze(sym, interval=intraday_interval)
                exec_rep = intra_rep
                if daily_fallback_used:
                    mtf_aligned = True
                    trend_score = intra_rep.direction_score
                else:
                    same_sign = (daily_rep.direction_score * intra_rep.direction_score) >= 0
                    mtf_aligned = bool(same_sign)
                    trend_score = 0.60 * daily_rep.direction_score + 0.40 * intra_rep.direction_score
                    if not mtf_aligned:
                        trend_score *= 0.72
                        flags.append(
                            f"大小周期分歧：日线({daily_rep.direction_score:+.0f}) vs {intraday_interval}({intra_rep.direction_score:+.0f})，趋势分已折减"
                        )
            except Exception as exc:
                logger.warning("Intraday %s unavailable for %s, fallback to 1d: %s", intraday_interval, sym, exc)
                trend_score = daily_rep.direction_score
        else:
            trend_score = daily_rep.direction_score

        w_trend_base = float(cal_w.get("趋势与多周期", 0.40))
        w_fc_base = float(cal_w.get("5日概率漂移", 0.22))

        if not fc_enabled:
            w_trend_eff = w_trend_base + w_fc_base * 0.65
            w_fc_possible = 0.0
            flags.append("🎯 依据大样本 OOS 审计，5日概率预测已自动降权至 0，权重已倾斜至趋势维度")
        else:
            w_trend_eff = w_trend_base
            w_fc_possible = w_fc_base

        dim_scores: dict[str, float] = {"趋势与多周期": round(float(np.clip(trend_score, -100.0, 100.0)), 1)}
        raw_weights: dict[str, float] = {"趋势与多周期": w_trend_eff}

        # 2. 维度二：5 日概率漂移
        try:
            fc_rep = self.forecaster.forecast(sym, period="2y")
            fc_score = float(np.clip((fc_rep.prob_up_5d_pct - 50.0) * 2.0, -100.0, 100.0))
            rel_w = max(0.0, min(1.0, float(getattr(fc_rep, "reliability_weight", 1.0))))
            brier_val = float(getattr(fc_rep, "brier_score", 0.25))
            dim_scores["5日概率漂移"] = round(fc_score, 1)

            if not fc_enabled:
                raw_weights["5日概率漂移"] = 0.0
            elif rel_w > 0.05 and brier_val < brier_cutoff:
                # P1: 平滑 Brier 衰减（0.20 以下满权，0.20~0.25 线性衰减至 0，消除 0.25 悬崖开关抖动）
                brier_smooth = max(0.0, min(1.0, (brier_cutoff - brier_val) / 0.05))
                raw_weights["5日概率漂移"] = w_fc_base * rel_w * brier_smooth
            else:
                raw_weights["5日概率漂移"] = 0.0
                flags.append(f"5日模型样本外校准偏弱 (Brier={brier_val:.3f} ≥ {brier_cutoff:.3f})，已自动降权至 0")
        except Exception as exc:
            logger.info("5d forecaster skipped for %s: %s", sym, exc)

        # 3. 维度三：基本面质量
        w_fq_base = float(cal_w.get("基本面质量", 0.20))
        try:
            fq_rep = evaluate_fundamental_quality(sym)
            fq_score = float(np.clip((float(fq_rep.quality_score) - 50.0) * 2.0, -100.0, 100.0))
            dim_scores["基本面质量"] = round(fq_score, 1)
            raw_weights["基本面质量"] = w_fq_base
            if fq_rep.red_flags:
                flags.append(f"财报提示：{fq_rep.red_flags[0]}")
        except Exception as exc:
            logger.info("Fundamental quality skipped for %s: %s", sym, exc)

        # 4. 维度四：防误报新闻舆情与 P1 避雷熔断
        w_nw_base = float(cal_w.get("新闻舆情", 0.12))
        hard_veto = False
        veto_reasons: list[str] = []
        try:
            comp_name = None
            if not is_hk:
                try:
                    sec_p = fetch_sec_edgar_profile(sym)
                    comp_name = sec_p.company_name if sec_p else None
                except Exception:
                    pass
            nw_rep = fetch_news_event_report(sym, company_name=comp_name)
            veto_reasons = list(getattr(nw_rep, "veto_reasons", []) or [])
            hard_veto = bool(getattr(nw_rep, "hard_veto", False) or veto_reasons)
            matched_cnt = int(getattr(nw_rep, "matched_count", 0) or 0)
            # v5.5.1 修正量纲与无信息权重稀释：sentiment_score 为 0~100（50 中性），中心化映射到 -100~+100；
            # 若无新闻或匹配到的例行新闻无任何方向性信号(|score|<0.5且无VETO)，剔除其活跃权重并重归一化，避免用 0.0 稀释融合分
            nw_score = float(np.clip((float(nw_rep.sentiment_score) - 50.0) * 2.0, -100.0, 100.0))
            if hard_veto or (matched_cnt > 0 and abs(nw_score) >= 0.5):
                dim_scores["新闻舆情"] = round(nw_score, 1)
                raw_weights["新闻舆情"] = w_nw_base
        except Exception as exc:
            logger.info("News event skipped for %s: %s", sym, exc)

        # 5. 维度五：港股专属筹码面
        w_hk_base = float(cal_w.get("港股筹码", 0.15)) if is_hk else 0.0
        if is_hk:
            try:
                hk_rep = load_hk_sentiment(sym)
                hk_score = self._score_hk_chip(hk_rep)
                if hk_score is not None:
                    dim_scores["港股筹码"] = hk_score
                    raw_weights["港股筹码"] = w_hk_base
            except Exception as exc:
                logger.info("HK sentiment skipped for %s: %s", sym, exc)

        # ==================== 缺源重归一化 + 逐股细粒度覆盖率 + 跨源分歧度惩罚 ====================
        possible_w = w_trend_eff + w_fc_possible + w_fq_base + w_nw_base + (w_hk_base if is_hk else 0.0)
        active_sum = sum(w for w in raw_weights.values() if w > 0)

        # 逐股真实数据丰富度系数（消除按市场分组 76.6%/66.1% 模板化）
        dim_richness: dict[str, float] = {}
        _n_bars = len(exec_rep.df) if getattr(exec_rep, "df", None) is not None else 0
        dim_richness["趋势与多周期"] = min(1.0, max(0.55, _n_bars / 80.0))
        if "5日概率漂移" in raw_weights and raw_weights["5日概率漂移"] > 0:
            dim_richness["5日概率漂移"] = min(1.0, 0.55 + 0.45 * float(locals().get("rel_w", 0.5)))
        if "基本面质量" in raw_weights and raw_weights["基本面质量"] > 0:
            _fq_obj = locals().get("fq_rep")
            _fq_attrs = (
                "pe_ratio", "pb_ratio", "roe_pct", "revenue_growth_pct",
                "profit_margin_pct", "debt_to_equity", "free_cash_flow", "gross_margin_pct",
                "market_cap", "dividend_yield_pct",
            )
            _fq_vals = [getattr(_fq_obj, a, None) for a in _fq_attrs] if _fq_obj is not None else []
            _filled = sum(1 for v in _fq_vals if v is not None)
            if _filled > 0:
                dim_richness["基本面质量"] = min(1.0, max(0.35, _filled / len(_fq_attrs)))
            else:
                _fq_q = float(getattr(_fq_obj, "quality_score", 50.0) or 50.0)
                dim_richness["基本面质量"] = round(min(0.85, max(0.40, 0.45 + abs(_fq_q - 50.0) / 120.0)), 3)
        if "新闻舆情" in raw_weights and raw_weights["新闻舆情"] > 0:
            _mc = int(locals().get("matched_cnt", 0) or 0)
            dim_richness["新闻舆情"] = min(1.0, 0.35 + 0.065 * min(_mc, 10))
        if "港股筹码" in raw_weights and raw_weights["港股筹码"] > 0:
            _hk_obj = locals().get("hk_rep")
            _hk_fields = [
                getattr(_hk_obj, "short_sell_ratio_pct", None),
                getattr(_hk_obj, "southbound_hold_pct", None),
                getattr(_hk_obj, "southbound_net_5d_pct", None),
            ] if _hk_obj is not None else []
            _hk_filled = sum(1 for v in _hk_fields if v is not None)
            dim_richness["港股筹码"] = min(1.0, max(0.45, (_hk_filled / max(len(_hk_fields), 1))))

        granular_active = sum(w * dim_richness.get(k, 0.85) for k, w in raw_weights.items() if w > 0)
        data_coverage_pct = round(min(100.0, (granular_active / max(possible_w, 1e-6)) * 100.0), 1)

        if active_sum <= 1e-9:
            norm_w = {"趋势与多周期": 1.0}
        else:
            norm_w = {k: (w / active_sum) for k, w in raw_weights.items() if w > 0}

        active_weights_pct = {k: round(norm_w.get(k, 0.0) * 100.0, 1) for k in dim_scores.keys()}
        raw_fusion = sum(dim_scores[k] * norm_w.get(k, 0.0) for k in dim_scores.keys())

        weighted_var = sum(norm_w.get(k, 0.0) * ((dim_scores[k] - raw_fusion) ** 2) for k in dim_scores.keys())
        weighted_std = math.sqrt(max(0.0, weighted_var))
        raw_std_conflict_pct = round(min(100.0, (weighted_std / 80.0) * 100.0), 1)

        # Scheme B+ 方向冲突分歧度：区分「正负反向打架」与「同向幅度差」，避免 AAPL 全正蓝筹被误杀
        w_pos = sum(norm_w.get(k, 0.0) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v > 0)
        w_neg = sum(norm_w.get(k, 0.0) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v < 0)
        if w_pos > 0 and w_neg > 0:
            pos_mag = sum(norm_w.get(k, 0.0) * v for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v > 0) / w_pos
            neg_mag = sum(norm_w.get(k, 0.0) * abs(v) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v < 0) / w_neg
            intensity = min(1.0, min(pos_mag, neg_mag) / 45.0)
            sign_conflict_pct = 2.0 * min(w_pos, w_neg) * intensity * 100.0
            # 同侧内部轻微离散度仅计 0.25× 权重
            pos_var = sum(norm_w.get(k, 0.0) * ((v - pos_mag) ** 2) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v > 0)
            neg_var = sum(norm_w.get(k, 0.0) * ((abs(v) - neg_mag) ** 2) for k, v in dim_scores.items() if norm_w.get(k, 0.0) > 0 and v < 0)
            within_std_pct = min(100.0, (math.sqrt(max(0.0, pos_var + neg_var)) / 80.0) * 100.0)
            conflict_pct = round(min(100.0, sign_conflict_pct + 0.25 * within_std_pct), 1)
        else:
            # 全部同向（如 AAPL +11/+90/+48）：无方向打架，仅保留 0.25× 幅度离散度
            conflict_pct = round(min(100.0, 0.25 * raw_std_conflict_pct), 1)

        # 高分歧强衰减（下限 0.35：分歧 100% 时仅保留 35% 信号，避免高分歧虚高）
        conflict_damping = max(0.35, 1.0 - 0.65 * (conflict_pct / 100.0))
        fusion_score = round(float(np.clip(raw_fusion * conflict_damping, -100.0, 100.0)), 1)

        if conflict_pct >= 45.0:
            flags.append(f"跨源方向分歧偏大 ({conflict_pct}%，旧标准差口径 {raw_std_conflict_pct}%)，已触发方向强度衰减与仓位折减")

        conviction = (
            0.40 * data_coverage_pct
            + 0.35 * (100.0 - conflict_pct)
            + 0.25 * min(100.0, abs(fusion_score) * 1.4)
        )
        if not mtf_aligned:
            conviction *= 0.85
        conviction_pct = round(float(np.clip(conviction, 10.0, 98.0)), 1)

        macro_mult = max(
            0.25,
            min(1.0, float(regime.position_multiplier) * float(geo.position_haircut) * jin10_haircut),
        )

        # ==================== 避雷熔断与最终行动指令 ====================
        if hard_veto:
            # 单调保序映射：raw_score ∈ [-100, +100] -> 严守 [-98, -50] 且按 veto 条数递减，彻底杜绝平顶压平
            veto_base = -72.0 + 0.20 * float(fusion_score) - 3.5 * min(max(len(veto_reasons) - 1, 0), 4)
            fusion_score = round(float(np.clip(veto_base, -98.0, -50.0)), 1)
            action = "🚫 避雷熔断 (VETO)"
            max_pos_pct = 0.0
            for vr in reversed(veto_reasons[:2]):
                flags.insert(0, f"🚨 避雷熔断：{vr}")
            summary = f"触发重大负面事件避雷熔断，建议仓位强制归零（参考止损 {exec_rep.stop_loss}）。"
        else:
            if fusion_score >= 45.0:
                action = "🟢 强共振多头 (Strong Long)"
            elif fusion_score >= 20.0:
                action = "🟩 黄金多头 (Golden Long)"
            elif fusion_score <= -42.0:
                action = "🔴 强共振防御/对冲 (Strong Short)"
            elif fusion_score <= -20.0:
                action = "🟧 偏空减仓 (Mild Short)"
            else:
                action = "⚪ 震荡观望 (Neutral)"

            if fusion_score >= 20.0:
                strength = min(1.0, max(0.40, fusion_score / 55.0))
                raw_cap = base_single_cap_pct * macro_mult * (conviction_pct / 100.0) * strength
                max_pos_pct = round(float(np.clip(raw_cap, 1.0, base_single_cap_pct)), 1)
            else:
                max_pos_pct = 0.0

            # v5.5.2 黑天鹅硬规则同步至融合引擎（MCP + Streamlit UI 全链路生效）：
            # 1) 任何单股（含观望票）都在 flags 顶部显式标注冻结状态，杜绝全站扫描误读；
            # 2) 若原本可买 (max_pos_pct > 0)，强制归零仓位并切换 action 为 FREEZE。
            if getattr(geo, "freeze_new_entries", False):
                flags.insert(
                    0,
                    f"⛔ 黑天鹅/休市未定价风控触发（压力 {getattr(geo, 'stress_score', 60)}/100 · {getattr(geo, 'session_state', '')}）：全市场已冻结新开仓",
                )
                if max_pos_pct > 0:
                    max_pos_pct = 0.0
                    action = "⛔ 黑天鹅冻结新开仓 (FREEZE)"

            summary = (
                f"融合总分 {fusion_score:+.1f}（置信 {conviction_pct}% / 分歧 {conflict_pct}% / 覆盖 {data_coverage_pct}%），"
                f"宏观×快讯上限 {int(macro_mult * 100)}%，建议单票上限 {max_pos_pct}%，{exec_rep.flip_status}。"
            )

        # 统一多头保护性止损语义：spot 场景下 stop_loss 必须严格低于现价（空头翻转阻力保留在 flip_trigger_price）
        long_stop_loss = float(exec_rep.stop_loss)
        if long_stop_loss >= float(exec_rep.last_price) and float(exec_rep.last_price) > 0:
            _atr_v = float(getattr(exec_rep, "atr14", 0.0) or 0.0)
            _fallback_sl = (
                float(exec_rep.last_price) - 2.0 * _atr_v
                if _atr_v > 0
                else float(exec_rep.last_price) * 0.94
            )
            long_stop_loss = round(max(0.01, _fallback_sl), 2)

        return FusedDecisionReport(
            ticker=sym,
            as_of_time=exec_rep.as_of_time,
            last_price=exec_rep.last_price,
            fusion_score=fusion_score,
            conviction_pct=conviction_pct,
            conflict_pct=conflict_pct,
            data_coverage_pct=data_coverage_pct,
            mtf_aligned=mtf_aligned,
            hard_veto=hard_veto,
            action=action,
            max_position_pct=max_pos_pct,
            flip_status=exec_rep.flip_status,
            flip_trigger_price=exec_rep.flip_trigger_price,
            stop_loss=long_stop_loss,
            take_profit_2r=exec_rep.take_profit_2r,
            dimension_scores=dim_scores,
            active_weights=active_weights_pct,
            flags=flags,
            summary=summary,
        )
