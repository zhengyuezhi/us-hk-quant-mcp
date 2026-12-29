from dataclasses import dataclass, field
import math
import numpy as np

from quant_studio.analytics.directional_signal import DirectionalSignalEngine
from quant_studio.analytics.forecaster import FiveDayForecaster
from quant_studio.analytics.fundamental_quality import evaluate_fundamental_quality
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.data.hk_sentiment import load_hk_sentiment
from quant_studio.data.news_events import fetch_news_event_report
from quant_studio.data.sec_edgar import fetch_sec_edgar_profile


@dataclass
class FusedDecisionReport:
    ticker: str
    as_of_time: str
    last_price: float
    fusion_score: float                  # -100 (极强看空) ~ +100 (极强看多)
    conviction_pct: float                # 信号置信度 (0 ~ 100%)
    data_coverage_pct: float             # 有效数据源覆盖率
    conflict_pct: float                  # 跨源信号分歧度 (0 ~ 100%)
    mtf_aligned: bool                    # 日线与盘中周期是否共振
    hard_veto: bool                      # 是否命中避雷熔断
    action: str                          # 最终统一动作指令
    max_position_pct: float              # 经宏观/政治/分歧/覆盖率折算后的建议单票仓位上限
    flip_status: str
    flip_trigger_price: float
    stop_loss: float
    take_profit_2r: float
    dimension_scores: dict[str, float] = field(default_factory=dict)  # 各正交维度 (-100~+100)
    active_weights: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    summary: str = ""


class FusionSignalEngine:
    """正交化分层信号融合引擎：统一解决页面分散、多源噪音放大与信号冲突问题。"""

    def __init__(self):
        self.dir_engine = DirectionalSignalEngine()
        self.forecaster = FiveDayForecaster()

    def evaluate(
        self,
        ticker: str,
        intraday_interval: str = "1h",
        base_single_cap_pct: float = 15.0,
        regime_report=None,
        geo_report=None,
    ) -> FusedDecisionReport:
        sym = normalize_ticker(ticker)
        flags: list[str] = []

        # 0. 宏观与政治面（批量扫描时可由外部传入复用，避免重复请求）
        regime = regime_report or MarketRegimeAnalyzer().evaluate()
        geo = geo_report or fetch_geopolitical_report()
        env_mult = float(regime.position_multiplier) * float(geo.position_haircut)

        # 1. 多周期趋势共振（日线定方向 + 小时/15m 找切入）
        d_daily = self.dir_engine.analyze(sym, interval="1d")
        d_intra = None
        try:
            d_intra = self.dir_engine.analyze(sym, interval=intraday_interval)
        except Exception:
            flags.append(f"盘中 {intraday_interval} 数据缺失，仅依赖日线结构")

        if d_intra is not None:
            mtf_raw = 0.65 * (d_daily.direction_score / 100.0) + 0.35 * (d_intra.direction_score / 100.0)
            mtf_aligned = not (abs(d_daily.direction_score) >= 25 and abs(d_intra.direction_score) >= 25 and (d_daily.direction_score * d_intra.direction_score < 0))
            if not mtf_aligned:
                mtf_raw *= 0.55
                flags.append(f"大小周期冲突（日线 {d_daily.direction_score:+.0f} vs {intraday_interval} {d_intra.direction_score:+.0f}），已自动降权防假突破")
        else:
            mtf_raw = d_daily.direction_score / 100.0
            mtf_aligned = True

        # 2. 其余 4 大正交维度按需加载，失败则动态重归一化（不拖垮整体评分）
        dim_norm: dict[str, float] = {"趋势与多周期": float(np.clip(mtf_raw, -1.0, 1.0))}
        base_weights: dict[str, float] = {"趋势与多周期": 0.40}
        available_sources = 1
        total_possible_sources = 5 if sym.endswith(".HK") else 4

        # 2a. 5 日概率预测（严格按样本外可靠性 reliability_weight 动态赋权）
        try:
            fc = self.forecaster.forecast(sym, period="2y")
            available_sources += 1
            fc_sig = float(np.clip((fc.prob_up_5d_pct - 50.0) / 30.0, -1.0, 1.0))
            dim_norm["5日概率漂移"] = fc_sig
            dyn_w = 0.22 * fc.reliability_weight
            base_weights["5日概率漂移"] = dyn_w
            if fc.reliability_weight <= 0.05:
                flags.append(f"5日预测样本外校准较弱（胜率 {fc.oos_directional_accuracy_pct}% / Brier {fc.brier_score}），融合权重已自动压至 0")
        except Exception:
            flags.append("5日预测跳过（历史样本不足或拉取异常）")

        # 2b. 基本面质量分
        company_name = None
        if not sym.endswith(".HK"):
            try:
                sec = fetch_sec_edgar_profile(sym)
                company_name = sec.company_name if sec else None
            except Exception:
                pass
        try:
            fq = evaluate_fundamental_quality(sym)
            available_sources += 1
            dim_norm["基本面质量"] = float(np.clip((fq.quality_score - 50.0) / 35.0, -1.0, 1.0))
            base_weights["基本面质量"] = 0.20
            for rf in fq.red_flags[:2]:
                flags.append(f"基本面警示：{rf}")
        except Exception:
            pass

        # 2c. 新闻舆情与避雷
        hard_veto = False
        try:
            nw = fetch_news_event_report(sym, company_name=company_name)
            available_sources += 1
            dim_norm["新闻舆情"] = float(np.clip((nw.sentiment_score - 50.0) / 35.0, -1.0, 1.0))
            base_weights["新闻舆情"] = 0.12
            if nw.hard_veto:
                hard_veto = True
                for vr in nw.veto_reasons[:2]:
                    flags.insert(0, f"避雷熔断：{vr}")
        except Exception:
            pass

        # 2d. 港股筹码（南向增减 + 估算沽空占比）
        if sym.endswith(".HK"):
            hk = load_hk_sentiment(sym)
            if hk and (hk.southbound_5d_chg_pct is not None or hk.short_sell_shares is not None):
                available_sources += 1
                chip_parts = []
                if hk.southbound_5d_chg_pct is not None:
                    chip_parts.append(math.tanh(hk.southbound_5d_chg_pct / 0.25))
                if hk.short_sell_shares is not None and not d_daily.df.empty:
                    last_vol = float(d_daily.df["Volume"].iloc[-1])
                    if last_vol > 0:
                        est_sr = (hk.short_sell_shares / last_vol) * 100.0
                        if 0 < est_sr <= 85.0:
                            # 估算沽空占比超过 20% 偏压制，低于 10% 偏中性/温和
                            chip_parts.append(float(np.clip((15.0 - est_sr) / 20.0, -1.0, 1.0)))
                if chip_parts:
                    dim_norm["港股筹码"] = float(np.mean(chip_parts))
                    base_weights["港股筹码"] = 0.15

        # 3. 缺源动态重归一化 + 跨源分歧惩罚
        w_sum = sum(base_weights.values())
        norm_weights = {k: (v / w_sum if w_sum > 0 else 0.0) for k, v in base_weights.items()}

        raw_mean = sum(norm_weights[k] * dim_norm[k] for k in norm_weights)
        variance = sum(norm_weights[k] * ((dim_norm[k] - raw_mean) ** 2) for k in norm_weights)
        disagreement = math.sqrt(max(0.0, variance))
        conflict_pct = round(min(100.0, disagreement * 125.0), 1)

        # 分歧越大，融合得分越向 0 收缩，避免“多空打架时给重仓建议”
        conflict_damping = 1.0 - 0.45 * min(1.0, disagreement)
        fused_score = round(float(np.clip(raw_mean * conflict_damping * 100.0, -100.0, 100.0)), 1)

        coverage_pct = round(available_sources / total_possible_sources * 100.0, 1)
        conviction = round(
            min(100.0, max(0.0, abs(fused_score) * (0.55 + 0.45 * (coverage_pct / 100.0)) * (1.0 - 0.3 * (conflict_pct / 100.0)))),
            1,
        )

        # 4. 最终行动与仓位上限
        if hard_veto:
            action = "🚨 避雷熔断（暂缓做多）"
            max_pos = 0.0
        else:
            if fused_score >= 42 and mtf_aligned:
                action = "🟢 高共振做多"
            elif fused_score >= 20:
                action = "🟩 偏多轻仓"
            elif fused_score <= -42 and mtf_aligned:
                action = "🔴 高共振做空/对冲"
            elif fused_score <= -20:
                action = "🟧 偏空减仓"
            else:
                action = "⚪ 观望/区间策略"

            cov_factor = 0.65 + 0.35 * (coverage_pct / 100.0)
            conv_factor = min(1.0, max(0.35, conviction / 55.0))
            max_pos = round(base_single_cap_pct * env_mult * cov_factor * conv_factor, 1) if abs(fused_score) >= 20 else 0.0

        summary = (
            f"融合分 {fused_score:+.1f}（置信 {conviction}% / 分歧 {conflict_pct}% / 数据覆盖 {coverage_pct}%）"
            f"｜建议：{action}｜单票上限：{max_pos}%｜翻转位：{d_daily.flip_trigger_price}"
        )

        return FusedDecisionReport(
            ticker=sym,
            as_of_time=d_intra.as_of_time if d_intra else d_daily.as_of_time,
            last_price=d_intra.last_price if d_intra else d_daily.last_price,
            fusion_score=fused_score,
            conviction_pct=conviction,
            data_coverage_pct=coverage_pct,
            conflict_pct=conflict_pct,
            mtf_aligned=mtf_aligned,
            hard_veto=hard_veto,
            action=action,
            max_position_pct=max_pos,
            flip_status=d_daily.flip_status,
            flip_trigger_price=d_daily.flip_trigger_price,
            stop_loss=d_daily.stop_loss,
            take_profit_2r=d_daily.take_profit_2r,
            dimension_scores={k: round(v * 100.0, 1) for k, v in dim_norm.items()},
            active_weights={k: round(v * 100.0, 1) for k, v in norm_weights.items()},
            flags=flags,
            summary=summary,
        )
