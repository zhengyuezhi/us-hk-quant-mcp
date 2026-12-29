import time

from quant_studio.analytics.fusion_engine import FusionSignalEngine
from quant_studio.analytics.hmm_regime import GaussianHMMRegime
from quant_studio.analytics.signal_audit import append_signal_records, calibrate_dimension_weights
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.data.watchlist import load_hk_watchlist
from quant_studio.notify.feishu import send_feishu_card
from quant_studio.portfolio.tracker import PaperPortfolioLedger


def main():
    regime = MarketRegimeAnalyzer().evaluate()
    geo = fetch_geopolitical_report()

    hmm_notes: list[str] = []
    hmm_mults: list[float] = []
    try:
        hmm_engine = GaussianHMMRegime()
        for idx_sym, label in [("SPY", "美股SPY"), ("^HSI", "港股HSI")]:
            h_res = hmm_engine.fit_predict(idx_sym, period="3y", causal_mode="expanding")
            hmm_mults.append(h_res.position_multiplier)
            hmm_notes.append(f"{label}:{h_res.current_state}({int(h_res.position_multiplier * 100)}%)")
    except Exception:
        pass

    hmm_avg = (sum(hmm_mults) / len(hmm_mults)) if hmm_mults else regime.position_multiplier
    final_mult = round(
        max(0.25, min(1.0, (0.55 * regime.position_multiplier + 0.45 * hmm_avg) * geo.position_haircut)),
        2,
    )

    lines: list[str] = [
        "**🌡️ 一、宏观、无前视 HMM 与政治面风控**",
        f"- 融合总仓位上限：**{int(final_mult * 100)}%**（规则 `{regime.regime_cn}` | VIX `{regime.vix_level}`）",
        f"- HMM 状态：{' ｜ '.join(hmm_notes) if hmm_notes else '暂不可用'}",
        f"- 政策/地缘面（`{geo.risk_level}`）：{geo.summary}",
        "",
    ]

    # 二、持仓 2×ATR 止损扫描
    ledger = PaperPortfolioLedger()
    snap = ledger.evaluate()
    lines.append(f"**💼 二、持仓风控（总浮盈 {snap.total_unrealized_pnl_pct:+.2f}%）**")
    if snap.alerts:
        for a in snap.alerts:
            lines.append(f"- {a}")
    else:
        lines.append("- 当前所有持仓均位于 2×ATR 安全垫上方，无触发止损。")
    lines.append("")

    # 三、核心自选股融合决策雷达
    watch_targets = list(dict.fromkeys(["NVDA", "TSLA", "0700.HK"] + load_hk_watchlist()[:4]))
    fusion = FusionSignalEngine()
    veto_count = 0

    lines.append("**⚡ 三、核心自选股正交融合信号（按融合分排序）**")
    reports = []
    for tk in watch_targets:
        try:
            rep = fusion.evaluate(
                tk,
                intraday_interval="1d",
                base_single_cap_pct=15.0,
                regime_report=regime,
                geo_report=geo,
            )
            reports.append(rep)
            if rep.hard_veto:
                veto_count += 1
            time.sleep(0.2)
        except Exception as exc:
            lines.append(f"- **{tk}**：扫描跳过 ({exc})")

    for r in sorted(reports, key=lambda x: x.fusion_score, reverse=True):
        veto_tag = " 🚨**【避雷熔断】**" if r.hard_veto else ""
        lines.append(
            f"- **{r.ticker}** `{r.last_price}` | 融合 **`{r.fusion_score:+.1f}`** (置信 `{r.conviction_pct}%` / 分歧 `{r.conflict_pct}%`) | "
            f"{r.action} | 上限 `{r.max_position_pct}%` | 翻转位 `{r.flip_trigger_price}`{veto_tag}"
        )
        if r.hard_veto and r.flags:
            lines.append(f"  ↳ {r.flags[0]}")

    # 四、自动落盘信号台账并执行 T+5 RankIC 权重自适应校准
    try:
        added_cnt = append_signal_records(reports)
        cal_payload = calibrate_dimension_weights(save=True)
        matured_total = int(cal_payload.get("matured_total", 0))
        lines.extend(
            [
                "",
                f"**📜 四、实盘审计与权重校准**：今日新入库 `{added_cnt}` 条信号，累计已满 5 日可验样本 `{matured_total}` 条。",
            ]
        )
    except Exception as exc:
        print("Signal audit/calibration warning:", exc)

    template = "red" if (veto_count > 0 or snap.alerts or final_mult <= 0.5) else ("orange" if final_mult < 0.80 else "green")
    title = f"Quant Studio 融合风控日报（建议总仓位 {int(final_mult * 100)}%）"
    resp = send_feishu_card(title=title, markdown_body="\n".join(lines), template=template)
    print("Feishu push response:", resp)


if __name__ == "__main__":
    main()
