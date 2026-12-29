import time
from quant_studio.analytics.directional_signal import DirectionalSignalEngine
from quant_studio.analytics.fundamental_quality import evaluate_fundamental_quality
from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.data.geo_politics import fetch_geopolitical_report
from quant_studio.data.news_events import fetch_news_event_report
from quant_studio.data.watchlist import load_hk_watchlist
from quant_studio.notify.feishu import send_feishu_card
from quant_studio.portfolio.tracker import PaperPortfolioLedger


def main():
    regime = MarketRegimeAnalyzer().evaluate()
    geo = fetch_geopolitical_report()
    final_mult = round(regime.position_multiplier * geo.position_haircut, 2)

    lines: list[str] = [
        "**🌡️ 一、大盘与政治面风控**",
        f"- 市场环境：**{regime.regime_cn}** | VIX: `{regime.vix_level}` | 最终建议仓位系数：**{int(final_mult * 100)}%**",
        f"- 政治/政策面（{geo.risk_level}）：{geo.summary}",
        "",
    ]

    # 二、持仓风控扫描
    ledger = PaperPortfolioLedger()
    snap = ledger.evaluate()
    lines.append(f"**💼 二、持仓风控（总浮盈 {snap.total_unrealized_pnl_pct:+.2f}%）**")
    if snap.alerts:
        for a in snap.alerts:
            lines.append(f"- {a}")
    else:
        lines.append("- 当前所有持仓均在 2×ATR 安全垫上方，无触发止损。")
    lines.append("")

    # 三、核心自选股（多空翻转 + 新闻避雷 + 财报质量）
    watch_targets = list(dict.fromkeys(["NVDA", "TSLA", "0700.HK"] + load_hk_watchlist()[:4]))
    dir_engine = DirectionalSignalEngine()
    veto_count = 0

    lines.append("**⚡ 三、核心自选股多空、舆情避雷与基本面**")
    for tk in watch_targets:
        try:
            d_rep = dir_engine.analyze(tk, interval="1d")
            n_rep = fetch_news_event_report(tk)
            f_rep = evaluate_fundamental_quality(tk)
            veto_tag = " 🚨**【避雷熔断】**" if n_rep.hard_veto else ""
            if n_rep.hard_veto:
                veto_count += 1
            lines.append(
                f"- **{d_rep.ticker}** `{d_rep.last_price}` | {d_rep.action} | {d_rep.flip_status} | "
                f"舆情 `{n_rep.sentiment_score}` | 财报 `{f_rep.grade}`{veto_tag}"
            )
            if n_rep.veto_reasons:
                lines.append(f"  ↳ 避雷详情：{n_rep.veto_reasons[0]}")
            time.sleep(0.25)
        except Exception as exc:
            lines.append(f"- **{tk}**：扫描跳过 ({exc})")

    template = "red" if (veto_count > 0 or snap.alerts or final_mult <= 0.5) else ("orange" if final_mult < 0.85 else "green")
    title = f"Quant Studio 每日量化风控日报（建议仓位 {int(final_mult * 100)}%）"
    resp = send_feishu_card(title=title, markdown_body="\n".join(lines), template=template)
    print("Feishu push response:", resp)


if __name__ == "__main__":
    main()
