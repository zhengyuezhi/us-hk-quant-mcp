import json
import os
import urllib.request

from quant_studio.analyzer.regime import MarketRegimeAnalyzer
from quant_studio.data.cache import MarketDataService
from quant_studio.engine.backtester import BacktestEngine
from quant_studio.recommender.engine import RiskProfile, StockRecommender
from quant_studio.screener.universe import UniverseManager
from quant_studio.strategies import StrategyRegistry


def build_daily_markdown() -> str:
    data_svc = MarketDataService()
    regime = MarketRegimeAnalyzer(data_svc).evaluate()

    watchlist = [
        x.strip()
        for x in os.environ.get("WATCHLIST", "NVDA,AAPL,0700.HK,06166.HK").split(",")
        if x.strip()
    ]
    bt = BacktestEngine()
    strat = StrategyRegistry.create("ma_cross", {"fast_ma": 20, "slow_ma": 60})

    lines = [
        "【Quant Studio 盘后量化日报】",
        f"宏观温度：{regime.regime_cn}（VIX={regime.vix_level}，建议仓位系数 {int(regime.position_multiplier * 100)}%）",
        "",
        "一、自选股最新双均线(20/60)信号：",
    ]
    for t in watchlist:
        try:
            df = data_svc.get_ohlcv(t, period="1y")
            if df.empty or len(df) < 65:
                continue
            res = bt.run(df, t, strat)
            lines.append(f"- {res.ticker}：现价 {round(float(df['Close'].iloc[-1]), 2)} | {res.latest_signal}")
        except Exception as exc:
            lines.append(f"- {t}：跳过 ({exc})")

    lines.append("")
    lines.append("二、平衡趋势型 Top 3 量化推荐（US+HK 核心池）：")
    tickers = UniverseManager.resolve("US_TECH_CORE")[:8] + UniverseManager.resolve("HK_HSTECH_CORE")[:8]
    rec = StockRecommender(data_svc).recommend(tickers, risk_profile=RiskProfile.BALANCED, top_n=3)
    for r in rec.recommendations:
        lines.append(
            f"- #{r.rank} {r.ticker}（{r.match_score}分 | 现价 {r.last_price} | 止损 {r.stop_loss_price} | 目标 {r.target_price_2r}）"
        )
    return "\n".join(lines)


def send_webhook(text: str) -> None:
    url = os.environ.get("WEBHOOK_URL", "").strip()
    if not url:
        print("未配置 WEBHOOK_URL，仅在日志输出日报：\n")
        print(text)
        return

    # 自动适配飞书 / 钉钉 / 企业微信文本格式
    if "feishu.cn" in url or "larksuite.com" in url:
        payload = {"msg_type": "text", "content": {"text": text}}
    else:
        payload = {"msgtype": "text", "text": {"content": text}}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        print(f"Webhook 推送成功，状态码: {resp.status}")


if __name__ == "__main__":
    report_text = build_daily_markdown()
    send_webhook(report_text)
