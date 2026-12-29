import json
from pathlib import Path

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.hk_sentiment import sync_hk_sentiment_cache
from quant_studio.screener.universe import UniverseManager

# 在这里直接维护你的长期自选港股（支持纯数字或带 .HK）
CUSTOM_HK_WATCHLIST = [
    "06166.HK",  # 剑桥科技
    "09868.HK",  # 小鹏汽车
    "02015.HK",  # 理想汽车
    "01810.HK",  # 小米集团
]


def _load_extra_hk_tickers() -> list[str]:
    extras: list[str] = list(CUSTOM_HK_WATCHLIST)

    # 1. 自动读取可选的纯文本自选股文件（每行一个代码，如 data/hk_watchlist.txt）
    wl_path = Path("data/hk_watchlist.txt")
    if wl_path.exists():
        for line in wl_path.read_text(encoding="utf-8").splitlines():
            code = line.strip()
            if code and not code.startswith("#"):
                extras.append(code)

    # 2. 自动读取模拟盘/持仓账本里的港股标的
    port_path = Path("data/paper_portfolio.json")
    if port_path.exists():
        try:
            raw = json.loads(port_path.read_text(encoding="utf-8"))
            for h in raw.get("holdings", []):
                sym = normalize_ticker(str(h.get("ticker", "")))
                if sym.endswith(".HK"):
                    extras.append(sym)
        except Exception:
            pass

    return [normalize_ticker(t) for t in extras if normalize_ticker(t).endswith(".HK")]


def main():
    hk_tickers = UniverseManager.resolve(universe_name="ALL_HK")
    extra_tickers = _load_extra_hk_tickers()
    all_targets = list(dict.fromkeys(hk_tickers + extra_tickers))
    result = sync_hk_sentiment_cache(all_targets)
    print(f"Synced HK sentiment cache for {len(result['items'])} tickers (as_of={result['as_of_date']})")


if __name__ == "__main__":
    main()
