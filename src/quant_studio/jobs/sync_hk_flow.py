from quant_studio.data.hk_sentiment import sync_hk_sentiment_cache
from quant_studio.screener.universe import UniverseManager


def main():
    hk_tickers = UniverseManager.resolve(universe_name="ALL_HK")
    # 可追加你的自选港股（如 06166.HK）
    extra = ["06166.HK"]
    all_targets = list(dict.fromkeys(hk_tickers + extra))
    result = sync_hk_sentiment_cache(all_targets)
    print(f"Synced HK sentiment cache for {len(result['items'])} tickers (as_of={result['as_of_date']})")


if __name__ == "__main__":
    main()
