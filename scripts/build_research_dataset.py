from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService

CACHE_DIR = ROOT / "data" / "research_cache"

# 85+ 只高流动性美港股 + 宽基基准 + 杠杆/反向 ETF 对（覆盖多行业、大小盘、牛熊周期）
LARGE_UNIVERSE_BENCHMARKS = ["SPY", "QQQ", "SOXX", "IWM", "^HSI", "03033.HK"]

LARGE_UNIVERSE_US = [
    # 科技与半导体
    "NVDA", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "TSLA", "AMD", "AVGO", "TSM",
    "MU", "QCOM", "INTC", "AMAT", "LRCX", "KLAC", "ARM", "PLTR", "CRM", "ORCL",
    "NFLX", "ADBE", "NOW", "PANW", "CRWD", "SNOW", "UBER", "SHOP", "COIN", "MSTR",
    # 金融 / 医药 / 消费 / 工业 / 能源（避免单一科技股幸存者偏差）
    "JPM", "GS", "BAC", "V", "MA", "BRK-B",
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "NVO",
    "COST", "WMT", "HD", "MCD", "NKE", "SBUX",
    "CAT", "GE", "BA", "LMT", "XOM", "CVX",
]

LARGE_UNIVERSE_HK = [
    # 恒生科技与互联网
    "0700.HK", "9988.HK", "3690.HK", "1810.HK", "9618.HK", "9999.HK", "9888.HK", "1024.HK", "0981.HK", "2382.HK",
    # 新能源车 / 消费 / 医药
    "1211.HK", "2015.HK", "9868.HK", "9866.HK", "2020.HK", "2331.HK", "6160.HK", "2269.HK",
    # 金融 / 高息中特估 / 交易所
    "0388.HK", "1299.HK", "2318.HK", "0939.HK", "1398.HK", "3968.HK", "0941.HK", "0883.HK", "0857.HK",
]

LARGE_UNIVERSE_LEVERAGED = [
    "SOXL", "SOXS", "TQQQ", "SQQQ", "UPRO", "SPXU", "07226.HK", "07552.HK", "07200.HK", "07500.HK",
]


def safe_filename(ticker: str) -> str:
    return ticker.replace("^", "IDX_").replace("/", "_").replace(".", "_") + ".csv"


def build_dataset(period: str = "5y", force: bool = False, sleep_sec: float = 0.35) -> dict[str, Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mds = MarketDataService()
    all_tickers = list(
        dict.fromkeys(
            [
                normalize_ticker(t)
                for t in (LARGE_UNIVERSE_BENCHMARKS + LARGE_UNIVERSE_US + LARGE_UNIVERSE_HK + LARGE_UNIVERSE_LEVERAGED)
            ]
        )
    )

    saved: dict[str, Path] = {}
    now = time.time()
    total = len(all_tickers)

    for idx, tk in enumerate(all_tickers, 1):
        out_path = CACHE_DIR / safe_filename(tk)
        # 24 小时内已拉取且非空的文件自动跳过，支持断点续传
        if (not force) and out_path.exists() and out_path.stat().st_size > 1000:
            age_h = (now - out_path.stat().st_mtime) / 3600.0
            if age_h < 24.0:
                saved[tk] = out_path
                continue

        try:
            df = mds.get_ohlcv(tk, period=period, interval="1d", force_refresh=force)
            if df is not None and len(df) >= 120:
                df.to_csv(out_path, index=True)
                saved[tk] = out_path
                print(f"[{idx:02d}/{total}] ✅ {tk:<10} -> {len(df)} bars")
            else:
                print(f"[{idx:02d}/{total}] ⚠️ {tk:<10} -> 数据不足 ({0 if df is None else len(df)})")
        except Exception as exc:
            print(f"[{idx:02d}/{total}] ❌ {tk:<10} -> 失败: {exc}")
        time.sleep(sleep_sec)

    print(f"\n[Dataset] 完成！本地研究数据仓可用标的：{len(saved)} / {total}（目录：{CACHE_DIR}）")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建美港股 5 年大样本本地研究数据仓")
    parser.add_argument("--period", default="5y", help="拉取周期，默认 5y")
    parser.add_argument("--force", action="store_true", help="忽略 24h 缓存强制重拉")
    parser.add_argument("--sleep", type=float, default=0.35, help="每次请求间隔秒数")
    args = parser.parse_args()
    build_dataset(period=args.period, force=args.force, sleep_sec=args.sleep)
