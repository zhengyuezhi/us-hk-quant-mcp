from quant_studio.config.markets import normalize_ticker

PRESET_UNIVERSES: dict[str, list[str]] = {
    "US_TECH_CORE": [
        "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA",
        "AVGO", "ORCL", "CRM", "ADBE", "NFLX", "PLTR", "NOW", "UBER",
    ],
    "US_SEMICONDUCTORS": [
        "NVDA", "AVGO", "TSM", "AMD", "QCOM", "TXN", "INTC",
        "AMAT", "LRCX", "KLAC", "MU", "MRVL", "ARM", "ASML", "SMCI",
    ],
    "HK_HSTECH_CORE": [
        "0700.HK", "9988.HK", "3690.HK", "1810.HK", "9618.HK",
        "9888.HK", "9999.HK", "1024.HK", "0981.HK", "2015.HK",
        "9868.HK", "9866.HK", "0268.HK", "0285.HK", "2382.HK",
    ],
    "HK_HIGH_DIVIDEND": [
        "0005.HK", "0939.HK", "1398.HK", "3988.HK", "0941.HK",
        "0883.HK", "0857.HK", "1088.HK", "0002.HK", "0006.HK",
        "2388.HK", "0012.HK", "0388.HK", "1299.HK", "0728.HK",
    ],
}

TICKER_NAMES: dict[str, str] = {
    # 美股核心科技
    "AAPL": "苹果", "MSFT": "微软", "NVDA": "英伟达", "GOOGL": "谷歌", "AMZN": "亚马逊",
    "META": "Meta", "TSLA": "特斯拉", "AVGO": "博通", "ORCL": "甲骨文", "CRM": "赛富时",
    "ADBE": "Adobe", "NFLX": "奈飞", "PLTR": "Palantir", "NOW": "ServiceNow", "UBER": "优步",
    # 美国半导体 / AI 算力
    "TSM": "台积电", "AMD": "超威半导体", "QCOM": "高通", "TXN": "德州仪器", "INTC": "英特尔",
    "AMAT": "应用材料", "LRCX": "泛林集团", "KLAC": "科磊", "MU": "美光科技", "MRVL": "迈威尔科技",
    "ARM": "Arm控股", "ASML": "阿斯麦", "SMCI": "超微电脑", "COHR": "相干公司", "AXTI": "AXT磷化铟", "ANET": "Arista网络", "CBRS": "Cerebras",
    # 港股恒生科技
    "0700.HK": "腾讯控股", "9988.HK": "阿里巴巴", "3690.HK": "美团", "1810.HK": "小米集团",
    "9618.HK": "京东集团", "9888.HK": "百度集团", "9999.HK": "网易", "1024.HK": "快手",
    "0981.HK": "中芯国际", "2015.HK": "理想汽车", "9868.HK": "小鹏汽车", "9866.HK": "蔚来",
    "0268.HK": "金蝶国际", "0285.HK": "比亚迪电子", "2382.HK": "舜宇光学",
    # 港股高股息防御
    "0005.HK": "汇丰控股", "0939.HK": "建设银行", "1398.HK": "工商银行", "3988.HK": "中国银行",
    "0941.HK": "中国移动", "0883.HK": "中国海油", "0857.HK": "中国石油", "1088.HK": "中国神华",
    "0002.HK": "中电控股", "0006.HK": "电能实业", "2388.HK": "中银香港", "0012.HK": "恒基地产",
    "0388.HK": "香港交易所", "1299.HK": "友邦保险", "0728.HK": "中国电信",
    # 常见美港蓝筹与指数
    "1211.HK": "比亚迪股份", "2318.HK": "中国平安", "0016.HK": "新鸿基地产", "0001.HK": "长和",
    "SPY": "标普500 ETF", "QQQ": "纳指100 ETF", "^HSI": "恒生指数",
    # 常见美港杠杆与反向 ETF
    "SOXL": "3倍做多半导体ETF", "SOXS": "3倍做空半导体ETF",
    "TQQQ": "3倍做多纳指100", "SQQQ": "3倍做空纳指100",
    "SPXL": "3倍做多标普500", "SPXS": "3倍做空标普500",
    "YINN": "3倍做多富时中国", "YANG": "3倍做空富时中国",
    "TSLL": "2倍做多特斯拉", "TSLQ": "2倍做空特斯拉",
    "NVDL": "2倍做多英伟达", "NVDQ": "2倍做空英伟达",
    "7226.HK": "南方两倍做多恒科", "7552.HK": "南方两倍做空恒科",
    "7200.HK": "南方两倍做多恒指", "7500.HK": "南方两倍做空恒指",
    # 热门港股 AI 次新股
    "2513.HK": "智谱", "0100.HK": "MiniMax",
}


def _fetch_sina_cn_name(sym: str) -> str | None:
    """对字典未收录的美港次新股/冷门股，通过新浪免 Key 接口 100ms 动态解析官方中文名称并缓存。"""
    try:
        import re
        import urllib.request

        if sym.endswith(".HK"):
            code = f"rt_hk{sym.replace('.HK', '').zfill(5)}"
        elif sym.startswith("^"):
            return None
        else:
            code = f"gb_{sym.lower().replace('-', '.')}"
        req = urllib.request.Request(
            f"https://hq.sinajs.cn/list={code}",
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"},
        )
        raw = urllib.request.urlopen(req, timeout=2.5).read().decode("gb18030", errors="ignore")
        m = re.search(r'"([^"]+)"', raw)
        if not m:
            return None
        parts = m.group(1).split(",")
        cn = (parts[1] if sym.endswith(".HK") and len(parts) > 1 else parts[0]).strip()
        if cn and cn.upper() != sym.upper():
            return cn
    except Exception:
        pass
    return None


def get_ticker_name(ticker: str) -> str:
    """零延迟返回美港股中文简称；若字典未收录则自动走新浪动态解析并缓存，覆盖全市场新股。"""
    sym = normalize_ticker(ticker)
    if sym in TICKER_NAMES:
        return TICKER_NAMES[sym]
    fetched = _fetch_sina_cn_name(sym)
    if fetched:
        TICKER_NAMES[sym] = fetched
        return fetched
    return sym


def format_ticker_label(ticker: str) -> str:
    """格式化为「代码 · 中文简称」（如 2513.HK · 智谱），便于小白一眼识别。"""
    sym = normalize_ticker(ticker)
    cn = get_ticker_name(sym)
    return f"{sym} · {cn}" if cn and cn != sym else sym


class UniverseManager:
    """股票池管理器：支持内置核心池、组合池及自定义代码列表的去重与规范化。"""

    @staticmethod
    def list_presets() -> dict[str, int]:
        return {name: len(tickers) for name, tickers in PRESET_UNIVERSES.items()}

    @staticmethod
    def resolve(universe_name: str | None = None, custom_tickers: list[str] | None = None) -> list[str]:
        raw: list[str] = []
        if universe_name:
            key = universe_name.strip().upper()
            if key == "ALL_US":
                raw.extend(PRESET_UNIVERSES["US_TECH_CORE"])
                raw.extend(PRESET_UNIVERSES["US_SEMICONDUCTORS"])
            elif key == "ALL_HK":
                raw.extend(PRESET_UNIVERSES["HK_HSTECH_CORE"])
                raw.extend(PRESET_UNIVERSES["HK_HIGH_DIVIDEND"])
            elif key in PRESET_UNIVERSES:
                raw.extend(PRESET_UNIVERSES[key])
            else:
                raise ValueError(f"未知股票池 '{universe_name}'，可选值: {list(PRESET_UNIVERSES.keys()) + ['ALL_US', 'ALL_HK']}")

        if custom_tickers:
            raw.extend(custom_tickers)

        # 规范化并保持原始顺序去重
        seen: set[str] = set()
        normalized: list[str] = []
        for t in raw:
            nt = normalize_ticker(t)
            if nt and nt not in seen:
                seen.add(nt)
                normalized.append(nt)
        return normalized
