from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_studio.analytics.oos_validator import _strip_tz_index
from quant_studio.screener.universe import PRESET_UNIVERSES

THEME_LABELS: dict[str, tuple[str, str]] = {
    "US_SEMICONDUCTORS": ("美国半导体 / AI算力", "⚡"),
    "US_TECH_CORE": ("美股核心科技", "💻"),
    "HK_HSTECH_CORE": ("港股恒生科技", "🚀"),
    "HK_HIGH_DIVIDEND": ("港股高股息防御", "🛡️"),
}


def build_daily_market_review(
    ohlcv_map: dict[str, pd.DataFrame],
    index_map: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """
    基于真实美港股日线行情自动生成机构级《每日正式收复盘》结构化战报：
    1. 一句话总收口
    2. 盘型/环境（SPY/QQQ/HSI 迷你走势 + 市场广度圆环 + 涨跌家数）
    3. 板块与个股强弱 TOP5（绿涨红跌双表）
    4. 主线 / 次主线 / 观察 / 风险方向 4 宫格 AI 裁定
    5. 次日三大观察与证伪预警条件
    6. 股票池三色更新（新补入 / 保留观察 / 降级风险）
    7. 市场风险等级与参与边界
    """
    # 1. 指数迷你走势与涨跌幅
    indices_info: list[dict[str, Any]] = []
    as_of_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for sym, label in [("SPY", "标普500 (SPY)"), ("QQQ", "纳指100 (QQQ)"), ("^HSI", "恒生指数 (HSI)")]:
        df = index_map.get(sym)
        if df is None or len(df) < 5:
            continue
        clean = _strip_tz_index(df)["Close"].astype(float).dropna()
        if len(clean) < 5:
            continue
        as_of_date = max(as_of_date, clean.index[-1].strftime("%Y-%m-%d")) if indices_info else clean.index[-1].strftime("%Y-%m-%d")
        chg_1d = float((clean.iloc[-1] / clean.iloc[-2] - 1.0) * 100.0)
        chg_5d = float((clean.iloc[-1] / clean.iloc[-6] - 1.0) * 100.0) if len(clean) >= 6 else chg_1d
        ma20 = float(clean.rolling(20, min_periods=5).mean().iloc[-1])
        spark = [round(float(x), 2) for x in clean.tail(20).tolist()]
        indices_info.append(
            {
                "symbol": sym,
                "label": label,
                "last_price": round(float(clean.iloc[-1]), 2),
                "chg_1d_pct": round(chg_1d, 2),
                "chg_5d_pct": round(chg_5d, 2),
                "above_ma20": bool(clean.iloc[-1] >= ma20),
                "sparkline": spark,
            }
        )

    # 2. 个股全池指标扫描（半导体优先于泛科技归类，保证 NVDA/AVGO 归入 AI 算力主线）
    stock_rows: list[dict[str, Any]] = []
    ticker_to_theme: dict[str, str] = {}
    for uni_key in ("US_SEMICONDUCTORS", "US_TECH_CORE", "HK_HSTECH_CORE", "HK_HIGH_DIVIDEND"):
        for tk in PRESET_UNIVERSES.get(uni_key, []):
            ticker_to_theme.setdefault(tk, uni_key)

    for tk, raw_df in ohlcv_map.items():
        if raw_df is None or len(raw_df) < 25 or tk in ("SPY", "QQQ", "^HSI"):
            continue
        df = _strip_tz_index(raw_df)
        close = df["Close"].astype(float).dropna()
        vol = df["Volume"].astype(float).reindex(close.index).fillna(0.0)
        if len(close) < 25:
            continue

        last_px = float(close.iloc[-1])
        chg_1d = float((last_px / float(close.iloc[-2]) - 1.0) * 100.0)
        chg_5d = float((last_px / float(close.iloc[-6]) - 1.0) * 100.0)
        chg_20d = float((last_px / float(close.iloc[-21]) - 1.0) * 100.0)
        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma50 = float(close.rolling(50, min_periods=20).mean().iloc[-1])
        vol_ma20 = float(vol.rolling(20, min_periods=5).mean().iloc[-1])
        vol_ratio = float(vol.iloc[-1] / vol_ma20) if vol_ma20 > 0 else 1.0
        above_ma20 = last_px >= ma20
        above_ma50 = last_px >= ma50

        # 综合强度分（用于股票池三色分栏）
        strength = 0.45 * chg_20d + 0.35 * chg_5d + 0.20 * chg_1d + (4.0 if (above_ma20 and above_ma50) else -3.0)
        theme_key = ticker_to_theme.get(tk, "US_TECH_CORE" if not tk.endswith(".HK") else "HK_HSTECH_CORE")
        stock_rows.append(
            {
                "ticker": tk,
                "market": "HK" if tk.endswith(".HK") else "US",
                "theme_key": theme_key,
                "theme_cn": THEME_LABELS.get(theme_key, (theme_key, "📊"))[0],
                "last_price": round(last_px, 2),
                "chg_1d_pct": round(chg_1d, 2),
                "chg_5d_pct": round(chg_5d, 2),
                "chg_20d_pct": round(chg_20d, 2),
                "vol_ratio": round(vol_ratio, 2),
                "above_ma20": above_ma20,
                "above_ma50": above_ma50,
                "strength_score": round(strength, 2),
            }
        )

    total_cnt = len(stock_rows)
    up_cnt = sum(1 for r in stock_rows if r["chg_1d_pct"] > 0)
    down_cnt = total_cnt - up_cnt
    strong_up_cnt = sum(1 for r in stock_rows if r["chg_1d_pct"] >= 3.0)
    sharp_dn_cnt = sum(1 for r in stock_rows if r["chg_1d_pct"] <= -3.0)
    above_ma20_cnt = sum(1 for r in stock_rows if r["above_ma20"])
    breadth_pct = round((up_cnt / max(total_cnt, 1)) * 100.0, 1)
    trend_breadth_pct = round((above_ma20_cnt / max(total_cnt, 1)) * 100.0, 1)

    # 3. 板块聚合强弱榜与 4 宫格主线裁定
    theme_stats: list[dict[str, Any]] = []
    for t_key, (t_cn, t_icon) in THEME_LABELS.items():
        members = [r for r in stock_rows if r["theme_key"] == t_key]
        if not members:
            continue
        avg_1d = float(np.mean([m["chg_1d_pct"] for m in members]))
        avg_5d = float(np.mean([m["chg_5d_pct"] for m in members]))
        avg_20d = float(np.mean([m["chg_20d_pct"] for m in members]))
        up_m = sum(1 for m in members if m["chg_1d_pct"] > 0)
        above_m = sum(1 for m in members if m["above_ma20"])
        leaders = sorted(members, key=lambda x: x["strength_score"], reverse=True)[:4]
        comp_score = 0.50 * avg_5d + 0.30 * avg_20d + 0.20 * avg_1d
        theme_stats.append(
            {
                "theme_key": t_key,
                "theme_cn": t_cn,
                "icon": t_icon,
                "count": len(members),
                "up_count": up_m,
                "above_ma20_count": above_m,
                "avg_1d_pct": round(avg_1d, 2),
                "avg_5d_pct": round(avg_5d, 2),
                "avg_20d_pct": round(avg_20d, 2),
                "theme_score": round(comp_score, 2),
                "leaders": [m["ticker"] for m in leaders],
            }
        )

    theme_stats.sort(key=lambda x: x["theme_score"], reverse=True)
    role_tags = [
        ("主线", "AI裁定：核心主线", "green"),
        ("次主线", "AI裁定：次主线承接", "cyan"),
        ("观察", "AI裁定：分化观察", "amber"),
        ("风险方向", "AI裁定：负反馈/防御", "red"),
    ]
    theme_cards: list[dict[str, Any]] = []
    for idx_t, ts in enumerate(theme_stats):
        r_tag, r_verdict, r_color = role_tags[min(idx_t, len(role_tags) - 1)]
        if ts["avg_5d_pct"] < -2.0 and ts["avg_1d_pct"] < 0:
            r_tag, r_verdict, r_color = "风险方向", "AI裁定：负反馈延续", "red"
        theme_cards.append({**ts, "role": r_tag, "verdict": r_verdict, "color": r_color})

    top_gainers = sorted(stock_rows, key=lambda x: x["chg_1d_pct"], reverse=True)[:5]
    top_losers = sorted(stock_rows, key=lambda x: x["chg_1d_pct"])[:5]

    # 4. 股票池三色更新（新补入/上修、保留观察、降级/风险）
    sorted_by_str = sorted(stock_rows, key=lambda x: x["strength_score"], reverse=True)
    upgraded = [r for r in sorted_by_str if r["above_ma20"] and r["above_ma50"] and r["chg_5d_pct"] > 0][:6]
    downgraded = [r for r in reversed(sorted_by_str) if (not r["above_ma20"]) and r["chg_5d_pct"] < -1.0][:6]
    up_set = {r["ticker"] for r in upgraded}
    dn_set = {r["ticker"] for r in downgraded}
    hold_watch = [r for r in sorted_by_str if r["ticker"] not in up_set and r["ticker"] not in dn_set][:6]

    # 5. 一句话总收口、风险等级、次日三大观察与证伪条件
    main_theme = theme_cards[0] if theme_cards else None
    weak_theme = theme_cards[-1] if len(theme_cards) > 1 else None

    if breadth_pct >= 62.0 and trend_breadth_pct >= 55.0:
        regime_title = "普涨多头强化"
        risk_level = "低"
        risk_boundary = "多头广度充沛，可围绕核心主线前排龙头按 1R 风控分批参与；仍须遵守单票上限，不追高偏离 20 日线过远的脉冲票。"
    elif breadth_pct >= 42.0:
        regime_title = "结构分化抱团"
        risk_level = "中"
        risk_boundary = "当前属于结构性分化行情，最大风险是盲目追后排补涨。只看主线前排核心龙头与低吸回踩位，后排弱势板块一律降级观察。"
    else:
        regime_title = "弱势普跌防御"
        risk_level = "中高"
        risk_boundary = "市场广度偏弱、负反馈扩散。严禁越跌越补摊平成本，总仓位主动收缩，仅保留极少数站稳均线的防御或核心主线标的。"

    main_str = f"「{main_theme['theme_cn']}」领跑（5日均涨 {main_theme['avg_5d_pct']:+.1f}%）" if main_theme else "暂无明确主线"
    weak_str = f"「{weak_theme['theme_cn']}」持续偏弱（5日 {weak_theme['avg_5d_pct']:+.1f}%）" if weak_theme else ""
    one_line = (
        f"今日美港股核心池呈【{regime_title}】格局（上涨广度 {breadth_pct:.1f}%，站上 20 日线占比 {trend_breadth_pct:.1f}%）；"
        f"{main_str}；{weak_str}。"
    )

    lead_names = "、".join(main_theme["leaders"][:3]) if main_theme else "核心龙头"
    weak_names = "、".join(weak_theme["leaders"][:2]) if weak_theme else "弱势板块"
    next_day_watch = [
        f"主线承接：关注 {lead_names} 能否继续守住 5 日/20 日均线并维持量能配合；",
        f"广度修复：池内上涨家数占比（当前 {breadth_pct:.1f}%）能否继续维持在 50% 以上；",
        "高低切换：观察次主线龙头是否出现放量突破，确认资金是否向二线核心扩散。",
    ]
    falsification_triggers = [
        f"主线龙头（{lead_names}）明日若大幅低开低走并放量跌破 20 日线，立即判定主线逻辑证伪；",
        f"池内单日大跌超 3% 标的（当前 {sharp_dn_cnt} 只）若显著扩容至 10 只以上，说明风险扩散需降仓；",
        f"弱势方向（{weak_names}）未企稳翻多前，严禁抄底补仓。",
    ]

    return {
        "as_of_date": as_of_date,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "regime_title": regime_title,
        "one_line_summary": one_line,
        "indices": indices_info,
        "breadth": {
            "total": total_cnt,
            "up": up_cnt,
            "down": down_cnt,
            "breadth_pct": breadth_pct,
            "above_ma20": above_ma20_cnt,
            "trend_breadth_pct": trend_breadth_pct,
            "strong_up_3pct": strong_up_cnt,
            "sharp_down_3pct": sharp_dn_cnt,
        },
        "theme_cards": theme_cards,
        "top_gainers": top_gainers,
        "top_losers": top_losers,
        "next_day_watch": next_day_watch,
        "falsification_triggers": falsification_triggers,
        "pool_updates": {
            "upgraded": [{"ticker": r["ticker"], "chg_5d_pct": r["chg_5d_pct"], "theme": r["theme_cn"]} for r in upgraded],
            "hold_watch": [{"ticker": r["ticker"], "chg_5d_pct": r["chg_5d_pct"], "theme": r["theme_cn"]} for r in hold_watch],
            "downgraded": [{"ticker": r["ticker"], "chg_5d_pct": r["chg_5d_pct"], "theme": r["theme_cn"]} for r in downgraded],
        },
        "risk_level": risk_level,
        "risk_boundary": risk_boundary,
    }


def save_daily_review_snapshot(payload: dict[str, Any], path: str | Path = "data/daily_market_review.json") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
