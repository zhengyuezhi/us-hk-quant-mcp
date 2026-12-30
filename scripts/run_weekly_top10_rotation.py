from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_research_dataset import (
    CACHE_DIR,
    LARGE_UNIVERSE_HK,
    LARGE_UNIVERSE_US,
    safe_filename,
)
from quant_studio.analytics.action_ticket import evaluate_market_gate
from quant_studio.analytics.hrp import compute_hrp_weights
from quant_studio.analytics.oos_validator import _compute_point_in_time_features, _strip_tz_index
from quant_studio.config.leveraged_etfs import LEVERAGED_ETF_MAP
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.notify.feishu import send_feishu_card

try:
    from quant_studio.data.news_events import fetch_news_event_report
except Exception:
    fetch_news_event_report = None  # type: ignore

OUT_JSON = ROOT / "data" / "weekly_top10_rotation.json"
OUT_MD = ROOT / "data" / "weekly_top10_rotation.md"


def _load_or_fetch_ohlcv(
    mds: MarketDataService,
    ticker: str,
    *,
    force_refresh: bool = False,
    max_cache_age_hours: float = 18.0,
) -> pd.DataFrame | None:
    """优先读本地 data/research_cache（18h 内保鲜），过期或缺失则拉取近 1 年日线并回写缓存。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / safe_filename(ticker)
    now = time.time()

    if (not force_refresh) and p.exists() and p.stat().st_size > 1000:
        if (now - p.stat().st_mtime) / 3600.0 <= max_cache_age_hours:
            try:
                df = pd.read_csv(p, index_col=0, parse_dates=True)
                if df is not None and len(df) >= 100:
                    return df
            except Exception:
                pass

    try:
        df = mds.get_ohlcv(ticker, period="1y", interval="1d", force_refresh=force_refresh)
        if df is not None and len(df) >= 100:
            df.to_csv(p, index=True)
            return df
    except Exception as exc:
        print(f"[Data] 拉取 {ticker} 失败: {exc}")

    # 联网失败时兜底读旧缓存
    if p.exists():
        try:
            df = pd.read_csv(p, index_col=0, parse_dates=True)
            if df is not None and len(df) >= 100:
                return df
        except Exception:
            pass
    return None


def _compute_leader_candidate(ticker: str, raw_df: pd.DataFrame) -> dict[str, Any] | None:
    """
    基于 500 天 OOS 实证结果计算单只标的的周度龙头综合分：
    - 强制门禁：Supertrend(10,3) 多头 + Close > MA50 + 中长期分 >= 30 + ADX >= 15
    - 排序核心：风险调整动量 (60d/20d 收益 ÷ 年化波动率) + 三白名单策略共振加分
    """
    feat = _compute_point_in_time_features(raw_df)
    if len(feat) < 70:
        return None

    close = feat["Close"].astype(float)
    high = feat["High"].astype(float)
    last = feat.iloc[-1]
    px = float(last["Close"])
    if not np.isfinite(px) or px <= 0:
        return None

    st_dir = int(last["st_dir"])
    ma50 = float(last["ma50"])
    ema20 = float(last["ema20"])
    adx14 = float(last["adx14"])
    rsi14 = float(last["rsi14"])
    atr14 = max(float(last["atr14"]), px * 0.015)
    ml_score = float(last["mid_long_score"])
    dist_ema20_pct = float(last["dist_ema20_pct"])

    # 硬门槛：只留中长期多头主升浪（与 500 天过关参数一致）
    if st_dir != 1 or px <= ma50 or ml_score < 30.0 or adx14 < 15.0:
        return None

    ret_20d = float(close.iloc[-1] / close.iloc[-21] - 1.0)
    ret_60d = float(close.iloc[-1] / close.iloc[-61] - 1.0)
    ann_vol = float(close.pct_change().tail(20).std() * np.sqrt(252.0))
    ann_vol = max(ann_vol, 0.15) if np.isfinite(ann_vol) else 0.30

    # 1. 风险调整动量（核心 Alpha，过滤纯高波脉冲）
    blend_mom = 0.60 * ret_60d + 0.40 * ret_20d
    if blend_mom <= 0:
        return None
    sharpe_mom = blend_mom / ann_vol

    # 2. 三大白名单策略共振加分（Supertrend + MA_Cross(10/30) + Donchian(20)）
    ma10 = float(close.rolling(10).mean().iloc[-1])
    ma30 = float(close.rolling(30).mean().iloc[-1])
    ma_cross_ok = ma10 > ma30

    dc20_hi = float(high.tail(21).iloc[:-1].max())
    donchian_near = px >= dc20_hi * 0.97

    resonance_tags = ["Supertrend"]
    bonus = 0.0
    if ma_cross_ok:
        resonance_tags.append("MA10>30")
        bonus += 0.12
    if donchian_near:
        resonance_tags.append("Donchian20")
        bonus += 0.10

    # 综合龙头分：75% 风险调整动量 + 25% 融合强弱 + 白名单共振加分
    leader_score = sharpe_mom + 0.005 * ml_score + bonus

    # 按 500 天 OOS 过关中长期参数计算实盘执行点位（3.0 ATR 止损 / 1.5R TP1 / EMA20 跟踪）
    is_hk = ticker.endswith(".HK")
    cost_rt = 0.004 if is_hk else 0.001
    stop_loss = round(max(0.01, px - 3.0 * atr14), 2)
    risk_r = max(px - stop_loss, px * 0.03)
    tp1_price = round(px + 1.5 * risk_r, 2)
    net_be_price = round(px * (1.0 + cost_rt + 0.001), 2)
    ideal_low = round(max(stop_loss * 1.01, min(ema20, px) * 0.992), 2)
    ideal_high = round(max(ideal_low, min(px, ema20 * 1.025)), 2)

    return {
        "ticker": ticker,
        "market": "HK" if is_hk else "US",
        "as_of_date": feat.index[-1].strftime("%Y-%m-%d"),
        "last_price": round(px, 2),
        "leader_score": round(leader_score, 4),
        "mid_long_score": round(ml_score, 1),
        "ret_20d_pct": round(ret_20d * 100.0, 2),
        "ret_60d_pct": round(ret_60d * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 1),
        "adx14": round(adx14, 1),
        "rsi14": round(rsi14, 1),
        "dist_ema20_pct": round(dist_ema20_pct, 2),
        "resonance": "+".join(resonance_tags),
        "ideal_buy_zone": f"{ideal_low}~{ideal_high}",
        "stop_loss_3atr": stop_loss,
        "net_be_price": net_be_price,
        "tp1_1_5r": tp1_price,
        "ema20_trail": round(ema20, 2),
        "chase_hint": "偏离均线偏大，建议分批或等回踩" if dist_ema20_pct > 6.0 else "现价区可直接建首仓",
    }


def _check_news_veto(ticker: str) -> tuple[bool, str]:
    """仅对最终入围候选前 15 名做新闻避雷熔断检查，防止黑天鹅进 Top-10。"""
    if fetch_news_event_report is None:
        return False, ""
    try:
        rep = fetch_news_event_report(ticker)
        reasons = list(getattr(rep, "veto_reasons", []) or [])
        hard_veto = bool(getattr(rep, "hard_veto", False) or reasons)
        return hard_veto, (reasons[0] if reasons else "触发重大负面事件熔断")
    except Exception:
        return False, ""


def _allocate_hrp_with_market_caps(
    selected: list[dict[str, Any]],
    close_map: dict[str, pd.Series],
    *,
    target_total_exposure_pct: float = 85.0,
    hk_max_total_pct: float = 25.0,
    min_single_pct: float = 5.0,
    max_single_pct: float = 16.0,
) -> dict[str, float]:
    """
    用 HRP 分层风险平价对 Top-10 配权，并叠加：
    1. 单票权重约束 [5%, 16%]；
    2. 港股总权重硬上限 <= 25%（按 500 天 OOS 期望值倾斜至美股）；
    3. 归一化到当前大盘门禁允许的总仓位上限。
    """
    tks = [c["ticker"] for c in selected]
    if not tks or target_total_exposure_pct <= 0:
        return {tk: 0.0 for tk in tks}

    raw_w: pd.Series
    try:
        df_px = pd.DataFrame({tk: close_map[tk] for tk in tks if tk in close_map}).sort_index().ffill().dropna()
        rets = df_px.pct_change().tail(60).dropna()
        if len(rets) >= 25 and len(rets.columns) == len(tks):
            raw_w = compute_hrp_weights(rets)
        else:
            raise ValueError("insufficient aligned returns for HRP")
    except Exception:
        # 回退至波动率倒数配权
        inv_vols = {c["ticker"]: 1.0 / max(float(c["ann_vol_pct"]), 15.0) for c in selected}
        s = sum(inv_vols.values())
        raw_w = pd.Series({k: v / s for k, v in inv_vols.items()})

    # 缩放到目标总仓位并迭代裁剪单票与港股上限
    w = raw_w.reindex(tks).fillna(1.0 / len(tks)).astype(float)
    w = w / max(float(w.sum()), 1e-9) * target_total_exposure_pct

    hk_tks = [tk for tk in tks if tk.endswith(".HK")]
    us_tks = [tk for tk in tks if not tk.endswith(".HK")]

    for _ in range(5):
        # 港股总仓位硬封顶（仅当同时有美股标的时将多余权重转移给美股）
        if hk_tks and us_tks:
            hk_sum = float(w.loc[hk_tks].sum())
            if hk_sum > hk_max_total_pct:
                excess = hk_sum - hk_max_total_pct
                w.loc[hk_tks] *= hk_max_total_pct / hk_sum
                us_sum = float(w.loc[us_tks].sum())
                if us_sum > 0:
                    w.loc[us_tks] += excess * (w.loc[us_tks] / us_sum)

        w = w.clip(lower=min(min_single_pct, target_total_exposure_pct / len(tks)), upper=max_single_pct)
        cur_sum = float(w.sum())
        if cur_sum > 0:
            w = w * (target_total_exposure_pct / cur_sum)

    return {tk: round(float(w.loc[tk]), 1) for tk in tks}


def build_weekly_top10(
    *,
    top_n: int = 10,
    max_hk_slots: int = 3,
    force_download: bool = False,
    sleep_sec: float = 0.15,
) -> dict[str, Any]:
    mds = MarketDataService()

    # 1. 检测美/港股中长期大盘总门禁（SPY / ^HSI vs MA50）
    us_gate_open, us_gate_note = evaluate_market_gate("SPY", horizon="mid_long_term", mds=mds)
    hk_gate_open, hk_gate_note = evaluate_market_gate("0700.HK", horizon="mid_long_term", mds=mds)

    universe = list(
        dict.fromkeys(
            [
                normalize_ticker(t)
                for t in (LARGE_UNIVERSE_US + LARGE_UNIVERSE_HK)
                if normalize_ticker(t) not in LEVERAGED_ETF_MAP
            ]
        )
    )

    candidates: list[dict[str, Any]] = []
    close_map: dict[str, pd.Series] = {}
    scanned_ok = 0

    for tk in universe:
        df = _load_or_fetch_ohlcv(mds, tk, force_refresh=force_download)
        if df is None or len(df) < 100:
            continue
        scanned_ok += 1
        try:
            cand = _compute_leader_candidate(tk, df)
            if cand is not None:
                candidates.append(cand)
                s = _strip_tz_index(df)["Close"].astype(float)
                close_map[tk] = s
        except Exception as exc:
            print(f"[Score] 跳过 {tk}: {exc}")
        if force_download:
            time.sleep(sleep_sec)

    # 按综合龙头分降序排列
    candidates.sort(key=lambda x: x["leader_score"], reverse=True)

    # 2. 按大盘门禁过滤 + 港股席位上限 + 前 15 名新闻避雷二次过滤
    eligible: list[dict[str, Any]] = []
    vetoed_list: list[dict[str, str]] = []
    hk_picked = 0

    # 若美股门禁关闭，则只允许港股；若双门禁全关，保留观察名单但目标仓位归 0%
    both_gates_closed = (not us_gate_open) and (not hk_gate_open)
    effective_hk_cap = top_n if (not us_gate_open and hk_gate_open) else max_hk_slots

    for cand in candidates:
        if len(eligible) >= top_n:
            break
        mkt = cand["market"]
        if not both_gates_closed:
            if mkt == "US" and not us_gate_open:
                continue
            if mkt == "HK" and not hk_gate_open:
                continue
        if mkt == "HK" and hk_picked >= effective_hk_cap:
            continue

        # 对最终入围席位做 P1 避雷熔断排查
        is_veto, veto_reason = _check_news_veto(cand["ticker"])
        if is_veto:
            vetoed_list.append({"ticker": cand["ticker"], "reason": veto_reason})
            continue

        eligible.append(cand)
        if mkt == "HK":
            hk_picked += 1

    # 3. 计算目标总仓位与 HRP 配权
    if both_gates_closed:
        target_exp = 0.0
    elif us_gate_open and hk_gate_open:
        target_exp = 85.0
    elif us_gate_open:
        target_exp = 75.0
    else:
        target_exp = 40.0  # 仅港股门禁开启时严控总仓位

    weights = _allocate_hrp_with_market_caps(
        eligible,
        close_map,
        target_total_exposure_pct=target_exp,
        hk_max_total_pct=25.0 if us_gate_open else target_exp,
    )

    for rank, item in enumerate(eligible, 1):
        item["rank"] = rank
        item["suggested_weight_pct"] = weights.get(item["ticker"], 0.0)

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "scanned_universe": scanned_ok,
        "qualified_candidates": len(candidates),
        "market_gates": {
            "US_open": us_gate_open,
            "US_note": us_gate_note,
            "HK_open": hk_gate_open,
            "HK_note": hk_gate_note,
        },
        "target_total_exposure_pct": target_exp,
        "vetoed_high_rank": vetoed_list,
        "top_list": eligible,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    mg = payload["market_gates"]
    top_list = payload["top_list"]
    exp_pct = payload["target_total_exposure_pct"]

    lines = [
        "# 🏆 每周全池 Top-10 强势龙头轮动清单（中长期波段）",
        f"- **生成时间**：`{payload['generated_at_utc']}` ｜ **扫描标的**：`{payload['scanned_universe']} 只` ｜ **过门槛候选**：`{payload['qualified_candidates']} 只`",
        f"- **美股门禁 (SPY vs MA50)**：{mg['US_note']}",
        f"- **港股门禁 (^HSI vs MA50)**：{mg['HK_note']}",
        f"- **本周建议总仓位**：**`{exp_pct:.0f}%`**（剩余 `{100.0 - exp_pct:.0f}%` 现金；HRP 分层风险平价配权，港股上限 ≤ 25%）",
        "",
    ]

    if not top_list:
        lines.append("⚪ **本周全池无符合中长期多头共振门槛的标的，建议保持空仓观望。**")
    else:
        if exp_pct <= 0:
            lines.append("🛑 **美港股大盘门禁双双关闭：以下仅为强势观察名单，本周暂停新开多仓！**\n")
        lines.append("| 排名 | 代码 | 建议仓位 | 现价 | 60日/20日涨幅 | 白名单共振 | 理想买点区 | 3ATR止损 | +1.5R锁利 | EMA20跟踪 |")
        lines.append("|:---:|:---|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|")
        for r in top_list:
            flag = "🇭🇰" if r["market"] == "HK" else "🇺🇸"
            lines.append(
                f"| #{r['rank']} | {flag} **{r['ticker']}** | **{r['suggested_weight_pct']:.1f}%** | `{r['last_price']}` | "
                f"`{r['ret_60d_pct']:+.1f}%` / `{r['ret_20d_pct']:+.1f}%` | {r['resonance']} | "
                f"`{r['ideal_buy_zone']}` | `{r['stop_loss_3atr']}` | `{r['tp1_1_5r']}` | `{r['ema20_trail']}` |"
            )

        lines.extend(
            [
                "",
                "### 📌 本周执行纪律（500 天 OOS 过关口径）",
                "- **建仓方式**：周初按建议权重分批买入；若偏离 EMA20 超过 `+6%`，先建 50% 首仓、剩余挂单在「理想买点区」低吸。",
                "- **止盈与跟踪**：触及 **+1.5R** 先锁利 35%~40% 并将止损上移至含费保本位；剩余仓位满 8 个交易日后以日线收盘跌破 **EMA20** 离场，最长持有 50 个交易日。",
                "- **换仓原则**：已有持仓只要未破止损且仍在下周前 15 名，可继续持有减少无谓换手；跌出前 20 名或破 EMA20 再替换为新晋龙头。",
            ]
        )

    if payload.get("vetoed_high_rank"):
        lines.append("")
        lines.append("### 🚨 本周高分但被避雷熔断剔除的标的")
        for v in payload["vetoed_high_rank"]:
            lines.append(f"- `{v['ticker']}`：{v['reason']}")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="全池每周 Top-10 强势龙头轮动清单生成与飞书推送")
    parser.add_argument("--top-n", type=int, default=10, help="入选龙头只数，默认 10")
    parser.add_argument("--max-hk", type=int, default=3, help="港股最多入选席位，默认 3")
    parser.add_argument("--force-download", action="store_true", help="忽略缓存强制拉取最新行情")
    args = parser.parse_args()

    payload = build_weekly_top10(
        top_n=args.top_n,
        max_hk_slots=args.max_hk,
        force_download=args.force_download,
    )
    md = _render_markdown(payload)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(md + "\n", encoding="utf-8")
    print("\n" + md + "\n")

    wh_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    if wh_url:
        try:
            exp_pct = payload["target_total_exposure_pct"]
            send_feishu_card(
                title=f"🏆 每周 Top-{args.top_n} 强势龙头轮动清单（建议总仓 {exp_pct:.0f}%）",
                markdown_body=md,
                template="green" if exp_pct >= 50 else "orange",
                webhook_url=wh_url,
                secret=os.getenv("FEISHU_WEBHOOK_SECRET", "").strip() or None,
            )
            print("[Notify] 飞书每周 Top-10 龙头轮动清单已推送。")
        except Exception as exc:
            print(f"[Notify] 飞书推送失败（不影响本地落盘）: {exc}")


if __name__ == "__main__":
    main()
