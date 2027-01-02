"""v4.0 美港股跨市场产业链领先—滞后传导图谱引擎（Lead-Lag Propagation Graph）。

核心思想（交易信息扩散速度差）：
- 美股上游/龙头往往先于港股二线/下游定价（如 NVDA/AVGO/ANET -> MRVL/AXTI -> 6166.HK 剑桥科技；
  微软/OpenAI/META -> 2513.HK / 0100.HK / 9888.HK；TSLA -> 1211.HK / 9868.HK）。
- 当龙头在近 N 日出现显著异动（|z-score| >= 1.5）时，计算下游/港股标的的“反应缺口（Propagation Gap）”：
  - 正向大涨 + 下游未跟涨 -> CATCH_UP_LONG（滞后补涨观察，仍须过 fail-closed 门槛）
  - 龙头暴跌 + 下游尚未补跌 -> CONTAGION_RISK（传染补跌预警，优先风控减仓）
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from quant_studio.config.markets import normalize_ticker
from quant_studio.screener.universe import get_ticker_name

CHAIN_CACHE_PATH = Path("data/v4_chain_signals_cache.json")


@dataclass(frozen=True)
class ChainEdge:
    leader: str
    follower: str
    exposure_weight: float  # 0.0 ~ 1.0 收入/情绪传导强度
    typical_lag_days: int   # 典型传导时滞（交易日）
    rationale: str


CHAIN_GRAPH: dict[str, dict[str, Any]] = {
    "OPTICAL_INTERCONNECT": {
        "label": "AI 光模块与算力互联链（美股龙头 → 港美二线）",
        "edges": [
            ChainEdge("NVDA", "ANET", 0.75, 1, "AI 集群出货节奏直接拉动高速交换机与以太网互联"),
            ChainEdge("NVDA", "MRVL", 0.70, 1, "定制 ASIC 与高速 DSP 光学互连同步受益"),
            ChainEdge("ANET", "6166.HK", 0.65, 2, "北美数据中心光互联景气向港股光模块传导"),
            ChainEdge("COHR", "6166.HK", 0.75, 2, "北美光模块龙头订单/涨价信号向二线模块厂扩散"),
            ChainEdge("COHR", "AXTI", 0.70, 2, "高速光模块需求向上游 InP 磷化铟衬底传导"),
            ChainEdge("MRVL", "6166.HK", 0.60, 2, "800G/1.6T 光模块 DSP 需求同源"),
        ],
    },
    "AI_COMPUTE_SEMI": {
        "label": "AI 芯片与半导体制造链（US → HK）",
        "edges": [
            ChainEdge("NVDA", "TSM", 0.85, 1, "AI GPU 先进制程与 CoWoS 封装核心代工"),
            ChainEdge("NVDA", "AVGO", 0.75, 1, "AI 算力与定制 XPU 资本开支共振"),
            ChainEdge("NVDA", "CBRS", 0.65, 2, "AI 算力基建与大模型训练算力情绪同源"),
            ChainEdge("TSM", "0981.HK", 0.55, 2, "晶圆代工景气度与产能利用率外溢"),
            ChainEdge("ASML", "1347.HK", 0.50, 3, "半导体设备与成熟/特色工艺周期联动"),
        ],
    },
    "AI_FOUNDATION_MODELS": {
        "label": "AI 大模型与软件应用链（US → HK）",
        "edges": [
            ChainEdge("MSFT", "0100.HK", 0.55, 2, "北美 AI 大模型商业化估值锚向港股模型标的映射"),
            ChainEdge("PLTR", "2513.HK", 0.50, 2, "企业级 AI Agent 落地叙事与风险偏好传导"),
            ChainEdge("META", "0700.HK", 0.60, 2, "AI 广告推荐提效与云资本开支逻辑共振"),
            ChainEdge("GOOGL", "9888.HK", 0.55, 2, "搜索+大模型云商业化重估联动"),
        ],
    },
    "CHINA_INTERNET_CLOUD": {
        "label": "中概互联与港股科技跨市场映射（US ADR → HK）",
        "edges": [
            ChainEdge("BABA", "9988.HK", 0.95, 1, "美股 ADR 隔夜定价直接映射港股次日开盘"),
            ChainEdge("JD", "9618.HK", 0.95, 1, "美股 ADR 隔夜定价直接映射港股次日开盘"),
            ChainEdge("BABA", "0700.HK", 0.70, 1, "中国云与互联网外资风险偏好共振"),
            ChainEdge("PDD", "3690.HK", 0.65, 2, "国内消费与电商竞争格局情绪传导"),
        ],
    },
    "EV_SMART_DRIVING": {
        "label": "智能电动车与自动驾驶链（US → HK）",
        "edges": [
            ChainEdge("TSLA", "9868.HK", 0.65, 2, "端到端智驾催化向港股新势力传导"),
            ChainEdge("TSLA", "1211.HK", 0.55, 2, "全球电动车估值锚与价格战预期联动"),
            ChainEdge("LI", "2015.HK", 0.95, 1, "美股 ADR 隔夜定价直接映射港股次日开盘"),
        ],
    },
}


def _calc_return_and_zscore(close_series: np.ndarray, lookback_days: int = 5) -> tuple[float | None, float | None]:
    """P1 F: 事前 60 日日收益（不含当前 lookback 异动窗口）估计均值与日波动，算真正去均值标准化 Z-score。"""
    if close_series is None or len(close_series) < lookback_days + 22:
        return None, None
    c = np.asarray(close_series, dtype=float)
    ret_n = ((c[-1] / c[-(lookback_days + 1)]) - 1.0) * 100.0
    # 严格事前窗口（不含最近 lookback_days，避免自归一化与重叠窗口压低标准差）
    hist_end = len(c) - lookback_days
    hist_start = max(0, hist_end - 61)
    hist_c = c[hist_start:hist_end]
    if len(hist_c) < 15:
        return round(float(ret_n), 2), 0.0
    daily_rets = ((hist_c[1:] / hist_c[:-1]) - 1.0) * 100.0
    mu_d = float(np.mean(daily_rets))
    sigma_d = float(np.std(daily_rets, ddof=1))
    denom = sigma_d * float(np.sqrt(max(lookback_days, 1)))
    z = ((ret_n - lookback_days * mu_d) / denom) if denom > 1e-6 else 0.0
    return round(float(ret_n), 2), round(float(z), 2)


def save_chain_signals_cache(payload: dict[str, Any], path: Path = CHAIN_CACHE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = {
        "cached_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **payload,
    }
    path.write_text(json.dumps(wrapped, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_chain_signals_cache(path: Path = CHAIN_CACHE_PATH, max_age_hours: float = 18.0) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        ts = raw.get("cached_at_utc")
        if ts:
            dt = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            age_h = (datetime.now(tz=timezone.utc) - dt).total_seconds() / 3600.0
            if age_h <= max_age_hours:
                return raw
    except Exception:
        return None
    return None


def compute_chain_lead_lag_signals(
    chain_id: str = "ALL",
    *,
    lookback_days: int = 5,
    impulse_z_threshold: float = 1.5,
    use_precomputed_cache: bool = True,
    mds=None,
    ohlcv_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """扫描美港股产业链龙头异动与下游反应缺口，输出可验证的领先-滞后传导信号（优先秒读预计算缓存）。"""
    key = (chain_id or "ALL").strip().upper()
    selected_chains = (
        list(CHAIN_GRAPH.keys()) if key == "ALL" else ([key] if key in CHAIN_GRAPH else [])
    )
    if not selected_chains:
        return {
            "error": f"未知产业链 ID '{chain_id}'，可选: ALL, {', '.join(CHAIN_GRAPH.keys())}",
            "signals": [],
        }

    # 优先读取预计算缓存（<50ms 热路径，解决 Render 冷启动 12s 拉价问题）
    if (
        use_precomputed_cache
        and ohlcv_override is None
        and lookback_days == 5
        and abs(impulse_z_threshold - 1.5) < 1e-6
    ):
        cached = load_chain_signals_cache()
        if cached and isinstance(cached.get("all_signals"), list):
            sigs = [s for s in cached["all_signals"] if key == "ALL" or s.get("chain_id") == key]
            act = [s for s in sigs if s.get("signal_type") in {"CONTAGION_RISK", "CATCH_UP_LONG"}]
            return {
                "source_mode": "precomputed_cache",
                "cached_at_utc": cached.get("cached_at_utc"),
                "lookback_days": lookback_days,
                "impulse_z_threshold": impulse_z_threshold,
                "gap_formula_note": cached.get("gap_formula_note", ""),
                "total_edges_evaluated": len(sigs),
                "actionable_count": len(act),
                "actionable_signals": act,
                "all_signals": sigs,
                "summary": f"[预计算缓存 {cached.get('cached_at_utc')}] 扫描 {len(sigs)} 条传导边，发现 {len(act)} 条显著缺口信号。",
            }

    if mds is None and ohlcv_override is None:
        from quant_studio.data.cache import MarketDataService

        mds = MarketDataService()

    # 收集唯一标的并只拉取一次 6mo 日线
    all_tickers: set[str] = set()
    for cid in selected_chains:
        for e in CHAIN_GRAPH[cid]["edges"]:
            all_tickers.add(normalize_ticker(e.leader))
            all_tickers.add(normalize_ticker(e.follower))

    metrics_map: dict[str, tuple[float | None, float | None]] = {}
    for tk in sorted(all_tickers):
        try:
            if ohlcv_override is not None and tk in ohlcv_override:
                df = ohlcv_override[tk]
            elif mds is not None:
                df = mds.get_ohlcv(tk, period="6mo")
            else:
                df = None
            if df is not None and not df.empty:
                metrics_map[tk] = _calc_return_and_zscore(df["Close"].values, lookback_days=lookback_days)
            else:
                metrics_map[tk] = (None, None)
        except Exception:
            metrics_map[tk] = (None, None)

    signals: list[dict[str, Any]] = []
    for cid in selected_chains:
        cmeta = CHAIN_GRAPH[cid]
        for edge in cmeta["edges"]:
            l_tk = normalize_ticker(edge.leader)
            f_tk = normalize_ticker(edge.follower)
            l_ret, l_z = metrics_map.get(l_tk, (None, None))
            f_ret, f_z = metrics_map.get(f_tk, (None, None))
            if l_ret is None or f_ret is None or l_z is None:
                continue

            expected_follower_ret = round(l_ret * edge.exposure_weight, 2)
            propagation_gap_pct = round(expected_follower_ret - f_ret, 2)

            if l_z >= impulse_z_threshold and propagation_gap_pct >= 2.5:
                signal_type = "CATCH_UP_LONG"
                gap_semantics = "BULLISH_CATCH_UP_GAP"
                action_hint = (
                    f"龙头 {l_tk} 近{lookback_days}日大涨 {l_ret:+.1f}% (Z={l_z:+.2f})，下游 {f_tk} 仅动 {f_ret:+.1f}%，"
                    f"存在 +{propagation_gap_pct:.1f}% 补涨反应缺口（典型时滞 {edge.typical_lag_days} 日，仍须过 fail-closed 门槛）。"
                )
            elif l_z <= -impulse_z_threshold and propagation_gap_pct <= -2.5:
                signal_type = "CONTAGION_RISK"
                gap_semantics = "BEARISH_CONTAGION_GAP"
                action_hint = (
                    f"⚠️ 龙头 {l_tk} 近{lookback_days}日大跌 {l_ret:+.1f}% (Z={l_z:+.2f})，下游 {f_tk} 尚未充分补跌 ({f_ret:+.1f}%)，"
                    f"存在 {propagation_gap_pct:.1f}% 传染补跌风险，谨慎抄底并优先检查止损！"
                )
            elif l_ret < 0 and propagation_gap_pct >= 2.5:
                signal_type = "SYNCED" if abs(l_z) >= impulse_z_threshold else "NO_IMPULSE"
                gap_semantics = "FOLLOWER_OVERSHOT_DOWN"
                action_hint = (
                    f"龙头 {l_tk} 下跌 {l_ret:+.1f}%（预期传导 {expected_follower_ret:+.1f}%），"
                    f"但下游 {f_tk} 已跌 {f_ret:+.1f}%（超跌 {propagation_gap_pct:.1f}%），非补涨缺口。"
                )
            elif l_ret > 0 and propagation_gap_pct <= -2.5:
                signal_type = "SYNCED" if abs(l_z) >= impulse_z_threshold else "NO_IMPULSE"
                gap_semantics = "FOLLOWER_OVERSHOT_UP"
                action_hint = (
                    f"龙头 {l_tk} 上涨 {l_ret:+.1f}%（预期传导 {expected_follower_ret:+.1f}%），"
                    f"下游 {f_tk} 已先涨 {f_ret:+.1f}%（超涨 {abs(propagation_gap_pct):.1f}%），谨防透支。"
                )
            elif abs(l_z) >= impulse_z_threshold:
                signal_type = "SYNCED"
                gap_semantics = "SYNCED"
                action_hint = f"龙头 {l_tk} ({l_ret:+.1f}%) 与下游 {f_tk} ({f_ret:+.1f}%) 已基本同步定价。"
            else:
                signal_type = "NO_IMPULSE"
                gap_semantics = "NEUTRAL"
                action_hint = "龙头未出现显著异动（|Z| < 1.5），无传导交易机会。"

            signals.append({
                "chain_id": cid,
                "chain_label": cmeta["label"],
                "leader": l_tk,
                "leader_name": get_ticker_name(l_tk),
                "follower": f_tk,
                "follower_name": get_ticker_name(f_tk),
                "leader_ret_pct": l_ret,
                "leader_zscore": l_z,
                "follower_ret_pct": f_ret,
                "follower_zscore": f_z,
                "exposure_weight": edge.exposure_weight,
                "typical_lag_days": edge.typical_lag_days,
                "expected_follower_ret_pct": expected_follower_ret,
                "propagation_gap_pct": propagation_gap_pct,
                "gap_semantics": gap_semantics,
                "signal_type": signal_type,
                "rationale": edge.rationale,
                "action_hint": action_hint,
            })

    # 将可操作信号（CONTAGION_RISK / CATCH_UP_LONG）排在最前
    prio = {"CONTAGION_RISK": 0, "CATCH_UP_LONG": 1, "SYNCED": 2, "NO_IMPULSE": 3}
    signals.sort(key=lambda x: (prio.get(x["signal_type"], 9), -abs(x["propagation_gap_pct"])))

    actionable = [s for s in signals if s["signal_type"] in {"CONTAGION_RISK", "CATCH_UP_LONG"}]
    return {
        "lookback_days": lookback_days,
        "impulse_z_threshold": impulse_z_threshold,
        "gap_formula_note": "propagation_gap_pct = expected_follower_ret_pct - follower_ret_pct（需结合 gap_semantics 解读：龙头大涨时正值为补涨缺口，龙头大跌时正值为下游已超跌）",
        "total_edges_evaluated": len(signals),
        "actionable_count": len(actionable),
        "actionable_signals": actionable,
        "all_signals": signals,
        "summary": (
            f"扫描 {len(signals)} 条美港股产业链传导边，发现 {len(actionable)} 条显著领先-滞后缺口信号"
            f"（传染预警 {sum(1 for s in actionable if s['signal_type'] == 'CONTAGION_RISK')} 条，"
            f"补涨观察 {sum(1 for s in actionable if s['signal_type'] == 'CATCH_UP_LONG')} 条）。"
        ),
    }
