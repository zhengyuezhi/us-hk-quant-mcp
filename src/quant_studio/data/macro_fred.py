from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from quant_studio.ops.health_monitor import ProviderHealthMonitor

logger = logging.getLogger(__name__)

SERIES_IDS = ("DGS10", "T10Y2Y", "BAMLH0A0HYM2")
SNAPSHOT_PATHS = (
    Path("data/macro_snapshot.json"),
    Path("/tmp/quant_studio_macro_snapshot.json"),
)
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; QuantStudioPro/2.0)",
    "Accept": "text/csv,text/plain,*/*",
}

# 一旦 FRED 在线兜底触发超时/异常，10 分钟内不再发起在线请求，防止页面阻塞
_FRED_COOLDOWN_SEC = 600
_FRED_COOLDOWN_UNTIL = 0.0


@dataclass
class MacroReport:
    us10y_yield_pct: float | None = None
    yield_curve_10y2y_pct: float | None = None
    hy_credit_spread_pct: float | None = None
    us10y_date: str | None = None
    yield_curve_date: str | None = None
    hy_spread_date: str | None = None
    updated_at: str = "N/A"
    source: str = "snapshot"
    is_inverted: bool = False
    stress_level: str = "正常"
    position_multiplier: float = 1.0
    summary: str = ""
    warnings: list[str] = field(default_factory=list)

    # 兼容不同调用方可能使用的常用字段别名
    @property
    def dgs10_pct(self) -> float | None:
        return self.us10y_yield_pct

    @property
    def t10y2y_pct(self) -> float | None:
        return self.yield_curve_10y2y_pct

    @property
    def curve_10y2y_pct(self) -> float | None:
        return self.yield_curve_10y2y_pct

    @property
    def hy_spread_pct(self) -> float | None:
        return self.hy_credit_spread_pct

    @property
    def as_of_date(self) -> str:
        return self.updated_at


def _load_snapshot_file() -> tuple[dict[str, dict[str, Any]], str, str]:
    """优先读取本地离线宏观快照，返回 (values_dict, updated_at, source_tag)。"""
    t0 = time.perf_counter()
    for path in SNAPSHOT_PATHS:
        if not path.exists():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            values = raw.get("values") or raw.get("series") or {}
            updated_at = str(raw.get("updated_at") or raw.get("as_of_utc") or "未知")
            if isinstance(values, dict) and values:
                ProviderHealthMonitor.record(
                    "fred_snapshot",
                    ok=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return values, updated_at, f"snapshot:{path.name}"
        except Exception as exc:
            logger.warning("读取宏观快照失败 (%s): %s", path, exc)

    ProviderHealthMonitor.record(
        "fred_snapshot",
        ok=False,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        degraded=True,
        error="macro_snapshot.json 缺失或为空",
    )
    return {}, "未生成", "missing_snapshot"


def _fetch_fred_live_fast(series_id: str, timeout: float = 2.5) -> tuple[float, str] | None:
    """极短超时在线兜底；单次失败即进入冷却期，绝不拖慢 UI 渲染。"""
    global _FRED_COOLDOWN_UNTIL
    if time.time() < _FRED_COOLDOWN_UNTIL:
        return None

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout)
        resp.raise_for_status()
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        for ln in reversed(lines[1:]):
            parts = ln.split(",")
            if len(parts) == 2 and parts[1] not in {".", "", "NaN"}:
                return float(parts[1]), parts[0]
    except Exception as exc:
        _FRED_COOLDOWN_UNTIL = time.time() + _FRED_COOLDOWN_SEC
        logger.warning("FRED %s 在线兜底失败，已进入 %ds 冷却: %s", series_id, _FRED_COOLDOWN_SEC, exc)
    return None


def _extract_value(values: dict[str, dict[str, Any]], series_id: str) -> tuple[float | None, str | None]:
    item = values.get(series_id)
    if not isinstance(item, dict):
        return None, None
    val = item.get("value")
    obs_date = item.get("obs_date") or item.get("date")
    try:
        return (round(float(val), 2) if val is not None else None), (str(obs_date) if obs_date else None)
    except Exception:
        return None, None


def fetch_fred_macro(allow_live_fallback: bool | None = None) -> MacroReport:
    """
    获取 FRED 核心美元流动性指标（DGS10 / T10Y2Y / BAMLH0A0HYM2）。
    默认严格只读离线快照（零阻塞）；如需在快照缺项时尝试 2.5s 快速直连，可传 allow_live_fallback=True
    或设置环境变量 QS_FRED_LIVE_FALLBACK=1。
    """
    if allow_live_fallback is None:
        allow_live_fallback = os.getenv("QS_FRED_LIVE_FALLBACK", "0").strip() == "1"

    values, updated_at, source_tag = _load_snapshot_file()
    warnings: list[str] = []

    us10y, d_10y = _extract_value(values, "DGS10")
    t10y2y, d_curve = _extract_value(values, "T10Y2Y")
    hy_spread, d_hy = _extract_value(values, "BAMLH0A0HYM2")

    # 仅在显式开启在线兜底且快照缺项时，执行单次短超时拉取
    if allow_live_fallback:
        if us10y is None:
            res = _fetch_fred_live_fast("DGS10")
            if res is not None:
                us10y, d_10y = round(res[0], 2), res[1]
                source_tag = "hybrid_live"
        if t10y2y is None:
            res = _fetch_fred_live_fast("T10Y2Y")
            if res is not None:
                t10y2y, d_curve = round(res[0], 2), res[1]
                source_tag = "hybrid_live"
        if hy_spread is None:
            res = _fetch_fred_live_fast("BAMLH0A0HYM2")
            if res is not None:
                hy_spread, d_hy = round(res[0], 2), res[1]
                source_tag = "hybrid_live"

    if us10y is None:
        warnings.append("DGS10 (10Y美债) 缺失")
    if t10y2y is None:
        warnings.append("T10Y2Y (10Y-2Y利差) 缺失")
    if hy_spread is None:
        warnings.append("BAMLH0A0HYM2 (高收益债利差) 缺失")

    # 宏观流动性压力评估与仓位折算
    mult = 1.0
    if us10y is not None:
        if us10y >= 4.75:
            mult -= 0.10
        elif us10y >= 4.50:
            mult -= 0.05

    is_inverted = bool(t10y2y is not None and t10y2y < 0.0)
    if t10y2y is not None:
        if t10y2y < -0.20:
            mult -= 0.10
        elif t10y2y < 0.0:
            mult -= 0.05

    if hy_spread is not None:
        if hy_spread >= 5.0:
            mult -= 0.20
        elif hy_spread >= 4.0:
            mult -= 0.10

    mult = round(max(0.55, min(1.0, mult)), 2)
    if mult <= 0.70:
        stress_level = "高压力"
    elif mult <= 0.85:
        stress_level = "偏紧"
    else:
        stress_level = "宽松/正常"

    parts = [
        f"10Y美债 {us10y}%" if us10y is not None else "10Y美债 N/A",
        f"10Y-2Y {t10y2y:+.2f}%" if t10y2y is not None else "10Y-2Y N/A",
        f"HY利差 {hy_spread}%" if hy_spread is not None else "HY利差 N/A",
    ]
    summary = f"美元流动性{stress_level}（{' / '.join(parts)}，来源 {source_tag}）"

    return MacroReport(
        us10y_yield_pct=us10y,
        yield_curve_10y2y_pct=t10y2y,
        hy_credit_spread_pct=hy_spread,
        us10y_date=d_10y,
        yield_curve_date=d_curve,
        hy_spread_date=d_hy,
        updated_at=updated_at,
        source=source_tag,
        is_inverted=is_inverted,
        stress_level=stress_level,
        position_multiplier=mult,
        summary=summary,
        warnings=warnings,
    )


class FredMacroClient:
    """类风格调用兼容封装。"""

    def __init__(self, allow_live_fallback: bool | None = None) -> None:
        self.allow_live_fallback = allow_live_fallback

    def fetch(self) -> MacroReport:
        return fetch_fred_macro(allow_live_fallback=self.allow_live_fallback)

    def evaluate(self) -> MacroReport:
        return self.fetch()


# 常见函数与类名别名兼容（防止外部模块以不同名称导入）
MacroLiquidityReport = MacroReport
FredMacroReport = MacroReport
MacroSnapshot = MacroReport
FredMacroService = FredMacroClient
fetch_macro_liquidity = fetch_fred_macro
fetch_macro_report = fetch_fred_macro
fetch_macro_snapshot = fetch_fred_macro
get_macro_snapshot = fetch_fred_macro
