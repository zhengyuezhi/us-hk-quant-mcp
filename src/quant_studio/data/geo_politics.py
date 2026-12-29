from datetime import datetime, timezone
from functools import lru_cache
import logging
from pydantic import BaseModel

from quant_studio.data.macro_fred import _fetch_fred_series

logger = logging.getLogger(__name__)


class GeoPoliticalReport(BaseModel):
    as_of_date: str
    us_epu_latest: float | None = None
    us_epu_30d_avg: float | None = None
    cn_epu_latest: float | None = None
    risk_level: str = "NORMAL"         # NORMAL / ELEVATED / HIGH_ALERT
    position_haircut: float = 1.0      # 政治面仓位折算系数 (1.0 / 0.85 / 0.70)
    summary: str = "政策与地缘不确定性处于常规区间。"


@lru_cache(maxsize=8)
def _fetch_geo_cached(day_key: str) -> GeoPoliticalReport:
    us_epu, us_avg30, cn_epu = None, None, None

    try:
        s_us = _fetch_fred_series("USEPUINDXD")
        if not s_us.empty:
            us_epu = round(float(s_us.iloc[-1]), 1)
            us_avg30 = round(float(s_us.tail(30).mean()), 1)
    except Exception as exc:
        logger.warning("FRED USEPUINDXD unavailable: %s", exc)

    try:
        s_cn = _fetch_fred_series("CHNMAINLANDEPU")
        if not s_cn.empty:
            cn_epu = round(float(s_cn.iloc[-1]), 1)
    except Exception as exc:
        logger.warning("FRED CHNMAINLANDEPU unavailable: %s", exc)

    risk = "NORMAL"
    haircut = 1.0
    notes: list[str] = []

    if us_avg30 is not None and us_avg30 >= 250:
        risk, haircut = "HIGH_ALERT", 0.70
        notes.append(f"美国政策不确定性 30日均值飙升至 {us_avg30}（≥250），谨防关税/政策突发冲击")
    elif us_avg30 is not None and us_avg30 >= 180:
        risk, haircut = "ELEVATED", 0.85
        notes.append(f"美国政策不确定性偏高（30日均值 {us_avg30}）")

    if cn_epu is not None and cn_epu >= 400:
        risk = "HIGH_ALERT" if risk == "HIGH_ALERT" else "ELEVATED"
        haircut = min(haircut, 0.80)
        notes.append(f"中国政策不确定性指数处于高位（{cn_epu}），港股风险溢价承压")

    summary = "；".join(notes) + "。" if notes else f"美政策不确定性(30D)={us_avg30}，中政策不确定性={cn_epu}，政治面相对平稳。"

    return GeoPoliticalReport(
        as_of_date=day_key,
        us_epu_latest=us_epu,
        us_epu_30d_avg=us_avg30,
        cn_epu_latest=cn_epu,
        risk_level=risk,
        position_haircut=haircut,
        summary=summary,
    )


def fetch_geopolitical_report() -> GeoPoliticalReport:
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _fetch_geo_cached(day_key)
