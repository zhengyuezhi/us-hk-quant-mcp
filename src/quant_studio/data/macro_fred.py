from datetime import datetime, timezone
from functools import lru_cache
import io
import logging
import urllib.request
import pandas as pd
from pydantic import BaseModel

logger = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


class MacroSnapshot(BaseModel):
    as_of_date: str | None = None
    us10y_yield_pct: float | None = None
    us10y_chg_20d_bps: float | None = None
    yield_curve_10y2y_pct: float | None = None
    hy_credit_spread_pct: float | None = None
    stress_level: str = "NORMAL"  # NORMAL / ELEVATED / HIGH
    summary: str = "宏观利率数据暂不可用"


def _fetch_fred_series(series_id: str, timeout: int = 10) -> pd.Series:
    url = FRED_CSV_URL.format(series_id=series_id)
    req = urllib.request.Request(url, headers={"User-Agent": "QuantStudioPro/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="ignore")
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] < 2:
        return pd.Series(dtype=float)
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["value"].sort_index()


@lru_cache(maxsize=8)
def _fetch_macro_cached(day_key: str) -> MacroSnapshot:
    us10y, chg_bps, curve_10y2y, hy_oas, latest_dt = None, None, None, None, None

    try:
        s10 = _fetch_fred_series("DGS10")
        if not s10.empty:
            us10y = round(float(s10.iloc[-1]), 2)
            latest_dt = s10.index[-1].strftime("%Y-%m-%d")
            if len(s10) >= 21:
                chg_bps = round((float(s10.iloc[-1]) - float(s10.iloc[-21])) * 100.0, 1)
    except Exception as exc:
        logger.warning("FRED DGS10 unavailable: %s", exc)

    try:
        s_curve = _fetch_fred_series("T10Y2Y")
        if not s_curve.empty:
            curve_10y2y = round(float(s_curve.iloc[-1]), 2)
    except Exception as exc:
        logger.warning("FRED T10Y2Y unavailable: %s", exc)

    try:
        s_hy = _fetch_fred_series("BAMLH0A0HYM2")
        if not s_hy.empty:
            hy_oas = round(float(s_hy.iloc[-1]), 2)
    except Exception as exc:
        logger.warning("FRED BAMLH0A0HYM2 unavailable: %s", exc)

    notes: list[str] = []
    stress = "NORMAL"

    if hy_oas is not None and hy_oas >= 5.0:
        stress = "HIGH"
        notes.append(f"高收益债信用利差扩大至 {hy_oas}%（≥5%），信用风险升温")
    elif hy_oas is not None and hy_oas >= 4.0:
        stress = "ELEVATED"
        notes.append(f"信用利差 {hy_oas}% 偏高")

    if us10y is not None and us10y >= 4.8:
        stress = "HIGH" if stress == "HIGH" else "ELEVATED"
        notes.append(f"10Y 美债利率 {us10y}% 压制科技与港股估值")
    elif chg_bps is not None and chg_bps >= 35:
        stress = "ELEVATED" if stress == "NORMAL" else stress
        notes.append(f"10Y 美债近 20 日急升 +{chg_bps}bps")

    if curve_10y2y is not None and curve_10y2y < 0:
        notes.append(f"10Y-2Y 收益率曲线倒挂（{curve_10y2y}%）")

    if not notes and (us10y is not None or hy_oas is not None):
        summary = f"美债 10Y={us10y}%，信用利差={hy_oas}%，美元流动性环境相对平稳。"
    elif notes:
        summary = "；".join(notes) + "。"
    else:
        summary = "宏观利率数据暂不可用，当前仅依赖股指与 VIX 评估。"

    return MacroSnapshot(
        as_of_date=latest_dt,
        us10y_yield_pct=us10y,
        us10y_chg_20d_bps=chg_bps,
        yield_curve_10y2y_pct=curve_10y2y,
        hy_credit_spread_pct=hy_oas,
        stress_level=stress,
        summary=summary,
    )


def fetch_fred_macro() -> MacroSnapshot:
    day_key = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    return _fetch_macro_cached(day_key)
