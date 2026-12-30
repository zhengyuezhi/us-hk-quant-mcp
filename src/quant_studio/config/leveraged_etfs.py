from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from quant_studio.config.markets import normalize_ticker


@dataclass(frozen=True)
class LeveragedEtfSpec:
    ticker: str
    underlying: str
    leverage: float       # +3.0 表示 3 倍做多，-3.0 表示 3 倍做空
    label: str


LEVERAGED_ETF_MAP: dict[str, LeveragedEtfSpec] = {
    # 美股半导体
    "SOXL": LeveragedEtfSpec("SOXL", "SOXX", 3.0, "3x 做多半导体"),
    "SOXS": LeveragedEtfSpec("SOXS", "SOXX", -3.0, "3x 做空半导体"),
    # 美股纳指 100
    "TQQQ": LeveragedEtfSpec("TQQQ", "QQQ", 3.0, "3x 做多纳指100"),
    "SQQQ": LeveragedEtfSpec("SQQQ", "QQQ", -3.0, "3x 做空纳指100"),
    # 美股标普 500
    "UPRO": LeveragedEtfSpec("UPRO", "SPY", 3.0, "3x 做多标普500"),
    "SPXU": LeveragedEtfSpec("SPXU", "SPY", -3.0, "3x 做空标普500"),
    "SH": LeveragedEtfSpec("SH", "SPY", -1.0, "1x 做空标普500"),
    # 热门单股杠杆
    "NVDL": LeveragedEtfSpec("NVDL", "NVDA", 2.0, "2x 做多 NVDA"),
    "NVDS": LeveragedEtfSpec("NVDS", "NVDA", -1.5, "1.5x 做空 NVDA"),
    "TSLL": LeveragedEtfSpec("TSLL", "TSLA", 2.0, "2x 做多 TSLA"),
    "TSLS": LeveragedEtfSpec("TSLS", "TSLA", -1.0, "1x 做空 TSLA"),
    # 港股恒生科技 / 恒指杠杆反向
    "07226.HK": LeveragedEtfSpec("07226.HK", "03033.HK", 2.0, "2x 做多恒生科技"),
    "07552.HK": LeveragedEtfSpec("07552.HK", "03033.HK", -2.0, "2x 做空恒生科技"),
    "07200.HK": LeveragedEtfSpec("07200.HK", "^HSI", 2.0, "2x 做多恒生指数"),
    "07500.HK": LeveragedEtfSpec("07500.HK", "^HSI", -2.0, "2x 做空恒生指数"),
}


def get_leveraged_spec(ticker: str) -> LeveragedEtfSpec | None:
    return LEVERAGED_ETF_MAP.get(normalize_ticker(ticker).upper())


def _flip_status_mirror(status: str) -> str:
    swaps = [
        ("空转多确认", "多转空确认"),
        ("多转空确认", "空转多确认"),
        ("空转多预警", "多转空预警"),
        ("多转空预警", "空转空预警"),
        ("多头趋势延续", "空头趋势延续"),
        ("空头趋势延续", "多头趋势延续"),
    ]
    for src, dst in swaps:
        if src in status:
            if src == "多转空预警":
                return "🌱 空转多预警（底层顶背离映射）"
            return status.replace(src, dst)
    return status


def reconcile_etf_with_underlying(etf_report, proxy_report, spec: LeveragedEtfSpec):
    """
    用底层标的趋势校准杠杆/反向 ETF 的方向打分与状态，消除正反 ETF 逻辑不自洽，
    并在底层震荡时明确预警波动率损耗。
    """
    sign = 1.0 if spec.leverage > 0 else -1.0
    mapped_score = round(float(np.clip(proxy_report.direction_score * sign, -100.0, 100.0)), 1)

    reasons = list(etf_report.reasons)
    reasons.insert(
        0,
        f"🔗 底层校准({spec.label})：方向由底层 {spec.underlying}（得分 {proxy_report.direction_score:+.1f} / ADX {proxy_report.adx14:.1f}）镜像映射",
    )

    # 底层处于无趋势震荡市：杠杆 ETF 双边损耗，强制压制至观望
    if proxy_report.adx14 < 18.0:
        mapped_score = round(mapped_score * 0.45, 1)
        etf_report.direction_score = mapped_score
        etf_report.action = "⚪ 震荡损耗观望 (Decay Risk)"
        etf_report.flip_status = "⚠️ 底层无趋势震荡（杠杆双边损耗期）"
        etf_report.strategy_adjustment = (
            f"底层 {spec.underlying} ADX={proxy_report.adx14:.1f}<18 处于横盘震荡，"
            f"{abs(spec.leverage):.0f}x 杠杆/反向 ETF 存在显著波动率损耗，正反两头均建议空仓观望。"
        )
        etf_report.reasons = reasons[:5]
        return etf_report

    etf_report.direction_score = mapped_score
    etf_report.flip_status = proxy_report.flip_status if sign > 0 else _flip_status_mirror(proxy_report.flip_status)

    if mapped_score >= 45:
        etf_report.action = "🟢 建议做多 (Long)"
        etf_report.strategy_adjustment = (
            f"底层 {spec.underlying} 趋势明确，{spec.ticker} 顺势做多；杠杆标的严守止损 {etf_report.stop_loss}，禁止长拿抗单。"
        )
    elif mapped_score >= 20:
        etf_report.action = "🟩 偏多试仓 (Mild Long)"
        etf_report.strategy_adjustment = f"底层 {spec.underlying} 偏顺向，可轻仓试错，跌破 {etf_report.stop_loss} 坚决离场。"
    elif mapped_score <= -45:
        etf_report.action = "🔴 禁止做多/逢高离场 (Avoid)"
        etf_report.strategy_adjustment = f"底层 {spec.underlying} 处于反向强趋势，切勿左侧抄底 {spec.ticker}。"
    elif mapped_score <= -20:
        etf_report.action = "🟧 偏空减仓 (Mild Short)"
        etf_report.strategy_adjustment = f"底层趋势不利于 {spec.ticker}，已有持仓建议逢反抽减仓。"
    else:
        etf_report.action = "⚪ 震荡观望 (Neutral)"

    etf_report.reasons = reasons[:5]
    return etf_report
