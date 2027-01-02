from pydantic import BaseModel
from quant_studio.data.cache import MarketDataService
from quant_studio.data.macro_fred import MacroSnapshot, fetch_fred_macro
from quant_studio.indicators.technical import sma


class IndexStatus(BaseModel):
    symbol: str
    name: str
    last_price: float | None = None
    ma200: float | None = None
    above_ma200: bool | None = None
    change_20d_pct: float | None = None


class MarketRegimeReport(BaseModel):
    regime: str                  # RISK_ON / NEUTRAL / RISK_OFF
    regime_cn: str
    position_multiplier: float   # 建议仓位折算系数 (1.0 / 0.8 / 0.7 / 0.5)
    vix_level: float | None = None
    summary: str
    indices: list[IndexStatus] = []
    macro: MacroSnapshot | None = None


class MarketRegimeAnalyzer:
    """基于 SPY、QQQ、恒生指数(^HSI)、VIX 与 FRED 美债/信用利差判断宏观风险环境。"""

    def __init__(self, data_service: MarketDataService | None = None):
        self.data_service = data_service or MarketDataService()

    def evaluate(self) -> MarketRegimeReport:
        targets = [
            ("SPY", "标普500 (SPY)"),
            ("QQQ", "纳指100 (QQQ)"),
            ("^HSI", "恒生指数 (HSI)"),
        ]
        indices: list[IndexStatus] = []
        bull_count = 0
        valid_count = 0

        for sym, name in targets:
            try:
                df = self.data_service.get_ohlcv(sym, period="1y")
                if df.empty or len(df) < 20:
                    indices.append(IndexStatus(symbol=sym, name=name))
                    continue
                close = df["Close"]
                last_px = round(float(close.iloc[-1]), 2)
                ma200_val = float(sma(close, 200).iloc[-1]) if len(close) >= 200 else float(sma(close, 60).iloc[-1])
                above = last_px > ma200_val
                ref_20 = float(close.iloc[-21]) if len(close) >= 21 else float(close.iloc[0])
                chg_20d = round((last_px / ref_20 - 1) * 100, 2) if ref_20 > 0 else 0.0
                valid_count += 1
                if above:
                    bull_count += 1
                indices.append(
                    IndexStatus(
                        symbol=sym,
                        name=name,
                        last_price=last_px,
                        ma200=round(ma200_val, 2),
                        above_ma200=above,
                        change_20d_pct=chg_20d,
                    )
                )
            except Exception:
                indices.append(IndexStatus(symbol=sym, name=name))

        vix_val = None
        try:
            vix_df = self.data_service.get_ohlcv("^VIX", period="3mo")
            if not vix_df.empty:
                vix_val = round(float(vix_df["Close"].iloc[-1]), 2)
        except Exception:
            pass

        macro = fetch_fred_macro()

        # P1: VIX 22~28 区间线性平滑插值（1.0 -> 0.5），消除单点阈值跳变
        vix_mult = 1.0
        if vix_val is not None:
            if vix_val >= 28.0:
                vix_mult = 0.5
            elif vix_val > 22.0:
                vix_mult = round(1.0 - 0.5 * ((vix_val - 22.0) / 6.0), 2)

        if (vix_val is not None and vix_val >= 28) or macro.stress_level == "HIGH":
            regime, regime_cn, mult = "RISK_OFF", "高波动/流动性防御模式", 0.5
            summary = f"VIX={vix_val}，宏观流动性承压（{macro.summary}），建议将单票与总仓位折半。"
        elif valid_count > 0 and bull_count == 0:
            regime, regime_cn, mult = "RISK_OFF", "空头防御模式", 0.5
            summary = "美港股核心指数均位于年线（MA200）下方，建议严控仓位，以防守和超卖短线为主。"
        elif valid_count > 0 and bull_count >= 2 and (vix_val is None or vix_val < 22):
            if macro.stress_level == "ELEVATED":
                regime, regime_cn, mult = "NEUTRAL", "多头但利率承压", 0.8
                summary = f"股指趋势偏多，但宏观利率边际收紧（{macro.summary}），建议仓位打 8 折。"
            else:
                regime, regime_cn, mult = "RISK_ON", "多头进攻模式", 1.0
                summary = f"核心宽基指数站稳年线且 VIX/利率处于安全区，可按正常风控预算执行趋势策略。"
        else:
            mult = round(min(0.85, max(0.5, min(0.75, vix_mult) if vix_val is not None and vix_val > 22.0 else 0.7)), 2)
            regime, regime_cn = "NEUTRAL", "分化震荡模式"
            summary = f"市场结构分化或波动率抬升（VIX={vix_val}，{macro.summary}），建议单票仓位上限折算至 {int(mult * 100)}%。"

        return MarketRegimeReport(
            regime=regime,
            regime_cn=regime_cn,
            position_multiplier=mult,
            vix_level=vix_val,
            summary=summary,
            indices=indices,
            macro=macro,
        )
