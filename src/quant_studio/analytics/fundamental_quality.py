from pydantic import BaseModel, Field

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.fundamentals import fetch_fundamental_profile
from quant_studio.data.sec_edgar import fetch_sec_edgar_profile


class FundamentalQualityReport(BaseModel):
    ticker: str
    quality_score: float = 50.0          # 0 ~ 100
    grade: str = "B (中性)"
    red_flags: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)


def evaluate_fundamental_quality(ticker: str) -> FundamentalQualityReport:
    sym = normalize_ticker(ticker)
    score = 50.0
    red_flags: list[str] = []
    highlights: list[str] = []

    sec = fetch_sec_edgar_profile(sym) if not sym.endswith(".HK") else None
    fund = fetch_fundamental_profile(sym)

    if sec:
        # P1 A: 连续平滑质量打分（消除 14.9% vs 15.1% 悬崖与超大盘全贴顶 95 分饱和），且质量与估值解耦
        if sec.revenue_yoy_pct is not None:
            rev = float(sec.revenue_yoy_pct)
            score += max(-15.0, min(15.0, (rev - 5.0) * 0.6))
            if rev >= 15:
                highlights.append(f"营收高增长 (+{rev:.1f}%)")
            elif rev < 0:
                red_flags.append(f"营收同比萎缩 ({rev:.1f}%)")

        if sec.net_income_b is not None:
            if sec.net_income_b > 0:
                score += 6.0
            else:
                score -= 14.0
                red_flags.append(f"年度净利润亏损 ({sec.net_income_b}B)")

        if sec.roe_pct is not None:
            roe = float(sec.roe_pct)
            score += max(-12.0, min(14.0, (roe - 10.0) * 0.45))
            if roe >= 15:
                highlights.append(f"高 ROE 盈利能力 ({roe:.1f}%)")
            elif roe < 5:
                red_flags.append(f"ROE 偏低 ({roe:.1f}%)")

        if sec.cash_b is not None and sec.cash_b >= 2.0:
            score += 3.0
            highlights.append(f"现金储备充裕 ({sec.cash_b}B)")
    else:
        if fund.roe_pct is not None:
            roe = float(fund.roe_pct)
            score += max(-14.0, min(15.0, (roe - 8.0) * 0.5))
            if roe >= 12:
                highlights.append(f"ROE 稳健 ({roe:.1f}%)")
            elif roe < 0:
                red_flags.append(f"ROE 为负 ({roe:.1f}%)")

        if fund.pe_ttm is not None:
            if 0 < fund.pe_ttm <= 18:
                score += 8.0
                highlights.append(f"估值具备安全边际 (PE={fund.pe_ttm})")
            elif fund.pe_ttm > 60:
                score -= 8.0
                red_flags.append(f"估值偏高 (PE={fund.pe_ttm})")

        if fund.dividend_yield_pct is not None and fund.dividend_yield_pct >= 4.0:
            score += min(10.0, 4.0 + (float(fund.dividend_yield_pct) - 4.0) * 1.2)
            highlights.append(f"高股息保护 ({fund.dividend_yield_pct}%)")

    if fund.earnings_warning:
        red_flags.append(fund.earnings_warning)

    score = round(max(0.0, min(100.0, score)), 1)
    if score >= 75:
        grade = "A (优质基本面)"
    elif score >= 55:
        grade = "B (基本面稳健)"
    elif score >= 40:
        grade = "C (基本面偏弱)"
    else:
        grade = "D (基本面高危)"

    return FundamentalQualityReport(
        ticker=sym,
        quality_score=score,
        grade=grade,
        red_flags=red_flags,
        highlights=highlights,
    )
