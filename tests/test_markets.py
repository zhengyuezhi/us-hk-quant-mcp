import pytest

from quant_studio.config.markets import Market, detect_market, get_market_rule, normalize_ticker


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("700", "0700.HK"),
        ("0700", "0700.HK"),
        ("700.hk", "0700.HK"),
        ("06166.HK", "6166.HK"),
        ("9988.HK", "9988.HK"),
        (" nvda ", "NVDA"),
        ("brk.b", "BRK-B"),
        ("^HSI", "^HSI"),
    ],
)
def test_normalize_ticker(raw: str, expected: str) -> None:
    assert normalize_ticker(raw) == expected


def test_market_rules_us_vs_hk() -> None:
    assert detect_market("NVDA") == Market.US
    assert detect_market("0700.HK") == Market.HK

    us_rule = get_market_rule("NVDA")
    hk_rule = get_market_rule("700")

    assert us_rule.currency == "USD"
    assert us_rule.stamp_duty_rate == 0.0
    assert us_rule.min_trade_unit == 1

    assert hk_rule.currency == "HKD"
    assert hk_rule.stamp_duty_rate == pytest.approx(0.001)
    assert hk_rule.min_trade_unit == 100
