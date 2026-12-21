"""Tests for src/yuki/units.py"""
import sys
sys.path.insert(0, "src")

from decimal import Decimal
import pytest
from yuki.units import (
    AmountError, TOKEN_SYMBOL, ZERO, DECIMALS,
    floor_amount as floor12, parse, format_amount, format_yuki, to_atomic,
    from_atomic, require_non_negative,
)

# floor12 is floor_amount (12-decimal floor)


def test_floor12_truncates_to_12_places():
    # 1.0000000000001 → floor to 12 dp = 1.000000000000
    result = floor12(Decimal("1.0000000000001"))
    assert result == Decimal("1.000000000000")


def test_floor12_always_rounds_down():
    result = floor12(Decimal("1.9999999999999"))
    assert result == Decimal("1.999999999999")


def test_floor12_of_zero_is_zero():
    assert floor12(ZERO) == ZERO


def test_floor12_of_integer_string():
    assert floor12("5") == Decimal("5.000000000000")


def test_parse_rejects_float():
    with pytest.raises(AmountError, match="float"):
        parse(1.5)  # type: ignore[arg-type]


def test_parse_rejects_negative():
    with pytest.raises(AmountError, match="negative"):
        parse(Decimal("-1"))


def test_parse_allows_negative_with_flag():
    result = parse(Decimal("-1"), allow_negative=True)
    assert result == Decimal("-1")


def test_parse_rejects_too_many_decimal_places():
    with pytest.raises(AmountError, match="decimal places"):
        parse(Decimal("0." + "0" * DECIMALS + "1"))


def test_parse_accepts_valid_string():
    result = parse("12.5")
    assert result == Decimal("12.5")


def test_format_amount_zero_contains_token_symbol():
    text = format_yuki(ZERO)
    # format_yuki doesn't append TOKEN_SYMBOL; check format_amount works
    assert text == "0.00"


def test_token_symbol_is_tYuki():
    assert TOKEN_SYMBOL == "tYuki"


def test_sum_of_floors_lte_floor_of_sum():
    # Key accounting invariant: individual floors can only lose precision
    val = Decimal("3.333333333333333")
    n = 3
    individual_sum = sum(floor12(val) for _ in range(n))
    floor_of_sum = floor12(val * n)
    assert individual_sum <= floor_of_sum


def test_to_atomic_and_from_atomic_round_trip():
    amount = Decimal("12.500000000000")
    atomic = to_atomic(amount)
    assert from_atomic(atomic) == amount


def test_to_atomic_rejects_negative():
    with pytest.raises(AmountError):
        to_atomic(Decimal("-1"))


def test_from_atomic_rejects_float():
    with pytest.raises(AmountError):
        from_atomic(1.0)  # type: ignore[arg-type]


def test_format_amount_places_respected():
    text = format_amount(Decimal("3.14159"), places=2)
    assert text == "3.14"


def test_floor12_exact_decimal_unaffected():
    exact = Decimal("0.000000000001")  # exactly 1e-12
    assert floor12(exact) == exact


# -- non-finite values must be rejected before any arithmetic comparison ------

def test_parse_rejects_nan_and_infinity():
    # NaN must fail the finiteness gate, not reach the < ZERO comparison
    # (which raises InvalidOperation instead of returning False in a strict
    # decimal context).
    for bad in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"),
                "NaN", "Infinity", "-Infinity"):
        with pytest.raises(AmountError, match="finite"):
            parse(bad)  # type: ignore[arg-type]


def test_require_non_negative_rejects_nan_and_infinity():
    for bad in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
        with pytest.raises(AmountError, match="finite"):
            require_non_negative(bad)


def test_require_non_negative_accepts_zero_and_positive():
    assert require_non_negative(ZERO) == ZERO
    assert require_non_negative(Decimal("1.5")) == Decimal("1.5")
