"""Exact fixed-point arithmetic for YUKI amounts.

YUKI is settled to eight decimal places and rounded **down** (Section 16.4(4)
of the whitepaper): remainders are unissued and never carried over.  Every
amount in this package is a :class:`decimal.Decimal` quantised to ``1e-8``.

Floats are never accepted.  ``0.1 + 0.2`` style drift in a settlement engine
would silently change who gets paid, so the only entry points are ``int``,
``str``, ``Decimal`` and the helpers in this module.
"""

from __future__ import annotations

from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal, localcontext
from typing import Union

Number = Union[int, str, Decimal]

DECIMALS = 8
QUANTUM = Decimal("1e-8")
ATOMIC_PER_YUKI = 10**8
ZERO = Decimal("0")

#: Working precision for intermediate products and the 0.98**n decay.  Far
#: wider than the 8 decimals that survive settlement.
PRECISION = 80


class AmountError(ValueError):
    """Raised for malformed, negative or over-precise amounts."""


def _to_decimal(value: Number) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return Decimal(value)
    if isinstance(value, str):
        try:
            return Decimal(value)
        except Exception as exc:  # pragma: no cover - Decimal raises broadly
            raise AmountError(f"not a decimal amount: {value!r}") from exc
    raise AmountError(
        f"unsupported amount type {type(value).__name__}; "
        "pass int, str or Decimal (floats are rejected to preserve exactness)"
    )


def as_decimal(value: Number) -> Decimal:
    """Return ``value`` as an exact Decimal without rounding."""
    return _to_decimal(value)


def floor8(value: Number) -> Decimal:
    """Round ``value`` down to eight decimal places.

    This is the whitepaper's ``floor8`` (Section 16.5): reward amounts and the
    treasury issuance are floored, and the remainder is *unissued*.
    """
    with localcontext() as ctx:
        ctx.prec = PRECISION
        return _to_decimal(value).quantize(QUANTUM, rounding=ROUND_FLOOR)


def require_non_negative(value: Number, *, field: str = "amount") -> Decimal:
    d = _to_decimal(value)
    if d < ZERO:
        raise AmountError(f"{field} must not be negative: {d}")
    return d


def parse(value: Number, *, field: str = "amount", allow_negative: bool = False) -> Decimal:
    """Parse and validate an amount, rejecting more than eight decimals."""
    d = _to_decimal(value)
    if not allow_negative and d < ZERO:
        raise AmountError(f"{field} must not be negative: {d}")
    exponent = d.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -DECIMALS:
        raise AmountError(
            f"{field} has more than {DECIMALS} decimal places: {d}"
        )
    if not d.is_finite():
        raise AmountError(f"{field} must be finite: {d}")
    return d


def to_atomic(value: Number) -> int:
    """Convert to integer units of ``1e-8`` YUKI (flooring any excess)."""
    return int(floor8(require_non_negative(value)) * ATOMIC_PER_YUKI)


def from_atomic(atomic: int) -> Decimal:
    if isinstance(atomic, bool) or not isinstance(atomic, int):
        raise AmountError("atomic amounts must be integers")
    return floor8(Decimal(atomic) / ATOMIC_PER_YUKI)


def format_amount(value: Number, *, places: int = DECIMALS, rounding=ROUND_HALF_UP) -> str:
    """Render an amount for display with a fixed number of decimals.

    Display rounding is **not** settlement rounding.  The whitepaper's tables
    are printed to two decimals (``628.3478`` shows as ``628.35``) while
    settlement floors at eight decimals.  Keeping the two separate avoids the
    classic bug where a displayed total does not add up because each row was
    floored instead of rounded.
    """
    d = _to_decimal(value).quantize(Decimal(1).scaleb(-places), rounding=rounding)
    return f"{d:.{places}f}"


def format_yuki(value: Number, *, places: int = 2) -> str:
    """Render an amount for humans (2 decimals by default, as in the tables)."""
    return format_amount(value, places=places)
