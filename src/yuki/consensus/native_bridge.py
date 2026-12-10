"""Minimal bridge from a NativeNode settlement manifest to a SETTLE payload.

Only single-worker windows are supported. Multi-worker allocation and the live
NativeNode database write path are intentionally not claimed here.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR

UNIT = 10 ** 12


class BridgeError(ValueError):
    pass


def _units(value, field: str, *, allow_zero: bool = False) -> int:
    try:
        amount = Decimal(str(value))
    except Exception as exc:
        raise BridgeError(f"{field} is not a decimal amount") from exc
    if not amount.is_finite() or amount < 0 or (amount == 0 and not allow_zero):
        raise BridgeError(f"{field} must be {'non-negative' if allow_zero else 'positive'}")
    units = int((amount * UNIT).to_integral_value(rounding=ROUND_FLOOR))
    if units == 0 and not allow_zero:
        raise BridgeError(f"{field} rounds to zero units")
    return units


def _amount(value, field: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, dict):
        value = value.get("amount")
    if value is None:
        if allow_zero:
            return 0
        raise BridgeError(f"{field} is missing")
    return _units(value, field, allow_zero=allow_zero)


def settlement_payload_from_manifest(
    manifest: dict, *, worker: str, treasury_account: str,
    audit_account: str, founder_account: str,
) -> dict:
    """Build one SETTLE payload for a single-worker sealed manifest."""
    if not isinstance(manifest, dict):
        raise BridgeError("manifest must be an object")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or len(entries) != 1:
        raise BridgeError("only single-worker manifests are supported")
    entry = entries[0]
    if not isinstance(entry, dict):
        raise BridgeError("manifest entry is malformed")
    allocation = entry.get("allocation", entry.get("amount"))
    if allocation is None:
        raise BridgeError("manifest entry has no allocation/amount")
    if entry.get("account") is not None and str(entry["account"]).lower() != worker.lower():
        raise BridgeError("worker does not match manifest entry account")
    work_id = manifest.get("digest") or manifest.get("manifest_digest")
    if not isinstance(work_id, str) or len(work_id) != 64 or work_id != work_id.lower():
        raise BridgeError("manifest digest must be 64 lowercase hex characters")
    try:
        bytes.fromhex(work_id)
    except ValueError as exc:
        raise BridgeError("manifest digest must be valid hex") from exc
    audit_units = (_amount(manifest.get("audit"), "audit", allow_zero=True)
                   + _amount(manifest.get("surcharge"), "surcharge", allow_zero=True))
    return {
        "work_id": work_id,
        "manifest_digest": work_id,
        "worker": worker,
        "work": _units(allocation, "allocation"),
        "treasury_account": treasury_account,
        "treasury": _amount(manifest.get("treasury"), "treasury", allow_zero=True),
        "audit_account": audit_account,
        "audit": audit_units,
        "founder_account": founder_account,
        "founder": _amount(manifest.get("founder"), "founder", allow_zero=True),
    }
