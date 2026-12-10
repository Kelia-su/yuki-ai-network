"""Minimal bridge from a NativeNode settlement manifest to a SETTLE payload.

Only single-worker windows are supported. Multi-worker allocation and the live
NativeNode database write path are intentionally not claimed here.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR

UNIT = 10 ** 12


class BridgeError(ValueError):
    pass


def _units(value, field: str) -> int:
    try:
        amount = Decimal(str(value))
    except Exception as exc:
        raise BridgeError(f"{field} is not a decimal amount") from exc
    if not amount.is_finite() or amount <= 0:
        raise BridgeError(f"{field} must be positive")
    units = int((amount * UNIT).to_integral_value(rounding=ROUND_FLOOR))
    if units <= 0:
        raise BridgeError(f"{field} rounds to zero units")
    return units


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
    if not isinstance(entry, dict) or "allocation" not in entry:
        raise BridgeError("manifest entry is malformed")
    work_id = manifest.get("manifest_digest") or manifest.get("leaf_root")
    if not isinstance(work_id, str) or len(work_id) != 64:
        raise BridgeError("manifest digest must be 64 hex characters")
    return {
        "work_id": work_id,
        "worker": worker,
        "work": _units(entry["allocation"], "allocation"),
        "treasury_account": treasury_account,
        "treasury": _units(manifest.get("treasury", "0"), "treasury"),
        "audit_account": audit_account,
        "audit": _units(manifest.get("audit", "0"), "audit"),
        "founder_account": founder_account,
        "founder": _units(manifest.get("founder", "0"), "founder"),
    }
