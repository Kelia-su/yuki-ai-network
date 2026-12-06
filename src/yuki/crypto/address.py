"""Account address commitment (whitepaper Section 20.8).

An address is a 256-bit *commitment* to the network, the signature suite and
both public keys.  It is computed once at registration; later transactions
identify the account by this commitment and resolve the current key version
from authenticated chain state, so the 1,344-byte public key never travels on
every transfer.

The commitment must stay stable across key rotation — a rotated account keeps
its identifier and appends to an authenticated history.  That is why rotation
is verified against the *current* keys, not by recomputing the address.
"""

from __future__ import annotations

import hashlib

from .. import canonical
from .hybrid import COMBINED_PUBLIC_KEY_BYTES, SUITE_NAME, HybridPublicKey

ADDRESS_BYTES = 32


class AddressError(ValueError):
    pass


def address_commitment(
    public_key: HybridPublicKey,
    *,
    network: str,
    suite: str = SUITE_NAME,
) -> bytes:
    """SHA-256 over a domain-separated encoding of (network, suite, keys)."""
    if not isinstance(network, str) or not network:
        raise AddressError("network must be a non-empty string")
    if not isinstance(suite, str) or not suite:
        raise AddressError("suite must be a non-empty string")
    if not isinstance(public_key, HybridPublicKey):
        raise AddressError("public_key must be a HybridPublicKey")
    payload = (
        canonical.blob(network.encode("utf-8"))
        + canonical.blob(suite.encode("utf-8"))
        + canonical.fixed(
            public_key.to_bytes(), COMBINED_PUBLIC_KEY_BYTES, field="public key"
        )
    )
    return hashlib.sha256(canonical.tagged(canonical.DOMAIN_ADDRESS, payload)).digest()


def format_address(address: bytes) -> str:
    """Display form: ``yki1`` + lowercase hex."""
    canonical.fixed(address, ADDRESS_BYTES, field="address")
    return "yki1" + address.hex()


def parse_address(text: str) -> bytes:
    if not isinstance(text, str):
        raise AddressError("address must be a string")
    body = text[4:] if text.startswith("yki1") else text
    if len(body) != ADDRESS_BYTES * 2:
        raise AddressError(f"address must be {ADDRESS_BYTES * 2} hex characters")
    try:
        return bytes.fromhex(body)
    except ValueError as exc:
        raise AddressError(f"address is not valid hex: {exc}") from exc
