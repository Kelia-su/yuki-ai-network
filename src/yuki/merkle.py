"""Merkle commitments for frozen settlement batches (Section 14.4).

This is RFC 6962/9162-style Merkle tree hashing, which the whitepaper's
"specify leaf/internal-node domain separation, byte encoding, tree ordering and
proof rules" demands:

* leaf hash   ``SHA-256(0x00 || DOMAIN_LEAF || data)``
* node hash   ``SHA-256(0x01 || DOMAIN_NODE || left || right)``
* tree shape  split at the largest power of two strictly less than ``n``

The important scope note: **a Merkle proof establishes inclusion in a root, not
truth**.  It cannot show that training happened, that an allocation was fair, or
that the evidence is retrievable.  Those still need independent review and
data-availability checks.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

from . import canonical

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"


class MerkleError(ValueError):
    pass


def _leaf_material(data: bytes) -> bytes:
    return LEAF_PREFIX + canonical.DOMAIN_MERKLE_LEAF + bytes(data)


def _node_material(left: bytes, right: bytes) -> bytes:
    return NODE_PREFIX + canonical.DOMAIN_MERKLE_NODE + left + right


def leaf_hash(data: bytes) -> bytes:
    if not isinstance(data, (bytes, bytearray)):
        raise MerkleError("leaf data must be bytes")
    return hashlib.sha256(_leaf_material(bytes(data))).digest()


def node_hash(left: bytes, right: bytes) -> bytes:
    canonical.fixed(left, 32, field="left child")
    canonical.fixed(right, 32, field="right child")
    return hashlib.sha256(_node_material(left, right)).digest()


def _split_point(n: int) -> int:
    """Largest power of two strictly less than ``n`` (RFC 6962 split)."""
    k = 1
    while k << 1 < n:
        k <<= 1
    return k


def root(leaves: Sequence[bytes]) -> bytes:
    """Merkle tree hash over pre-hashed leaf values."""
    values = list(leaves)
    if not values:
        raise MerkleError("cannot build a Merkle root over zero leaves")
    for value in values:
        canonical.fixed(value, 32, field="leaf hash")
    return _root(values)


def _root(hashes: list[bytes]) -> bytes:
    n = len(hashes)
    if n == 1:
        return hashes[0]
    k = _split_point(n)
    return node_hash(_root(hashes[:k]), _root(hashes[k:]))


def root_of_data(items: Sequence[bytes]) -> bytes:
    return root([leaf_hash(item) for item in items])


def audit_path(index: int, leaves: Sequence[bytes]) -> list[bytes]:
    """RFC 9162 inclusion path for ``index`` (bottom-up sibling hashes)."""
    values = list(leaves)
    if not values:
        raise MerkleError("cannot build a proof over zero leaves")
    if not 0 <= index < len(values):
        raise MerkleError(f"index {index} out of range for {len(values)} leaves")
    return _audit_path(index, values)


def _audit_path(m: int, hashes: list[bytes]) -> list[bytes]:
    n = len(hashes)
    if n == 1:
        return []
    k = _split_point(n)
    if m < k:
        return _audit_path(m, hashes[:k]) + [_root(hashes[k:])]
    return _audit_path(m - k, hashes[k:]) + [_root(hashes[:k])]


def verify_inclusion(
    leaf_data: bytes,
    *,
    index: int,
    size: int,
    path: Sequence[bytes],
    expected_root: bytes,
) -> bool:
    """Iterative RFC 9162 inclusion verification.

    Returns ``False`` for any malformed or non-matching input instead of
    raising; callers that want an error should check the boolean.
    """
    if size <= 0 or not 0 <= index < size:
        return False
    if not isinstance(expected_root, (bytes, bytearray)) or len(expected_root) != 32:
        return False
    running = leaf_hash(leaf_data)
    fn, sn = index, size - 1
    for sibling in path:
        if not isinstance(sibling, (bytes, bytearray)) or len(sibling) != 32:
            return False
        sibling = bytes(sibling)
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            running = node_hash(sibling, running)
            while fn & 1 == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            running = node_hash(running, sibling)
        fn >>= 1
        sn >>= 1
    return sn == 0 and running == bytes(expected_root)
