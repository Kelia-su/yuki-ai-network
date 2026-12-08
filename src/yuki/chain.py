"""Block headers that commit to the previous block and to a settlement batch.

A block here is a *settlement window* with a hash commitment, not a consensus
block: nobody votes on it, but the chain of hashes makes the settlement history
append-only and detectable if rewritten.

Each header binds:

* ``index`` and the previous header's hash (chain linkage);
* the settlement window it settles (day, block, cap, denominator);
* the settlement manifest digest and the Merkle root of its allocations;
* a slot number so a block can be tied to wall-clock time (14.4 min per block
  for 100 blocks a day).
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass

from . import canonical, units

GENESIS_PREVIOUS = "0" * 64
BLOCKS_PER_DAY = 100
SECONDS_PER_BLOCK = 24 * 60 * 60 // BLOCKS_PER_DAY  # 864 s


def epoch_for_height(height: int) -> int:
    """Epoch index for a 1-based block height.

    Heights 1..100 are epoch 0, 101..200 epoch 1, and so on.  Height 0 is
    pre-genesis and belongs to epoch 0.
    """
    if isinstance(height, bool) or not isinstance(height, int):
        raise ChainError("height must be an integer")
    if height < 0:
        raise ChainError("height must not be negative")
    if height == 0:
        return 0
    return (height - 1) // BLOCKS_PER_DAY


def epoch_start_height(epoch: int) -> int:
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ChainError("epoch must be a non-negative integer")
    return 1 + epoch * BLOCKS_PER_DAY


def epoch_end_height(epoch: int) -> int:
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ChainError("epoch must be a non-negative integer")
    return (epoch + 1) * BLOCKS_PER_DAY


class ChainError(ValueError):
    pass


@dataclass(frozen=True)
class BlockHeader:
    index: int
    previous_hash: str
    slot: int
    day: int
    block: int
    cap: str
    denominator: str
    user_total: str
    treasury: str
    unissued: str
    manifest_digest: str
    leaf_root: str
    producer: str = ""
    signature: str = ""

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ChainError("index must not be negative")
        for name in ("previous_hash", "manifest_digest", "leaf_root"):
            value = getattr(self, name)
            if len(value) != 64:
                raise ChainError(f"{name} must be a 64-character digest")

    def payload(self) -> dict:
        return {
            "version": 1,
            "index": self.index,
            "previous_hash": self.previous_hash,
            "slot": self.slot,
            "day": self.day,
            "block": self.block,
            "cap": self.cap,
            "denominator": self.denominator,
            "user_total": self.user_total,
            "treasury": self.treasury,
            "unissued": self.unissued,
            "manifest_digest": self.manifest_digest,
            "leaf_root": self.leaf_root,
            "producer": self.producer,
        }

    @property
    def hash(self) -> str:
        return hashlib.sha256(
            canonical.tagged(b"YUKI/v0.7/block-header", canonical.canonical_json(self.payload()))
        ).hexdigest()

    def to_dict(self) -> dict:
        return {**self.payload(), "signature": self.signature, "hash": self.hash}

    @classmethod
    def from_dict(cls, data: dict) -> "BlockHeader":
        header = cls(
            index=int(data["index"]),
            previous_hash=str(data["previous_hash"]),
            slot=int(data["slot"]),
            day=int(data["day"]),
            block=int(data["block"]),
            cap=str(data["cap"]),
            denominator=str(data["denominator"]),
            user_total=str(data["user_total"]),
            treasury=str(data["treasury"]),
            unissued=str(data["unissued"]),
            manifest_digest=str(data["manifest_digest"]),
            leaf_root=str(data["leaf_root"]),
            producer=str(data.get("producer", "")),
            signature=str(data.get("signature", "")),
        )
        if data.get("hash") != header.hash:
            raise ChainError(f"block {header.index} hash does not match its contents")
        return header


def _signing_bytes(header: BlockHeader) -> bytes:
    return canonical.tagged(b"YUKI/v0.7/block-sign", header.hash.encode())


def build_block(previous: BlockHeader | None, manifest, *, slot: int, signer=None) -> BlockHeader:
    """Create the header for ``manifest``, linked to ``previous``."""
    index = 0 if previous is None else previous.index + 1
    previous_hash = GENESIS_PREVIOUS if previous is None else previous.hash
    return BlockHeader(
        index=index,
        previous_hash=previous_hash,
        slot=slot,
        day=manifest.day,
        block=manifest.day,
        cap=units.format_amount(manifest.cap),
        denominator=units.format_amount(manifest.denominator),
        user_total=units.format_amount(manifest.user_total),
        treasury=units.format_amount(manifest.treasury),
        unissued=units.format_amount(manifest.unissued),
        manifest_digest=manifest.digest.hex(),
        leaf_root=manifest.leaf_root.hex(),
        producer=(signer.public_key.to_bytes().hex() if signer is not None else ""),
    )


def sign_block(header: BlockHeader, signer) -> BlockHeader:
    """Attach the producer's hybrid signature over the header hash."""
    from .crypto.hybrid import HybridKeyPair

    if not isinstance(signer, HybridKeyPair):
        raise ChainError("signer must be a HybridKeyPair")
    if header.producer != signer.public_key.to_bytes().hex():
        raise ChainError("header producer does not match the signing key")
    signature = signer.sign(_signing_bytes(header), ctx=b"YUKI/v0.7/block-sign")
    return dataclasses.replace(header, signature=signature.to_bytes().hex())


def verify_block(header: BlockHeader, public_key) -> None:
    """Check the producer's signature over the header hash."""
    from .crypto.hybrid import HybridSignature

    if not header.signature:
        raise ChainError(f"block {header.index} is unsigned")
    if header.producer != public_key.to_bytes().hex():
        raise ChainError(f"block {header.index} was produced by a different key")
    signature = HybridSignature.from_bytes(bytes.fromhex(header.signature))
    from .crypto.hybrid import verify as hybrid_verify

    hybrid_verify(
        public_key, _signing_bytes(header), signature, ctx=b"YUKI/v0.7/block-sign"
    )


def verify_chain(headers: list[BlockHeader]) -> None:
    """Raise if any link, index or hash is inconsistent."""
    previous: BlockHeader | None = None
    for header in headers:
        if previous is None:
            if header.index != 0 or header.previous_hash != GENESIS_PREVIOUS:
                raise ChainError("first block must be index 0 with the genesis predecessor")
        else:
            if header.index != previous.index + 1:
                raise ChainError(f"block {header.index} follows {previous.index}")
            if header.previous_hash != previous.hash:
                raise ChainError(f"block {header.index} does not link to block {previous.index}")
            if header.slot <= previous.slot:
                raise ChainError(f"block {header.index} slot is not after its predecessor")
        # Recomputation happens in from_dict / on access; touch it explicitly.
        _ = header.hash
        previous = header


def slot_for(timestamp: float) -> int:
    """Wall-clock slot, 14.4 minutes per block."""
    return int(timestamp // SECONDS_PER_BLOCK)


HeaderWithSignature = dataclasses.replace
