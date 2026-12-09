"""Dual-anchor primitives: model timeline + composite checkpoint anchor.

This module is deliberately pure and non-consensus.  It defines the data that a
future native BFT chain can commit in a block header, without changing the
current single-producer testnode.

Two commitments are kept separate:

* ``model_root`` is an append-only Merkle root over ``ModelRecord`` leaves.
* ``anchor_root`` binds ``ledger_root`` and ``model_root`` to a chain height,
  block hash and validator-set hash.  Bitcoin/OpenTimestamps anchors the
  ``anchor_root``; the model timeline remains independently verifiable.

The Bitcoin timestamp proves existence in time, not model quality, training
correctness, chain finality or data licensing.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable, Sequence

from . import canonical, merkle

DOMAIN_MODEL_LEAF = b"YUKI/model-record/v1"
DOMAIN_MODEL_EMPTY = b"YUKI/model-root-empty/v1"
DOMAIN_ANCHOR = b"YUKI/checkpoint-anchor/v1"

EMPTY_MODEL_ROOT = hashlib.sha256(DOMAIN_MODEL_EMPTY).digest()


class AnchorError(ValueError):
    pass


def _require_digest(value: str, field: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise AnchorError(f"{field} must be a 64-character hex digest")
    try:
        bytes.fromhex(text)
    except ValueError as exc:
        raise AnchorError(f"{field} must be valid hex") from exc
    return text.lower()


@dataclass(frozen=True)
class ModelRecord:
    model_id: str
    parent_model_id: str | None
    weights_sha256: str
    config_digest: str
    corpus_manifest_sha256: str
    code_commit: str
    eval_digest: str
    created_height: int
    creator: str
    signature: str = ""

    def __post_init__(self) -> None:
        if not self.model_id:
            raise AnchorError("model_id must not be empty")
        if self.parent_model_id is not None and not self.parent_model_id:
            raise AnchorError("parent_model_id must be None or non-empty")
        for name in ("weights_sha256", "config_digest", "corpus_manifest_sha256",
                     "eval_digest"):
            _require_digest(getattr(self, name), name)
        if not self.code_commit:
            raise AnchorError("code_commit must not be empty")
        if self.created_height < 0:
            raise AnchorError("created_height must not be negative")
        _require_digest(self.creator, "creator")
        if self.signature:
            _require_digest(self.signature, "signature")

    def payload(self) -> dict:
        return {
            "domain": "yuki-model-record/v1",
            "model_id": self.model_id,
            "parent_model_id": self.parent_model_id,
            "weights_sha256": self.weights_sha256.lower(),
            "config_digest": self.config_digest.lower(),
            "corpus_manifest_sha256": self.corpus_manifest_sha256.lower(),
            "code_commit": self.code_commit,
            "eval_digest": self.eval_digest.lower(),
            "created_height": int(self.created_height),
            "creator": self.creator.lower(),
            "signature": self.signature.lower(),
        }

    def leaf(self) -> bytes:
        # Use the repository's RFC 6962 leaf hash so the standard inclusion
        # verifier and the anchor root share exactly one tree convention.  The
        # model domain is inside the canonical payload.
        return merkle.leaf_hash(canonical.canonical_json(self.payload()))

    def digest(self) -> str:
        return self.leaf().hex()


class ModelTimeline:
    """Append-only in-memory model timeline with inclusion proofs."""

    def __init__(self, records: Iterable[ModelRecord] = ()) -> None:
        self._records: list[ModelRecord] = []
        self._by_id: dict[str, int] = {}
        for record in records:
            self.append(record)

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> tuple[ModelRecord, ...]:
        return tuple(self._records)

    def append(self, record: ModelRecord) -> int:
        if record.model_id in self._by_id:
            raise AnchorError(f"duplicate model_id: {record.model_id}")
        if record.parent_model_id is not None:
            if record.parent_model_id not in self._by_id:
                raise AnchorError(
                    f"unknown parent_model_id: {record.parent_model_id}")
        elif self._records:
            raise AnchorError("only the first model record may have no parent")
        index = len(self._records)
        self._records.append(record)
        self._by_id[record.model_id] = index
        return index

    def leaves(self) -> list[bytes]:
        return [record.leaf() for record in self._records]

    def root(self) -> bytes:
        if not self._records:
            return EMPTY_MODEL_ROOT
        return merkle.root(self.leaves())

    def root_hex(self) -> str:
        return self.root().hex()

    def proof(self, index: int) -> list[bytes]:
        if not 0 <= index < len(self._records):
            raise AnchorError(f"model index out of range: {index}")
        return merkle.audit_path(index, self.leaves())

    def verify(self, index: int, proof: Sequence[bytes] | None = None) -> bool:
        if not 0 <= index < len(self._records):
            return False
        proof = list(proof) if proof is not None else self.proof(index)
        return merkle.verify_inclusion(
            canonical.canonical_json(self._records[index].payload()),
            index=index,
            size=len(self._records),
            path=proof,
            expected_root=self.root(),
        )

    def index_of(self, model_id: str) -> int:
        try:
            return self._by_id[model_id]
        except KeyError as exc:
            raise AnchorError(f"unknown model_id: {model_id}") from exc

    def to_dict(self) -> dict:
        return {
            "domain": "yuki-model-timeline/v1",
            "model_root": self.root_hex(),
            "records": [record.payload() for record in self._records],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelTimeline":
        records = []
        for item in data.get("records", []):
            records.append(ModelRecord(
                model_id=str(item["model_id"]),
                parent_model_id=item.get("parent_model_id"),
                weights_sha256=str(item["weights_sha256"]),
                config_digest=str(item["config_digest"]),
                corpus_manifest_sha256=str(item["corpus_manifest_sha256"]),
                code_commit=str(item["code_commit"]),
                eval_digest=str(item["eval_digest"]),
                created_height=int(item["created_height"]),
                creator=str(item["creator"]),
                signature=str(item.get("signature", "")),
            ))
        timeline = cls(records)
        if "model_root" in data and timeline.root_hex() != data["model_root"]:
            raise AnchorError("model timeline root does not match records")
        return timeline


@dataclass(frozen=True)
class CheckpointAnchor:
    chain_id: int
    height: int
    block_hash: str
    ledger_root: str
    model_root: str
    validator_set_hash: str
    created_at: int

    def __post_init__(self) -> None:
        if self.chain_id < 0:
            raise AnchorError("chain_id must not be negative")
        if self.height < 0:
            raise AnchorError("height must not be negative")
        for name in ("block_hash", "ledger_root", "model_root", "validator_set_hash"):
            _require_digest(getattr(self, name), name)
        if self.created_at < 0:
            raise AnchorError("created_at must not be negative")

    def payload(self) -> dict:
        return {
            "domain": "yuki-checkpoint-anchor/v1",
            "chain_id": int(self.chain_id),
            "height": int(self.height),
            "block_hash": self.block_hash.lower(),
            "ledger_root": self.ledger_root.lower(),
            "model_root": self.model_root.lower(),
            "validator_set_hash": self.validator_set_hash.lower(),
            "created_at": int(self.created_at),
        }

    def root(self) -> bytes:
        return hashlib.sha256(
            DOMAIN_ANCHOR + b"|" + canonical.canonical_json(self.payload())
        ).digest()

    def root_hex(self) -> str:
        return self.root().hex()


@dataclass(frozen=True)
class AnchorBundle:
    """Public bundle for one dual anchor."""

    anchor: CheckpointAnchor
    model_index: int | None = None
    model_proof: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "domain": "yuki-dual-anchor-bundle/v1",
            "anchor": self.anchor.payload(),
            "anchor_root": self.anchor.root_hex(),
            "model_index": self.model_index,
            "model_proof": list(self.model_proof),
        }


def build_anchor(
    timeline: ModelTimeline,
    *,
    chain_id: int,
    height: int,
    block_hash: str,
    ledger_root: str,
    validator_set_hash: str,
    created_at: int,
    model_id: str | None = None,
) -> AnchorBundle:
    """Build a composite anchor and optional model inclusion proof."""
    anchor = CheckpointAnchor(
        chain_id=chain_id,
        height=height,
        block_hash=block_hash,
        ledger_root=ledger_root,
        model_root=timeline.root_hex(),
        validator_set_hash=validator_set_hash,
        created_at=created_at,
    )
    if model_id is None:
        return AnchorBundle(anchor=anchor)
    index = timeline.index_of(model_id)
    proof = timeline.proof(index)
    return AnchorBundle(
        anchor=anchor,
        model_index=index,
        model_proof=tuple(item.hex() for item in proof),
    )


def verify_bundle(bundle: AnchorBundle, timeline: ModelTimeline) -> bool:
    anchor = bundle.anchor
    if anchor.model_root != timeline.root_hex():
        return False
    if bundle.model_index is None:
        return True
    try:
        proof = [bytes.fromhex(item) for item in bundle.model_proof]
    except ValueError:
        return False
    return timeline.verify(bundle.model_index, proof)


def bundle_json(bundle: AnchorBundle) -> str:
    return json.dumps(bundle.to_dict(), sort_keys=True, separators=(",", ":"))
