"""Dual-anchor primitives: model timeline + composite checkpoint anchor.

This module is deliberately pure and non-consensus.  It defines the data that a
future native BFT chain can commit in a block header, without changing the
current single-producer testnode.

Two commitments are kept separate:

* ``model_root`` is an append-only Merkle root over ``ModelRecord`` leaves.
* ``anchor_root`` binds ``ledger_root`` and ``model_root`` to a chain height,
  block hash and validator-set hash.  Bitcoin/OpenTimestamps anchors the
  ``anchor_root``; the model timeline remains independently verifiable.

Hashes use the repository's length-prefixed ``canonical.tagged`` domain
separation.  Hex digests are strict lowercase 64-character strings; whitespace
and uppercase are rejected rather than silently normalized.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from . import canonical, merkle

DOMAIN_MODEL_LEAF = b"YUKI/model-record/v1"
DOMAIN_MODEL_EMPTY = b"YUKI/model-root-empty/v1"
DOMAIN_ANCHOR = b"YUKI/checkpoint-anchor/v1"
MODEL_TIMELINE_DOMAIN = "yuki-model-timeline/v1"
MAX_SIGNATURE_HEX = 16384

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX_SIG = re.compile(r"^[0-9a-f]*$")

EMPTY_MODEL_ROOT = hashlib.sha256(
    canonical.tagged(DOMAIN_MODEL_EMPTY, b"empty")
).digest()


class AnchorError(ValueError):
    pass


def _require_digest(value: str, field: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise AnchorError(
            f"{field} must be exactly 64 lowercase hex characters")
    if len(bytes.fromhex(value)) != 32:
        raise AnchorError(f"{field} must decode to 32 bytes")
    return value


def _require_signature(value: str, field: str) -> str:
    if not isinstance(value, str) or not _HEX_SIG.fullmatch(value):
        raise AnchorError(f"{field} must be lowercase hex")
    if len(value) > MAX_SIGNATURE_HEX:
        raise AnchorError(f"{field} is unreasonably long")
    if len(value) % 2:
        raise AnchorError(f"{field} must have an even number of hex characters")
    return value


def _require_int(value: int, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise AnchorError(f"{field} must be an integer >= {minimum}")
    return value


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
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise AnchorError("model_id must be a non-empty string")
        if self.parent_model_id is not None:
            if (not isinstance(self.parent_model_id, str)
                    or not self.parent_model_id.strip()):
                raise AnchorError("parent_model_id must be None or a non-empty string")
        for name in ("weights_sha256", "config_digest", "corpus_manifest_sha256",
                     "eval_digest"):
            _require_digest(getattr(self, name), name)
        if not isinstance(self.code_commit, str) or not self.code_commit.strip():
            raise AnchorError("code_commit must be a non-empty string")
        _require_int(self.created_height, "created_height")
        _require_digest(self.creator, "creator")
        _require_signature(self.signature, "signature")

    def body(self, *, include_signature: bool = True) -> dict:
        payload = {
            "domain": "yuki-model-record/v1",
            "model_id": self.model_id,
            "parent_model_id": self.parent_model_id,
            "weights_sha256": self.weights_sha256,
            "config_digest": self.config_digest,
            "corpus_manifest_sha256": self.corpus_manifest_sha256,
            "code_commit": self.code_commit,
            "eval_digest": self.eval_digest,
            "created_height": self.created_height,
            "creator": self.creator,
        }
        if include_signature:
            payload["signature"] = self.signature
        return payload

    def payload(self) -> dict:
        return self.body(include_signature=True)

    def signing_payload(self) -> dict:
        return self.body(include_signature=False)

    def signing_digest(self) -> bytes:
        return hashlib.sha256(canonical.tagged(
            DOMAIN_MODEL_LEAF, canonical.canonical_json(self.signing_payload())
        )).digest()

    def leaf(self) -> bytes:
        # Use the repository's RFC 6962 leaf hash so the standard inclusion
        # verifier and the anchor root share exactly one tree convention.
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
        if not isinstance(record, ModelRecord):
            raise AnchorError("record must be a ModelRecord")
        if record.model_id in self._by_id:
            raise AnchorError(f"duplicate model_id: {record.model_id}")
        if record.parent_model_id is not None:
            if record.parent_model_id not in self._by_id:
                raise AnchorError(
                    f"unknown parent_model_id: {record.parent_model_id}")
            parent = self._records[self._by_id[record.parent_model_id]]
            if record.created_height < parent.created_height:
                raise AnchorError("model height must not precede its parent")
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
        if isinstance(index, bool) or not isinstance(index, int):
            raise AnchorError("model index must be an integer")
        if not 0 <= index < len(self._records):
            raise AnchorError(f"model index out of range: {index}")
        return merkle.audit_path(index, self.leaves())

    def verify(self, index: int, proof: Sequence[bytes] | None = None) -> bool:
        if isinstance(index, bool) or not isinstance(index, int):
            return False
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
            "domain": MODEL_TIMELINE_DOMAIN,
            "model_root": self.root_hex(),
            "records": [record.payload() for record in self._records],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelTimeline":
        if not isinstance(data, dict):
            raise AnchorError("model timeline must be an object")
        if data.get("domain") != MODEL_TIMELINE_DOMAIN:
            raise AnchorError("unexpected model timeline domain")
        raw_records = data.get("records")
        if not isinstance(raw_records, list):
            raise AnchorError("model timeline records must be a list")
        records = []
        string_fields = ("model_id", "weights_sha256", "config_digest",
                         "corpus_manifest_sha256", "code_commit", "eval_digest",
                         "creator", "signature")
        for item in raw_records:
            if not isinstance(item, dict):
                raise AnchorError("each model record must be an object")
            if item.get("domain") != "yuki-model-record/v1":
                raise AnchorError("unexpected model record domain")
            try:
                for name in string_fields:
                    if name == "signature" and name not in item:
                        continue
                    if not isinstance(item[name], str):
                        raise AnchorError(f"{name} must be a string")
                parent = item.get("parent_model_id")
                if parent is not None and not isinstance(parent, str):
                    raise AnchorError("parent_model_id must be a string or null")
                height = item["created_height"]
                if isinstance(height, bool) or not isinstance(height, int):
                    raise AnchorError("created_height must be an integer")
                records.append(ModelRecord(
                    model_id=item["model_id"],
                    parent_model_id=parent,
                    weights_sha256=item["weights_sha256"],
                    config_digest=item["config_digest"],
                    corpus_manifest_sha256=item["corpus_manifest_sha256"],
                    code_commit=item["code_commit"],
                    eval_digest=item["eval_digest"],
                    created_height=height,
                    creator=item["creator"],
                    signature=item.get("signature", ""),
                ))
            except KeyError as exc:
                raise AnchorError(f"missing model record field: {exc}") from exc
        try:
            timeline = cls(records)
        except (TypeError, ValueError) as exc:
            raise AnchorError(f"invalid model timeline: {exc}") from exc
        if "model_root" in data:
            if not isinstance(data["model_root"], str):
                raise AnchorError("model_root must be a string")
            _require_digest(data["model_root"], "model_root")
            if timeline.root_hex() != data["model_root"]:
                raise AnchorError("model timeline root does not match records")
        return timeline


@dataclass(frozen=True)
class CheckpointAnchor:
    chain_id: int
    height: int
    block_hash: str
    ledger_root: str
    model_root: str
    timeline_size: int
    validator_set_hash: str
    created_at: int

    def __post_init__(self) -> None:
        _require_int(self.chain_id, "chain_id")
        _require_int(self.height, "height")
        for name in ("block_hash", "ledger_root", "model_root", "validator_set_hash"):
            _require_digest(getattr(self, name), name)
        _require_int(self.timeline_size, "timeline_size")
        _require_int(self.created_at, "created_at")

    def payload(self) -> dict:
        return {
            "domain": "yuki-checkpoint-anchor/v1",
            "chain_id": self.chain_id,
            "height": self.height,
            "block_hash": self.block_hash,
            "ledger_root": self.ledger_root,
            "model_root": self.model_root,
            "timeline_size": self.timeline_size,
            "validator_set_hash": self.validator_set_hash,
            "created_at": self.created_at,
        }

    def root(self) -> bytes:
        return hashlib.sha256(canonical.tagged(
            DOMAIN_ANCHOR, canonical.canonical_json(self.payload())
        )).digest()

    def root_hex(self) -> str:
        return self.root().hex()


@dataclass(frozen=True)
class AnchorBundle:
    """Public bundle for one dual anchor."""

    anchor: CheckpointAnchor
    model_index: int | None = None
    model_proof: tuple[str, ...] = ()
    timeline_size: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.anchor, CheckpointAnchor):
            raise AnchorError("anchor must be a CheckpointAnchor")
        if isinstance(self.model_proof, (str, bytes)):
            raise AnchorError("model_proof must be a sequence of digest strings")
        proof = tuple(self.model_proof)
        object.__setattr__(self, "model_proof", proof)
        for item in proof:
            _require_digest(item, "model_proof")
        if self.model_index is not None:
            _require_int(self.model_index, "model_index")
            if self.timeline_size is None:
                object.__setattr__(self, "timeline_size", self.anchor.timeline_size)
            _require_int(self.timeline_size, "timeline_size")
            if self.timeline_size != self.anchor.timeline_size:
                raise AnchorError("bundle timeline_size does not match anchor")
            if self.model_index >= self.timeline_size:
                raise AnchorError("model_index is outside the timeline")
        else:
            if proof:
                raise AnchorError("model proof requires a model index")
            if self.timeline_size is None:
                object.__setattr__(self, "timeline_size", self.anchor.timeline_size)
            if self.timeline_size != self.anchor.timeline_size:
                raise AnchorError("bundle timeline_size does not match anchor")

    def to_dict(self) -> dict:
        return {
            "domain": "yuki-dual-anchor-bundle/v1",
            "anchor": self.anchor.payload(),
            "anchor_root": self.anchor.root_hex(),
            "model_index": self.model_index,
            "model_proof": list(self.model_proof),
            "timeline_size": self.timeline_size,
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
    if not isinstance(timeline, ModelTimeline):
        raise AnchorError("timeline must be a ModelTimeline")
    anchor = CheckpointAnchor(
        chain_id=chain_id,
        height=height,
        block_hash=block_hash,
        ledger_root=ledger_root,
        model_root=timeline.root_hex(),
        timeline_size=len(timeline),
        validator_set_hash=validator_set_hash,
        created_at=created_at,
    )
    if model_id is None:
        return AnchorBundle(anchor=anchor, timeline_size=len(timeline))
    index = timeline.index_of(model_id)
    proof = timeline.proof(index)
    return AnchorBundle(
        anchor=anchor,
        model_index=index,
        model_proof=tuple(item.hex() for item in proof),
        timeline_size=len(timeline),
    )


def verify_bundle(bundle: AnchorBundle, timeline: ModelTimeline) -> bool:
    if not isinstance(bundle, AnchorBundle) or not isinstance(timeline, ModelTimeline):
        return False
    anchor = bundle.anchor
    if anchor.model_root != timeline.root_hex():
        return False
    if anchor.timeline_size != len(timeline):
        return False
    if bundle.timeline_size != len(timeline):
        return False
    if bundle.model_index is None:
        return not bundle.model_proof
    if bundle.timeline_size != len(timeline):
        return False
    try:
        proof = [bytes.fromhex(item) for item in bundle.model_proof]
    except ValueError:
        return False
    return timeline.verify(bundle.model_index, proof)


def bundle_json(bundle: AnchorBundle) -> str:
    return canonical.canonical_json(bundle.to_dict()).decode("utf-8")
