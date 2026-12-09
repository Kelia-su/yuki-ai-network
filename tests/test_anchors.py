"""Tests for the dual-anchor and plan-B consensus scaffolds."""
from __future__ import annotations

import hashlib

import pytest

from yuki import anchors
from yuki.anchors import AnchorBundle, CheckpointAnchor, ModelRecord, ModelTimeline
from yuki.consensus import (
    AppState,
    Block,
    BlockHeader,
    CommitCertificate,
    ConsensusError,
    Transaction,
    Vote,
    app_hash,
    block_tx_root,
)


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def model(model_id: str, parent: str | None, height: int = 0) -> ModelRecord:
    return ModelRecord(
        model_id=model_id,
        parent_model_id=parent,
        weights_sha256=digest("weights-" + model_id),
        config_digest=digest("config-" + model_id),
        corpus_manifest_sha256=digest("corpus-" + model_id),
        code_commit="commit-" + model_id,
        eval_digest=digest("eval-" + model_id),
        created_height=height,
        creator=digest("creator"),
    )


def test_model_timeline_root_and_inclusion_proofs():
    timeline = ModelTimeline()
    assert timeline.root() == anchors.EMPTY_MODEL_ROOT
    assert timeline.root_hex() == anchors.EMPTY_MODEL_ROOT.hex()
    first = timeline.append(model("m0", None))
    second = timeline.append(model("m1", "m0", 1))
    assert (first, second) == (0, 1)
    assert timeline.verify(0) and timeline.verify(1)
    assert timeline.verify(0, timeline.proof(0))
    assert timeline.root_hex() != anchors.EMPTY_MODEL_ROOT.hex()
    assert timeline.index_of("m1") == 1
    with pytest.raises(anchors.AnchorError):
        timeline.append(model("m1", "m0", 2))
    with pytest.raises(anchors.AnchorError):
        timeline.append(model("m2", "missing", 2))


def test_model_timeline_rejects_non_genesis_first_record():
    timeline = ModelTimeline()
    with pytest.raises(anchors.AnchorError):
        timeline.append(model("m0", "missing"))


def test_model_record_and_timeline_round_trip():
    timeline = ModelTimeline([model("m0", None), model("m1", "m0", 1)])
    restored = ModelTimeline.from_dict(timeline.to_dict())
    assert restored.root_hex() == timeline.root_hex()
    assert [r.digest() for r in restored.records] == [r.digest() for r in timeline.records]
    bad = timeline.to_dict()
    bad["model_root"] = "00" * 32
    with pytest.raises(anchors.AnchorError):
        ModelTimeline.from_dict(bad)


def test_anchor_root_binds_ledger_model_and_validator_set():
    timeline = ModelTimeline([model("m0", None), model("m1", "m0", 1)])
    first = CheckpointAnchor(
        chain_id=7, height=10, block_hash=digest("block"),
        ledger_root=digest("ledger"), model_root=timeline.root_hex(),
        validator_set_hash=digest("validators"), created_at=100)
    second = CheckpointAnchor(
        chain_id=7, height=10, block_hash=digest("block"),
        ledger_root=digest("other-ledger"), model_root=timeline.root_hex(),
        validator_set_hash=digest("validators"), created_at=100)
    assert first.root() != second.root()
    assert first.payload()["model_root"] == timeline.root_hex()


def test_dual_anchor_bundle_verifies_model_inclusion():
    timeline = ModelTimeline([model("m0", None), model("m1", "m0", 1)])
    bundle = anchors.build_anchor(
        timeline, chain_id=7, height=10, block_hash=digest("block"),
        ledger_root=digest("ledger"), validator_set_hash=digest("validators"),
        created_at=100, model_id="m1")
    assert anchors.verify_bundle(bundle, timeline)
    assert bundle.model_index == 1
    payload = bundle.to_dict()
    assert payload["anchor_root"] == bundle.anchor.root_hex()
    assert len(payload["model_proof"]) >= 1
    bad = AnchorBundle(
        anchor=bundle.anchor, model_index=bundle.model_index,
        model_proof=("00" * 32,))
    assert not anchors.verify_bundle(bad, timeline)


def test_empty_model_timeline_bundle_has_no_proof():
    timeline = ModelTimeline()
    bundle = anchors.build_anchor(
        timeline, chain_id=7, height=1, block_hash=digest("block"),
        ledger_root=digest("ledger"), validator_set_hash=digest("validators"),
        created_at=1)
    assert bundle.model_index is None
    assert anchors.bundle_json(bundle)
    assert anchors.verify_bundle(bundle, timeline)


def header(**overrides) -> BlockHeader:
    values = dict(
        version=1, chain_id=7, height=2, previous_hash=digest("prev"),
        app_hash=digest("app"), ledger_root=digest("ledger"),
        model_root=digest("model"), params_hash=digest("params"),
        tx_root=block_tx_root(()).hex(), timestamp=10,
        proposer=digest("proposer"), validator_set_hash=digest("validators"),
    )
    values.update(overrides)
    return BlockHeader(**values)


def tx(nonce: int = 0) -> Transaction:
    return Transaction(
        tx_type="TRANSFER", chain_id=7, nonce=nonce,
        sender=digest("sender"), payload={"to": digest("to"), "amount": "1"})


def test_app_hash_separates_ledger_and_model():
    a = app_hash(digest("ledger"), digest("model"), digest("params"))
    b = app_hash(digest("ledger"), digest("other-model"), digest("params"))
    assert len(a) == 32 and a != b
    assert AppState(digest("ledger"), digest("model"), digest("params")).digest() == a


def test_block_tx_root_and_header_hash_are_deterministic():
    transactions = (tx(0), tx(1))
    root = block_tx_root(transactions)
    assert root != block_tx_root(())
    b = Block(header(tx_root=root.hex()), transactions)
    assert b.header.tx_root == root.hex()
    assert b.header.hash() == header(tx_root=root.hex()).hash()
    with pytest.raises(ConsensusError):
        Block(header(), transactions)


def test_commit_certificate_threshold():
    votes = tuple(
        Vote(validator=digest(f"v{i}"), height=2, block_hash=digest("block"),
             round=0, phase="precommit", signature=digest(f"sig{i}"))
        for i in range(4))
    cert = CommitCertificate(height=2, block_hash=digest("block"), votes=votes)
    assert len(cert.precommits) == 4
    assert cert.has_threshold(4)
    assert not CommitCertificate(height=2, block_hash=digest("block"),
                                 votes=votes[:2]).has_threshold(4)

