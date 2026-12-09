"""Tests for the dual-anchor and plan-B consensus scaffolds."""
from __future__ import annotations

import hashlib

import pytest

from yuki import anchors, canonical, merkle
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


def header(**overrides) -> BlockHeader:
    ledger = digest("ledger")
    model_root = digest("model")
    params = digest("params")
    values = dict(
        version=1, chain_id=7, height=2, previous_hash=digest("prev"),
        app_hash=AppState(ledger, model_root, params).digest_hex(),
        ledger_root=ledger, model_root=model_root, params_hash=params,
        tx_root=block_tx_root(()).hex(), timestamp=10,
        proposer=digest("proposer"), validator_set_hash=digest("validators"),
    )
    values.update(overrides)
    return BlockHeader(**values)


def tx(nonce: int = 0, signature: str = "") -> Transaction:
    return Transaction(
        tx_type="TRANSFER", chain_id=7, nonce=nonce,
        sender=digest("sender"), payload={"to": digest("to"), "amount": "1"},
        signature=signature)


def vote(validator: int, *, round: int = 0, phase: str = "precommit",
         height: int = 2, chain_id: int = 7) -> Vote:
    return Vote(chain_id=chain_id, validator=digest(f"v{validator}"),
                height=height, block_hash=digest("block"), round=round,
                phase=phase, signature=digest(f"sig{validator}"))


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
    with pytest.raises(anchors.AnchorError):
        timeline.append(model("m2", "m1", 0))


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
    bad_domain = timeline.to_dict()
    bad_domain["domain"] = "wrong"
    with pytest.raises(anchors.AnchorError):
        ModelTimeline.from_dict(bad_domain)
    bad_records = timeline.to_dict()
    bad_records["records"] = None
    with pytest.raises(anchors.AnchorError):
        ModelTimeline.from_dict(bad_records)


def test_anchor_root_binds_ledger_model_and_validator_set():
    timeline = ModelTimeline([model("m0", None), model("m1", "m0", 1)])
    first = CheckpointAnchor(
        chain_id=7, height=10, block_hash=digest("block"),
        ledger_root=digest("ledger"), model_root=timeline.root_hex(),
        timeline_size=2, validator_set_hash=digest("validators"), created_at=100)
    second = CheckpointAnchor(
        chain_id=7, height=10, block_hash=digest("block"),
        ledger_root=digest("other-ledger"), model_root=timeline.root_hex(),
        timeline_size=2, validator_set_hash=digest("validators"), created_at=100)
    assert first.root() != second.root()
    sized = CheckpointAnchor(
        chain_id=7, height=10, block_hash=digest("block"),
        ledger_root=digest("ledger"), model_root=timeline.root_hex(),
        timeline_size=3, validator_set_hash=digest("validators"), created_at=100)
    assert sized.root() != first.root()
    assert first.payload()["timeline_size"] == 2
    assert first.payload()["model_root"] == timeline.root_hex()


def test_dual_anchor_bundle_verifies_model_inclusion():
    timeline = ModelTimeline([model("m0", None), model("m1", "m0", 1)])
    bundle = anchors.build_anchor(
        timeline, chain_id=7, height=10, block_hash=digest("block"),
        ledger_root=digest("ledger"), validator_set_hash=digest("validators"),
        created_at=100, model_id="m1")
    assert anchors.verify_bundle(bundle, timeline)
    assert bundle.model_index == 1
    assert bundle.timeline_size == 2
    payload = bundle.to_dict()
    assert payload["anchor_root"] == bundle.anchor.root_hex()
    assert payload["timeline_size"] == 2
    assert len(payload["model_proof"]) >= 1
    bad = AnchorBundle(
        anchor=bundle.anchor, model_index=bundle.model_index,
        model_proof=("00" * 32,), timeline_size=2)
    assert not anchors.verify_bundle(bad, timeline)
    with pytest.raises(anchors.AnchorError):
        AnchorBundle(anchor=bundle.anchor, model_index=bundle.model_index,
                     model_proof=bundle.model_proof, timeline_size=1)
    with pytest.raises(anchors.AnchorError):
        AnchorBundle(anchor=bundle.anchor, model_proof=("00" * 32,))


def test_empty_model_timeline_bundle_has_no_proof():
    timeline = ModelTimeline()
    bundle = anchors.build_anchor(
        timeline, chain_id=7, height=1, block_hash=digest("block"),
        ledger_root=digest("ledger"), validator_set_hash=digest("validators"),
        created_at=1)
    assert bundle.model_index is None
    assert bundle.timeline_size == 0
    assert anchors.bundle_json(bundle)
    assert anchors.verify_bundle(bundle, timeline)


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


def test_block_tx_root_supports_standard_merkle_inclusion_proof():
    transactions = (tx(0), tx(1))
    leaves = [canonical.canonical_json(item.body()) for item in transactions]
    root = block_tx_root(transactions)
    proof = merkle.audit_path(1, [merkle.leaf_hash(item) for item in leaves])
    assert merkle.verify_inclusion(
        leaves[1], index=1, size=2, path=proof, expected_root=root)


def test_header_rejects_inconsistent_app_hash():
    with pytest.raises(ConsensusError):
        header(app_hash=digest("wrong"))


def test_transaction_payload_is_frozen_after_validation():
    payload = {"to": digest("to"), "amount": "1"}
    item = Transaction(tx_type="TRANSFER", chain_id=7, nonce=0,
                       sender=digest("sender"), payload=payload)
    before = item.digest()
    payload["amount"] = "999"
    assert item.digest() == before
    assert item.payload["amount"] == "1"


def test_signature_lengths_accept_ed25519_and_hybrid_hex():
    ed = "ab" * 64
    hybrid = "cd" * 2484
    assert Transaction(
        tx_type="TRANSFER", chain_id=7, nonce=0, sender=digest("sender"),
        payload={"x": 1}, signature=ed).signature == ed
    item = tx(0, hybrid)
    assert len(item.signature) == 4968
    block = header(signature=hybrid)
    assert block.signature == hybrid
    assert ModelRecord(
        model_id="signed", parent_model_id=None,
        weights_sha256=digest("w"), config_digest=digest("c"),
        corpus_manifest_sha256=digest("d"), code_commit="c",
        eval_digest=digest("e"), created_height=0,
        creator=digest("creator"), signature=ed).signature == ed


@pytest.mark.parametrize("bad", [" " * 64, "A" * 64, "0" * 63, "0" * 65])
def test_digest_fields_reject_whitespace_uppercase_and_wrong_length(bad):
    with pytest.raises(anchors.AnchorError):
        CheckpointAnchor(chain_id=7, height=1, block_hash=bad,
                         ledger_root=digest("ledger"),
                         model_root=digest("model"),
                         timeline_size=0,
                         validator_set_hash=digest("validators"),
                         created_at=1)
    with pytest.raises(ConsensusError):
        Transaction(tx_type="TRANSFER", chain_id=7, nonce=0,
                    sender=bad, payload={"x": 1})


def test_anchor_bundle_freezes_proof_and_rejects_out_of_bounds():
    timeline = ModelTimeline([model("m0", None), model("m1", "m0", 1)])
    bundle = anchors.build_anchor(
        timeline, chain_id=7, height=10, block_hash=digest("block"),
        ledger_root=digest("ledger"), validator_set_hash=digest("validators"),
        created_at=100, model_id="m1")
    proof = list(bundle.model_proof)
    proof.append("00" * 32)
    assert isinstance(bundle.model_proof, tuple)
    assert len(bundle.model_proof) == 1
    with pytest.raises(anchors.AnchorError):
        AnchorBundle(anchor=bundle.anchor, model_index=5,
                     model_proof=bundle.model_proof, timeline_size=2)
    with pytest.raises(anchors.AnchorError):
        AnchorBundle(anchor=bundle.anchor, model_index=0,
                     model_proof=bundle.model_proof, timeline_size=1)


def test_model_timeline_rejects_bool_float_index_and_malformed_records():
    timeline = ModelTimeline([model("m0", None), model("m1", "m0", 1)])
    assert not timeline.verify(True)
    assert not timeline.verify(0.5)
    with pytest.raises(anchors.AnchorError):
        timeline.proof(0.5)
    bad = timeline.to_dict()
    bad["records"][0]["domain"] = "EVIL"
    with pytest.raises(anchors.AnchorError):
        ModelTimeline.from_dict(bad)
    bad = timeline.to_dict()
    bad["records"][0]["model_id"] = None
    with pytest.raises(anchors.AnchorError):
        ModelTimeline.from_dict(bad)
    bad = timeline.to_dict()
    bad["records"][0]["created_height"] = 1.5
    with pytest.raises(anchors.AnchorError):
        ModelTimeline.from_dict(bad)


def test_deep_frozen_payload_and_cross_chain_block_rejection():
    payload = {"nested": {"amount": "1"}, "tags": ["a"]}
    item = Transaction(tx_type="TRANSFER", chain_id=7, nonce=0,
                       sender=digest("sender"), payload=payload)
    before = item.digest()
    with pytest.raises(TypeError):
        item.payload["nested"]["amount"] = "999"
    assert item.payload["tags"] == ("a",)
    assert item.digest() == before
    root = block_tx_root((item,))
    assert Block(header(tx_root=root.hex()), (item,))
    tx_other = Transaction(tx_type="TRANSFER", chain_id=999, nonce=0,
                           sender=digest("sender"), payload={"x": 1})
    with pytest.raises(ConsensusError):
        Block(header(tx_root=block_tx_root((tx_other,)).hex()), (tx_other,))


def test_vote_requires_signature_and_rejects_equivocation():
    with pytest.raises(ConsensusError):
        Vote(chain_id=7, validator=digest("v0"), height=2,
             block_hash=digest("block"), round=0, phase="precommit",
             signature="")
    bad = CommitCertificate(
        chain_id=7, height=2, round=0, block_hash=digest("block"),
        votes=(vote(0), vote(1), vote(2),
               Vote(chain_id=7, validator=digest("v0"), height=2,
                    block_hash=digest("other"), round=0,
                    phase="precommit", signature=digest("other-sig"))))
    assert not bad.has_threshold(4)


def test_wire_parser_rejects_coercion_and_unknown_fields():
    with pytest.raises(ConsensusError):
        Transaction.from_dict({
            "tx_type": None, "chain_id": 7, "nonce": 0,
            "sender": digest("sender"), "payload": {}})
    with pytest.raises(ConsensusError):
        Transaction.from_dict({
            "tx_type": "TRANSFER", "chain_id": 7, "nonce": 0,
            "sender": digest("sender"), "payload": {}, "extra": 1})
    header_data = header().payload()
    with pytest.raises(ConsensusError):
        BlockHeader.from_dict({k: v for k, v in header_data.items()
                               if k != "ledger_root"})
    with pytest.raises(ConsensusError):
        BlockHeader.from_dict({**header_data, "signature": 1234})
    with pytest.raises(ConsensusError):
        Vote.from_dict({"chain_id": 7, "validator": digest("v0"), "height": 2,
                        "block_hash": digest("block"), "round": 0,
                        "phase": "precommit", "signature": 1234})
    cert = CommitCertificate(chain_id=7, height=2, round=0,
                             block_hash=digest("block"), votes=(vote(0),))
    assert CommitCertificate.from_dict(cert.to_dict()).to_dict() == cert.to_dict()


def test_nested_payload_survives_dataclasses_replace():
    from dataclasses import replace
    item = Transaction(tx_type="TRANSFER", chain_id=7, nonce=0,
                       sender=digest("sender"),
                       payload={"nested": {"amount": "1"}, "tags": ["a"]})
    signed = replace(item, signature="ab" * 64)
    assert signed.payload["nested"]["amount"] == "1"
    assert signed.signature == "ab" * 64
    assert signed.digest() == item.digest()
    assert signed.body()["payload"]["nested"]["amount"] == "1"


def test_app_state_accepts_bytes_and_normalizes_to_text():
    roots = (bytes.fromhex(digest("ledger")), bytes.fromhex(digest("model")),
             bytes.fromhex(digest("params")))
    state = AppState(*roots)
    assert state.ledger_root == digest("ledger")
    assert isinstance(state.ledger_root, str)
    assert state.digest() == app_hash(*roots)


def test_commit_certificate_threshold_is_strict_and_unique():
    votes = tuple(vote(i) for i in range(4))
    cert = CommitCertificate(chain_id=7, height=2, round=0,
                             block_hash=digest("block"), votes=votes)
    assert len(cert.precommits) == 4
    assert cert.has_threshold(4, [digest(f"v{i}") for i in range(4)])
    assert not cert.has_threshold(4, [digest(f"v{i}") for i in range(3)])
    # Duplicate votes from one validator cannot satisfy 4-validator threshold.
    duplicated = CommitCertificate(chain_id=7, height=2, round=0,
                                   block_hash=digest("block"),
                                   votes=(vote(0), vote(0), vote(0), vote(0)))
    assert not duplicated.has_threshold(4)
    # Votes from another round do not count.
    cross_round = CommitCertificate(
        chain_id=7, height=2, round=0, block_hash=digest("block"),
        votes=(vote(0), vote(1), vote(2, round=1), vote(3, round=1)))
    assert not cross_round.has_threshold(4)
    # n=3 needs all three, not two.
    three = tuple(vote(i) for i in range(3))
    cert3 = CommitCertificate(chain_id=7, height=2, round=0,
                              block_hash=digest("block"), votes=three)
    assert cert3.has_threshold(3)
    assert not CommitCertificate(chain_id=7, height=2, round=0,
                                 block_hash=digest("block"),
                                 votes=three[:2]).has_threshold(3)
    # Cross-chain votes do not count.
    cross_chain = CommitCertificate(
        chain_id=7, height=2, round=0, block_hash=digest("block"),
        votes=(vote(0), vote(1), vote(2, chain_id=8), vote(3, chain_id=8)))
    assert not cross_chain.has_threshold(4)
