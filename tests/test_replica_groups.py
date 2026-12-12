from __future__ import annotations
import hashlib, pathlib
from decimal import Decimal
from functools import lru_cache
import numpy as np
import pytest
from yuki import SIGNATURE_SUITE, canonical, native_node, text_lm, text_work
from yuki.accounts import RotationEnvelope, registration_message, rotation_possession_message
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode, NativeNodeError
from yuki.replica_protocol import MIN_REPLICA_SPOT_CHECK_RATE, make_commitment
from yuki.replica_beacon import SpotBeacon
from yuki.replica_http import ReplicaOperatorAPI
from yuki.replica_referee import RefereeAttestation
from yuki.node_store import NodeStore


@lru_cache(maxsize=None)
def _backend_hash():
    return hashlib.sha256(canonical.canonical_json(
        text_lm.backend_fingerprint("cpu"))).hexdigest()


def _worker(account):
    return HybridKeyPair.from_seeds(
        hashlib.sha256(b"ed" + account).digest(),
        hashlib.sha256(b"ml" + account).digest())


def _signature(node, key, coordinate, slot, *, chain_id=None, **digests):
    with node.store.read() as conn:
        row = conn.execute(
            "SELECT worker_account, account FROM replica_slots WHERE coordinate_digest=? AND slot=?",
            (coordinate, slot)).fetchone()
    message = canonical.canonical_json({
        "domain": "yuki-replica-reveal/v1", "coordinate_digest": coordinate,
        "slot": slot, "chain_id": node.chain_id if chain_id is None else chain_id,
        "worker_account": bytes(row["worker_account"]).hex(),
        "payout_account": bytes(row["account"]).hex(), **digests})
    return key.sign(message, ctx=canonical.MLDSA_CTX_REPLICA).to_bytes()


def _signed_reveal(node, coordinate, slot, **kwargs):
    with node.store.read() as conn:
        account = bytes(conn.execute(
            "SELECT account FROM replica_slots WHERE coordinate_digest=? AND slot=?",
            (coordinate, slot)).fetchone()["account"])
    signature = _signature(node, _worker(account), coordinate, slot, **{
        name: kwargs[name] for name in
        ("evidence_digest", "checkpoint_sha256", "result_digest")})
    return node.record_replica_reveal(coordinate, slot, worker_signature=signature, **kwargs)


@pytest.fixture
def share_node(tmp_path):
    node = NativeNode(tmp_path / "shares.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    yield node
    node.store.close()


@pytest.mark.parametrize("rate", [1e-9, MIN_REPLICA_SPOT_CHECK_RATE / 2,
                                  MIN_REPLICA_SPOT_CHECK_RATE - 1e-12])
def test_evaluate_rejects_below_minimum_sampling_rate(share_node, rate):
    with pytest.raises(NativeNodeError, match="spot_check_rate.*at least"):
        share_node.evaluate_replica_group("a" * 64, [], spot_check_rate=rate)
    with share_node.store.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM replica_groups").fetchone()[0] == 0


def _share_slots(count):
    return [{"worker_public_key": _worker(bytes([i + 1]) * 32).public_key.to_bytes(),
             "account": bytes([i + 1]) * 32, "backend_hash": _backend_hash(),
             "commitment": "b" * 64} for i in range(count)]


@pytest.mark.parametrize("weight,count,expected", [
    (10, 3, ["4", "3", "3"]),
    ("10", 3, ["4", "3", "3"]),
    ("00010", 3, ["4", "3", "3"]),
    (2, 4, ["1", "1", "0", "0"]),
    (1, 2, ["1", "0"]),
    ((1 << 63) - 1, 2, [str(1 << 62), str((1 << 62) - 1)]),
    (str((1 << 63) - 1), 2, [str(1 << 62), str((1 << 62) - 1)]),
])
def test_replica_share_plan_splits_and_persists(share_node, weight, count, expected):
    digest = "f" * 64
    slots = _share_slots(count)
    share_node.create_replica_group(
        digest, assignment_account=b"\x11" * 32, allow_unregistered_workers=True, steps=1, settlement_day=0, window_id="shares",
        slots=slots, total_weight=weight, require_commitment=False)
    plan = share_node.replica_share_plan(digest)
    assert plan == {"total_weight": str(int(weight)), "slots": [
        {"slot": i, "account": slot["account"].hex(),
         "share_weight": expected[i], "status": "committed"}
        for i, slot in enumerate(slots)]}
    assert sum(int(slot["share_weight"]) for slot in plan["slots"]) == int(plan["total_weight"])
    assert share_node.replica_share_plan(digest) == plan
    # Reopening the database must preserve the plan, including zero shares.
    share_node.store.close()
    share_node.store = NodeStore(share_node.store.path, network="yuki-testnet")
    assert share_node.replica_share_plan(digest) == plan
    share_node.record_replica_arbitration(digest, {i: i != 0 for i in range(count)})
    updated = share_node.replica_share_plan(digest)
    assert [slot["status"] for slot in updated["slots"]] == ["outlier"] + ["accepted"] * (count - 1)
    assert [slot["share_weight"] for slot in updated["slots"]] == expected
    with share_node.store.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM works").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM rewards").fetchone()[0] == 0


@pytest.mark.parametrize("weight", [
    0, -1, "0", "-1", True, False, 1.0, 0.5, "1.0", "1e3", "", " 1", "+1",
    "\u0661", None, 1 << 63, str(1 << 63), 10**100, "9" * 5000,
])
def test_replica_group_rejects_invalid_weights(share_node, weight):
    with pytest.raises(NativeNodeError, match="total_weight"):
        share_node.create_replica_group(
            "f" * 64, assignment_account=b"\x11" * 32, allow_unregistered_workers=True, steps=1, settlement_day=0, window_id="shares",
            slots=_share_slots(3), total_weight=weight, require_commitment=False)
    with share_node.store.read() as conn:
        for table in ("replica_groups", "replica_slots", "works", "rewards"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_replica_share_plan_rejects_unknown_group(share_node):
    with pytest.raises(NativeNodeError, match="unknown replica group"):
        share_node.replica_share_plan("f" * 64)


def _evidence(tmp_path):
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("Alice followed the rabbit into the long tunnel. " * 8,
                           encoding="utf-8")
    cfg = text_lm.TrainingConfig(context=8, n_layer=1, n_head=1, d_model=8, d_ff=16,
                                 batch=2, eval_batch=2, precision="float64", seed=11)
    corpus = text_lm.load_corpus(corpus_path)
    baseline = tmp_path / "baseline.pt"
    text_lm.train(corpus, cfg, steps=1, checkpoint_path=baseline, report_path=None,
                  device="cpu")
    loaded = text_lm.load_checkpoint(baseline, expected_config=cfg,
                                     expected_corpus_sha256=corpus.sha256)
    assignment = text_work.TextWorkAssignment(
        task_id="replica-group", account=b"\x11" * 32, config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline),
        baseline_weights_digest=str(loaded.payload["weights_digest"]),
        start_step=1, end_step=2)
    worker = text_work.run_worker_segment(
        assignment, baseline_path=baseline, corpus_path=corpus_path,
        work_dir=tmp_path / "worker")
    header, delta = text_work.parse_evidence(pathlib.Path(worker.evidence_path).read_bytes())
    honest = text_work.encode_evidence(
        assignment, delta=delta,
        result_checkpoint_sha256=str(header["result_checkpoint_sha256"]),
        losses=[float(v) for v in header["losses"]])
    name = sorted(delta)[0]
    bad = {k: v.copy() for k, v in delta.items()}
    bad[name] = bad[name] + 6.4e-4
    tampered = text_work.encode_evidence(
        assignment, delta=bad,
        result_checkpoint_sha256=str(header["result_checkpoint_sha256"]),
        losses=[float(v) for v in header["losses"]])
    return assignment, honest, tampered


def _group(tmp_path, assignment, evidence, *, second=None):
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    second = second or evidence
    slots = [
        {"worker_public_key": _worker(b"\x21" * 32).public_key.to_bytes(),
         "account": b"\x21" * 32, "backend_hash": _backend_hash(), "commitment": "b" * 64},
        {"worker_public_key": _worker(b"\x22" * 32).public_key.to_bytes(),
         "account": b"\x22" * 32, "backend_hash": _backend_hash(), "commitment": "d" * 64},
    ]
    node.create_replica_group(assignment.coordinate_digest, assignment_account=b"\x11" * 32, steps=assignment.steps,
                              allow_unregistered_workers=True,
                              settlement_day=0, window_id="replica-window", slots=slots,
                              total_weight=10, require_commitment=False)
    for index, payload in enumerate((evidence, second)):
        _signed_reveal(node,
            assignment.coordinate_digest, index,
            evidence_digest=hashlib.sha256(payload).hexdigest(),
            checkpoint_sha256=hashlib.sha256(b"checkpoint-" + payload).hexdigest(),
            result_digest=hashlib.sha256(payload).hexdigest())
    return node


def test_replica_group_accepts_agreeing_evidence(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        result = node.evaluate_replica_group(assignment.coordinate_digest,
                                             [honest, honest])
        assert result["status"] == "accepted"
        assert result["audit_mode"] == "replicated"
        plan = node.replica_share_plan(assignment.coordinate_digest)
        assert plan["total_weight"] == "10"
        assert [slot["share_weight"] for slot in plan["slots"]] == ["5", "5"]
        assert [slot["status"] for slot in plan["slots"]] == ["accepted", "accepted"]
        with node.store.read() as conn:
            assert conn.execute("SELECT status FROM replica_groups").fetchone()["status"] == "accepted"
        with pytest.raises(NativeNodeError):
            node.seal_training_window(0, "replica-window", window_cap=10)
    finally:
        node.store.close()


def test_replica_group_disputes_tampered_evidence(tmp_path):
    assignment, honest, tampered = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest, second=tampered)
    try:
        result = node.evaluate_replica_group(assignment.coordinate_digest,
                                             [honest, tampered])
        assert result["status"] == "disputed"
        assert result["audit_mode"] == "pending"
    finally:
        node.store.close()


@pytest.mark.parametrize("rate,arbitrate,allowed", [
    (0.0, False, False),
    (MIN_REPLICA_SPOT_CHECK_RATE, False, True),
    (0.0, True, True),
    (1.0, True, True),
])
def test_materialization_requires_referee_or_sampling(tmp_path, rate, arbitrate, allowed):
    assignment, honest, _ = _evidence(tmp_path)
    coordinate = assignment.coordinate_digest
    node = _group(tmp_path, assignment, honest)
    try:
        result = node.evaluate_replica_group(coordinate, [honest, honest],
                                             spot_check_rate=rate)
        assert result["status"] == ("disputed" if rate == 1.0 else "accepted")
        if rate == 1.0:
            assert result["verdict"]["spot_check"] is True
            with pytest.raises(NativeNodeError, match="only accepted/arbitrated"):
                node.finalize_replica_group(coordinate)
            with pytest.raises(NativeNodeError, match="not finalized"):
                node.materialize_replica_works(coordinate)
        with node.store.read() as conn:
            group = conn.execute("SELECT * FROM replica_groups").fetchone()
            assert group["spot_checked"] == int(rate == MIN_REPLICA_SPOT_CHECK_RATE)
            assert group["referee_verified"] == 0
        if arbitrate:
            node.record_replica_arbitration(coordinate, {0: True, 1: True})
        node.produce_block()
        node.produce_block()
        node.finalize_replica_group(coordinate)
        # Eligibility must survive reopening, rather than depending on process state.
        node.store.close()
        node.store = NodeStore(node.store.path, network=node.network)
        with node.store.read() as conn:
            group = conn.execute("SELECT * FROM replica_groups").fetchone()
            assert group["referee_verified"] == int(arbitrate)
        if allowed:
            result = node.materialize_replica_works(coordinate)
            assert [work["weight"] for work in result["works"]] == ["5", "5"]
            assert node.materialize_replica_works(coordinate) == result
        else:
            with pytest.raises(NativeNodeError, match="referee verification or spot-check"):
                node.materialize_replica_works(coordinate)
            with node.store.read() as conn:
                for table in ("tasks", "works", "rewards"):
                    assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    finally:
        node.store.close()


def test_evaluation_cannot_be_redrawn_after_acceptance(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest],
                                    spot_check_rate=MIN_REPLICA_SPOT_CHECK_RATE)
        with node.store.read() as conn:
            assert conn.execute("SELECT spot_checked FROM replica_groups").fetchone()[0] == 1
        with pytest.raises(NativeNodeError, match="not ready for comparison"):
            node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest],
                                        spot_check_rate=0.0)
        with node.store.read() as conn:
            assert conn.execute("SELECT status, spot_checked FROM replica_groups").fetchone()[:] == (
                "accepted", 1)
    finally:
        node.store.close()


def test_replica_group_requires_all_reveals(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        node.create_replica_group(
            assignment.coordinate_digest, assignment_account=b"\x11" * 32, steps=assignment.steps,
            allow_unregistered_workers=True, settlement_day=0,
            window_id="incomplete", total_weight=10,
            slots=[{"worker_public_key": _worker(b"\x21" * 32).public_key.to_bytes(),
                    "account": b"\x21" * 32, "backend_hash": _backend_hash(), "commitment": "b" * 64},
                   {"worker_public_key": _worker(b"\x22" * 32).public_key.to_bytes(),
                    "account": b"\x22" * 32, "backend_hash": _backend_hash(), "commitment": "d" * 64}], require_commitment=False)
        with pytest.raises(NativeNodeError):
            node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest])
    finally:
        node.store.close()


def test_replica_reveal_rejects_a_commitment_mismatch(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        node.create_replica_group(
            assignment.coordinate_digest, assignment_account=b"\x11" * 32, steps=assignment.steps,
            allow_unregistered_workers=True, settlement_day=0,
            window_id="commit-check", total_weight=10,
            slots=[{"worker_public_key": _worker(b"\x21" * 32).public_key.to_bytes(),
                    "account": b"\x21" * 32, "backend_hash": _backend_hash(),
                    "commitment": "b" * 64},
                   {"worker_public_key": _worker(b"\x22" * 32).public_key.to_bytes(),
                    "account": b"\x22" * 32, "backend_hash": _backend_hash(),
                    "commitment": "d" * 64}], require_commitment=False)
        with pytest.raises(NativeNodeError):
            _signed_reveal(node,
                assignment.coordinate_digest, 0,
                evidence_digest=hashlib.sha256(honest).hexdigest(),
                checkpoint_sha256="e" * 64, result_digest=hashlib.sha256(honest).hexdigest(),
                evidence=honest, reveal_nonce="00" * 32)
    finally:
        node.store.close()


def _three_slot_group(node, assignment, evidences):
    slots = [
        {"worker_public_key": _worker(bytes([0x31 + i]) * 32).public_key.to_bytes(),
         "account": bytes([0x31 + i]) * 32, "backend_hash": _backend_hash(),
         "commitment": str(i + 5) * 64}
        for i in range(3)
    ]
    node.create_replica_group(assignment.coordinate_digest, assignment_account=b"\x11" * 32, steps=assignment.steps,
                              allow_unregistered_workers=True,
                              settlement_day=0, window_id="three-replicas", slots=slots,
                              total_weight=10, require_commitment=False)
    for index, evidence in enumerate(evidences):
        _signed_reveal(node,
            assignment.coordinate_digest, index,
            evidence_digest=hashlib.sha256(evidence).hexdigest(),
            checkpoint_sha256=hashlib.sha256(b"cp-" + evidence).hexdigest(),
            result_digest=hashlib.sha256(b"res-" + evidence).hexdigest())
    return node


def test_three_replicas_dispute_a_single_outlier(tmp_path):
    assignment, honest, tampered = _evidence(tmp_path)
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        _three_slot_group(node, assignment, [honest, honest, tampered])
        result = node.evaluate_replica_group(
            assignment.coordinate_digest, [honest, honest, tampered])
        assert result["status"] == "disputed"
        assert result["verdict"]["outlier"] == 2
        with node.store.read() as conn:
            assert conn.execute("SELECT COUNT(*) AS n FROM works").fetchone()["n"] == 0
    finally:
        node.store.close()


def test_two_colluding_replicas_are_not_a_majority(tmp_path):
    assignment, honest, tampered = _evidence(tmp_path)
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        _three_slot_group(node, assignment, [tampered, tampered, honest])
        result = node.evaluate_replica_group(
            assignment.coordinate_digest, [tampered, tampered, honest])
        assert result["status"] == "disputed"
        assert result["audit_mode"] == "pending"
        with node.store.read() as conn:
            assert conn.execute("SELECT COUNT(*) AS n FROM works").fetchone()["n"] == 0
    finally:
        node.store.close()


def test_repeated_group_evaluation_does_not_create_work_or_reward(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        first = node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest])
        assert first["status"] == "accepted"
        with pytest.raises(NativeNodeError, match="not ready for comparison"):
            node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest])
        with node.store.read() as conn:
            assert conn.execute("SELECT COUNT(*) AS n FROM works").fetchone()["n"] == 0
            assert conn.execute("SELECT COUNT(*) AS n FROM rewards").fetchone()["n"] == 0
    finally:
        node.store.close()


def test_referee_writeback_marks_slots_without_creating_work(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        node.create_replica_group(
            assignment.coordinate_digest, assignment_account=b"\x11" * 32, steps=assignment.steps,
            allow_unregistered_workers=True, settlement_day=0,
            window_id="referee-writeback", total_weight=10,
            slots=[{"worker_public_key": _worker(b"\x41" * 32).public_key.to_bytes(),
                    "account": b"\x41" * 32, "backend_hash": _backend_hash(),
                    "commitment": "b" * 64},
                   {"worker_public_key": _worker(b"\x42" * 32).public_key.to_bytes(),
                    "account": b"\x42" * 32, "backend_hash": _backend_hash(),
                    "commitment": "d" * 64}], require_commitment=False)
        result = node.record_replica_arbitration(assignment.coordinate_digest,
                                                 {0: True, 1: True})
        assert result["status"] == "arbitrated"
        assert result["audit_mode"] == "replicated"
        with node.store.read() as conn:
            statuses = [r["status"] for r in conn.execute(
                "SELECT status FROM replica_slots ORDER BY slot")]
            assert statuses == ["accepted", "accepted"]
            assert conn.execute("SELECT COUNT(*) AS n FROM works").fetchone()["n"] == 0
    finally:
        node.store.close()


def test_referee_writeback_can_reject_a_bad_replica(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        node.create_replica_group(
            assignment.coordinate_digest, assignment_account=b"\x11" * 32, steps=assignment.steps,
            allow_unregistered_workers=True, settlement_day=0,
            window_id="referee-reject", total_weight=10,
            slots=[{"worker_public_key": _worker(b"\x51" * 32).public_key.to_bytes(),
                    "account": b"\x51" * 32, "backend_hash": _backend_hash(),
                    "commitment": "b" * 64},
                   {"worker_public_key": _worker(b"\x52" * 32).public_key.to_bytes(),
                    "account": b"\x52" * 32, "backend_hash": _backend_hash(),
                    "commitment": "d" * 64}], require_commitment=False)
        result = node.record_replica_arbitration(assignment.coordinate_digest,
                                                 {0: True, 1: False})
        assert result["status"] == "disputed"
        assert result["audit_mode"] == "pending"
        with node.store.read() as conn:
            statuses = [r["status"] for r in conn.execute(
                "SELECT status FROM replica_slots ORDER BY slot")]
            assert statuses == ["accepted", "outlier"]
    finally:
        node.store.close()


def test_replica_finality_materializes_shared_works_and_seals(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    treasury_key = HybridKeyPair.generate()
    treasury = address_commitment(treasury_key.public_key, network="yuki-testnet",
                                  suite=SIGNATURE_SUITE)
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=treasury)
    try:
        message = registration_message(
            treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE,
            activation_height=node.status()["height"])
        node.register(treasury_key.public_key,
                      treasury_key.sign(message, ctx=canonical.MLDSA_CTX_POP))
        group_keys = [HybridKeyPair.generate() for _ in range(2)]
        group_accounts = []
        for key in group_keys:
            message = registration_message(
                key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE,
                activation_height=node.status()["height"])
            group_accounts.append(node.register(
                key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP)))
        slots = [
            {"worker_public_key": _worker(group_accounts[0]).public_key.to_bytes(),
             "account": group_accounts[0], "backend_hash": _backend_hash(), "commitment": "b" * 64},
            {"worker_public_key": _worker(group_accounts[1]).public_key.to_bytes(),
             "account": group_accounts[1], "backend_hash": _backend_hash(), "commitment": "d" * 64},
        ]
        node.create_replica_group(assignment.coordinate_digest, assignment_account=b"\x11" * 32, steps=assignment.steps,
                                  allow_unregistered_workers=True,
                                  settlement_day=0, window_id="finality-window",
                                  slots=slots, total_weight=10, require_commitment=False)
        for index in range(2):
            _signed_reveal(node,
                assignment.coordinate_digest, index,
                evidence_digest=hashlib.sha256(honest).hexdigest(),
                checkpoint_sha256=hashlib.sha256(b"cp" + bytes([index])).hexdigest(),
                result_digest=hashlib.sha256(b"res" + bytes([index])).hexdigest())
        assert node.record_replica_arbitration(
            assignment.coordinate_digest, {0: True, 1: True})["status"] == "arbitrated"
        with pytest.raises(NativeNodeError, match="challenge window"):
            node.finalize_replica_group(assignment.coordinate_digest)
        challenger = b"\x71" * 32
        assert node.challenge_replica_group(
            assignment.coordinate_digest, challenger,
            reason="test challenge")["status"] == "pending"
        node.produce_block()
        node.produce_block()
        with pytest.raises(NativeNodeError, match="pending challenge"):
            node.finalize_replica_group(assignment.coordinate_digest)
        assert node.resolve_replica_challenge(
            assignment.coordinate_digest, challenger, upheld=False)["status"] == "rejected"
        assert node.finalize_replica_group(
            assignment.coordinate_digest)["finalized_height"] == 2
        result = node.materialize_replica_works(assignment.coordinate_digest)
        assert [w["weight"] for w in result["works"]] == ["5", "5"]
        assert all(w["audit_mode"] == "replicated" for w in result["works"])
        assert sum(int(w["weight"]) for w in result["works"]) == 10
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        sealed = node.seal_training_window(0, "finality-window", window_cap=10)
        assert sealed["manifest"]["user_total"] == "9.400000000000"
        assert sorted(e["amount"] for e in sealed["entries"]) == [
            "4.700000000000", "4.700000000000"]
        retry = node.seal_training_window(0, "finality-window", window_cap=10)
        assert retry["idempotent"] is True
        with pytest.raises(NativeNodeError, match="already finalized"):
            node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest])
        with pytest.raises(NativeNodeError, match="already finalized"):
            node.record_replica_arbitration(
                assignment.coordinate_digest, {0: True, 1: True})
    finally:
        node.store.close()


def test_upheld_group_challenge_blocks_finality(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        assert node.evaluate_replica_group(
            assignment.coordinate_digest, [honest, honest], spot_check_rate=MIN_REPLICA_SPOT_CHECK_RATE)["status"] == "accepted"
        challenger = b"\x72" * 32
        node.challenge_replica_group(assignment.coordinate_digest, challenger,
                                     reason="upheld challenge")
        assert node.resolve_replica_challenge(
            assignment.coordinate_digest, challenger, upheld=True)["status"] == "upheld"
        node.produce_block(); node.produce_block()
        with pytest.raises(NativeNodeError):
            node.finalize_replica_group(assignment.coordinate_digest)
        with pytest.raises(NativeNodeError):
            node.materialize_replica_works(assignment.coordinate_digest)
    finally:
        node.store.close()


def test_challenge_window_anchors_to_acceptance_height(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        node.produce_block(); node.produce_block()
        assert node.record_replica_arbitration(
            assignment.coordinate_digest, {0: True, 1: True})["status"] == "arbitrated"
        challenger = b"\x73" * 32
        assert node.challenge_replica_group(
            assignment.coordinate_digest, challenger,
            reason="late acceptance")["status"] == "pending"
        with pytest.raises(NativeNodeError, match="pending challenge"):
            node.finalize_replica_group(assignment.coordinate_digest)
        assert node.resolve_replica_challenge(
            assignment.coordinate_digest, challenger, upheld=False)["status"] == "rejected"
        with pytest.raises(NativeNodeError, match="challenge window"):
            node.finalize_replica_group(assignment.coordinate_digest)
        node.produce_block(); node.produce_block()
        assert node.finalize_replica_group(
            assignment.coordinate_digest)["finalized_height"] == 4
    finally:
        node.store.close()


def test_materialize_rejects_sealed_window(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        node.record_replica_arbitration(assignment.coordinate_digest, {0: True, 1: True})
        node.produce_block(); node.produce_block()
        node.finalize_replica_group(assignment.coordinate_digest)
        with node.store.transaction() as conn:
            conn.execute(
                "INSERT INTO sealed_windows(day, window_id, pool, cap, manifest_version, "
                "manifest_digest, sealed_digest, manifest_json, sealed_height, status) "
                "VALUES(0, 'replica-window', 'training', '10', 1, ?, ?, '{}', 2, 'sealed')",
                ("a" * 64, "b" * 64))
        with pytest.raises(NativeNodeError, match="already sealed"):
            node.materialize_replica_works(assignment.coordinate_digest)
    finally:
        node.store.close()


def _funded_challenger(node, amount="10"):
    key = HybridKeyPair.generate()
    message = registration_message(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"])
    account = node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))
    node.testnet_faucet(account, Decimal(amount))
    return account


def test_bonded_upheld_challenge_releases_bond(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest])
        challenger = _funded_challenger(node)
        filed = node.challenge_replica_group(
            assignment.coordinate_digest, challenger,
            reason="bonded", bond_amount=Decimal("5"))
        assert filed["bond_id"] is not None
        node.resolve_replica_challenge(
            assignment.coordinate_digest, challenger, upheld=True)
        with node.store.read() as conn:
            row = conn.execute("SELECT status FROM bonds WHERE id=?", (filed["bond_id"],)).fetchone()
            assert row["status"] == "released"
    finally:
        node.store.close()


def test_bonded_rejected_challenge_slashes_to_beneficiary(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest])
        challenger = _funded_challenger(node)
        beneficiary = _funded_challenger(node)
        filed = node.challenge_replica_group(
            assignment.coordinate_digest, challenger,
            reason="bonded-rejected", bond_amount=Decimal("5"))
        node.resolve_replica_challenge(
            assignment.coordinate_digest, challenger, upheld=False,
            beneficiary=beneficiary)
        with node.store.read() as conn:
            row = conn.execute("SELECT status, beneficiary FROM bonds WHERE id=?",
                               (filed["bond_id"],)).fetchone()
            assert row["status"] == "slashed"
            assert bytes(row["beneficiary"]) == beneficiary
    finally:
        node.store.close()


def test_worker_binding_and_signed_reveal(share_node):
    coordinate = "a" * 64
    slots = _share_slots(2)
    share_node.create_replica_group(coordinate, assignment_account=b"\x11" * 32, allow_unregistered_workers=True, steps=1, settlement_day=0,
                                   window_id="signed", slots=slots, total_weight=10, require_commitment=False)
    with share_node.store.read() as conn:
        rows = conn.execute("SELECT * FROM replica_slots ORDER BY slot").fetchall()
        for row, slot in zip(rows, slots):
            assert bytes(row["worker_public_key"]) == slot["worker_public_key"]
            assert bytes(row["worker_account"]) == address_commitment(
                _worker(slot["account"]).public_key, network=share_node.network,
                suite=SIGNATURE_SUITE)
            assert bytes(row["account"]) == slot["account"]
            assert bytes(row["worker_account"]) != slot["account"]
    digests = dict(evidence_digest="b" * 64, checkpoint_sha256="c" * 64,
                   result_digest="d" * 64)
    signature = _signature(share_node, _worker(slots[0]["account"]), coordinate, 0, **digests)
    assert share_node.record_replica_reveal(
        coordinate, 0, worker_signature=signature, **digests)["status"] == "revealed"
    assert share_node.record_replica_reveal(
        coordinate, 0, worker_signature=signature, **digests)["idempotent"]
    # Authentication is required even on an otherwise idempotent retry.
    with pytest.raises(TypeError, match="worker_signature"):
        share_node.record_replica_reveal(coordinate, 0, **digests)
    for invalid in (b"", b"x" * len(signature), None):
        with pytest.raises(NativeNodeError, match="signature"):
            share_node.record_replica_reveal(
                coordinate, 0, worker_signature=invalid, **digests)


@pytest.mark.parametrize("changed", ["slot", "coordinate", "evidence_digest",
                                    "checkpoint_sha256", "result_digest", "key", "context",
                                    "chain_id", "worker_account", "payout_account"])
def test_reveal_rejects_replay_and_changed_payload(share_node, changed):
    coordinate = "a" * 64
    slots = _share_slots(2)
    for group in (coordinate, "f" * 64):
        share_node.create_replica_group(group, assignment_account=b"\x11" * 32, allow_unregistered_workers=True, steps=1, settlement_day=0,
                                       window_id="replay", slots=slots, total_weight=10, require_commitment=False)
    digests = dict(evidence_digest="b" * 64, checkpoint_sha256="c" * 64,
                   result_digest="d" * 64)
    key = _worker(slots[0]["account"])
    signed_coordinate, signed_slot = coordinate, 0
    if changed == "slot":
        signed_slot = 1
    elif changed == "coordinate":
        signed_coordinate = "f" * 64
    elif changed == "key":
        key = _worker(slots[1]["account"])
    signature = _signature(share_node, key, signed_coordinate, signed_slot,
                           chain_id=share_node.chain_id + 1 if changed == "chain_id" else None,
                           **digests)
    if changed in ("worker_account", "payout_account"):
        column = "account" if changed == "payout_account" else "worker_account"
        with share_node.store.transaction() as conn:
            conn.execute(f"UPDATE replica_slots SET {column}=? WHERE coordinate_digest=? AND slot=0",
                         (b"\x99" * 32, coordinate))
    if changed == "context":
        signature = key.sign(canonical.canonical_json({
            "domain": "yuki-replica-reveal/v1", "coordinate_digest": coordinate,
            "slot": 0, "chain_id": share_node.chain_id,
            "worker_account": address_commitment(key.public_key, network=share_node.network,
                                                  suite=SIGNATURE_SUITE).hex(),
            "payout_account": slots[0]["account"].hex(),
            **digests}), ctx=canonical.MLDSA_CTX_TX).to_bytes()
    if changed in digests:
        digests[changed] = "e" * 64
    with pytest.raises(NativeNodeError, match="signature"):
        share_node.record_replica_reveal(coordinate, 0, worker_signature=signature, **digests)
    with share_node.store.read() as conn:
        assert {row[0] for row in conn.execute("SELECT status FROM replica_slots")} == {"committed"}


def test_swapped_worker_key_rejects_original_signature(share_node):
    slots = _share_slots(2)
    original = _worker(slots[0]["account"])
    slots[0]["worker_public_key"], slots[1]["worker_public_key"] = (
        slots[1]["worker_public_key"], slots[0]["worker_public_key"])
    share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32, allow_unregistered_workers=True, steps=1, settlement_day=0,
                                   window_id="swapped", slots=slots, total_weight=10, require_commitment=False)
    digests = dict(evidence_digest="b" * 64, checkpoint_sha256="c" * 64,
                   result_digest="d" * 64)
    with pytest.raises(NativeNodeError, match="signature"):
        share_node.record_replica_reveal("a" * 64, 0, **digests,
            worker_signature=_signature(share_node, original, "a" * 64, 0, **digests))


@pytest.mark.parametrize("invalid", [None, b"", b"x" * 1343, "hex", "duplicate"])
def test_group_rejects_invalid_or_duplicate_worker_keys(share_node, invalid):
    slots = _share_slots(2)
    slots[1]["worker_public_key"] = slots[0]["worker_public_key"] if invalid == "duplicate" else invalid
    with pytest.raises(NativeNodeError, match="worker"):
        share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32, allow_unregistered_workers=True, steps=1, settlement_day=0,
                                       window_id="invalid", slots=slots, total_weight=10, require_commitment=False)
    with share_node.store.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM replica_groups").fetchone()[0] == 0


def test_evaluate_rejects_bytes_that_do_not_match_signed_digest(tmp_path, share_node):
    assignment, honest, _ = _evidence(tmp_path)
    coordinate = assignment.coordinate_digest
    slots = _share_slots(2)
    share_node.create_replica_group(coordinate, assignment_account=b"\x11" * 32, steps=assignment.steps,
                                    allow_unregistered_workers=True, settlement_day=0,
                                    window_id="evidence-bind", slots=slots,
                                    total_weight=10, require_commitment=False)
    digest = hashlib.sha256(honest).hexdigest()
    for slot in range(2):
        _signed_reveal(share_node, coordinate, slot,
                       evidence_digest=digest, checkpoint_sha256="c" * 64,
                       result_digest=digest)
    with pytest.raises(NativeNodeError, match="signed digest"):
        share_node.evaluate_replica_group(coordinate, [honest, b"wrong-evidence"])


def _register_worker(node, key):
    message = registration_message(key.public_key, network=node.network,
                                   suite=SIGNATURE_SUITE,
                                   activation_height=node.status()["height"])
    return node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))


def test_registered_workers_can_sign_reveals(share_node):
    slots = _share_slots(2)
    for slot in slots:
        _register_worker(share_node, _worker(slot["account"]))
    share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
                                   window_id="registered", slots=slots, total_weight=10, require_commitment=False)
    assert _signed_reveal(share_node, "a" * 64, 0, evidence_digest="b" * 64,
                          checkpoint_sha256="c" * 64, result_digest="d" * 64)["status"] == "revealed"


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("condition", ["unregistered", "revoked", "rotated"])
def test_worker_registry_validation(share_node, condition, override):
    slots = _share_slots(2)
    key = _worker(slots[0]["account"])
    if condition != "unregistered":
        address = _register_worker(share_node, key)
        if condition == "revoked":
            with share_node.store.transaction() as conn:
                state, registry = share_node._load(conn)
                registry.revoke(address)
                share_node._save_state(conn, registry, height=int(state["height"]),
                                       day=int(state["current_day"]))
        else:
            new_key = _worker(b"rotated" * 4)
            rotation = RotationEnvelope(sender=address, new_public_key=new_key.public_key,
                                        old_key_version=1, new_key_version=2,
                                        activation_height=0, nonce=0, expiry_height=100,
                                        chain_id=share_node.chain_id)
            possession = rotation_possession_message(address, new_key.public_key,
                network=share_node.network, new_key_version=2, activation_height=0)
            share_node.rotate(rotation,
                key.sign(rotation.signing_message(), ctx=rotation.signing_ctx()),
                new_key.sign(possession, ctx=canonical.MLDSA_CTX_ROTATION))
    kwargs = dict(steps=1, settlement_day=0, window_id="registry", slots=slots,
                  total_weight=10)
    if condition == "unregistered" and override:
        share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32, allow_unregistered_workers=True, **kwargs, require_commitment=False)
        return
    error = {"unregistered": "not registered", "revoked": "revoked",
             "rotated": "active registry key"}[condition]
    with pytest.raises(NativeNodeError, match=error):
        if override:
            kwargs["allow_unregistered_workers"] = True
        share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32, **kwargs, require_commitment=False)
    with share_node.store.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM replica_groups").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM replica_slots").fetchone()[0] == 0


@pytest.mark.parametrize("target", [0, 1, "duplicate"])
def test_payout_accounts_cannot_overlap_workers_or_each_other(share_node, target):
    slots = _share_slots(2)
    slots[0]["account"] = (slots[1]["account"] if target == "duplicate" else
        address_commitment(_worker(slots[target]["account"]).public_key,
                           network=share_node.network, suite=SIGNATURE_SUITE))
    with pytest.raises(NativeNodeError, match="distinct"):
        share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
            window_id="overlap", slots=slots, total_weight=10, allow_unregistered_workers=True, require_commitment=False)
    with share_node.store.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM replica_groups").fetchone()[0] == 0


@pytest.mark.parametrize("invalid", [None, 0, 1, "true", [], {}])
def test_unregistered_override_requires_boolean(share_node, invalid):
    with pytest.raises(NativeNodeError, match="must be a boolean"):
        share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
            window_id="types", slots=_share_slots(2), total_weight=10,
            allow_unregistered_workers=invalid, require_commitment=False)


def test_group_defaults_to_require_evidence_and_nonce(share_node):
    slots = _share_slots(2)
    share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
                                    window_id="secure-default", slots=slots,
                                    total_weight=10, assignment_work_units=10,
                                    allow_unregistered_workers=True,
                                    require_commitment=True)
    digests = dict(evidence_digest="b" * 64, checkpoint_sha256="c" * 64,
                   result_digest="d" * 64)
    signature = _signature(share_node, _worker(slots[0]["account"]), "a" * 64, 0, **digests)
    with pytest.raises(NativeNodeError, match="evidence and reveal_nonce"):
        share_node.record_replica_reveal("a" * 64, 0, worker_signature=signature, **digests)


def test_commit_required_group_accepts_valid_evidence_nonce(tmp_path, share_node):
    assignment, honest, _ = _evidence(tmp_path)
    header, delta = text_work.parse_evidence(honest)
    values = [float(value) for name in sorted(delta) for value in delta[name].reshape(-1)]
    nonce = bytes(range(32))
    coordinate = assignment.coordinate_digest
    slots = _share_slots(2)
    for slot in slots:
        _register_worker(share_node, _worker(slot["account"]))
        slots[slots.index(slot)]["commitment"] = make_commitment(
            bytes(slot["account"]).hex(), coordinate, values, nonce)
    share_node.create_replica_group(coordinate, assignment_account=b"\x11" * 32, steps=assignment.steps,
                                    settlement_day=0, window_id="commit-valid",
                                    slots=slots, total_weight=assignment.work_units,
                                    assignment_work_units=assignment.work_units,
                                    require_commitment=True)
    digests = dict(evidence_digest=hashlib.sha256(honest).hexdigest(),
                   checkpoint_sha256=str(header["result_checkpoint_sha256"]),
                   result_digest=hashlib.sha256(b"result").hexdigest())
    signature = _signature(share_node, _worker(slots[0]["account"]), coordinate, 0, **digests)
    result = share_node.record_replica_reveal(
        coordinate, 0, worker_signature=signature, evidence=honest,
        reveal_nonce=nonce.hex(), **digests)
    assert result["status"] == "revealed"


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("change", ["rotated", "revoked"])
def test_reveal_rechecks_registry_after_creation(share_node, override, change):
    slots = _share_slots(2)
    addresses = [_register_worker(share_node, _worker(s["account"])) for s in slots]
    share_node.create_replica_group(
        "a" * 64, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
        window_id="recheck", slots=slots, total_weight=10,
        allow_unregistered_workers=override, require_commitment=False)
    key = _worker(slots[0]["account"])
    if change == "revoked":
        with share_node.store.transaction() as conn:
            state, registry = share_node._load(conn)
            registry.revoke(addresses[0])
            share_node._save_state(conn, registry, height=int(state["height"]),
                                   day=int(state["current_day"]))
    else:
        new_key = _worker(b"rotated" * 4)
        rotation = RotationEnvelope(
            sender=addresses[0], new_public_key=new_key.public_key,
            old_key_version=1, new_key_version=2, activation_height=0,
            nonce=0, expiry_height=100, chain_id=share_node.chain_id)
        possession = rotation_possession_message(
            addresses[0], new_key.public_key, network=share_node.network,
            new_key_version=2, activation_height=0)
        share_node.rotate(rotation,
            key.sign(rotation.signing_message(), ctx=rotation.signing_ctx()),
            new_key.sign(possession, ctx=canonical.MLDSA_CTX_ROTATION))
    # Reopen to prove the explicit bypass policy is persisted.
    share_node.store.close()
    share_node.store = NodeStore(share_node.store.path, network=share_node.network)
    digests = dict(evidence_digest="b" * 64, checkpoint_sha256="c" * 64,
                   result_digest="d" * 64)
    if override:
        assert _signed_reveal(share_node, "a" * 64, 0, **digests)["status"] == "revealed"
    else:
        error = "revoked" if change == "revoked" else "active registry key"
        with pytest.raises(NativeNodeError, match=error):
            _signed_reveal(share_node, "a" * 64, 0, **digests)
        assert share_node.replica_share_plan("a" * 64)["slots"][0]["status"] == "committed"


def test_unregistered_reveal_policy_persists(share_node):
    share_node.create_replica_group(
        "a" * 64, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
        window_id="unregistered", slots=_share_slots(2), total_weight=10,
        allow_unregistered_workers=True, require_commitment=False)
    share_node.store.close()
    share_node.store = NodeStore(share_node.store.path, network=share_node.network)
    digests = dict(evidence_digest="b" * 64, checkpoint_sha256="c" * 64,
                   result_digest="d" * 64)
    assert _signed_reveal(share_node, "a" * 64, 0, **digests)["status"] == "revealed"
    with share_node.store.transaction() as conn:
        assert conn.execute("SELECT allow_unregistered_workers FROM replica_groups").fetchone()[0] == 1
        conn.execute("UPDATE replica_groups SET allow_unregistered_workers=0")
    with pytest.raises(NativeNodeError, match="not registered"):
        _signed_reveal(share_node, "a" * 64, 1, **digests)


@pytest.mark.parametrize("invalid", [None, "11" * 32, b"", b"a" * 31, b"a" * 33])
def test_assignment_account_must_be_32_bytes(share_node, invalid):
    with pytest.raises(NativeNodeError, match="assignment_account must be 32 bytes"):
        share_node.create_replica_group(
            "a" * 64, assignment_account=invalid, steps=1, settlement_day=0,
            window_id="account", slots=_share_slots(2), total_weight=10)


@pytest.mark.parametrize("changed", ["account", "coordinate_digest", "result_checkpoint_sha256", "digest"])
def test_reveal_binds_evidence_header_and_bytes(tmp_path, share_node, changed):
    assignment, evidence, _ = _evidence(tmp_path)
    header, delta = text_work.parse_evidence(evidence)
    checkpoint = header["result_checkpoint_sha256"]
    if changed != "digest":
        header[changed] = "99" * 32
        offset = len(text_work.EVIDENCE_MAGIC)
        length = int.from_bytes(evidence[offset:offset + 4], "big")
        encoded = canonical.canonical_json(header)
        evidence = (text_work.EVIDENCE_MAGIC + len(encoded).to_bytes(4, "big")
                    + encoded + evidence[offset + 4 + length:])
    values = [float(v) for name in sorted(delta) for v in delta[name].reshape(-1)]
    nonce = b"n" * 32
    slots = _share_slots(2)
    for slot in slots:
        slot["commitment"] = make_commitment(
            slot["account"].hex(), assignment.coordinate_digest, values, nonce)
    share_node.create_replica_group(
        assignment.coordinate_digest, assignment_account=assignment.account,
        steps=assignment.steps, settlement_day=0, window_id="header", slots=slots,
        total_weight=assignment.work_units, assignment_work_units=assignment.work_units,
        allow_unregistered_workers=True)
    errors = {"account": "assignment account", "coordinate_digest": "another coordinate",
              "result_checkpoint_sha256": "checkpoint", "digest": "signed digest"}
    with pytest.raises(NativeNodeError, match=errors[changed]):
        _signed_reveal(share_node, assignment.coordinate_digest, 0,
            evidence_digest="77" * 32 if changed == "digest" else hashlib.sha256(evidence).hexdigest(),
            checkpoint_sha256=checkpoint, result_digest="d" * 64,
            evidence=evidence, reveal_nonce=nonce.hex())


def test_cross_assignment_evidence_rejected_at_evaluate(tmp_path):
    from dataclasses import replace

    assignment, honest, _ = _evidence(tmp_path)
    header, delta = text_work.parse_evidence(honest)
    other_assignment = replace(assignment, account=b"\x99" * 32)
    assert other_assignment.coordinate_digest == assignment.coordinate_digest
    foreign = text_work.encode_evidence(
        other_assignment, delta=delta,
        result_checkpoint_sha256=header["result_checkpoint_sha256"], losses=[])
    node = _group(tmp_path, assignment, foreign)
    try:
        with pytest.raises(NativeNodeError, match="assignment account"):
            _signed_reveal(node, assignment.coordinate_digest, 0,
                evidence_digest=hashlib.sha256(foreign).hexdigest(),
                checkpoint_sha256=header["result_checkpoint_sha256"],
                result_digest=hashlib.sha256(foreign).hexdigest(),
                evidence=foreign, reveal_nonce="00" * 32)
        with pytest.raises(NativeNodeError, match="assignment account"):
            node.evaluate_replica_group(assignment.coordinate_digest, [foreign, foreign])
    finally:
        node.store.close()


def test_insecure_replica_flags_require_explicit_env(monkeypatch, share_node):
    monkeypatch.delenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", raising=False)
    slots = _share_slots(2)
    with pytest.raises(NativeNodeError, match="insecure replica test mode"):
        share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32,
                                        steps=1, settlement_day=0, window_id="insecure",
                                        slots=slots, total_weight=10,
                                        allow_unregistered_workers=True)
    with pytest.raises(NativeNodeError, match="insecure replica test mode"):
        share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32,
                                        steps=1, settlement_day=0, window_id="insecure2",
                                        slots=slots, total_weight=10,
                                        require_commitment=False)
    monkeypatch.setenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", "1")
    assert share_node.create_replica_group(
        "a" * 64, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
        window_id="insecure-ok", slots=slots, total_weight=10,
        allow_unregistered_workers=True, require_commitment=False)["status"] == "collecting"


def test_finalize_rechecks_revoked_worker(share_node):
    slots = _share_slots(2)
    workers = [_worker(slot["account"]) for slot in slots]
    addresses = [_register_worker(share_node, key) for key in workers]
    share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32,
                                    steps=1, settlement_day=0, window_id="revoked-final",
                                    slots=slots, total_weight=10, require_commitment=False)
    share_node.record_replica_arbitration("a" * 64, {0: True, 1: True})
    share_node.produce_block(); share_node.produce_block()
    with share_node.store.transaction() as conn:
        state, registry = share_node._load(conn)
        registry.revoke(addresses[0])
        share_node._save_state(conn, registry, height=int(state["height"]),
                               day=int(state["current_day"]))
    with pytest.raises(NativeNodeError, match="revoked"):
        share_node.finalize_replica_group("a" * 64)


def test_evaluate_rejects_backend_hash_mismatch(tmp_path, share_node):
    assignment, honest, _ = _evidence(tmp_path)
    coordinate = assignment.coordinate_digest
    slots = _share_slots(2)
    for slot in slots:
        slot["backend_hash"] = "f" * 64
    share_node.create_replica_group(coordinate, assignment_account=b"\x11" * 32,
                                    steps=assignment.steps, settlement_day=0,
                                    window_id="backend-mismatch", slots=slots,
                                    total_weight=10, allow_unregistered_workers=True,
                                    require_commitment=False)
    digest = hashlib.sha256(honest).hexdigest()
    for slot in range(2):
        _signed_reveal(share_node, coordinate, slot, evidence_digest=digest,
                       checkpoint_sha256="c" * 64, result_digest=digest)
    with pytest.raises(NativeNodeError, match="backend does not match"):
        share_node.evaluate_replica_group(coordinate, [honest, honest])


def test_manual_roster_requires_test_mode(monkeypatch, share_node):
    monkeypatch.delenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", raising=False)
    with pytest.raises(NativeNodeError, match="manual replica roster"):
        share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32,
                                        steps=1, settlement_day=0, window_id="manual",
                                        slots=_share_slots(2), total_weight=10)


def test_pool_selection_creates_group(monkeypatch, share_node):
    monkeypatch.setenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", "1")
    pool = _share_slots(3)
    result = share_node.create_replica_group_from_pool(
        "a" * 64, steps=1, settlement_day=0, window_id="pool",
        worker_pool=pool, replica_count=2, selection_seed=b"pool-seed",
        total_weight=10, assignment_account=b"\x11" * 32,
        allow_unregistered_workers=True, require_commitment=False)
    assert result["slots"] == 2
    with share_node.store.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM replica_slots").fetchone()[0] == 2


def test_registry_selection_ignores_caller_roster(share_node):
    keys = [HybridKeyPair.generate() for _ in range(3)]
    accounts = [_register_worker(share_node, key) for key in keys]
    for account, key in zip(accounts, keys):
        share_node.enroll_replica_worker(
            account, worker_public_key=key.public_key.to_bytes(),
            backend_hash=_backend_hash())
    payouts = [_register_worker(share_node, HybridKeyPair.generate()) for _ in accounts]
    metadata = {
        account.hex(): {"backend_hash": _backend_hash(), "commitment": "b" * 64,
                        "payout_account": payout}
        for account, payout in zip(accounts, payouts)
    }
    result = share_node.create_replica_group_from_registry(
        "a" * 64, steps=1, settlement_day=0, window_id="registry-pool",
        replica_count=2, selection_seed=b"registry-seed", total_weight=10,
        assignment_work_units=10, assignment_account=b"\x11" * 32,
        worker_metadata=metadata, require_commitment=True)
    assert result["slots"] == 2
    with share_node.store.read() as conn:
        selected = {
            bytes(row["account"])
            for row in conn.execute(
                "SELECT account FROM replica_slots WHERE coordinate_digest=?", ("a" * 64,))
        }
    assert selected.issubset(set(payouts))
    assert len(selected) == 2


def test_arbitration_without_reveals_cannot_materialize(share_node):
    slots = _share_slots(2)
    share_node.create_replica_group("a" * 64, assignment_account=b"\x11" * 32,
                                    steps=1, settlement_day=0, window_id="no-reveal-arb",
                                    slots=slots, total_weight=10,
                                    allow_unregistered_workers=True,
                                    require_commitment=False)
    share_node.record_replica_arbitration("a" * 64, {0: True, 1: True})
    with share_node.store.read() as conn:
        group = conn.execute("SELECT * FROM replica_groups").fetchone()
        assert group["status"] == "arbitrated"
        assert group["referee_verified"] == 0
    share_node.produce_block(); share_node.produce_block()
    share_node.finalize_replica_group("a" * 64)
    with pytest.raises(NativeNodeError, match="referee verification or spot-check"):
        share_node.materialize_replica_works("a" * 64)


def test_signed_referee_attestations_apply_threshold(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        referee_keys = [HybridKeyPair.generate() for _ in range(2)]
        referees = [_register_worker(node, key) for key in referee_keys]
        with node.store.read() as conn:
            slots = conn.execute(
                "SELECT slot, evidence_digest, checkpoint_sha256, result_digest "
                "FROM replica_slots ORDER BY slot").fetchall()
        for slot in slots:
            for key, referee in zip(referee_keys, referees):
                attestation = RefereeAttestation(
                    coordinate_digest=assignment.coordinate_digest,
                    slot=int(slot["slot"]),
                    evidence_digest=str(slot["evidence_digest"]),
                    checkpoint_sha256=str(slot["checkpoint_sha256"]),
                    result_digest=str(slot["result_digest"]),
                    passed=True,
                    replay_digest=hashlib.sha256(b"replay").hexdigest(),
                    referee=referee, chain_id=node.chain_id, network=node.network)
                node.record_referee_attestation(
                    attestation.body(), attestation.sign(key), key.public_key.to_bytes())
        applied = node.apply_referee_attestations(assignment.coordinate_digest, threshold=2)
        assert applied["status"] == "arbitrated"
        assert applied["referee_verified"] == 1
        node.produce_block(); node.produce_block()
        node.finalize_replica_group(assignment.coordinate_digest)
        result = node.materialize_replica_works(assignment.coordinate_digest)
        assert [work["weight"] for work in result["works"]] == ["5", "5"]
    finally:
        node.store.close()


def test_referee_threshold_is_required(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        key = HybridKeyPair.generate()
        referee = _register_worker(node, key)
        with node.store.read() as conn:
            slot = conn.execute("SELECT * FROM replica_slots WHERE slot=0").fetchone()
        attestation = RefereeAttestation(
            coordinate_digest=assignment.coordinate_digest, slot=0,
            evidence_digest=str(slot["evidence_digest"]),
            checkpoint_sha256=str(slot["checkpoint_sha256"]),
            result_digest=str(slot["result_digest"]), passed=True,
            replay_digest=hashlib.sha256(b"replay").hexdigest(), referee=referee,
            chain_id=node.chain_id, network=node.network)
        node.record_referee_attestation(
            attestation.body(), attestation.sign(key), key.public_key.to_bytes())
        applied = node.apply_referee_attestations(assignment.coordinate_digest, threshold=2)
        assert applied["status"] == "disputed"
        assert applied["referee_verified"] == 0
    finally:
        node.store.close()


def test_duplicate_bonded_challenge_rolls_back(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest])
        challenger = _funded_challenger(node)
        node.challenge_replica_group(
            assignment.coordinate_digest, challenger, reason="first",
            bond_amount=Decimal("5"))
        with pytest.raises(NativeNodeError, match="already has an open bond|already challenged"):
            node.challenge_replica_group(
                assignment.coordinate_digest, challenger, reason="second",
                bond_amount=Decimal("5"))
        with node.store.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM bonds").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM replica_challenges").fetchone()[0] == 1
    finally:
        node.store.close()


def test_conflicting_referee_attestations_dispute_slot(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        keys = [HybridKeyPair.generate() for _ in range(2)]
        referees = [_register_worker(node, key) for key in keys]
        with node.store.read() as conn:
            slot = conn.execute("SELECT * FROM replica_slots WHERE slot=0").fetchone()
        for key, referee, passed in zip(keys, referees, (True, False)):
            attestation = RefereeAttestation(
                coordinate_digest=assignment.coordinate_digest, slot=0,
                evidence_digest=str(slot["evidence_digest"]),
                checkpoint_sha256=str(slot["checkpoint_sha256"]),
                result_digest=str(slot["result_digest"]), passed=passed,
                replay_digest=hashlib.sha256(b"replay-conflict").hexdigest(),
                referee=referee, chain_id=node.chain_id, network=node.network)
            node.record_referee_attestation(
                attestation.body(), attestation.sign(key), key.public_key.to_bytes())
        applied = node.apply_referee_attestations(assignment.coordinate_digest, threshold=1)
        assert applied["status"] == "disputed"
        assert applied["referee_verified"] == 0
    finally:
        node.store.close()


def test_production_requires_referee_allowlist(tmp_path, monkeypatch):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        monkeypatch.delenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", raising=False)
        key = HybridKeyPair.generate()
        referee = _register_worker(node, key)
        with node.store.read() as conn:
            slot = conn.execute("SELECT * FROM replica_slots WHERE slot=0").fetchone()
        attestation = RefereeAttestation(
            coordinate_digest=assignment.coordinate_digest, slot=0,
            evidence_digest=str(slot["evidence_digest"]),
            checkpoint_sha256=str(slot["checkpoint_sha256"]),
            result_digest=str(slot["result_digest"]), passed=True,
            replay_digest=hashlib.sha256(b"replay").hexdigest(), referee=referee,
            chain_id=node.chain_id, network=node.network)
        with pytest.raises(NativeNodeError, match="referee allowlist"):
            node.record_referee_attestation(
                attestation.body(), attestation.sign(key), key.public_key.to_bytes())
    finally:
        node.store.close()


def test_signed_spot_beacon_is_recorded(tmp_path):
    key = HybridKeyPair.generate()
    node = NativeNode(tmp_path / "beacon.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      spot_beacon_public_key=key.public_key.to_bytes())
    try:
        beacon = SpotBeacon(height=0, value=b"\x42" * 32)
        node.submit_spot_beacon(beacon.body(), beacon.sign(key))
        with pytest.raises(NativeNodeError, match="already recorded"):
            node.submit_spot_beacon(beacon.body(), beacon.sign(key))
        bad = SpotBeacon(height=0, value=b"\x43" * 32)
        with pytest.raises(NativeNodeError, match="invalid spot beacon"):
            node.submit_spot_beacon(bad.body(), beacon.sign(key))
        wrong_chain = SpotBeacon(height=0, value=b"\x44" * 32, chain_id=999)
        with pytest.raises(NativeNodeError, match="invalid spot beacon"):
            node.submit_spot_beacon(wrong_chain.body(), wrong_chain.sign(key))
        api_node = NativeNode(
            tmp_path / "beacon-api.db", network="yuki-testnet",
            producer_key=HybridKeyPair.generate(),
            spot_beacon_public_key=key.public_key.to_bytes())
        try:
            status, status_body = ReplicaOperatorAPI(api_node).dispatch(
                "GET", "/replica/status", None)
            assert status == 200 and "height" in status_body
            api_beacon = SpotBeacon(height=0, value=b"\x45" * 32)
            status, body = ReplicaOperatorAPI(api_node).dispatch(
                "POST", "/replica/beacon", {
                    "height": 0,
                    "value_hex": api_beacon.value.hex(),
                    "signature_hex": api_beacon.sign(key).hex(),
                })
            assert status == 200 and body["height"] == 0
        finally:
            api_node.store.close()
        future = SpotBeacon(height=1, value=b"\x46" * 32)
        with pytest.raises(NativeNodeError, match="future"):
            node.submit_spot_beacon(future.body(), future.sign(key))
    finally:
        node.store.close()


def test_replica_group_audit_report_classifies_legacy(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        report = node.replica_group_audit_report()
        assert len(report["bound"]) == 0
        assert len(report["legacy"]) == 1
        assert report["legacy"][0]["assignment_id"] is None
    finally:
        node.store.close()


def test_production_rejects_zero_spot_rate(tmp_path, monkeypatch):
    monkeypatch.delenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", raising=False)
    with pytest.raises(NativeNodeError, match="must be positive"):
        NativeNode(tmp_path / "zero.db", network="yuki-testnet",
                   producer_key=HybridKeyPair.generate(),
                   replica_spot_check_rate=0.0)


def test_reveal_deadline_fails_group(tmp_path):
    node = NativeNode(tmp_path / "deadline.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        coordinate = "d" * 64
        slots = [
            {"worker_public_key": _worker(b"\x31" * 32).public_key.to_bytes(),
             "account": b"\x31" * 32, "backend_hash": _backend_hash(),
             "commitment": "b" * 64},
            {"worker_public_key": _worker(b"\x32" * 32).public_key.to_bytes(),
             "account": b"\x32" * 32, "backend_hash": _backend_hash(),
             "commitment": "d" * 64},
        ]
        node.create_replica_group(
            coordinate, steps=1, settlement_day=0, window_id="deadline-window",
            total_weight=10, assignment_account=b"\x11" * 32, slots=slots,
            allow_unregistered_workers=True, require_commitment=False)
        for _ in range(4):
            node.produce_block()
        expired = node.expire_replica_group(coordinate)
        assert expired["expired"] is True
        assert expired["status"] == "disputed"
        with node.store.read() as conn:
            status = conn.execute(
                "SELECT status FROM replica_groups WHERE coordinate_digest=?",
                (coordinate,)).fetchone()[0]
        assert status == "disputed"
    finally:
        node.store.close()


def test_expire_slashes_operator_bond(tmp_path):
    treasury_key = HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    node = NativeNode(tmp_path / "slash.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=treasury)
    try:
        _register_worker(node, treasury_key)
        worker_key = HybridKeyPair.generate()
        worker = _register_worker(node, worker_key)
        node.testnet_faucet(worker, Decimal("10"))
        node.lock_bond(worker, "operator:op", Decimal("5"))
        node.enroll_replica_worker(
            worker, worker_public_key=worker_key.public_key.to_bytes(),
            backend_hash=_backend_hash(), operator_id="op")
        payout = _register_worker(node, HybridKeyPair.generate())
        coordinate = "e" * 64
        slots = [
            {"worker_public_key": worker_key.public_key.to_bytes(),
             "account": payout, "worker_account": worker,
             "backend_hash": _backend_hash(), "commitment": "b" * 64},
            {"worker_public_key": _worker(b"\x42" * 32).public_key.to_bytes(),
             "account": b"\x42" * 32, "backend_hash": _backend_hash(),
             "commitment": "d" * 64},
        ]
        node.create_replica_group(
            coordinate, steps=1, settlement_day=0, window_id="slash-window",
            total_weight=10, assignment_account=b"\x11" * 32, slots=slots,
            allow_unregistered_workers=True, require_commitment=False)
        for _ in range(4):
            node.produce_block()
        expired = node.expire_replica_group(coordinate)
        assert expired["expired"] is True
        assert expired["slashed"] and expired["slashed"][0]["bond_id"]
        with node.store.read() as conn:
            status = conn.execute("SELECT status FROM bonds").fetchone()[0]
        assert status == "slashed"
    finally:
        node.store.close()


def test_replica_group_accepts_128_step_policy(share_node):
    group = share_node.create_replica_group(
        "e" * 64, assignment_account=b"\x11" * 32,
        allow_unregistered_workers=True, steps=128, settlement_day=0,
        window_id="steps", slots=_share_slots(2), total_weight=2,
        require_commitment=False)
    assert int(group["steps"]) == 128
    with pytest.raises(NativeNodeError, match=r"steps must be in \[1, 128\]"):
        share_node.create_replica_group(
            "d" * 64, assignment_account=b"\x11" * 32,
            allow_unregistered_workers=True, steps=129, settlement_day=0,
            window_id="steps", slots=_share_slots(2), total_weight=2,
            require_commitment=False)


# -- hardening: referee arbitration and replica-evidence DoS -----------------


def _disputed_referee_group(tmp_path, slot_count=2):
    """A revealed group in ``disputed`` state, ready for arbitration."""
    node = NativeNode(tmp_path / "referee-arb.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    coordinate = "a" * 64
    node.create_replica_group(
        coordinate, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
        window_id="referee-arb", slots=_share_slots(slot_count), total_weight=10,
        allow_unregistered_workers=True, require_commitment=False)
    for index in range(slot_count):
        _signed_reveal(
            node, coordinate, index,
            evidence_digest=hashlib.sha256(f"evidence-{index}".encode()).hexdigest(),
            checkpoint_sha256=hashlib.sha256(b"cp" + bytes([index])).hexdigest(),
            result_digest=hashlib.sha256(b"res" + bytes([index])).hexdigest())
    verdicts = {index: index != slot_count - 1 for index in range(slot_count)}
    assert node.record_replica_arbitration(
        coordinate, verdicts)["status"] == "disputed"
    return node, coordinate


def _record_referee_attestations(node, coordinate, keys, *, verdicts=None):
    """Register referee keys and record an attestation for every slot.

    ``verdicts`` optionally maps a slot index to one ``passed`` flag per key.
    Slots omitted from the mapping are attested as passed by every key.
    """
    with node.store.read() as conn:
        slots = conn.execute(
            "SELECT slot, evidence_digest, checkpoint_sha256, result_digest "
            "FROM replica_slots WHERE coordinate_digest=? ORDER BY slot",
            (coordinate,)).fetchall()
    referees = []
    for index, key in enumerate(keys):
        referee = _register_worker(node, key)
        referees.append(referee)
        for slot in slots:
            passed = bool(verdicts.get(int(slot["slot"]),
                                       [True] * len(keys))[index]) if verdicts else True
            attestation = RefereeAttestation(
                coordinate_digest=coordinate, slot=int(slot["slot"]),
                evidence_digest=str(slot["evidence_digest"]),
                checkpoint_sha256=str(slot["checkpoint_sha256"]),
                result_digest=str(slot["result_digest"]), passed=passed,
                replay_digest=hashlib.sha256(b"replay-" + referee).hexdigest(),
                referee=referee, chain_id=node.chain_id, network=node.network)
            node.record_referee_attestation(
                attestation.body(), attestation.sign(key), key.public_key.to_bytes())
    return referees


def test_arbitrated_group_settles_only_accepted_slots(tmp_path):
    treasury_key = HybridKeyPair.generate()
    treasury = address_commitment(treasury_key.public_key, network="yuki-testnet",
                                  suite=SIGNATURE_SUITE)
    node = NativeNode(tmp_path / "arbitrated-settle.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=treasury)
    coordinate = "a" * 64
    try:
        message = registration_message(
            treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE,
            activation_height=node.status()["height"])
        node.register(treasury_key.public_key,
                      treasury_key.sign(message, ctx=canonical.MLDSA_CTX_POP))
        payout_keys = [HybridKeyPair.generate() for _ in range(3)]
        accounts = []
        for key in payout_keys:
            message = registration_message(
                key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE,
                activation_height=node.status()["height"])
            accounts.append(node.register(
                key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP)))
        slots = [
            {"worker_public_key": _worker(account).public_key.to_bytes(),
             "account": account, "backend_hash": _backend_hash(),
             "commitment": str(index + 1) * 64}
            for index, account in enumerate(accounts)
        ]
        node.create_replica_group(
            coordinate, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
            window_id="arbitrated-settle", slots=slots, total_weight=10,
            allow_unregistered_workers=True, require_commitment=False)
        for index in range(3):
            _signed_reveal(
                node, coordinate, index,
                evidence_digest=hashlib.sha256(f"evidence-{index}".encode()).hexdigest(),
                checkpoint_sha256=hashlib.sha256(b"cp" + bytes([index])).hexdigest(),
                result_digest=hashlib.sha256(b"res" + bytes([index])).hexdigest())
        assert node.record_replica_arbitration(
            coordinate, {0: True, 1: True, 2: False})["status"] == "disputed"
        keys = [HybridKeyPair.generate() for _ in range(2)]
        _record_referee_attestations(node, coordinate, keys, verdicts={
            0: [True, True], 1: [True, True], 2: [False, False]})
        applied = node.apply_referee_attestations(coordinate, threshold=2)
        assert applied["status"] == "arbitrated"
        assert applied["referee_verified"] == 1
        assert applied["verdicts"] == {"0": True, "1": True, "2": False}
        with node.store.read() as conn:
            assert [str(row["status"]) for row in conn.execute(
                "SELECT status FROM replica_slots WHERE coordinate_digest=? "
                "ORDER BY slot", (coordinate,))] == [
                    "accepted", "accepted", "outlier"]
        node.produce_block()
        node.produce_block()
        node.finalize_replica_group(coordinate)
        materialized = node.materialize_replica_works(coordinate)
        assert [work["account"] for work in materialized["works"]] == [
            accounts[0].hex(), accounts[1].hex()]
        # The cheater's 3-unit share is excluded instead of failing the group.
        assert [int(work["weight"]) for work in materialized["works"]] == [4, 3]
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        sealed = node.seal_training_window(0, "arbitrated-settle", window_cap=10)
        paid = {entry["account"] for entry in sealed["entries"]}
        assert paid == {accounts[0].hex(), accounts[1].hex()}
        with node.store.read() as conn:
            rewards = conn.execute(
                "SELECT account, amount FROM rewards ORDER BY account").fetchall()
            works = conn.execute(
                "SELECT account FROM works ORDER BY account").fetchall()
        assert {bytes(row["account"]) for row in rewards} == {
            accounts[0], accounts[1]}
        assert {bytes(row["account"]) for row in works} == {
            accounts[0], accounts[1]}
        assert sum(Decimal(str(row["amount"])) for row in rewards) > Decimal("9")
    finally:
        node.store.close()


def test_contradictory_referee_attestations_leave_slot_undecided(tmp_path):
    node, coordinate = _disputed_referee_group(tmp_path, slot_count=3)
    try:
        keys = [HybridKeyPair.generate() for _ in range(2)]
        _record_referee_attestations(node, coordinate, keys, verdicts={
            0: [True, False], 1: [True, True], 2: [True, True]})
        applied = node.apply_referee_attestations(coordinate, threshold=2)
        assert applied["status"] == "disputed"
        assert applied["referee_verified"] == 0
        # Slot 0's eligible referees contradict each other: no final verdict.
        assert applied["verdicts"] == {"0": False, "1": True, "2": True}
        with node.store.read() as conn:
            assert str(conn.execute(
                "SELECT status FROM replica_groups WHERE coordinate_digest=?",
                (coordinate,)).fetchone()["status"]) == "disputed"
            assert str(conn.execute(
                "SELECT status FROM replica_slots WHERE coordinate_digest=? AND slot=0",
                (coordinate,)).fetchone()["status"]) != "accepted"
    finally:
        node.store.close()


def test_insufficient_referee_attestations_keep_group_disputed(tmp_path):
    node, coordinate = _disputed_referee_group(tmp_path, slot_count=3)
    try:
        # One eligible attestation per slot is below threshold=2 for every slot.
        keys = [HybridKeyPair.generate()]
        _record_referee_attestations(node, coordinate, keys, verdicts={
            index: [True] for index in range(3)})
        applied = node.apply_referee_attestations(coordinate, threshold=2)
        assert applied["status"] == "disputed"
        assert applied["referee_verified"] == 0
        assert applied["verdicts"] == {"0": False, "1": False, "2": False}
        with node.store.read() as conn:
            assert str(conn.execute(
                "SELECT status FROM replica_groups WHERE coordinate_digest=?",
                (coordinate,)).fetchone()["status"]) == "disputed"
            assert conn.execute(
                "SELECT COUNT(*) FROM replica_slots WHERE coordinate_digest=? "
                "AND status='accepted'", (coordinate,)).fetchone()[0] == 0
    finally:
        node.store.close()


def test_unanimous_referee_failures_keep_group_disputed(tmp_path):
    node, coordinate = _disputed_referee_group(tmp_path, slot_count=3)
    try:
        keys = [HybridKeyPair.generate() for _ in range(2)]
        _record_referee_attestations(node, coordinate, keys, verdicts={
            index: [False, False] for index in range(3)})
        applied = node.apply_referee_attestations(coordinate, threshold=2)
        assert applied["status"] == "disputed"
        assert applied["referee_verified"] == 0
        assert applied["verdicts"] == {"0": False, "1": False, "2": False}
        with node.store.read() as conn:
            assert str(conn.execute(
                "SELECT status FROM replica_groups WHERE coordinate_digest=?",
                (coordinate,)).fetchone()["status"]) == "disputed"
            assert [str(row["status"]) for row in conn.execute(
                "SELECT status FROM replica_slots WHERE coordinate_digest=? "
                "ORDER BY slot", (coordinate,))] == ["outlier", "outlier", "outlier"]
    finally:
        node.store.close()


def test_single_cheater_cannot_block_two_honest_replicas(tmp_path):
    assignment, honest, tampered = _evidence(tmp_path)
    node = NativeNode(tmp_path / "cheater-block.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    coordinate = assignment.coordinate_digest
    accounts = [bytes([0x31 + index]) * 32 for index in range(3)]
    try:
        _three_slot_group(node, assignment, [honest, honest, tampered])
        evaluated = node.evaluate_replica_group(
            coordinate, [honest, honest, tampered])
        assert evaluated["status"] == "disputed"
        keys = [HybridKeyPair.generate() for _ in range(2)]
        _record_referee_attestations(node, coordinate, keys, verdicts={
            0: [True, True], 1: [True, True], 2: [False, False]})
        applied = node.apply_referee_attestations(coordinate, threshold=2)
        assert applied["status"] == "arbitrated"
        assert applied["referee_verified"] == 1
        with node.store.read() as conn:
            assert [str(row["status"]) for row in conn.execute(
                "SELECT status FROM replica_slots WHERE coordinate_digest=? "
                "ORDER BY slot", (coordinate,))] == [
                    "accepted", "accepted", "outlier"]
        node.produce_block()
        node.produce_block()
        node.finalize_replica_group(coordinate)
        materialized = node.materialize_replica_works(coordinate)
        assert [work["account"] for work in materialized["works"]] == [
            accounts[0].hex(), accounts[1].hex()]
        with node.store.read() as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM works").fetchone()[0] == 2
            assert conn.execute(
                "SELECT COUNT(*) FROM works WHERE account=?",
                (accounts[2],)).fetchone()[0] == 0
            assert conn.execute(
                "SELECT COUNT(*) FROM rewards").fetchone()[0] == 0
    finally:
        node.store.close()


def test_unauthorized_referee_attestation_does_not_block_arbitration(
        tmp_path, monkeypatch):
    node, coordinate = _disputed_referee_group(tmp_path)
    try:
        keys = [HybridKeyPair.generate() for _ in range(3)]
        referees = _record_referee_attestations(node, coordinate, keys)
        # The third referee fell out of the allowlist after its attestation was
        # recorded.  One ineligible referee must not veto the valid threshold.
        node.referee_allowlist = {referees[0].hex(), referees[1].hex()}
        monkeypatch.delenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", raising=False)
        applied = node.apply_referee_attestations(coordinate, threshold=2)
        assert applied["status"] == "arbitrated"
        assert applied["referee_verified"] == 1
        assert applied["verdicts"] == {"0": True, "1": True}
    finally:
        node.store.close()


def test_revoked_referee_attestation_does_not_block_arbitration(tmp_path, monkeypatch):
    node, coordinate = _disputed_referee_group(tmp_path)
    try:
        keys = [HybridKeyPair.generate() for _ in range(3)]
        referees = _record_referee_attestations(node, coordinate, keys)
        node.referee_allowlist = {referee.hex() for referee in referees}
        with node.store.transaction() as conn:
            state, registry = node._load(conn)
            registry.revoke(referees[2])
            node._save_state(conn, registry, height=int(state["height"]),
                             day=int(state["current_day"]))
        monkeypatch.delenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", raising=False)
        applied = node.apply_referee_attestations(coordinate, threshold=2)
        assert applied["status"] == "arbitrated"
        assert applied["referee_verified"] == 1
    finally:
        node.store.close()


def test_all_ineligible_referee_attestations_leave_group_disputed(
        tmp_path, monkeypatch):
    node, coordinate = _disputed_referee_group(tmp_path)
    try:
        keys = [HybridKeyPair.generate() for _ in range(2)]
        _record_referee_attestations(node, coordinate, keys)
        node.referee_allowlist = {bytes(32).hex()}
        monkeypatch.delenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", raising=False)
        applied = node.apply_referee_attestations(coordinate, threshold=2)
        assert applied["status"] == "disputed"
        assert applied["referee_verified"] == 0
        assert applied["verdicts"] == {"0": False, "1": False}
        with node.store.read() as conn:
            assert conn.execute(
                "SELECT status FROM replica_groups").fetchone()["status"] == "disputed"
    finally:
        node.store.close()


def test_malformed_referee_attestation_is_still_rejected_at_record_time(tmp_path):
    node, coordinate = _disputed_referee_group(tmp_path)
    try:
        with pytest.raises(NativeNodeError, match="invalid referee attestation"):
            node.record_referee_attestation({"domain": "yuki-replica-referee/v2"},
                                            b"", b"")
        with node.store.read() as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM replica_referee_attestations").fetchone()[0] == 0
    finally:
        node.store.close()


def _attestation_for_first_slot(node, coordinate, *, chain_id=None, network=None):
    """Build a signed attestation for slot 0 with optional foreign bindings."""
    settled_network = node.network if network is None else network
    settled_chain = node.chain_id if chain_id is None else chain_id
    key = HybridKeyPair.generate()
    _register_worker(node, key)
    with node.store.read() as conn:
        slot = conn.execute(
            "SELECT slot, evidence_digest, checkpoint_sha256, result_digest "
            "FROM replica_slots WHERE coordinate_digest=? ORDER BY slot LIMIT 1",
            (coordinate,)).fetchone()
    attestation = RefereeAttestation(
        coordinate_digest=coordinate, slot=int(slot["slot"]),
        evidence_digest=str(slot["evidence_digest"]),
        checkpoint_sha256=str(slot["checkpoint_sha256"]),
        result_digest=str(slot["result_digest"]), passed=True,
        replay_digest=hashlib.sha256(b"replay-bindings").hexdigest(),
        referee=address_commitment(
            key.public_key, network=settled_network, suite=SIGNATURE_SUITE),
        chain_id=settled_chain, network=settled_network)
    return attestation, key


def test_referee_attestation_chain_id_must_match_the_node(tmp_path):
    node, coordinate = _disputed_referee_group(tmp_path)
    try:
        attestation, key = _attestation_for_first_slot(
            node, coordinate, chain_id=node.chain_id + 1)
        with pytest.raises(NativeNodeError, match="chain_id"):
            node.record_referee_attestation(
                attestation.body(), attestation.sign(key),
                key.public_key.to_bytes())
        with node.store.read() as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM replica_referee_attestations").fetchone()[0] == 0
    finally:
        node.store.close()


def test_referee_attestation_network_must_match_the_node(tmp_path):
    node, coordinate = _disputed_referee_group(tmp_path)
    try:
        attestation, key = _attestation_for_first_slot(
            node, coordinate, network="other-network")
        with pytest.raises(NativeNodeError, match="network"):
            node.record_referee_attestation(
                attestation.body(), attestation.sign(key),
                key.public_key.to_bytes())
        with node.store.read() as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM replica_referee_attestations").fetchone()[0] == 0
    finally:
        node.store.close()


def _oversized_evidence(assignment, elements):
    return text_work.encode_evidence(
        assignment, delta={"big": np.zeros(elements)},
        result_checkpoint_sha256="a" * 64, losses=[])


def test_oversized_replica_evidence_is_rejected_before_flattening(
        tmp_path, monkeypatch):
    assignment, honest, _ = _evidence(tmp_path)
    monkeypatch.setattr(native_node, "MAX_REPLICA_EVIDENCE_ELEMENTS", 8)
    oversized = _oversized_evidence(assignment, 9)
    node = _group(tmp_path, assignment, oversized)
    try:
        with pytest.raises(NativeNodeError, match="8-element protocol limit"):
            node.evaluate_replica_group(assignment.coordinate_digest,
                                        [oversized, oversized])
        with node.store.read() as conn:
            status = conn.execute(
                "SELECT status FROM replica_groups").fetchone()["status"]
        assert status == "disputed", "a rejected reveal must not wedge the group"
    finally:
        node.store.close()


def test_oversized_loss_trace_is_rejected_before_flattening(tmp_path, monkeypatch):
    assignment, honest, _ = _evidence(tmp_path)
    monkeypatch.setattr(native_node, "MAX_REPLICA_EVIDENCE_LOSSES", 4)
    header, delta = text_work.parse_evidence(honest)
    evidence = text_work.encode_evidence(
        assignment, delta=delta,
        result_checkpoint_sha256=str(header["result_checkpoint_sha256"]),
        losses=[1.0] * 5)
    node = _group(tmp_path, assignment, evidence)
    try:
        with pytest.raises(NativeNodeError, match="loss trace exceeds"):
            node.evaluate_replica_group(assignment.coordinate_digest,
                                        [evidence, evidence])
        with node.store.read() as conn:
            status = conn.execute(
                "SELECT status FROM replica_groups").fetchone()["status"]
        assert status == "disputed"
    finally:
        node.store.close()


def test_oversized_replica_reveal_is_rejected_at_record_time(tmp_path, monkeypatch):
    assignment, honest, _ = _evidence(tmp_path)
    monkeypatch.setattr(native_node, "MAX_REPLICA_EVIDENCE_ELEMENTS", 8)
    oversized = _oversized_evidence(assignment, 9)
    node = NativeNode(tmp_path / "oversized-record.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    coordinate = "a" * 64
    node.create_replica_group(
        coordinate, assignment_account=b"\x11" * 32, steps=1, settlement_day=0,
        window_id="oversized-record", slots=_share_slots(2), total_weight=10,
        allow_unregistered_workers=True, require_commitment=False)
    try:
        with pytest.raises(NativeNodeError,
                           match="cannot verify replica commitment.*8-element"):
            node.record_replica_reveal(
                coordinate, 0,
                evidence_digest=hashlib.sha256(oversized).hexdigest(),
                checkpoint_sha256="c" * 64, result_digest="d" * 64,
                worker_signature=b"", evidence=oversized,
                reveal_nonce="00" * 32)
        with node.store.read() as conn:
            assert conn.execute(
                "SELECT status FROM replica_slots WHERE slot=0").fetchone()["status"] == "committed"
            assert conn.execute(
                "SELECT status FROM replica_groups").fetchone()["status"] == "collecting"
    finally:
        node.store.close()


def test_malformed_replica_reveal_does_not_wedge_group(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    garbage = b"not a text-work evidence file"
    node = _group(tmp_path, assignment, garbage)
    try:
        with pytest.raises(NativeNodeError, match="malformed"):
            node.evaluate_replica_group(assignment.coordinate_digest,
                                        [garbage, garbage])
        with node.store.read() as conn:
            status = conn.execute(
                "SELECT status FROM replica_groups").fetchone()["status"]
        assert status == "disputed", "a malformed reveal must not wedge the group"
        # The group is retryable: arbitration can still resolve it.
        assert node.record_replica_arbitration(
            assignment.coordinate_digest, {0: True, 1: True})["status"] == "arbitrated"
    finally:
        node.store.close()
