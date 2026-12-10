from __future__ import annotations
import hashlib, pathlib
from decimal import Decimal
import pytest
from yuki import SIGNATURE_SUITE, canonical, text_lm, text_work
from yuki.accounts import registration_message
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode, NativeNodeError
from yuki.node_store import NodeStore


@pytest.fixture
def share_node(tmp_path):
    node = NativeNode(tmp_path / "shares.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    yield node
    node.store.close()


def _share_slots(count):
    return [{"account": bytes([i + 1]) * 32, "backend_hash": "a" * 64,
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
        digest, steps=1, settlement_day=0, window_id="shares",
        slots=slots, total_weight=weight)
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
            "f" * 64, steps=1, settlement_day=0, window_id="shares",
            slots=_share_slots(3), total_weight=weight)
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
        {"account": b"\x21" * 32, "backend_hash": "a" * 64, "commitment": "b" * 64},
        {"account": b"\x22" * 32, "backend_hash": "c" * 64, "commitment": "d" * 64},
    ]
    node.create_replica_group(assignment.coordinate_digest, steps=assignment.steps,
                              settlement_day=0, window_id="replica-window", slots=slots,
                              total_weight=10)
    for index, payload in enumerate((evidence, second)):
        node.record_replica_reveal(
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


def test_replica_group_requires_all_reveals(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        node.create_replica_group(
            assignment.coordinate_digest, steps=assignment.steps, settlement_day=0,
            window_id="incomplete", total_weight=10,
            slots=[{"account": b"\x21" * 32, "backend_hash": "a" * 64, "commitment": "b" * 64},
                   {"account": b"\x22" * 32, "backend_hash": "c" * 64, "commitment": "d" * 64}])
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
            assignment.coordinate_digest, steps=assignment.steps, settlement_day=0,
            window_id="commit-check", total_weight=10,
            slots=[{"account": b"\x21" * 32, "backend_hash": "a" * 64,
                    "commitment": "b" * 64},
                   {"account": b"\x22" * 32, "backend_hash": "c" * 64,
                    "commitment": "d" * 64}])
        with pytest.raises(NativeNodeError):
            node.record_replica_reveal(
                assignment.coordinate_digest, 0,
                evidence_digest=hashlib.sha256(honest).hexdigest(),
                checkpoint_sha256="e" * 64, result_digest=hashlib.sha256(honest).hexdigest(),
                evidence=honest, reveal_nonce="00" * 32)
    finally:
        node.store.close()


def _three_slot_group(node, assignment, evidences):
    slots = [
        {"account": bytes([0x31 + i]) * 32, "backend_hash": str(i + 1) * 64,
         "commitment": str(i + 5) * 64}
        for i in range(3)
    ]
    node.create_replica_group(assignment.coordinate_digest, steps=assignment.steps,
                              settlement_day=0, window_id="three-replicas", slots=slots,
                              total_weight=10)
    for index, evidence in enumerate(evidences):
        node.record_replica_reveal(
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
        second = node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest])
        assert first["status"] == second["status"] == "accepted"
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
            assignment.coordinate_digest, steps=assignment.steps, settlement_day=0,
            window_id="referee-writeback", total_weight=10,
            slots=[{"account": b"\x41" * 32, "backend_hash": "a" * 64,
                    "commitment": "b" * 64},
                   {"account": b"\x42" * 32, "backend_hash": "c" * 64,
                    "commitment": "d" * 64}])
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
            assignment.coordinate_digest, steps=assignment.steps, settlement_day=0,
            window_id="referee-reject", total_weight=10,
            slots=[{"account": b"\x51" * 32, "backend_hash": "a" * 64,
                    "commitment": "b" * 64},
                   {"account": b"\x52" * 32, "backend_hash": "c" * 64,
                    "commitment": "d" * 64}])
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
            {"account": group_accounts[0], "backend_hash": "a" * 64, "commitment": "b" * 64},
            {"account": group_accounts[1], "backend_hash": "c" * 64, "commitment": "d" * 64},
        ]
        node.create_replica_group(assignment.coordinate_digest, steps=assignment.steps,
                                  settlement_day=0, window_id="finality-window",
                                  slots=slots, total_weight=10)
        for index in range(2):
            node.record_replica_reveal(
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
    finally:
        node.store.close()


def test_upheld_group_challenge_blocks_finality(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        assert node.evaluate_replica_group(
            assignment.coordinate_digest, [honest, honest])["status"] == "accepted"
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


def test_bonded_challenge_release_returns_bond(tmp_path):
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
            assignment.coordinate_digest, challenger, upheld=False)
        with node.store.read() as conn:
            row = conn.execute("SELECT status FROM bonds WHERE id=?", (filed["bond_id"],)).fetchone()
            assert row["status"] == "released"
    finally:
        node.store.close()


def test_bonded_upheld_challenge_slashes_to_beneficiary(tmp_path):
    assignment, honest, _ = _evidence(tmp_path)
    node = _group(tmp_path, assignment, honest)
    try:
        node.evaluate_replica_group(assignment.coordinate_digest, [honest, honest])
        challenger = _funded_challenger(node)
        beneficiary = _funded_challenger(node)
        filed = node.challenge_replica_group(
            assignment.coordinate_digest, challenger,
            reason="bonded-upheld", bond_amount=Decimal("5"))
        node.resolve_replica_challenge(
            assignment.coordinate_digest, challenger, upheld=True,
            beneficiary=beneficiary)
        with node.store.read() as conn:
            row = conn.execute("SELECT status, beneficiary FROM bonds WHERE id=?",
                               (filed["bond_id"],)).fetchone()
            assert row["status"] == "slashed"
            assert bytes(row["beneficiary"]) == beneficiary
    finally:
        node.store.close()
