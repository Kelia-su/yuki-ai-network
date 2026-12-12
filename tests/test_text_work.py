"""Stage-3: real tiny text segment -> replay audit -> sealed settlement.

The training fixture is deliberately tiny.  These tests prove the plumbing and
the audit verdict, not model quality or production-scale audit cost.
"""

from __future__ import annotations

import copy
import hashlib

import numpy as np
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from yuki import SIGNATURE_SUITE, canonical, text_lm, text_work
from yuki.accounts import registration_message
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.replica_assignment import ReplicaAssignment
from yuki.replica_protocol import make_commitment
from yuki.native_node import (
    BudgetExceeded,
    FreezeNotAllowed,
    NativeNode,
    NativeNodeError,
)


def test_delta_tolerance_is_selected_by_backend_and_can_be_overridden():
    cpu = text_work.delta_tolerance_for_backend({"device": "cpu"}, environ={})
    cuda = text_work.delta_tolerance_for_backend({"device": "cuda"}, environ={})
    assert cpu.max_relative_l2 == text_work.MAX_DELTA_RELATIVE_L2
    assert cpu.min_cosine == text_work.MIN_DELTA_COSINE
    assert cuda.max_relative_l2 > cpu.max_relative_l2
    assert cuda.min_cosine <= cpu.min_cosine

    custom = text_work.delta_tolerance_for_backend(
        {"device": "cuda"},
        environ={"YUKI_DELTA_RELATIVE_L2": "2e-4", "YUKI_DELTA_COSINE": "0.9995"},
    )
    assert custom.max_relative_l2 == 2e-4
    assert custom.min_cosine == 0.9995

    with pytest.raises(text_work.TextWorkError):
        text_work.delta_tolerance_for_backend(
            {"device": "cpu"}, environ={"YUKI_DELTA_RELATIVE_L2": "bad"})


def register(node, key_pair):
    message = registration_message(
        key_pair.public_key,
        network=node.network,
        suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"],
    )
    proof = key_pair.sign(message, ctx=canonical.MLDSA_CTX_POP)
    address = node.register(key_pair.public_key, proof)
    assert address == address_commitment(
        key_pair.public_key, network=node.network, suite=SIGNATURE_SUITE
    )
    return address


def make_node(path, *, producer, treasury_account=None):
    return NativeNode(
        path,
        network="yuki-testnet",
        producer_key=producer,
        treasury_account=treasury_account,
    )


@pytest.fixture(scope="module")
def text_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("text-work")
    corpus_path = root / "corpus.txt"
    corpus_path.write_text(
        (
            "Alice was beginning to get very tired of sitting by her sister. "
            "The rabbit hole went straight on like a tunnel for some way. "
        )
        * 4,
        encoding="utf-8",
    )
    cfg = text_lm.TrainingConfig(
        context=8,
        n_layer=1,
        n_head=1,
        d_model=8,
        d_ff=16,
        batch=2,
        eval_batch=2,
        lr=1e-2,
        precision="float64",
        seed=77,
    )
    corpus = text_lm.load_corpus(corpus_path)
    baseline_path = root / "baseline.pt"
    text_lm.train(
        corpus,
        cfg,
        steps=1,
        checkpoint_path=baseline_path,
        report_path=None,
        device="cpu",
    )
    loaded = text_lm.load_checkpoint(
        baseline_path, expected_config=cfg, expected_corpus_sha256=corpus.sha256
    )
    alice_key = HybridKeyPair.from_seeds(b"\x01" * 32, b"\x02" * 32)
    treasury_key = HybridKeyPair.from_seeds(b"\x03" * 32, b"\x04" * 32)
    alice = address_commitment(
        alice_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    assignment = text_work.TextWorkAssignment(
        task_id="tiny-text-segment-1",
        account=alice,
        config=cfg,
        corpus_sha256=corpus.sha256,
        baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
        baseline_weights_digest=str(loaded.payload["weights_digest"]),
        start_step=1,
        end_step=2,
    )
    worker = text_work.run_worker_segment(
        assignment,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        work_dir=root / "worker",
    )
    evidence = Path(worker.evidence_path).read_bytes()
    share = text_work.build_signed_share(
        assignment, evidence_digest=worker.evidence_digest, key_pair=alice_key
    )
    return SimpleNamespace(
        root=root,
        corpus_path=corpus_path,
        baseline_path=baseline_path,
        assignment=assignment,
        worker=worker,
        evidence=evidence,
        share=share,
        alice=alice,
        alice_key=alice_key,
        treasury=treasury,
        treasury_key=treasury_key,
    )


def _prepare_node(tmp_path, fixture):
    producer = HybridKeyPair.generate()
    node = make_node(
        tmp_path / "node.db",
        producer=producer,
        treasury_account=fixture.treasury,
    )
    assert register(node, fixture.alice_key) == fixture.alice
    assert register(node, fixture.treasury_key) == fixture.treasury
    return node, producer


def _submit(node, fixture, auditor_name):
    return node.submit_text_work_result(
        fixture.assignment,
        baseline_path=fixture.baseline_path,
        corpus_path=fixture.corpus_path,
        evidence_bytes=fixture.evidence,
        signed_share=fixture.share,
        public_key=fixture.alice_key.public_key,
        auditor_dir=fixture.root / auditor_name,
        settlement_day=0,
        window_id="window-1",
        result_checkpoint_path=fixture.worker.checkpoint_path,
    )


def _seal(node):
    node.advance_test_clock(8)
    node.resolve_disputes(0)
    return node.seal_training_window(0, "window-1", window_cap=Decimal("10"))


def _forge_checkpoint(fixture, target, *, mutate_model: bool):
    """Rebuild a well-formed checkpoint with changed model and/or optimizer.

    The attacker recomputes ``weights_digest`` and then the evidence checkpoint
    digest, so file-hash and self-digest checks alone cannot catch this.
    """
    payload = torch.load(
        Path(fixture.worker.checkpoint_path), map_location="cpu", weights_only=True
    )
    forged = copy.deepcopy(payload)
    if mutate_model:
        name = sorted(forged["model_state"])[0]
        forged["model_state"][name] = forged["model_state"][name] + 0.25
    mutated_optimizer = False
    for key in sorted(forged["optimizer_state"]["state"]):
        state = forged["optimizer_state"]["state"][key]
        for field, value in list(state.items()):
            if torch.is_tensor(value) and value.is_floating_point():
                state[field] = value + 0.5
                mutated_optimizer = True
                break
        if mutated_optimizer:
            break
    assert mutated_optimizer, "fixture optimizer state has no floating tensor to forge"
    forged["weights_digest"] = text_lm.state_dict_digest(forged["model_state"])
    torch.save(forged, target)
    return text_lm.checkpoint_sha256(target)


def _evidence_with_checkpoint(fixture, checkpoint_sha256: str):
    header, delta = text_work.parse_evidence(fixture.evidence)
    evidence = text_work.encode_evidence(
        fixture.assignment,
        delta=delta,
        result_checkpoint_sha256=checkpoint_sha256,
        losses=[float(loss) for loss in header["losses"]],
    )
    digest = hashlib.sha256(evidence).hexdigest()
    signed = text_work.build_signed_share(
        fixture.assignment, evidence_digest=digest, key_pair=fixture.alice_key
    )
    return evidence, signed


def test_assignment_enforces_the_256_step_recovery_limit(text_fixture):
    """Longer segments cannot be replayed inside four blocks; split them instead."""
    from dataclasses import replace

    allowed = replace(text_fixture.assignment, start_step=1, end_step=1 + 256)
    assert allowed.steps == 256
    with pytest.raises(text_work.TextWorkError, match="exceeds 256 steps"):
        replace(text_fixture.assignment, start_step=1, end_step=1 + 257)


def test_precheck_rejects_zero_and_accepts_real_evidence(text_fixture):
    header, delta = text_work.parse_evidence(text_fixture.evidence)
    text_work.precheck_evidence(text_fixture.assignment, text_fixture.evidence)
    zero = {name: np.zeros_like(array) for name, array in delta.items()}
    zero_evidence = text_work.encode_evidence(
        text_fixture.assignment, delta=zero,
        result_checkpoint_sha256=header["result_checkpoint_sha256"],
        losses=[0.0] * text_fixture.assignment.steps)
    with pytest.raises(text_work.TextWorkError, match="all-zero"):
        text_work.precheck_evidence(text_fixture.assignment, zero_evidence)


def test_real_segment_audits_and_settles_with_treasury(tmp_path, text_fixture):
    node, producer = _prepare_node(tmp_path, text_fixture)
    submitted = _submit(node, text_fixture, "audit-success")
    assert submitted["idempotent"] is False
    assert submitted["work"]["result_digest"] == text_fixture.worker.evidence_digest
    assert submitted["audit"]["passed"] is True
    assert submitted["audit"]["mode"] == "audit_all_cpu_test"

    sealed = _seal(node)
    assert sealed["idempotent"] is False
    assert sealed["manifest"]["user_total"] == "9.400000000000"
    assert sealed["manifest"]["treasury"] == "0.100000000000"
    assert sealed["entries"][0]["amount"] == "9.400000000000"
    assert sealed["treasury"]["amount"] == "0.100000000000"

    frozen = node.reconcile()
    assert Decimal(frozen["frozen_rewards"]) == Decimal("9.4")
    assert Decimal(frozen["frozen_treasury"]) == Decimal("0.1")
    assert Decimal(frozen["total_supply"]) == Decimal("0")

    retry = _seal(node)
    assert retry["idempotent"] is True
    assert retry["sealed_digest"] == sealed["sealed_digest"]
    with pytest.raises(NativeNodeError):
        node.seal_training_window(0, "window-1", window_cap=Decimal("9"))
    with pytest.raises(BudgetExceeded):
        node.seal_training_window(0, "window-2", window_cap=Decimal("1001"))
    with pytest.raises(FreezeNotAllowed):
        node.submit_audited_work(
            text_fixture.assignment.task_id,
            account=text_fixture.alice,
            result_digest=bytes.fromhex(text_fixture.worker.evidence_digest),
            audit_digest=bytes.fromhex(submitted["audit"]["audit_digest"]),
            settlement_day=0,
            window_id="window-1",
        )

    restarted = make_node(tmp_path / "node.db", producer=producer)
    retry_again = _seal(restarted)
    assert retry_again["idempotent"] is True
    assert retry_again["sealed_digest"] == sealed["sealed_digest"]

    for _ in range(4):
        restarted.produce_block()
    balanced = restarted.reconcile()
    assert Decimal(balanced["confirmed_rewards"]) == Decimal("9.4")
    assert Decimal(balanced["confirmed_treasury"]) == Decimal("0.1")
    assert Decimal(balanced["minted"]) == Decimal("9.5")
    assert Decimal(balanced["total_supply"]) == Decimal("9.5")
    assert balanced["reconciled"] is True
    assert restarted.account(text_fixture.alice).balance == Decimal("9.4")
    assert restarted.account(text_fixture.treasury).balance == Decimal("0.1")
    assert restarted.status()["rewards"] == 1

    restarted_again = make_node(tmp_path / "node.db", producer=producer)
    stable = restarted_again.reconcile()
    assert Decimal(stable["confirmed_rewards"]) == Decimal("9.4")
    assert Decimal(stable["confirmed_treasury"]) == Decimal("0.1")
    assert Decimal(stable["minted"]) == Decimal("9.5")
    assert stable["reconciled"] is True


def test_fake_checkpoint_is_rejected_before_persisting_work(tmp_path, text_fixture):
    node, _ = _prepare_node(tmp_path, text_fixture)
    fake = tmp_path / "fake-checkpoint.pt"
    original = Path(text_fixture.worker.checkpoint_path).read_bytes()
    fake.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
    with pytest.raises(NativeNodeError, match="replay audit rejected"):
        node.submit_text_work_result(
            text_fixture.assignment,
            baseline_path=text_fixture.baseline_path,
            corpus_path=text_fixture.corpus_path,
            evidence_bytes=text_fixture.evidence,
            signed_share=text_fixture.share,
            public_key=text_fixture.alice_key.public_key,
            auditor_dir=tmp_path / "audit-fake",
            settlement_day=0,
            window_id="window-bad",
            result_checkpoint_path=fake,
        )
    assert node.status()["works"] == 0
    assert node.status()["rewards"] == 0


@pytest.mark.parametrize("mutate_model", [True, False])
def test_self_consistent_forged_checkpoint_is_rejected(
    tmp_path, text_fixture, mutate_model
):
    """A changed model and/or optimizer with recomputed digests still fails.

    The evidence tensor delta is the honest one.  The first case changes the
    loaded worker model and optimizer, so the model-minus-baseline check fails.
    The second leaves the model honest and changes only AdamW state, so the
    independent optimizer replay check must catch it.
    """
    node, _ = _prepare_node(tmp_path, text_fixture)
    forged_path = tmp_path / f"forged-{mutate_model}.pt"
    forged_sha = _forge_checkpoint(
        text_fixture, forged_path, mutate_model=mutate_model
    )
    forged_evidence, forged_share = _evidence_with_checkpoint(text_fixture, forged_sha)
    with pytest.raises(NativeNodeError, match="replay audit rejected"):
        node.submit_text_work_result(
            text_fixture.assignment,
            baseline_path=text_fixture.baseline_path,
            corpus_path=text_fixture.corpus_path,
            evidence_bytes=forged_evidence,
            signed_share=forged_share,
            public_key=text_fixture.alice_key.public_key,
            auditor_dir=tmp_path / f"audit-forged-{mutate_model}",
            settlement_day=0,
            window_id=f"window-forged-{mutate_model}",
            result_checkpoint_path=forged_path,
        )
    assert node.status()["works"] == 0
    assert node.status()["rewards"] == 0


def test_production_coordinator_rejects_missing_checkpoint(tmp_path, text_fixture):
    node, _ = _prepare_node(tmp_path, text_fixture)
    with pytest.raises(NativeNodeError, match="replay audit rejected"):
        node.submit_text_work_result(
            text_fixture.assignment,
            baseline_path=text_fixture.baseline_path,
            corpus_path=text_fixture.corpus_path,
            evidence_bytes=text_fixture.evidence,
            signed_share=text_fixture.share,
            public_key=text_fixture.alice_key.public_key,
            auditor_dir=tmp_path / "audit-missing",
            settlement_day=0,
            window_id="window-missing",
        )
    assert node.status()["works"] == 0
    assert node.status()["rewards"] == 0


def test_tampered_delta_and_duplicate_work_are_not_rewarded(tmp_path, text_fixture):
    node, _ = _prepare_node(tmp_path, text_fixture)
    header, original_delta = text_work.parse_evidence(text_fixture.evidence)
    tampered_delta = {name: value.copy() for name, value in original_delta.items()}
    # A low mantissa-bit flip can fall inside the declared numerical tolerance.
    # Forge a finite, well-formed delta with a material out-of-tolerance change.
    tampered_delta[sorted(tampered_delta)[0]].flat[0] += 0.01
    bad_evidence = text_work.encode_evidence(
        text_fixture.assignment, delta=tampered_delta,
        result_checkpoint_sha256=header["result_checkpoint_sha256"],
        losses=[float(value) for value in header["losses"]],
    )
    bad_digest = hashlib.sha256(bad_evidence).hexdigest()
    bad_share = text_work.build_signed_share(
        text_fixture.assignment,
        evidence_digest=bad_digest,
        key_pair=text_fixture.alice_key,
    )
    with pytest.raises(NativeNodeError, match="replay audit rejected"):
        node.submit_text_work_result(
            text_fixture.assignment,
            baseline_path=text_fixture.baseline_path,
            corpus_path=text_fixture.corpus_path,
            evidence_bytes=bad_evidence,
            signed_share=bad_share,
            public_key=text_fixture.alice_key.public_key,
            auditor_dir=tmp_path / "audit-tampered",
            settlement_day=0,
            window_id="window-tampered",
            result_checkpoint_path=text_fixture.worker.checkpoint_path,
        )
    assert node.status()["works"] == 0
    assert node.status()["rewards"] == 0


def test_cpu_referee_can_audit_a_backend_mismatched_evidence(tmp_path, text_fixture):
    header, delta = text_work.parse_evidence(text_fixture.evidence)
    header = dict(header)
    header["backend"] = {"device": "cuda", "device_name": "fake-5060"}
    parts = [text_work.EVIDENCE_MAGIC]
    header_bytes = canonical.canonical_json(header)
    parts += [len(header_bytes).to_bytes(4, "big"), header_bytes]
    for name in sorted(delta):
        parts.append(np.ascontiguousarray(delta[name], dtype="<f8").tobytes(order="C"))
    evidence = b"".join(parts)
    share = text_work.build_signed_share(
        text_fixture.assignment,
        evidence_digest=hashlib.sha256(evidence).hexdigest(),
        key_pair=text_fixture.alice_key)
    with pytest.raises(text_work.BackendMismatch):
        text_work.audit_worker_result(
            text_fixture.assignment, evidence_bytes=evidence, signed_share=share,
            public_key=text_fixture.alice_key.public_key,
            baseline_path=text_fixture.baseline_path,
            corpus_path=text_fixture.corpus_path,
            auditor_dir=tmp_path / "strict", result_checkpoint_path=text_fixture.worker.checkpoint_path)
    verdict = text_work.audit_worker_result(
        text_fixture.assignment, evidence_bytes=evidence, signed_share=share,
        public_key=text_fixture.alice_key.public_key,
        baseline_path=text_fixture.baseline_path,
        corpus_path=text_fixture.corpus_path,
        auditor_dir=tmp_path / "referee", result_checkpoint_path=text_fixture.worker.checkpoint_path,
        device_override="cpu", referee=True)
    assert verdict.passed is True


def test_referee_replay_can_run_without_worker_share(tmp_path, text_fixture):
    audit = text_work.audit_worker_result(
        text_fixture.assignment,
        evidence_bytes=text_fixture.evidence,
        signed_share=None, public_key=None, verify_share=False,
        baseline_path=text_fixture.baseline_path,
        corpus_path=text_fixture.corpus_path,
        auditor_dir=tmp_path / "referee-replay",
        result_checkpoint_path=text_fixture.worker.checkpoint_path,
        device_override="cpu", referee=True)
    assert audit.passed is True


def test_native_node_referee_replay_drill(tmp_path, text_fixture):
    referee_key = HybridKeyPair.generate()
    node = NativeNode(
        tmp_path / "referee-node.db", network="yuki-testnet",
        producer_key=HybridKeyPair.generate(), referee_key=referee_key)
    try:
        register(node, text_fixture.alice_key)
        register(node, text_fixture.treasury_key)
        register(node, referee_key)
        requester_key = HybridKeyPair.generate()
        requester = register(node, requester_key)
        header, delta = text_work.parse_evidence(text_fixture.evidence)
        coordinate = str(header["coordinate_digest"])
        assignment = ReplicaAssignment(
            work_key=hashlib.sha256(b"referee-drill-work").hexdigest(),
            coordinate_digest=coordinate,
            requester=requester,
            account=text_fixture.alice,
            steps=text_fixture.assignment.steps,
            work_units=text_fixture.assignment.work_units,
            config_digest=str(header["config_digest"]),
            corpus_sha256=str(header["corpus_sha256"]),
            baseline_digest=str(header["baseline_file_sha256"]),
            layout_digest=hashlib.sha256(
                canonical.canonical_json(header["tensors"])).hexdigest(),
            expires_height=100, nonce=1)
        node.issue_signed_assignment(
            assignment.body(), assignment.sign(requester_key),
            requester_key.public_key.to_bytes())
        worker_keys = [HybridKeyPair.generate() for _ in range(2)]
        worker_accounts = [register(node, key) for key in worker_keys]
        payouts = [register(node, HybridKeyPair.generate()) for _ in range(2)]
        backend_hash = hashlib.sha256(
            canonical.canonical_json(header["backend"])).hexdigest()
        for index, (key, account) in enumerate(zip(worker_keys, worker_accounts)):
            node.enroll_replica_worker(
                account, worker_public_key=key.public_key.to_bytes(),
                backend_hash=backend_hash, operator_id=f"ref-{index}")
        values = [float(value) for name in sorted(delta)
                  for value in delta[name].reshape(-1)]
        nonces = [b"A" * 32, b"B" * 32]
        metadata = {
            worker_accounts[index].hex(): {
                "payout_account": payouts[index],
                "commitment": make_commitment(
                    payouts[index].hex(), coordinate, values, nonces[index]),
            }
            for index in range(2)
        }
        node.create_replica_group_from_assignment(
            assignment.assignment_id, worker_metadata=metadata, replica_count=2,
            selection_seed=b"ignored", require_commitment=False)
        with node.store.read() as conn:
            slots = conn.execute(
                "SELECT slot, account FROM replica_slots WHERE coordinate_digest=? "
                "ORDER BY slot", (coordinate,)).fetchall()
        slot_to_worker = {
            int(row["slot"]): i for i, row in enumerate(slots)
            if bytes(row["account"]) == payouts[i]}
        result_digest = hashlib.sha256(b"referee-result").hexdigest()
        checkpoint = str(header["result_checkpoint_sha256"])
        for slot, index in slot_to_worker.items():
            message = canonical.canonical_json({
                "domain": "yuki-replica-reveal/v1", "chain_id": node.chain_id,
                "worker_account": worker_accounts[index].hex(),
                "payout_account": payouts[index].hex(),
                "coordinate_digest": coordinate, "slot": slot,
                "evidence_digest": hashlib.sha256(text_fixture.evidence).hexdigest(),
                "checkpoint_sha256": checkpoint, "result_digest": result_digest,
            })
            node.record_replica_reveal(
                coordinate, slot,
                evidence_digest=hashlib.sha256(text_fixture.evidence).hexdigest(),
                checkpoint_sha256=checkpoint, result_digest=result_digest,
                worker_signature=worker_keys[index].sign(
                    message, ctx=canonical.MLDSA_CTX_REPLICA).to_bytes(),
                evidence=text_fixture.evidence, reveal_nonce=nonces[index].hex())
        for slot in sorted(slot_to_worker):
            recorded = node.replay_referee_slot(
                text_fixture.assignment, slot=slot,
                baseline_path=text_fixture.baseline_path,
                corpus_path=text_fixture.corpus_path,
                result_checkpoint_path=text_fixture.worker.checkpoint_path,
                auditor_dir=tmp_path / f"referee-replay-{slot}", atol=1e-9)
            assert recorded["passed"] is True
        with node.store.read() as conn:
            rows = conn.execute(
                "SELECT slot, passed FROM replica_referee_attestations "
                "WHERE coordinate_digest=? ORDER BY slot", (coordinate,)).fetchall()
        assert [int(row["slot"]) for row in rows] == sorted(slot_to_worker)
        assert all(int(row["passed"]) == 1 for row in rows)
    finally:
        node.store.close()


# -- hardening: referee tolerance must follow the auditor's backend ----------


def _rebuild_evidence(fixture, *, backend=None, scale=None):
    """Rewrite the forged header and/or rescale the submitted delta."""
    header, delta = text_work.parse_evidence(fixture.evidence)
    header = dict(header)
    if backend is not None:
        header["backend"] = backend
    if scale is not None:
        delta = {name: array * scale for name, array in delta.items()}
    parts = [text_work.EVIDENCE_MAGIC]
    header_bytes = canonical.canonical_json(header)
    parts += [len(header_bytes).to_bytes(4, "big"), header_bytes]
    for name in sorted(delta):
        parts.append(np.ascontiguousarray(delta[name], dtype="<f8").tobytes(order="C"))
    return b"".join(parts)


def _referee_audit(tmp_path, fixture, evidence, *, device_override, name):
    return text_work.audit_worker_result(
        fixture.assignment, evidence_bytes=evidence, signed_share=None,
        public_key=None, verify_share=False,
        baseline_path=fixture.baseline_path, corpus_path=fixture.corpus_path,
        auditor_dir=tmp_path / name,
        result_checkpoint_path=fixture.worker.checkpoint_path,
        device_override=device_override, referee=True)


@pytest.mark.parametrize("device_override", [None, "cpu"])
def test_referee_tolerance_uses_auditor_backend_not_claimed_header(
        tmp_path, text_fixture, monkeypatch, device_override):
    selected = []
    original = text_work.delta_tolerance_for_backend

    def spy(backend, **kwargs):
        selected.append(dict(backend or {}))
        return original(backend, **kwargs)

    monkeypatch.setattr(text_work, "delta_tolerance_for_backend", spy)
    forged = _rebuild_evidence(
        text_fixture, backend={"device": "cuda", "device_name": "fake-5060"})
    verdict = _referee_audit(tmp_path, text_fixture, forged,
                             device_override=device_override, name="tolerance-spy")
    assert verdict.passed is True
    assert selected == [{"device": "cpu"}]


def test_forged_cuda_header_cannot_get_the_loose_cuda_guard(tmp_path, text_fixture):
    # A +5e-5 relative rescale passes the provisional CUDA guard (1e-4) but fails
    # the CPU guard (1e-5).  rtol=1e-3 keeps the element-wise check open so only
    # the global Delta-W guard decides the verdict.
    forged = _rebuild_evidence(
        text_fixture, backend={"device": "cuda", "device_name": "fake-5060"},
        scale=1.0 + 5e-5)
    verdict = text_work.audit_worker_result(
        text_fixture.assignment, evidence_bytes=forged, signed_share=None,
        public_key=None, verify_share=False,
        baseline_path=text_fixture.baseline_path,
        corpus_path=text_fixture.corpus_path,
        auditor_dir=tmp_path / "forged-guard",
        result_checkpoint_path=text_fixture.worker.checkpoint_path,
        rtol=1e-3, atol=1e-9, device_override="cpu", referee=True)
    assert verdict.passed is False
    assert "relative L2" in verdict.reason
    # The rejection names the strict CPU threshold (1e-5), not the CUDA 1e-4 one.
    assert "1.000e-05" in verdict.reason


def test_honest_cpu_referee_evidence_is_unchanged(tmp_path, text_fixture):
    verdict = _referee_audit(tmp_path, text_fixture, text_fixture.evidence,
                             device_override="cpu", name="honest-guard")
    assert verdict.passed is True
    # The same honest CPU evidence still passes the ordinary strict audit.
    strict = text_work.audit_worker_result(
        text_fixture.assignment, evidence_bytes=text_fixture.evidence,
        signed_share=text_fixture.share,
        public_key=text_fixture.alice_key.public_key,
        baseline_path=text_fixture.baseline_path,
        corpus_path=text_fixture.corpus_path,
        auditor_dir=tmp_path / "honest-strict",
        result_checkpoint_path=text_fixture.worker.checkpoint_path)
    assert strict.passed is True
