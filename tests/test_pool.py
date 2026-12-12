"""Cross-module regressions for the pooled, per-work audit and settlement path."""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
import urllib.request
from decimal import Decimal

import numpy as np
import pytest

from yuki.artefacts import ArtefactStore
from yuki.audit import AUDITED_PASS, AUDIT_FAILED, NOT_SAMPLED, RECEIVED, TaskSpec
from yuki.crypto import HybridKeyPair
from yuki.issuance import PoolShares
from yuki.pool import (
    DuplicateWork,
    PoolError,
    PoolService,
    SettlementWindowMismatch,
)
from yuki.pool_http import make_server
from yuki.settlement import (
    ExecutionLedger,
    ManifestExists,
    POOL_TRAINING,
    SettlementEngine,
)
from yuki.shares import Share, ShareError, SignedShare

SPEC = TaskSpec(
    task_id="task-pool-1", base_digest="a" * 64, shard_digest="b" * 64,
    data_order="order-v1", code_version="code@1", steps=3, batch=2,
    optimizer="sgd", seed=7,
)
SPEC2 = TaskSpec(
    task_id="task-pool-2", base_digest="a" * 64, shard_digest="b" * 64,
    data_order="order-v1", code_version="code@1", steps=3, batch=2,
    optimizer="sgd", seed=7,
)


def delta(value: float = 1.0) -> dict[str, np.ndarray]:
    return {"w": np.full((2, 2), 0.1 * value)}


def build(tmp_path):
    store = ArtefactStore(tmp_path / "artefacts")
    pool = PoolService(store)
    pool.register_task(SPEC, lambda spec: delta(1.0))
    pool.register_task(SPEC2, lambda spec: delta(1.0))
    return pool, store


def account(pool: PoolService, byte: int):
    key = HybridKeyPair.generate()
    address = bytes([byte]) * 32
    pool.register_account(address, key.public_key)
    return key, address


def submit(
    pool: PoolService,
    store: ArtefactStore,
    key: HybridKeyPair,
    address: bytes,
    *,
    task: TaskSpec = SPEC,
    result: float = 1.0,
    unit: str | None = None,
    tokens: int | None = None,
    audit: bool = True,
    signer: HybridKeyPair | None = None,
):
    assignment = pool.assignment(task.task_id, address)
    cid, blob = store.upload(delta(result))
    share = Share(
        account=address,
        work_unit_id=unit or assignment.work_unit_id,
        tokens=task.work_units if tokens is None else tokens,
        evidence_digest=hashlib.sha256(blob).digest(),
        task_id=task.task_id,
        spec_digest=task.digest,
    )
    signed = share.sign(signer or key)
    return pool.submit(signed, artefact_id=cid, audit=audit)


def test_two_accounts_same_task_are_paid_separately(tmp_path):
    pool, store = build(tmp_path)
    key_a, a = account(pool, 1)
    key_b, b = account(pool, 2)
    work_a = submit(pool, store, key_a, a)
    work_b = submit(pool, store, key_b, b)

    assert work_a.status == AUDITED_PASS and work_b.status == AUDITED_PASS
    assert work_a.weight == Decimal(SPEC.work_units) == Decimal(6)
    assert work_a.work_unit_id != work_b.work_unit_id

    events = pool.contribution_events(day=0)
    assert len(events) == 2
    assert {event.account for event in events} == {a, b}
    assert all(event.evidence_digest != b"\x00" * 32 for event in events)
    assert {event.event_id for event in events} == {work_a.event_id, work_b.event_id}
    record = next(r for r in pool.auditor.records() if r.account == a)
    assert bytes.fromhex(record.recomputed_digest) == work_a.result_digest


def test_extra_unaudited_and_failed_shares_do_not_add_weight(tmp_path):
    pool, store = build(tmp_path)
    key_a, a = account(pool, 1)
    key_b, b = account(pool, 2)
    assert submit(pool, store, key_a, a).status == AUDITED_PASS

    # A valid signature on a new unit is not a new assignment and cannot add weight.
    with pytest.raises(PoolError, match="work_unit_id"):
        submit(pool, store, key_a, a, unit="wu-extra", tokens=1_000_000)

    failed = submit(pool, store, key_b, b, result=0.5)
    assert failed.status == AUDIT_FAILED
    eligible = pool.settleable()
    assert [work.account for work in eligible] == [a]
    events = pool.contribution_events(day=0)
    assert len(events) == 1 and events[0].account == a
    assert events[0].weight == Decimal(6)


def test_not_sampled_is_not_settleable(tmp_path):
    pool, store = build(tmp_path)
    key, a = account(pool, 1)
    queued = submit(pool, store, key, a, audit=False)
    assert queued.status == RECEIVED
    assert pool.settleable() == []

    marked = pool.mark_not_sampled(a, SPEC.task_id)
    assert marked.status == NOT_SAMPLED
    assert pool.settleable() == []
    assert pool.contribution_events(day=0) == []


def test_self_signed_inflated_tokens_are_rejected(tmp_path):
    pool, store = build(tmp_path)
    key, a = account(pool, 1)
    with pytest.raises(PoolError, match="declared tokens"):
        submit(pool, store, key, a, tokens=10**6)
    assert pool.settleable() == []


def test_cross_account_and_cross_task_replay_are_rejected(tmp_path):
    pool, store = build(tmp_path)
    key_a, a = account(pool, 1)
    key_b, b = account(pool, 2)
    assignment_a = pool.assignment(SPEC.task_id, a)
    cid, blob = store.upload(delta(1.0))
    digest = hashlib.sha256(blob).digest()

    # B's account, B's assignment, but A's signature.
    wrong_signer = Share(
        account=b, work_unit_id=pool.assignment(SPEC.task_id, b).work_unit_id,
        tokens=6, evidence_digest=digest, task_id=SPEC.task_id,
        spec_digest=SPEC.digest,
    ).sign(key_a)
    with pytest.raises(ShareError):
        pool.submit(wrong_signer, artefact_id=cid)

    # A valid signature for SPEC moved to SPEC2 must not verify.
    signed = Share(
        account=a, work_unit_id=assignment_a.work_unit_id, tokens=6,
        evidence_digest=digest, task_id=SPEC.task_id, spec_digest=SPEC.digest,
    ).sign(key_a)
    moved = Share(
        account=a, work_unit_id=pool.assignment(SPEC2.task_id, a).work_unit_id,
        tokens=6, evidence_digest=digest, task_id=SPEC2.task_id,
        spec_digest=SPEC2.digest,
    )
    with pytest.raises(ShareError):
        pool.submit(SignedShare(moved, signed.signature), artefact_id=cid)


def test_result_digest_change_cannot_reuse_audit(tmp_path):
    pool, store = build(tmp_path)
    key, a = account(pool, 1)
    first = submit(pool, store, key, a)
    assert first.status == AUDITED_PASS

    with pytest.raises(DuplicateWork):
        submit(pool, store, key, a, result=0.5)
    # Same result under another task id is still the same work for this account.
    with pytest.raises(DuplicateWork):
        submit(pool, store, key, a, task=SPEC2)
    assert len(pool.settleable()) == 1


def test_cross_day_export_is_rejected_and_same_day_is_idempotent(tmp_path):
    pool, store = build(tmp_path)
    key, a = account(pool, 1)
    submit(pool, store, key, a)

    first = pool.contribution_events(day=0)
    assert len(first) == 1
    again = pool.contribution_events(day=0)
    assert [event.event_id for event in again] == [event.event_id for event in first]

    with pytest.raises(SettlementWindowMismatch):
        pool.contribution_events(day=1)
    with pytest.raises(SettlementWindowMismatch):
        pool.contribution_events(day=0, manifest_version=2)


class _Registry:
    def __init__(self) -> None:
        self.minted = Decimal(0)
        self.calls = []

    def mint(self, address, amount, *, reason="") -> None:
        self.minted += amount
        self.calls.append((address, amount))


def test_repeated_execution_does_not_mint_twice(tmp_path):
    pool, store = build(tmp_path)
    key, a = account(pool, 1)
    submit(pool, store, key, a)

    engine = SettlementEngine()
    for event in pool.contribution_events(day=0):
        engine.add_event(event)
    engine.resolve_disputes(0)
    manifest = engine.freeze(
        day=0, pool=POOL_TRAINING, shares=PoolShares.l0(),
        current_day=8, height=100, eligible=[a],
    )
    registry = _Registry()
    ledger = ExecutionLedger(registry, treasury_account=bytes([99]) * 32)
    first = ledger.execute(manifest)
    second = ledger.execute(manifest)
    assert [item.key for item in first] == [item.key for item in second]
    assert registry.minted == manifest.user_total + manifest.treasury
    with pytest.raises(ManifestExists):
        engine.freeze(
            day=0, pool=POOL_TRAINING, shares=PoolShares.l0(),
            current_day=8, height=100, eligible=[a],
        )


def test_independent_http_client_triggers_audit(tmp_path):
    pool, store = build(tmp_path)
    key_a, a = account(pool, 1)
    key_b, b = account(pool, 2)
    key_c, c = account(pool, 3)
    server = make_server(pool)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(
            f"{base}/task/{SPEC.task_id}?account={a.hex()}", timeout=10
        ) as response:
            info = json.loads(response.read())
        assert info["spec_digest"] == SPEC.digest
        assert info["assignment"]["weight"] == "6.000000000000"

        for name, key, address, value, expected in (
            ("honest", key_a, a, 1.0, AUDITED_PASS),
            ("lazy", key_b, b, 0.5, AUDIT_FAILED),
        ):
            cid, blob = store.upload(delta(value))
            share = Share(
                account=address, work_unit_id=pool.assignment(SPEC.task_id, address).work_unit_id,
                tokens=6, evidence_digest=hashlib.sha256(blob).digest(),
                task_id=SPEC.task_id, spec_digest=SPEC.digest,
            ).sign(key)
            body = json.dumps({
                "account": address.hex(), "work_unit_id": share.share.work_unit_id,
                "tokens": share.share.tokens,
                "evidence_digest": share.share.evidence_digest.hex(),
                "task_id": SPEC.task_id, "spec_digest": SPEC.digest,
                "signature": share.signature.to_bytes().hex(), "artefact_id": cid,
            }).encode()
            request = urllib.request.Request(
                f"{base}/share", data=body, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.loads(response.read())
            assert result["status"] == expected, name

        # A POST-only client with a bad signature is rejected at the service.
        cid, blob = store.upload(delta(1.0))
        forged = Share(
            account=c, work_unit_id=pool.assignment(SPEC.task_id, c).work_unit_id,
            tokens=6, evidence_digest=hashlib.sha256(blob).digest(),
            task_id=SPEC.task_id, spec_digest=SPEC.digest,
        ).sign(key_b)
        body = json.dumps({
            "account": c.hex(), "work_unit_id": forged.share.work_unit_id, "tokens": 6,
            "evidence_digest": forged.share.evidence_digest.hex(),
            "task_id": SPEC.task_id, "spec_digest": SPEC.digest,
            "signature": forged.signature.to_bytes().hex(), "artefact_id": cid,
        }).encode()
        request = urllib.request.Request(
            f"{base}/share", data=body, headers={"Content-Type": "application/json"}
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(request, timeout=10)
        assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert len(pool.settleable()) == 1
    assert len(pool.contribution_events(day=0)) == 1


def test_signed_share_round_trips_through_bytes():
    """The stored form must verify the same way the original did."""
    share = Share(account=bytes(range(32)), work_unit_id="unit-1", tokens=8,
                  evidence_digest=b"\x11" * 32, device="cpu",
                  task_id="task-1", spec_digest="ab" * 32)
    wallet = HybridKeyPair.generate()
    signed = share.sign(wallet)
    blob = signed.to_bytes()
    restored = SignedShare.from_bytes(blob)
    assert restored.share == share
    assert restored.to_bytes() == blob, "encoding must be stable"
    restored.verify(wallet.public_key)


def test_pool_http_server_applies_bounded_transport(tmp_path):
    from yuki.http_limits import (
        DEFAULT_MAX_CONCURRENT_REQUESTS,
        DEFAULT_REQUEST_QUEUE_SIZE,
    )

    pool, store = build(tmp_path)
    server = make_server(pool, max_concurrent=3)
    try:
        assert server.request_gate.max_concurrent == 3
        assert server.request_queue_size == DEFAULT_REQUEST_QUEUE_SIZE
        assert server.request_gate.in_flight == 0
        assert server.daemon_threads is True
    finally:
        server.server_close()
    server = make_server(pool)
    try:
        assert server.request_gate.max_concurrent == DEFAULT_MAX_CONCURRENT_REQUESTS
    finally:
        server.server_close()
