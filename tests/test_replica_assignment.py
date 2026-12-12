from __future__ import annotations

from decimal import Decimal

import hashlib

import pytest

from yuki import SIGNATURE_SUITE, canonical
from yuki.accounts import registration_message
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode, NativeNodeError
from yuki.replica_assignment import ReplicaAssignment, verify_assignment
from yuki.replica_http import ReplicaOperatorAPI
from yuki.replica_protocol import MIN_REPLICA_SPOT_CHECK_RATE


def _register(node, key):
    message = registration_message(
        key.public_key, network=node.network, suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"])
    return node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture()
def assignment_setup(tmp_path):
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    requester_key = HybridKeyPair.generate()
    requester = _register(node, requester_key)
    account = _register(node, HybridKeyPair.generate())
    yield node, requester_key, requester, account
    node.store.close()


def _assignment(account: bytes, requester: bytes, **changes) -> ReplicaAssignment:
    values = dict(
        work_key=_digest("work"),
        coordinate_digest=_digest("coordinate"),
        requester=requester,
        account=account,
        steps=32,
        work_units=1024,
        config_digest=_digest("config"),
        corpus_sha256=_digest("corpus"),
        baseline_digest=_digest("baseline"),
        layout_digest=_digest("layout"),
        expires_height=100,
        nonce=1,
    )
    values.update(changes)
    return ReplicaAssignment(**values)


def test_signed_assignment_is_issued(assignment_setup):
    node, requester_key, requester, account = assignment_setup
    assignment = _assignment(account, requester)
    result = node.issue_signed_assignment(
        assignment.body(), assignment.sign(requester_key), requester_key.public_key.to_bytes())
    assert result["assignment_id"] == assignment.assignment_id
    assert result["work_units"] == 1024
    with node.store.read() as conn:
        row = conn.execute("SELECT * FROM replica_assignment_envelopes").fetchone()
        assert row["status"] == "issued"
        assert row["work_key"] == assignment.work_key


def test_duplicate_work_key_is_rejected(assignment_setup):
    node, requester_key, requester, account = assignment_setup
    first = _assignment(account, requester)
    node.issue_signed_assignment(
        first.body(), first.sign(requester_key), requester_key.public_key.to_bytes())
    second = _assignment(account, requester, nonce=2)
    with pytest.raises(NativeNodeError, match="work_key"):
        node.issue_signed_assignment(
            second.body(), second.sign(requester_key), requester_key.public_key.to_bytes())


def test_expired_assignment_is_rejected(assignment_setup):
    node, requester_key, requester, account = assignment_setup
    assignment = _assignment(account, requester, expires_height=1)
    node.produce_block()
    with pytest.raises(NativeNodeError, match="expired"):
        node.issue_signed_assignment(
            assignment.body(), assignment.sign(requester_key),
            requester_key.public_key.to_bytes())


def test_tampered_assignment_is_rejected(assignment_setup):
    node, requester_key, requester, account = assignment_setup
    assignment = _assignment(account, requester)
    signature = assignment.sign(requester_key)
    tampered = assignment.body()
    tampered["steps"] = 64
    with pytest.raises(NativeNodeError, match="signature"):
        node.issue_signed_assignment(
            tampered, signature, requester_key.public_key.to_bytes())


def test_wrong_requester_key_is_rejected(assignment_setup):
    node, requester_key, requester, account = assignment_setup
    assignment = _assignment(account, requester)
    other = HybridKeyPair.generate()
    _register(node, other)
    with pytest.raises(NativeNodeError, match="signature"):
        node.issue_signed_assignment(
            assignment.body(), assignment.sign(requester_key),
            other.public_key.to_bytes())


def test_group_is_created_from_signed_assignment(assignment_setup):
    node, requester_key, requester, account = assignment_setup
    assignment = _assignment(account, requester)
    node.issue_signed_assignment(
        assignment.body(), assignment.sign(requester_key), requester_key.public_key.to_bytes())
    workers = [HybridKeyPair.generate() for _ in range(2)]
    worker_accounts = [_register(node, key) for key in workers]
    for index, (worker, worker_account) in enumerate(zip(workers, worker_accounts)):
        node.enroll_replica_worker(
            worker_account, worker_public_key=worker.public_key.to_bytes(),
            backend_hash=_digest("backend"), operator_id=f"operator-{index}")
    payouts = [_register(node, HybridKeyPair.generate()) for _ in range(2)]
    metadata = {
        worker_account.hex(): {
            "payout_account": payout,
            "commitment": _digest("commitment-" + str(index)),
        }
        for index, (worker_account, payout) in enumerate(zip(worker_accounts, payouts))
    }
    result = node.create_replica_group_from_assignment(
        assignment.assignment_id, worker_metadata=metadata, replica_count=2,
        selection_seed=b"assignment-seed", require_commitment=True)
    assert result["slots"] == 2
    with node.store.read() as conn:
        group = conn.execute("SELECT * FROM replica_groups").fetchone()
        assert group["coordinate_digest"] == assignment.coordinate_digest
        assert int(group["steps"]) == assignment.steps
        assert int(group["total_weight"]) == assignment.work_units
        assert bytes(group["assignment_account"]) == assignment.account
        assert group["assignment_id"] == assignment.assignment_id
        assert Decimal(group["spot_check_rate"]) == Decimal(str(MIN_REPLICA_SPOT_CHECK_RATE))
        assert int(group["spot_check_height"]) == int(group["created_height"]) + 1
        assert conn.execute("SELECT status FROM replica_assignment_envelopes").fetchone()[0] == "active"
    with pytest.raises(NativeNodeError, match="already exists"):
        node.create_replica_group_from_assignment(
            assignment.assignment_id, worker_metadata=metadata, replica_count=2,
            selection_seed=b"assignment-seed", require_commitment=True)


def test_http_operator_can_create_group_from_assignment(assignment_setup):
    node, requester_key, requester, account = assignment_setup
    assignment = _assignment(account, requester)
    node.issue_signed_assignment(
        assignment.body(), assignment.sign(requester_key), requester_key.public_key.to_bytes())
    workers = [HybridKeyPair.generate() for _ in range(2)]
    worker_accounts = [_register(node, key) for key in workers]
    for index, (worker, worker_account) in enumerate(zip(workers, worker_accounts)):
        node.enroll_replica_worker(
            worker_account, worker_public_key=worker.public_key.to_bytes(),
            backend_hash=_digest("backend"), operator_id=f"operator-{index}")
    payouts = [_register(node, HybridKeyPair.generate()) for _ in range(2)]
    metadata = {
        worker_account.hex(): {
            "payout_account_hex": payout.hex(),
            "commitment": _digest("commitment-" + str(index)),
        }
        for index, (worker_account, payout) in enumerate(zip(worker_accounts, payouts))
    }
    status, body = ReplicaOperatorAPI(node).dispatch(
        "POST", "/replica/group/from-assignment", {
            "assignment_id": assignment.assignment_id,
            "worker_metadata": metadata,
            "replica_count": 2,
            "selection_seed_hex": "11" * 8,
            "require_commitment": True,
        })
    assert status == 200, body
    assert body["slots"] == 2


def test_replica_operator_allowlist_is_enforced(tmp_path):
    node = NativeNode(tmp_path / "allow.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      operator_allowlist={"allowed"})
    try:
        worker = HybridKeyPair.generate()
        account = _register(node, worker)
        with pytest.raises(Exception, match="allowlist"):
            node.enroll_replica_worker(
                account, worker_public_key=worker.public_key.to_bytes(),
                backend_hash=_digest("backend"), operator_id="evil")
        enrolled = node.enroll_replica_worker(
            account, worker_public_key=worker.public_key.to_bytes(),
            backend_hash=_digest("backend"), operator_id="allowed")
        assert enrolled["operator_id"] == "allowed"
    finally:
        node.store.close()


def test_assignment_issuer_allowlist_is_enforced(tmp_path):
    requester_key = HybridKeyPair.generate()
    requester = address_commitment(
        requester_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    allowed = NativeNode(
        tmp_path / "allowed.db", network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
        assignment_issuer_allowlist={requester.hex()})
    try:
        _register(allowed, requester_key)
        account = _register(allowed, HybridKeyPair.generate())
        assignment = _assignment(account, requester)
        allowed.issue_signed_assignment(
            assignment.body(), assignment.sign(requester_key),
            requester_key.public_key.to_bytes())
    finally:
        allowed.store.close()
    denied = NativeNode(
        tmp_path / "denied.db", network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
        assignment_issuer_allowlist={"00" * 32})
    try:
        _register(denied, requester_key)
        account = _register(denied, HybridKeyPair.generate())
        assignment = _assignment(account, requester)
        with pytest.raises(Exception, match="authorized issuer"):
            denied.issue_signed_assignment(
                assignment.body(), assignment.sign(requester_key),
                requester_key.public_key.to_bytes())
    finally:
        denied.store.close()


def test_verify_assignment_checks_chain_network_and_suite():
    key = HybridKeyPair.generate()
    requester = address_commitment(
        key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    assignment = _assignment(b"\x11" * 32, requester)
    signature = assignment.sign(key)

    verify_assignment(
        assignment, signature, key.public_key,
        chain_id=assignment.chain_id, network=assignment.network,
        suite=SIGNATURE_SUITE)

    with pytest.raises(ValueError, match="chain_id"):
        verify_assignment(
            assignment, signature, key.public_key,
            chain_id=assignment.chain_id + 1, network=assignment.network,
            suite=SIGNATURE_SUITE)
    with pytest.raises(ValueError, match="network"):
        verify_assignment(
            assignment, signature, key.public_key,
            chain_id=assignment.chain_id, network="other-network",
            suite=SIGNATURE_SUITE)
    with pytest.raises(ValueError, match="suite"):
        verify_assignment(
            assignment, signature, key.public_key,
            chain_id=assignment.chain_id, network=assignment.network,
            suite="legacy-suite")


def test_issue_signed_assignment_rejects_foreign_chain_binding(assignment_setup):
    node, requester_key, requester, account = assignment_setup
    assignment = _assignment(account, requester, chain_id=7)
    # A valid signature over an assignment for another chain must be refused
    # with the node's expected chain id instead of being persisted.
    with pytest.raises(Exception, match="chain_id"):
        node.issue_signed_assignment(
            assignment.body(), assignment.sign(requester_key),
            requester_key.public_key.to_bytes())


def test_operator_admission_bond_is_required(tmp_path):
    node = NativeNode(
        tmp_path / "bond.db", network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
        operator_bond_amount=Decimal("5"))
    try:
        key = HybridKeyPair.generate()
        account = _register(node, key)
        node.testnet_faucet(account, Decimal("10"))
        with pytest.raises(NativeNodeError, match="operator bond"):
            node.enroll_replica_worker(
                account, worker_public_key=key.public_key.to_bytes(),
                backend_hash=_digest("backend"), operator_id="op-bond")
        node.bond_operator(account, "op-bond")
        enrolled = node.enroll_replica_worker(
            account, worker_public_key=key.public_key.to_bytes(),
            backend_hash=_digest("backend"), operator_id="op-bond")
        assert enrolled["operator_id"] == "op-bond"
    finally:
        node.store.close()


def test_production_operator_signature_binds_worker(tmp_path, monkeypatch):
    monkeypatch.delenv("YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE", raising=False)
    node = NativeNode(tmp_path / "operator-sig.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      operator_allowlist={"op"})
    try:
        worker_key = HybridKeyPair.generate()
        worker = _register(node, worker_key)
        operator_key = HybridKeyPair.generate()
        operator = _register(node, operator_key)
        backend = _digest("backend")
        with pytest.raises(NativeNodeError, match="operator signature"):
            node.enroll_replica_worker(
                worker, worker_public_key=worker_key.public_key.to_bytes(),
                backend_hash=backend, operator_id="op")
        message = canonical.canonical_json({
            "domain": "yuki-replica-operator-enroll/v1",
            "chain_id": node.chain_id,
            "worker_account": worker.hex(),
            "backend_hash": backend,
            "operator_id": "op",
            "operator_account": operator.hex(),
        })
        signature = operator_key.sign(message, ctx=canonical.MLDSA_CTX_OPERATOR).to_bytes()
        enrolled = node.enroll_replica_worker(
            worker, worker_public_key=worker_key.public_key.to_bytes(),
            backend_hash=backend, operator_id="op",
            operator_account=operator, operator_signature=signature)
        assert enrolled["operator_account"] == operator.hex()
    finally:
        node.store.close()
