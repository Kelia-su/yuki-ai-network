from __future__ import annotations

import hashlib

import pytest

from yuki import SIGNATURE_SUITE, canonical
from yuki.accounts import registration_message
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode, NativeNodeError
from yuki.replica_assignment import ReplicaAssignment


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
