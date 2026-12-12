from __future__ import annotations

import hashlib

import pytest

from yuki.consensus.ledger import Ledger, LedgerError
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _setup(failed, allowlist=()):
    key = HybridKeyPair.generate()
    creator = digest("threshold-creator")
    replicas = (digest("threshold-r1"), digest("threshold-r2"))
    coordinate = digest("threshold-coordinate")
    ledger = Ledger(require_signatures=True,
                    native_referee_accounts=tuple(allowlist))
    ledger.credit(creator, 1, key.public_key)
    ledger.native_replica_groups[coordinate] = {
        "assignment_id": digest("threshold-assignment"),
        "replicas": replicas, "creator": creator}
    ledger.native_replica_weights[coordinate] = {
        "total_weight": 10, "shares": (4, 6)}
    for slot in range(2):
        ledger.native_replica_commits[(coordinate, slot)] = {
            "worker": replicas[slot], "commitment": digest(f"commit-{slot}")}
        ledger.native_replica_reveals[(coordinate, slot)] = {
            "worker": replicas[slot], "delta_digest": digest(f"delta-{slot}"),
            "nonce": f"n{slot}"}
        ledger.native_referee_attestations[(coordinate, slot, digest(f"ref-{slot}"))] = {
            "passed": True, "replay_digest": digest(f"replay-{slot}"),
            "evidence_digest": digest(f"evidence-{slot}"),
            "checkpoint_sha256": digest(f"checkpoint-{slot}"),
            "result_digest": digest(f"result-{slot}")}
    for index in range(failed):
        ledger.native_referee_attestations[
            (coordinate, 0, digest(f"failed-ref-{index}"))] = {
                "passed": False, "replay_digest": digest(f"bad-{index}"),
                "evidence_digest": digest(f"bad-evidence-{index}"),
                "checkpoint_sha256": digest(f"bad-checkpoint-{index}"),
                "result_digest": digest(f"bad-result-{index}")}
    unsigned = Transaction(
        tx_type="NATIVE_REPLICA_FINALIZE", chain_id=7, nonce=0,
        sender=creator, payload={"coordinate_digest": coordinate})
    tx = Transaction(
        tx_type=unsigned.tx_type, chain_id=7, nonce=unsigned.nonce,
        sender=creator, payload=unsigned.payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    return ledger, tx, coordinate


def test_single_failed_attestation_does_not_block():
    ledger, tx, coordinate = _setup(1)
    ledger.apply(tx)
    assert coordinate in ledger.native_replica_finalized


def test_two_failed_attestations_block():
    ledger, tx, _coordinate = _setup(2)
    with pytest.raises(LedgerError, match="threshold"):
        ledger.apply(tx)


def test_outsider_failures_ignored_when_allowlist_is_configured():
    ledger, tx, coordinate = _setup(2, allowlist=(digest("allowed-ref"),))
    ledger.apply(tx)
    assert coordinate in ledger.native_replica_finalized


def test_allowlisted_failed_attestation_blocks():
    ledger, tx, _coordinate = _setup(
        1, allowlist=(digest("failed-ref-0"),))
    with pytest.raises(LedgerError, match="allowlisted"):
        ledger.apply(tx)


def test_slot_with_only_failed_attestation_cannot_finalize():
    ledger, tx, coordinate = _setup(1)
    del ledger.native_referee_attestations[(coordinate, 0, digest("ref-0"))]
    with pytest.raises(LedgerError, match="passed"):
        ledger.apply(tx)
