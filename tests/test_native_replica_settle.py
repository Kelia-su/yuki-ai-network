from __future__ import annotations

import hashlib

import pytest

from yuki.consensus.ledger import Ledger, LedgerError
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _setup(reserve_balance=100):
    key = HybridKeyPair.generate()
    creator = digest("settle-creator")
    replicas = (digest("settle-r1"), digest("settle-r2"))
    reserve = digest("settle-reserve")
    coordinate = digest("settle-coordinate")
    ledger = Ledger(require_signatures=True, native_treasury=reserve)
    ledger.credit(creator, 1, key.public_key)
    ledger.credit(replicas[0], 1)
    ledger.credit(replicas[1], 1)
    ledger.credit(reserve, reserve_balance)
    ledger.native_replica_groups[coordinate] = {
        "assignment_id": digest("settle-assignment"),
        "replicas": replicas, "creator": creator}
    ledger.native_replica_weights[coordinate] = {
        "total_weight": 10, "shares": (4, 6)}
    ledger.native_replica_sealed[coordinate] = {
        "work_ids": (digest("work-1"), digest("work-2")),
        "shares": (4, 6)}
    unsigned = Transaction(
        tx_type="NATIVE_REPLICA_SETTLE", chain_id=7, nonce=0,
        sender=creator, payload={"coordinate_digest": coordinate})
    tx = Transaction(
        tx_type=unsigned.tx_type, chain_id=7, nonce=unsigned.nonce,
        sender=creator, payload=unsigned.payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    return ledger, tx, coordinate, reserve, replicas, key


def test_settle_transfers_sealed_shares_from_reserve():
    ledger, tx, coordinate, reserve, replicas, _key = _setup()
    ledger.apply(tx)
    assert ledger.balance(reserve) == 90
    assert ledger.balance(replicas[0]) == 5
    assert ledger.balance(replicas[1]) == 7
    assert ledger.native_replica_settlements[coordinate] == {
        "total": 10, "reserve": reserve, "paid_shares": (4, 6)}
    with pytest.raises(LedgerError, match="already settled"):
        ledger.apply(tx)


def test_settle_rejects_insufficient_reserve():
    ledger, tx, *_ = _setup(reserve_balance=9)
    with pytest.raises(LedgerError, match="insufficient"):
        ledger.apply(tx)


def test_worker_slot_can_be_slashed_back_to_treasury_after_upheld_challenge():
    ledger, _tx, coordinate, reserve, replicas, key = _setup()
    ledger.credit(replicas[0], 10)
    ledger.native_challenges[(coordinate, digest("challenger"))] = {
        "reason": "bad", "bond_amount": 0, "status": "upheld"}
    unsigned = Transaction(
        tx_type="NATIVE_REPLICA_SLASH", chain_id=7, nonce=0,
        sender=digest("settle-creator"),
        payload={"coordinate_digest": coordinate, "slot": 0})
    slash = Transaction(
        tx_type=unsigned.tx_type, chain_id=7, nonce=unsigned.nonce,
        sender=unsigned.sender, payload=unsigned.payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    ledger.apply(slash)
    assert ledger.balance(replicas[0]) == 7
    assert ledger.balance(reserve) == 104
    assert ledger.native_replica_slashes[(coordinate, 0)]["amount"] == 4


def test_settle_after_slash_pays_only_unslashed_slot():
    ledger, _zero, coordinate, reserve, replicas, key = _setup()
    ledger.credit(replicas[0], 10)
    ledger.native_challenges[(coordinate, digest("challenger"))] = {
        "reason": "bad", "bond_amount": 0, "status": "upheld"}
    slash_unsigned = Transaction(
        tx_type="NATIVE_REPLICA_SLASH", chain_id=7, nonce=0,
        sender=digest("settle-creator"),
        payload={"coordinate_digest": coordinate, "slot": 0})
    slash = Transaction(
        tx_type=slash_unsigned.tx_type, chain_id=7, nonce=0,
        sender=slash_unsigned.sender, payload=slash_unsigned.payload,
        signature=key.sign(slash_unsigned.signing_digest(),
                           ctx=TX_CTX).to_bytes().hex())
    ledger.apply(slash)
    settle_unsigned = Transaction(
        tx_type="NATIVE_REPLICA_SETTLE", chain_id=7, nonce=1,
        sender=digest("settle-creator"),
        payload={"coordinate_digest": coordinate})
    settle = Transaction(
        tx_type=settle_unsigned.tx_type, chain_id=7, nonce=1,
        sender=settle_unsigned.sender, payload=settle_unsigned.payload,
        signature=key.sign(settle_unsigned.signing_digest(),
                           ctx=TX_CTX).to_bytes().hex())
    ledger.apply(settle)
    assert ledger.balance(reserve) == 98
    assert ledger.balance(replicas[0]) == 7
    assert ledger.balance(replicas[1]) == 7
    assert ledger.native_replica_settlements[coordinate]["total"] == 6
