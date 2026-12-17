"""Challenge bonds: locked without moving coins, settled by moving them once."""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki import CHAIN_ID, SIGNATURE_SUITE, canonical, units
from yuki.accounts import TransferEnvelope, registration_message
from yuki.crypto.hybrid import HybridKeyPair
from yuki.crypto.wallet import Wallet
from yuki.native_node import NativeNode, NativeNodeError


def setup(tmp_path, balance="10"):
    treasury = Wallet.generate(account="bond-treasury", network="yuki-testnet")
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=treasury.address())
    worker = Wallet.generate(account="bond-worker", network="yuki-testnet")
    challenger = Wallet.generate(account="bond-challenger", network="yuki-testnet")
    for wallet in (worker, challenger):
        key = wallet.key_pair()
        message = registration_message(key.public_key, network=node.network, suite=SIGNATURE_SUITE,
                                      activation_height=node.status()["height"])
        node.register(key.public_key, key.sign(message, ctx=canonical.MLDSA_CTX_POP))
    node.testnet_faucet(worker.address(), Decimal(balance))
    return node, worker, challenger


def test_locking_restricts_without_moving_coins(tmp_path):
    node, worker, _ = setup(tmp_path)
    try:
        before = node.account(worker.address()).balance
        result = node.lock_bond(worker.address(), "work-1", "4")
        assert result["status"] == "locked"
        assert node.account(worker.address()).balance == before, "locking must not debit"
        reconcile = node.reconcile()
        assert reconcile["reconciled"] is True
        assert reconcile["locked_bonds"] == units.format_amount(Decimal("4"))
    finally:
        node.store.close()


def test_a_work_cannot_have_two_open_bonds(tmp_path):
    node, worker, _ = setup(tmp_path)
    try:
        node.lock_bond(worker.address(), "work-1", "1")
        with pytest.raises(NativeNodeError):
            node.lock_bond(worker.address(), "work-1", "1")
    finally:
        node.store.close()


def test_bond_cannot_exceed_the_available_balance(tmp_path):
    node, worker, _ = setup(tmp_path, balance="1")
    try:
        with pytest.raises(NativeNodeError):
            node.lock_bond(worker.address(), "work-1", "2")
        # Locking the whole balance is allowed; a second bond is not.
        node.lock_bond(worker.address(), "work-1", "1")
        with pytest.raises(NativeNodeError):
            node.lock_bond(worker.address(), "work-2", "1")
    finally:
        node.store.close()


def test_release_frees_the_balance_and_keeps_the_row(tmp_path):
    node, worker, _ = setup(tmp_path)
    try:
        bond = node.lock_bond(worker.address(), "work-1", "3")
        released = node.release_bond(bond["bond_id"])
        assert released["status"] == "released"
        assert node.reconcile()["locked_bonds"] == units.format_amount(units.ZERO)
        # The same work may be bonded again once the first bond resolved.
        node.lock_bond(worker.address(), "work-1", "3")
    finally:
        node.store.close()


def test_slash_moves_the_bond_and_nothing_is_minted(tmp_path):
    node, worker, challenger = setup(tmp_path)
    try:
        before_reconcile = node.reconcile()
        bond = node.lock_bond(worker.address(), "work-1", "4")
        worker_before = node.account(worker.address()).balance
        challenger_before = node.account(challenger.address()).balance
        result = node.slash_bond(bond["bond_id"], challenger.address())
        assert result["status"] == "slashed"
        assert node.account(worker.address()).balance == worker_before - Decimal("4")
        assert node.account(challenger.address()).balance == challenger_before + Decimal("4")
        after = node.reconcile()
        assert after["reconciled"] is True
        assert after["total_supply"] == before_reconcile["total_supply"], "slashing must not mint"
        assert after["locked_bonds"] == units.format_amount(units.ZERO)
    finally:
        node.store.close()


def test_a_resolved_bond_cannot_be_settled_twice(tmp_path):
    node, worker, challenger = setup(tmp_path)
    try:
        bond = node.lock_bond(worker.address(), "work-1", "2")
        node.slash_bond(bond["bond_id"], challenger.address())
        with pytest.raises(NativeNodeError):
            node.slash_bond(bond["bond_id"], challenger.address())
        with pytest.raises(NativeNodeError):
            node.release_bond(bond["bond_id"])
    finally:
        node.store.close()


def test_bonded_coins_cannot_be_transferred_away(tmp_path):
    """A worker that can move a bond would have nothing to slash."""
    node, worker, challenger = setup(tmp_path, balance="10")
    try:
        node.lock_bond(worker.address(), "work-1", "8")
        key = worker.key_pair()
        envelope = TransferEnvelope(sender=worker.address(), recipient=challenger.address(),
                                    amount=Decimal("5"), fee=Decimal("0.000001"), nonce=0,
                                    expiry_height=1000, key_version=1, chain_id=CHAIN_ID)
        signature = key.sign(envelope.signing_message(), ctx=envelope.signing_ctx())
        with pytest.raises(Exception):
            node.transfer(envelope, signature)
        # Two coins are still spendable, so a small transfer succeeds.
        small = TransferEnvelope(sender=worker.address(), recipient=challenger.address(),
                                 amount=Decimal("1.999999"), fee=Decimal("0.000001"), nonce=0,
                                 expiry_height=1000, key_version=1, chain_id=CHAIN_ID)
        node.transfer(small, key.sign(small.signing_message(), ctx=small.signing_ctx()))
        assert node.reconcile()["reconciled"] is True
    finally:
        node.store.close()


def test_bond_listing_filters_by_status_and_account(tmp_path):
    node, worker, challenger = setup(tmp_path)
    try:
        first = node.lock_bond(worker.address(), "work-1", "2")
        node.lock_bond(worker.address(), "work-2", "3")
        node.release_bond(first["bond_id"])
        all_bonds = node.bonds()
        assert [row["status"] for row in all_bonds].count("locked") == 1
        assert [row["status"] for row in all_bonds].count("released") == 1
        assert node.bonds(status="released")[0]["bond_id"] == first["bond_id"]
        assert node.bonds(account=challenger.address()) == []
        assert node.bond(first["bond_id"])["status"] == "released"
        with pytest.raises(LookupError):
            node.bond(9999)
    finally:
        node.store.close()


def test_rollback_releases_bonds_opened_above_the_target(tmp_path):
    node, worker, _ = setup(tmp_path)
    try:
        for _ in range(3):
            node.produce_block()
        bond = node.lock_bond(worker.address(), "work-rb", "1")
        for _ in range(2):
            node.produce_block()
        node.rollback_to(2)
        with pytest.raises(LookupError):
            node.bond(bond["bond_id"])
        assert node.bonds(status="locked") == []
        assert node.reconcile()["locked_bonds"] == units.format_amount(units.ZERO)
    finally:
        node.store.close()


def test_rollback_at_the_bond_creation_height_releases_it(tmp_path):
    node, worker, _ = setup(tmp_path)
    try:
        node.produce_block()  # height 1
        bond = node.lock_bond(worker.address(), "work-rb-created-at-target", "1")
        node.produce_block()  # height 2
        node.rollback_to(1)
        with pytest.raises(LookupError):
            node.bond(bond["bond_id"])
        assert node.bonds(status="locked") == []
        assert node.reconcile()["locked_bonds"] == units.format_amount(units.ZERO)
    finally:
        node.store.close()


def test_rollback_undoes_a_slash_above_the_target(tmp_path):
    node, worker, challenger = setup(tmp_path)
    try:
        bond = node.lock_bond(worker.address(), "work-rb2", "2")
        node.produce_block()
        node.produce_block()
        node.produce_block()
        before = node.account(worker.address()).balance
        node.slash_bond(bond["bond_id"], challenger.address())
        assert node.account(worker.address()).balance == before - Decimal("2")
        node.rollback_to(1)
        assert node.bond(bond["bond_id"])["status"] == "locked"
        assert node.account(worker.address()).balance == before
        assert node.reconcile()["reconciled"] is True
    finally:
        node.store.close()


def test_rollback_to_the_slash_height_undoes_the_slash(tmp_path):
    node, worker, challenger = setup(tmp_path)
    try:
        node.produce_block()  # height 1
        bond = node.lock_bond(worker.address(), "work-slash-at-target", "2")
        node.produce_block()  # height 2
        before = node.account(worker.address()).balance
        node.slash_bond(bond["bond_id"], challenger.address())
        assert node.account(worker.address()).balance == before - Decimal("2")
        node.produce_block()  # height 3 gives a target below current
        node.rollback_to(2)
        assert node.bond(bond["bond_id"])["status"] == "locked"
        assert node.account(worker.address()).balance == before
        assert node.reconcile()["locked_bonds"] == units.format_amount(Decimal("2"))
    finally:
        node.store.close()


def test_rollback_removes_challenges_recorded_above_the_target(tmp_path):
    node, worker, challenger = setup(tmp_path)
    try:
        node.produce_block()
        node.produce_block()
        node.produce_block()
        with node.store.transaction() as conn:
            conn.execute(
                "INSERT INTO challenges(work_id, challenger, verdict, created_height) "
                "VALUES('wu-late', ?, 'upheld', 3)", (challenger.address(),))
        node.rollback_to(1)
        with node.store.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM challenges").fetchone()[0] == 0
    finally:
        node.store.close()
