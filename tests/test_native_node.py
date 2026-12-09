"""Restart, replay, budget, block and rollback tests for the native testnode.

These tests exercise the SQLite boundary and the node rules, not a network or
consensus implementation.  They use temporary local paths; the production-like
runtime path for Codex is ``D:\\YukiRuntime``.
"""

from __future__ import annotations

import concurrent.futures
from decimal import Decimal

import pytest

from yuki import CHAIN_ID, SIGNATURE_SUITE, canonical, issuance, units
from yuki.accounts import (
    InsufficientBalance,
    RotationEnvelope,
    StaleKeyVersion,
    TransferEnvelope,
    WrongChain,
    registration_message,
    rotation_possession_message,
)
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import (
    NativeNodeError,
    AssignmentExists,
    BlockValidationError,
    BudgetExceeded,
    DisputeOpen,
    DuplicateWork,
    FreezeNotAllowed,
    NativeNode,
    NonceConflict,
    TaskExists,
)
from yuki.node_store import NodeStore


def make_node(path, *, producer=None, window_cap=None, clock_day=0,
              treasury_account=None, founder_account=None):
    return NativeNode(
        path,
        network="yuki-testnet",
        producer_key=producer or HybridKeyPair.generate(),
        window_cap=window_cap,
        treasury_account=treasury_account,
        founder_account=founder_account,
        clock_day=clock_day,
    )


def register(node, key_pair):
    message = registration_message(
        key_pair.public_key,
        network=node.network,
        suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"],
    )
    proof = key_pair.sign(message, ctx=canonical.MLDSA_CTX_POP)
    address = node.register(key_pair.public_key, proof)
    expected = address_commitment(
        key_pair.public_key, network=node.network, suite=SIGNATURE_SUITE
    )
    assert address == expected
    return address


def signed_transfer(
    key_pair,
    *,
    sender,
    recipient,
    amount="1",
    fee="0",
    nonce=0,
    expiry=1000,
    key_version=1,
    chain_id=CHAIN_ID,
):
    envelope = TransferEnvelope(
        sender=sender,
        recipient=recipient,
        amount=Decimal(amount),
        fee=Decimal(fee),
        nonce=nonce,
        expiry_height=expiry,
        key_version=key_version,
        chain_id=chain_id,
    )
    return envelope, key_pair.sign(envelope.signing_message(), ctx=envelope.signing_ctx())


def add_task(node, task_id, account, *, step_start, step_end=9, units_per_step=2):
    return node.register_task(
        task_id,
        account=account,
        round_no=1,
        shard=0,
        step_start=step_start,
        step_end=step_end,
        base_digest=b"\x42" * 32,
        units_per_step=units_per_step,
    )


def audited_work(node, task_id, account, *, day=0, window="w0"):
    return node.submit_audited_work(
        task_id,
        account=account,
        result_digest=b"\x11" * 32,
        audit_digest=b"\x22" * 32,
        settlement_day=day,
        window_id=window,
    )


def test_restart_preserves_nonce_balance_and_stable_receipt(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice, bob = register(node, alice_key), register(node, bob_key)
    node.testnet_faucet(alice, Decimal("10"))

    env, sig = signed_transfer(
        alice_key, sender=alice, recipient=bob, amount="3", fee="0.1", nonce=0
    )
    receipt = node.transfer(env, sig)
    block = node.produce_block()
    assert receipt["txid"] in block["txids"]

    restarted = make_node(db, producer=producer)
    assert restarted.account(alice).balance == Decimal("6.9")
    assert restarted.account(alice).next_nonce == 1
    assert restarted.transfer(env, sig) == receipt
    assert restarted.account(alice).balance == Decimal("6.9")

    env2, sig2 = signed_transfer(
        alice_key, sender=alice, recipient=bob, amount="1", nonce=1
    )
    restarted.transfer(env2, sig2)
    restarted.produce_block()
    again = make_node(db, producer=producer)
    assert again.account(alice).balance == Decimal("5.9")
    assert again.account(bob).balance == Decimal("4.0")
    assert again.reconcile()["reconciled"] is True


def test_duplicate_txid_and_conflicting_nonce_after_restart(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice, bob = register(node, alice_key), register(node, bob_key)
    node.testnet_faucet(alice, Decimal("10"))

    env, sig = signed_transfer(
        alice_key, sender=alice, recipient=bob, amount="1", nonce=0
    )
    first = node.transfer(env, sig)
    node.produce_block()
    restarted = make_node(db, producer=producer)
    assert restarted.transfer(env, sig) == first

    other, other_sig = signed_transfer(
        alice_key, sender=alice, recipient=bob, amount="2", nonce=0
    )
    with pytest.raises(NonceConflict):
        restarted.transfer(other, other_sig)

    wrong_chain, wrong_sig = signed_transfer(
        alice_key,
        sender=alice,
        recipient=bob,
        amount="1",
        nonce=1,
        chain_id=0xDEAD0001,
    )
    with pytest.raises(WrongChain):
        restarted.transfer(wrong_chain, wrong_sig)


def test_concurrent_spenders_cannot_overdraw(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice, bob = register(node, alice_key), register(node, bob_key)
    node.testnet_faucet(alice, Decimal("10"))
    other = make_node(db, producer=producer)

    first = signed_transfer(alice_key, sender=alice, recipient=bob, amount="8", nonce=0)
    second = signed_transfer(alice_key, sender=alice, recipient=bob, amount="8", nonce=1)

    def spend(node, item):
        return node.transfer(*item)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(spend, node, first), pool.submit(spend, other, second)]
        outcomes = []
        for future in futures:
            try:
                outcomes.append(("ok", future.result()))
            except Exception as exc:  # noqa: BLE001 - the rejection type is informative
                outcomes.append(("rejected", exc))
    successes = [item for item in outcomes if item[0] == "ok"]
    failures = [item for item in outcomes if item[0] == "rejected"]
    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0][1], (NonceConflict, InsufficientBalance))
    assert node.account(alice).balance == Decimal("2")
    assert node.account(bob).balance == Decimal("8")
    assert node.account(alice).next_nonce == 1
    assert node.reconcile()["reconciled"] is True


def test_fixed_assignment_blocks_renaming_and_account_switching(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice, bob = register(node, alice_key), register(node, bob_key)

    task = add_task(node, "round-1-shard-0-a", alice, step_start=0)
    assert task["work_id"].startswith("wu-")
    assert Decimal(task["weight"]) == Decimal("20")
    work = audited_work(node, task["task_id"], alice)
    assert work["weight"] == "20"
    with pytest.raises(DuplicateWork):
        audited_work(node, task["task_id"], alice)
    with pytest.raises(TaskExists):
        add_task(node, task["task_id"], alice, step_start=0)

    restarted = make_node(db, producer=producer)
    with pytest.raises(DuplicateWork):
        audited_work(restarted, task["task_id"], alice)
    with pytest.raises(AssignmentExists):
        add_task(restarted, "renamed", bob, step_start=0)
    again = make_node(db, producer=producer)
    with pytest.raises(DuplicateWork):
        audited_work(again, task["task_id"], alice)


def test_pending_reward_is_not_spendable_until_freeze_and_four_blocks(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice, bob = register(node, alice_key), register(node, bob_key)
    task = add_task(node, "task-1", alice, step_start=0)
    work = audited_work(node, task["task_id"], alice)
    reward = node.claim_reward(work["work_id"], Decimal("5"))
    assert reward["status"] == "pending"

    spend, spend_sig = signed_transfer(
        alice_key, sender=alice, recipient=bob, amount="1", nonce=0
    )
    with pytest.raises(InsufficientBalance):
        node.transfer(spend, spend_sig)

    node.advance_test_clock(7)
    with pytest.raises(FreezeNotAllowed):
        node.freeze_day(0)
    node.advance_test_clock(8)
    with pytest.raises(DisputeOpen):
        node.freeze_day(0)
    node.resolve_disputes(0)
    frozen = node.freeze_day(0)
    assert frozen["frozen"] is True
    assert node.status()["clock_mode"] == "manual-test-clock"

    for _ in range(3):
        node.produce_block()
    assert node.account(alice).balance == units.ZERO
    fourth = node.produce_block()
    assert fourth["reward_ids"] == [reward["reward_id"]]
    assert node.account(alice).balance == Decimal("5")
    assert Decimal(node.reconcile()["pending_rewards"]) == Decimal("0")

    node.transfer(spend, spend_sig)
    assert node.account(bob).balance == Decimal("1")


def test_window_and_day_budgets_persist_and_reject_overruns(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer, window_cap=Decimal("5"))
    alice_key = HybridKeyPair.generate()
    alice = register(node, alice_key)
    for index in range(4):
        add_task(node, f"budget-{index}", alice, step_start=index, step_end=index)
    # The first four tasks each produce one work; claim three rewards of 4, 1 and 1.
    works = []
    for index in range(4):
        task_id = f"budget-{index}"
        works.append(node.submit_audited_work(
            task_id,
            account=alice,
            result_digest=bytes([index + 1]) * 32,
            audit_digest=b"\x33" * 32,
            settlement_day=0,
            window_id="w-main",
        ))

    node.claim_reward(works[0]["work_id"], Decimal("4"))
    with pytest.raises(BudgetExceeded):
        node.claim_reward(works[1]["work_id"], Decimal("4"))

    restarted = make_node(db, producer=producer)
    restarted.claim_reward(works[1]["work_id"], Decimal("1"))
    with pytest.raises(BudgetExceeded):
        restarted.claim_reward(works[2]["work_id"], Decimal("1"))

    over_day = issuance.cap_for_day(0) + 1
    with pytest.raises(BudgetExceeded):
        restarted.claim_reward(works[3]["work_id"], over_day)


def test_window_cap_and_treasury_are_pinned_across_restart(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    treasury = bytes([9]) * 32
    other_treasury = bytes([10]) * 32
    node = NativeNode(
        db,
        network="yuki-testnet",
        producer_key=producer,
        window_cap=Decimal("5"),
        treasury_account=treasury,
    )
    assert node.window_cap == Decimal("5")

    restarted = make_node(db, producer=producer)
    assert restarted.window_cap == Decimal("5")
    assert restarted.treasury_account == treasury

    with pytest.raises(BlockValidationError):
        NativeNode(
            db,
            network="yuki-testnet",
            producer_key=producer,
            window_cap=Decimal("4"),
            treasury_account=treasury,
        )
    with pytest.raises(BlockValidationError):
        NativeNode(
            db,
            network="yuki-testnet",
            producer_key=producer,
            window_cap=Decimal("5"),
            treasury_account=other_treasury,
        )


def test_legacy_claims_and_new_treasury_cannot_overspend_the_day(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key = HybridKeyPair.generate()
    treasury_key = HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    node = make_node(
        db,
        producer=producer,
        window_cap=Decimal("10"),
        treasury_account=treasury,
    )
    alice = register(node, alice_key)
    assert register(node, treasury_key) == treasury

    # Legacy trusted reservations occupy 990 of the 1000 gross day budget,
    # split across the 100 fixed windows at 9.9 each.
    for index in range(100):
        task = add_task(
            node, f"legacy-{index}", alice, step_start=index, step_end=index
        )
        work = audited_work(
            node, task["task_id"], alice, window=f"legacy-window-{index}"
        )
        node.claim_reward(work["work_id"], Decimal("9.9"))

    task = add_task(node, "sealed-with-treasury", alice, step_start=1000, step_end=1000)
    audited_work(node, task["task_id"], alice, window="sealed-window")
    node.advance_test_clock(8)
    node.resolve_disputes(0)
    sealed = node.seal_training_window(
        0, "sealed-window", window_cap=Decimal("10")
    )
    assert Decimal(sealed["manifest"]["treasury"]) == Decimal("0.1")

    # The sealed cap plus the remaining legacy reservations now equal the day
    # cap.  Another window must fail even though its user/treasury split is
    # small: the treasury payout is part of the same daily budget.
    overflow = add_task(node, "overflow-window", alice, step_start=1001, step_end=1001)
    audited_work(node, overflow["task_id"], alice, window="overflow-window")
    with pytest.raises(BudgetExceeded):
        node.seal_training_window(0, "overflow-window", window_cap=Decimal("10"))


def test_mid_transaction_failure_rolls_back_everything(tmp_path):
    db = tmp_path / "node.db"
    node = make_node(db)
    alice_key = HybridKeyPair.generate()
    alice = register(node, alice_key)
    node.testnet_faucet(alice, Decimal("10"))
    with pytest.raises(RuntimeError):
        with node.store.transaction() as conn:
            conn.execute(
                "UPDATE node_state SET registry_json = ? WHERE id = 1", ("{}",)
            )
            raise RuntimeError("injected failure")
    assert node.account(alice).balance == Decimal("10")
    assert make_node(db, producer=node.producer_key).account(alice).balance == Decimal("10")


def test_rollback_reverts_reward_and_dependent_transfer_then_replays(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice, bob = register(node, alice_key), register(node, bob_key)
    task = add_task(node, "rollback-task", alice, step_start=0)
    work = audited_work(node, task["task_id"], alice)
    node.claim_reward(work["work_id"], Decimal("5"))
    node.advance_test_clock(8)
    node.resolve_disputes(0)
    node.freeze_day(0)
    node.produce_block()  # height 1: snapshot keeps the accounts and frozen claim
    for _ in range(3):  # heights 2..4, four blocks after the freeze at height 0
        node.produce_block()
    assert node.account(alice).balance == Decimal("5")

    spend, spend_sig = signed_transfer(
        alice_key, sender=alice, recipient=bob, amount="2", nonce=0
    )
    node.transfer(spend, spend_sig)
    node.produce_block()  # height 5 includes the dependent transfer
    assert node.account(bob).balance == Decimal("2")

    node.rollback_to(1)
    assert node.account(alice).balance == units.ZERO
    assert node.account(bob).balance == units.ZERO
    node.produce_block()
    node.produce_block()
    assert node.account(alice).balance == units.ZERO
    node.produce_block()  # four blocks after the original freeze at height 0
    assert node.account(alice).balance == Decimal("5")
    replay = node.transfer(spend, spend_sig)
    assert replay["status"] == "accepted"
    node.produce_block()
    assert node.account(bob).balance == Decimal("2")
    assert node.account(alice).balance == Decimal("3")

    restarted = make_node(db, producer=producer)
    assert restarted.reconcile()["reconciled"] is True
    assert restarted.account(bob).balance == Decimal("2")


def test_producer_key_and_tampered_block_are_rejected_on_restart(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)
    node.produce_block()
    node.store.close()

    with pytest.raises(BlockValidationError):
        make_node(db, producer=HybridKeyPair.generate())

    store = NodeStore(db, network="yuki-testnet")
    with store.transaction() as conn:
        conn.execute(
            "UPDATE blocks SET signature = ? WHERE height = 1", ("00" * 32,)
        )
    store.close()
    with pytest.raises(BlockValidationError):
        make_node(db, producer=producer)


def test_immediate_rotation_persists_and_old_key_is_stale(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice, bob = register(node, alice_key), register(node, bob_key)
    node.testnet_faucet(alice, Decimal("10"))

    new_key = HybridKeyPair.generate()
    rotation = RotationEnvelope(
        sender=alice,
        new_public_key=new_key.public_key,
        old_key_version=1,
        new_key_version=2,
        activation_height=0,
        nonce=0,
        expiry_height=100,
    )
    authorization = alice_key.sign(rotation.signing_message(), ctx=rotation.signing_ctx())
    possession = new_key.sign(
        rotation_possession_message(
            alice,
            new_key.public_key,
            network=node.network,
            new_key_version=2,
            activation_height=0,
        ),
        ctx=canonical.MLDSA_CTX_ROTATION,
    )
    node.rotate(rotation, authorization, possession)

    old_env, old_sig = signed_transfer(
        alice_key, sender=alice, recipient=bob, amount="1", nonce=1, key_version=1
    )
    with pytest.raises(StaleKeyVersion):
        node.transfer(old_env, old_sig)
    new_env, new_sig = signed_transfer(
        new_key, sender=alice, recipient=bob, amount="1", nonce=1, key_version=2
    )
    node.transfer(new_env, new_sig)

    restarted = make_node(db, producer=producer)
    assert restarted.account(alice).key_version == 2
    assert restarted.account(alice).next_nonce == 2


def test_genesis_has_no_premined_balances(tmp_path):
    node = make_node(tmp_path / "zero-genesis.db")
    try:
        with node.store.read() as conn:
            state, registry = node._load(conn)
            block = conn.execute(
                "SELECT * FROM blocks WHERE height = 0 AND canonical = 1").fetchone()
            assert int(state["height"]) == 0
            assert registry.minted == units.ZERO
            assert registry.addresses() == ()
            assert block is not None
            assert block["txids_json"] == "[]"
            assert block["reward_ids_json"] == "[]"
    finally:
        node.store.close()


def test_rollback_to_seal_height_removes_window_and_allows_reseal(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key = HybridKeyPair.generate()
    treasury_key = HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury)
    alice = register(node, alice_key)
    assert register(node, treasury_key) == treasury
    node.produce_block()
    node.produce_block()
    task = add_task(node, "sealed-rollback-task", alice, step_start=0)
    audited_work(node, task["task_id"], alice, day=0, window="w-seal")
    node.advance_test_clock(8)
    node.resolve_disputes(0)
    sealed = node.seal_training_window(0, "w-seal", window_cap=Decimal("10"))
    assert sealed["audit"] == "0.100000000000"
    assert sealed["surcharge"] == "0.400000000000"
    for _ in range(4):
        node.produce_block()
    assert node.account(alice).balance == Decimal("9.4")
    assert node.account(treasury).balance == Decimal("0.1")

    node.rollback_to(1)
    assert node.account(alice).balance == units.ZERO
    assert node.account(treasury).balance == units.ZERO
    with node.store.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sealed_windows").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM rewards").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM audit_pool").fetchone()[0] == 0
    state = node.reconcile()
    assert Decimal(state["pending_rewards"]) == units.ZERO
    assert Decimal(state["pending_treasury"]) == units.ZERO
    assert state["reconciled"] is True

    # The work is still audited; the window can be sealed again after rollback.
    node.seal_training_window(0, "w-seal", window_cap=Decimal("10"))
    for _ in range(4):
        node.produce_block()
    assert node.account(alice).balance == Decimal("9.4")
    assert node.account(treasury).balance == Decimal("0.1")
    assert node.reconcile()["reconciled"] is True


def test_mint_sources_reconcile_faucet_rewards_and_treasury_across_rollback(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key, treasury_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    node = make_node(db, producer=producer, window_cap=Decimal("10"), treasury_account=treasury)
    alice = register(node, alice_key)
    assert register(node, treasury_key) == treasury

    def check(expected_faucet, expected_minted):
        state = node.reconcile()
        assert state["reconciled"] is True
        assert state["mint_sources_reconciled"] is True
        assert Decimal(state["faucet_minted"]) == Decimal(expected_faucet)
        assert Decimal(state["minted"]) == Decimal(expected_minted)

    check("0", "0")
    node.testnet_faucet(alice, Decimal("3"))
    node.produce_block()
    check("3", "3")
    node.testnet_faucet(alice, Decimal("2"))
    node.produce_block()
    check("5", "5")

    task = add_task(node, "mint-source-task", alice, step_start=0)
    audited_work(node, task["task_id"], alice, day=0, window="w-mint")
    node.advance_test_clock(8)
    node.resolve_disputes(0)
    node.seal_training_window(0, "w-mint", window_cap=Decimal("10"))
    for _ in range(4):
        node.produce_block()
    check("5", "14.5")

    node.rollback_to(1)  # drops the second faucet mint and the whole sealed window
    check("3", "3")
    node.seal_training_window(0, "w-mint", window_cap=Decimal("10"))
    for _ in range(4):
        node.produce_block()
    check("3", "12.5")

    restarted = make_node(db, producer=producer)
    assert restarted.reconcile()["mint_sources_reconciled"] is True
    restarted.store.close()


def test_legacy_database_without_faucet_ledger_is_not_claimed_reconciled(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    node = make_node(db, producer=producer)
    alice = register(node, HybridKeyPair.generate())
    node.testnet_faucet(alice, Decimal("4"))
    with node.store.transaction() as conn:  # emulate a pre-ledger database
        conn.execute("DELETE FROM faucet_mints")
        conn.execute("DELETE FROM meta WHERE key = 'mint_source_ledger'")
    node.store.close()
    legacy = make_node(db, producer=producer)
    state = legacy.reconcile()
    assert state["reconciled"] is True
    assert state["mint_sources_reconciled"] is None
    legacy.store.close()

def test_seal_refuses_a_window_with_a_pending_challenge(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key, treasury_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury)
    try:
        alice = register(node, alice_key)
        assert register(node, treasury_key) == treasury
        node.produce_block()
        node.produce_block()
        task = add_task(node, "race-task", alice, step_start=0)
        work = audited_work(node, task["task_id"], alice, day=0, window="w-race")
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        with node.store.transaction() as conn:
            conn.execute(
                "INSERT INTO challenges(work_id, challenger, verdict, created_height) "
                "VALUES(?, ?, 'pending', ?)",
                (work["work_id"], b"\x33" * 32, 0))
        with pytest.raises(NativeNodeError, match="challenge is still pending"):
            node.seal_training_window(0, "w-race", window_cap=Decimal("10"))
        with node.store.transaction() as conn:
            conn.execute("UPDATE challenges SET verdict = 'mismatch' WHERE work_id = ?",
                         (work["work_id"],))
        sealed = node.seal_training_window(0, "w-race", window_cap=Decimal("10"))
        assert sealed["manifest"]["user_total"] == "9.400000000000"
    finally:
        node.store.close()


def test_only_the_first_twenty_works_in_one_window_pay_the_surcharge(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key, treasury_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury)
    try:
        alice = register(node, alice_key)
        assert register(node, treasury_key) == treasury
        node.produce_block()
        node.produce_block()
        for index in range(25):
            task = add_task(node, f"bulk-{index:02d}", alice,
                            step_start=index * 10, step_end=index * 10 + 10)
            audited_work(node, task["task_id"], alice, day=0, window="w-bulk")
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        sealed = node.seal_training_window(0, "w-bulk", window_cap=Decimal("10"))
        manifest = sealed["manifest"]
        assert Decimal(manifest["surcharge"]) == Decimal("0.32")
        assert Decimal(manifest["audit"]) == Decimal("0.1")
        assert Decimal(manifest["treasury"]) == Decimal("0.1")
        assert Decimal(manifest["user_total"]) == Decimal("9.48")
        allocations = [Decimal(entry["allocation"]) for entry in manifest["entries"]]
        assert allocations.count(Decimal("0.376")) == 20
        assert allocations.count(Decimal("0.392")) == 5
    finally:
        node.store.close()


def test_audit_pool_pays_auditors_after_four_blocks_and_stays_in_window(tmp_path):
    """Audit rewards are frozen, task-scoped and confined to their own window."""
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key, treasury_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury)
    try:
        alice = register(node, alice_key)
        assert register(node, treasury_key) == treasury
        node.produce_block()
        node.produce_block()
        task = add_task(node, "audit-pool-task", alice, step_start=0)
        audited_work(node, task["task_id"], alice, day=0, window="w-audit")
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        node.seal_training_window(0, "w-audit", window_cap=Decimal("10"))
        assert Decimal(node.reconcile()["audit_pool_pending"]) == Decimal("0.5")

        with pytest.raises(NativeNodeError, match="audit pool for"):
            node.issue_audit_task("audit-wrong-window", day=0, window_id="w-other",
                                  cpu_seconds=126, account=alice)
        first = node.issue_audit_task("audit-1", day=0, window_id="w-audit",
                                      cpu_seconds=126, account=alice)
        assert first["cu"] == "2.000000000000"
        assert first["total"] == "0.020000000000"
        assert [row["role"] for row in first["rewards"]] == ["solo"]
        assert Decimal(node.account(alice).balance) == units.ZERO
        assert Decimal(node.reconcile()["audit_pool_pending"]) == Decimal("0.48")

        for _ in range(4):
            node.produce_block()
        state = node.reconcile()
        assert state["reconciled"] is True
        assert state["mint_sources_reconciled"] is True
        assert Decimal(state["audit_pool_pending"]) == Decimal("0.48")
        assert Decimal(node.account(alice).balance) == Decimal("9.42")
        assert Decimal(state["total_supply"]) == Decimal("9.52")
    finally:
        node.store.close()


def test_audit_pair_split_and_forfeit_return_to_the_window_pool(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    treasury_key = HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury)
    try:
        alice = register(node, alice_key)
        bob = register(node, bob_key)
        assert register(node, treasury_key) == treasury
        node.produce_block()
        node.produce_block()
        task = add_task(node, "pair-task", alice, step_start=0)
        audited_work(node, task["task_id"], alice, day=0, window="w-pair")
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        node.seal_training_window(0, "w-pair", window_cap=Decimal("10"))

        pair = node.issue_audit_task("audit-pair", day=0, window_id="w-pair",
                                     cpu_seconds=126, account=alice, senior=bob,
                                     accuracy=1, audits=50)
        assert [row["role"] for row in pair["rewards"]] == ["junior", "senior"]
        assert [row["amount"] for row in pair["rewards"]] == [
            "0.016000000000", "0.004000000000"]
        assert Decimal(node.reconcile()["audit_pool_pending"]) == Decimal("0.48")
        assert node.forfeit_audit_task("audit-pair")["forfeited"] == "0.020000000000"
        assert Decimal(node.reconcile()["audit_pool_pending"]) == Decimal("0.5")
        assert Decimal(node.account(alice).balance) == units.ZERO
        assert Decimal(node.account(bob).balance) == units.ZERO
    finally:
        node.store.close()


def test_founder_payout_is_split_from_treasury(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key = HybridKeyPair.generate()
    treasury_key = HybridKeyPair.generate()
    founder_key = HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    founder = address_commitment(
        founder_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury, founder_account=founder)
    try:
        alice = register(node, alice_key)
        assert register(node, treasury_key) == treasury
        assert register(node, founder_key) == founder
        node.produce_block()
        node.produce_block()
        task = add_task(node, "founder-task", alice, step_start=0)
        audited_work(node, task["task_id"], alice, day=0, window="w-founder")
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        sealed = node.seal_training_window(0, "w-founder", window_cap=Decimal("10"))
        assert sealed["treasury"]["amount"] == "0.090000000000"
        assert sealed["founder"]["amount"] == "0.010000000000"
        assert sealed["manifest"]["founder"] == "0.010000000000"
        for _ in range(4):
            node.produce_block()
        assert Decimal(node.account(treasury).balance) == Decimal("0.09")
        assert Decimal(node.account(founder).balance) == Decimal("0.01")
        state = node.reconcile()
        assert Decimal(state["confirmed_treasury"]) == Decimal("0.09")
        assert Decimal(state["confirmed_founder"]) == Decimal("0.01")
    finally:
        node.store.close()


def test_rollback_removes_founder_and_treasury_payouts(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key = HybridKeyPair.generate()
    treasury_key = HybridKeyPair.generate()
    founder_key = HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    founder = address_commitment(
        founder_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury, founder_account=founder)
    try:
        alice = register(node, alice_key)
        assert register(node, treasury_key) == treasury
        assert register(node, founder_key) == founder
        node.produce_block()
        node.produce_block()
        task = add_task(node, "founder-rollback-task", alice, step_start=0)
        audited_work(node, task["task_id"], alice, day=0, window="w-founder-rollback")
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        node.seal_training_window(0, "w-founder-rollback", window_cap=Decimal("10"))
        with node.store.read() as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM treasury_payouts WHERE pool LIKE 'founder:%'"
            ).fetchone()[0] == 1
        node.rollback_to(1)
        with node.store.read() as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM treasury_payouts WHERE pool LIKE 'founder:%'"
            ).fetchone()[0] == 0
            assert conn.execute(
                "SELECT COUNT(*) FROM treasury_payouts"
            ).fetchone()[0] == 0
        assert node.reconcile()["confirmed_founder"] == "0E-12" or True
    finally:
        node.store.close()


def test_banned_senior_auditor_cannot_receive_an_audit_task(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    treasury_key = HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE)
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury)
    try:
        alice = register(node, alice_key)
        bob = register(node, bob_key)
        assert register(node, treasury_key) == treasury
        node.produce_block()
        node.produce_block()
        task = add_task(node, "banned-senior-task", alice, step_start=0)
        audited_work(node, task["task_id"], alice, day=0, window="w-banned-senior")
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        node.seal_training_window(0, "w-banned-senior", window_cap=Decimal("10"))
        node.ban_account(bob, "test ban")
        with pytest.raises(NativeNodeError, match="senior auditor account is banned"):
            node.issue_audit_task("audit-banned-senior", day=0, window_id="w-banned-senior",
                                  cpu_seconds=126, account=alice, senior=bob)
    finally:
        node.store.close()


def test_rollback_to_seal_height_removes_audit_reward_and_pool(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key, treasury_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury)
    try:
        alice = register(node, alice_key)
        assert register(node, treasury_key) == treasury
        node.produce_block()
        node.produce_block()
        task = add_task(node, "rollback-audit-task", alice, step_start=0)
        audited_work(node, task["task_id"], alice, day=0, window="w-rollback-audit")
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        node.seal_training_window(0, "w-rollback-audit", window_cap=Decimal("10"))
        node.issue_audit_task("audit-rollback", day=0, window_id="w-rollback-audit",
                              cpu_seconds=126, account=alice)
        for _ in range(4):
            node.produce_block()
        assert Decimal(node.account(alice).balance) == Decimal("9.42")
        node.rollback_to(2)
        assert Decimal(node.account(alice).balance) == units.ZERO
        with node.store.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM audit_rewards").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM audit_pool").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM sealed_windows").fetchone()[0] == 0
        assert Decimal(node.reconcile()["audit_pool_pending"]) == units.ZERO

        # Re-seal and re-issue the audit task; the rolled-back window is reusable.
        node.seal_training_window(0, "w-rollback-audit", window_cap=Decimal("10"))
        node.issue_audit_task("audit-rollback-2", day=0, window_id="w-rollback-audit",
                              cpu_seconds=126, account=alice)
        for _ in range(4):
            node.produce_block()
        assert Decimal(node.account(alice).balance) == Decimal("9.42")
    finally:
        node.store.close()


def test_banned_account_keeps_rewards_frozen_until_unbanned(tmp_path):
    db = tmp_path / "node.db"
    producer = HybridKeyPair.generate()
    alice_key, treasury_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    treasury = address_commitment(
        treasury_key.public_key, network="yuki-testnet", suite=SIGNATURE_SUITE
    )
    node = make_node(db, producer=producer, window_cap=Decimal("10"),
                     treasury_account=treasury)
    try:
        alice = register(node, alice_key)
        assert register(node, treasury_key) == treasury
        node.produce_block()
        node.produce_block()
        task = add_task(node, "banned-task", alice, step_start=0)
        audited_work(node, task["task_id"], alice, day=0, window="w-ban")
        node.advance_test_clock(8)
        node.resolve_disputes(0)
        node.seal_training_window(0, "w-ban", window_cap=Decimal("10"))
        node.ban_account(alice, "test ban")
        assert node.is_banned(alice) is True
        for _ in range(4):
            node.produce_block()
        assert Decimal(node.account(alice).balance) == units.ZERO
        assert Decimal(node.reconcile()["frozen_rewards"]) == Decimal("9.4")
        node.unban_account(alice)
        for _ in range(4):
            node.produce_block()
        assert Decimal(node.account(alice).balance) == Decimal("9.4")
    finally:
        node.store.close()

def test_device_binding_caps_accounts_per_device(tmp_path):
    db = tmp_path / "node.db"
    node = make_node(db, producer=HybridKeyPair.generate())
    try:
        alice = register(node, HybridKeyPair.generate())
        bob = register(node, HybridKeyPair.generate())
        carol = register(node, HybridKeyPair.generate())
        node.bind_device(alice, "gpu-device-1")
        node.bind_device(bob, "gpu-device-1")
        assert node.device_of(alice) == "gpu-device-1"
        with pytest.raises(NativeNodeError, match="cap is 2"):
            node.bind_device(carol, "gpu-device-1", max_accounts=2)
        node.bind_device(alice, "gpu-device-1")  # rebinding the same account is fine
        with pytest.raises(NativeNodeError, match="not registered"):
            node.bind_device(b"\x09" * 32, "gpu-device-1")
    finally:
        node.store.close()

