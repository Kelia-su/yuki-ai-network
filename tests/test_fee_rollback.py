"""Verify fee distribution accounting across rollback.

rollback_to(H) restores the state_json from block H, which was written AFTER
fee distribution — so the rolled-back state has fees_collected=0 and the
proposer's balance already includes the fee.  This is correct BTC-style
semantics: rollback to H means H's end-state stands; H+1 and above are gone.

These tests confirm:
1. Fee is distributed to the proposer in the same block as the transfer.
2. rollback_to(fee_block) keeps the fee (block H end-state is preserved).
3. rollback_to(before_fee_block) drops the transfer AND the fee distribution
   together (the pre-block state has fees_collected > 0 and original balances).
4. Supply invariant holds at every step.
"""
from __future__ import annotations

from decimal import Decimal

from yuki.accounts import TransferEnvelope, registration_message
from yuki import CHAIN_ID, SIGNATURE_SUITE, canonical
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode


def make_node(path, *, producer=None):
    pk = producer or HybridKeyPair.generate()
    return NativeNode(path, network="yuki-testnet", producer_key=pk)


def register(node, key_pair):
    msg = registration_message(
        key_pair.public_key,
        network=node.network,
        suite=SIGNATURE_SUITE,
        activation_height=node.status()["height"],
    )
    proof = key_pair.sign(msg, ctx=canonical.MLDSA_CTX_POP)
    return node.register(key_pair.public_key, proof)


def transfer(node, sender_key, sender, recipient, amount="1", fee="0.000001", nonce=0):
    env = TransferEnvelope(
        sender=sender,
        recipient=recipient,
        amount=Decimal(amount),
        fee=Decimal(fee),
        nonce=nonce,
        expiry_height=100_000,
        key_version=1,
        chain_id=CHAIN_ID,
    )
    sig = sender_key.sign(env.signing_message(), ctx=env.signing_ctx())
    return node.transfer(env, sig)


def test_fee_distributed_to_proposer_and_rollback_to_fee_block_preserves_it(tmp_path):
    """Rollback to the fee block keeps the fee (BTC-style: block H end-state stands)."""
    producer_key = HybridKeyPair.generate()
    node = make_node(tmp_path / "node.db", producer=producer_key)

    # Register accounts
    alice_key = HybridKeyPair.generate()
    alice = register(node, alice_key)
    producer_addr = address_commitment(producer_key.public_key, network=node.network)
    node.register(
        producer_key.public_key,
        producer_key.sign(
            registration_message(
                producer_key.public_key,
                network=node.network,
                suite=SIGNATURE_SUITE,
                activation_height=node.status()["height"],
            ),
            ctx=canonical.MLDSA_CTX_POP,
        ),
    )

    node.testnet_faucet(alice, Decimal("10"))
    # A third-party recipient so the proposer's balance delta is fee-only
    bob_key = HybridKeyPair.generate()
    bob = register(node, bob_key)
    # Produce genesis block so there's a previous block
    node.produce_block()

    # Height before the fee-bearing transfer block
    height_before = node.status()["height"]
    producer_balance_before = node.account(producer_addr).balance

    # Submit transfer (fee = 0.000001) to bob, not to the proposer
    transfer(node, alice_key, alice, bob, amount="1", fee="0.000001", nonce=0)
    fee_block = node.produce_block()
    fee_height = fee_block["height"]

    # Fee was distributed: proposer balance increased by 0.000001
    producer_balance_after = node.account(producer_addr).balance
    assert producer_balance_after == producer_balance_before + Decimal("0.000001"), (
        f"expected proposer to receive fee: {producer_balance_before} + 0.000001 "
        f"= {producer_balance_before + Decimal('0.000001')}, got {producer_balance_after}"
    )

    # fees_collected should be zero after distribution
    recon = node.reconcile()
    assert recon["reconciled"] is True, f"supply invariant broken: {recon}"

    # Rollback to the fee block itself — block H end-state stands.  A block
    # must exist above it for the rollback to have something to remove.
    node.produce_block()
    assert node.status()["height"] > fee_height
    node.rollback_to(fee_height)
    # State at fee_height has fees_collected=0 and proposer already received fee
    recon2 = node.reconcile()
    assert recon2["reconciled"] is True, f"post-rollback invariant broken: {recon2}"
    # Proposer still has the fee (block H end-state is preserved)
    assert node.account(producer_addr).balance == producer_balance_after


def test_rollback_before_fee_block_reverts_both_transfer_and_fee(tmp_path):
    """Rollback to before the transfer block drops both the transfer and the fee."""
    producer_key = HybridKeyPair.generate()
    node = make_node(tmp_path / "node.db", producer=producer_key)

    alice_key = HybridKeyPair.generate()
    alice = register(node, alice_key)
    producer_addr = address_commitment(producer_key.public_key, network=node.network)
    node.register(
        producer_key.public_key,
        producer_key.sign(
            registration_message(
                producer_key.public_key,
                network=node.network,
                suite=SIGNATURE_SUITE,
                activation_height=node.status()["height"],
            ),
            ctx=canonical.MLDSA_CTX_POP,
        ),
    )

    node.testnet_faucet(alice, Decimal("10"))
    # Produce a block to have something to roll back to
    node.produce_block()
    baseline_height = node.status()["height"]

    producer_balance_baseline = node.account(producer_addr).balance
    alice_balance_baseline = node.account(alice).balance

    # Submit and confirm a transfer with a fee
    transfer(node, alice_key, alice, producer_addr, amount="2", fee="0.000001", nonce=0)
    node.produce_block()

    # Confirm state changed
    assert node.account(alice).balance == alice_balance_baseline - Decimal("2.000001")
    assert node.reconcile()["reconciled"] is True

    # Rollback to before the transfer block
    node.rollback_to(baseline_height)

    # Both alice's debit and the fee credit are gone
    assert node.account(alice).balance == alice_balance_baseline, (
        f"alice balance not restored: got {node.account(alice).balance}"
    )
    assert node.account(producer_addr).balance == producer_balance_baseline, (
        f"producer balance not restored: got {node.account(producer_addr).balance}"
    )
    # Supply invariant must still hold
    assert node.reconcile()["reconciled"] is True


def test_supply_invariant_holds_through_multiple_fee_blocks(tmp_path):
    """fees_collected + balances == minted - burned across multiple fee-collecting blocks."""
    producer_key = HybridKeyPair.generate()
    node = make_node(tmp_path / "node.db", producer=producer_key)

    alice_key = HybridKeyPair.generate()
    alice = register(node, alice_key)
    producer_addr = address_commitment(producer_key.public_key, network=node.network)
    node.register(
        producer_key.public_key,
        producer_key.sign(
            registration_message(
                producer_key.public_key,
                network=node.network,
                suite=SIGNATURE_SUITE,
                activation_height=node.status()["height"],
            ),
            ctx=canonical.MLDSA_CTX_POP,
        ),
    )

    node.testnet_faucet(alice, Decimal("10"))
    node.produce_block()

    for i in range(3):
        transfer(node, alice_key, alice, producer_addr, amount="0.5", fee="0.000001", nonce=i)
        node.produce_block()
        assert node.reconcile()["reconciled"] is True, f"invariant broken after block {i+1}"

    # After 3 transfers: alice sent 3×0.500001; producer received 3×0.5 amount + 3×0.000001 fee
    assert node.account(alice).balance == Decimal("10") - 3 * Decimal("0.500001")
    assert node.account(producer_addr).balance == 3 * Decimal("0.500001")
    assert node.reconcile()["reconciled"] is True
