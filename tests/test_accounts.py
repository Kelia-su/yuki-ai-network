"""Native accounts: registration, transfers, replay rejection and rotation."""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki import CHAIN_ID, canonical, units
from yuki.accounts import (
    AccountRegistry,
    BadNonce,
    DuplicateAccount,
    ExpiredTransaction,
    InsufficientBalance,
    InvalidProofOfPossession,
    InvalidSignature,
    RotationEnvelope,
    StaleKeyVersion,
    TransferEnvelope,
    WrongChain,
    registration_message,
    rotation_possession_message,
)
from yuki.crypto import HybridSignature, Wallet

from .conftest import register_into


@pytest.fixture(scope="module")
def wallets() -> tuple[Wallet, Wallet]:
    return Wallet.generate(account="alice"), Wallet.generate(account="bob")


@pytest.fixture()
def chain(wallets):
    alice, bob = wallets
    registry = AccountRegistry()
    addr_alice = register_into(registry, alice)
    addr_bob = register_into(registry, bob)
    registry.mint(addr_alice, Decimal("100"))
    return registry, alice, bob, addr_alice, addr_bob


def signed(registry, wallet, *, sender, recipient, amount, fee, nonce, expiry=100, key_version=1, chain_id=CHAIN_ID):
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
    key_pair = wallet.key_pair(key_version)
    return envelope, key_pair.sign(envelope.signing_message(), ctx=envelope.signing_ctx())


def test_registration_is_unique(chain, wallets):
    registry, alice, *_ = chain
    key_pair = alice.key_pair(1)
    message = registration_message(
        key_pair.public_key,
        network=registry.network,
        suite=registry.suite,
        activation_height=registry.height,
    )
    with pytest.raises(DuplicateAccount):
        registry.register(
            key_pair.public_key, key_pair.sign(message, ctx=canonical.MLDSA_CTX_POP)
        )


def test_registration_requires_proof_of_possession(wallets):
    registry = AccountRegistry()
    alice, _ = wallets
    key_pair = alice.key_pair(1)
    # Signed over the wrong domain: a transfer signature is not a PoP.
    bad = key_pair.sign(b"anything", ctx=canonical.MLDSA_CTX_TX)
    with pytest.raises(InvalidProofOfPossession):
        registry.register(key_pair.public_key, bad)


def test_transfer_moves_funds_and_collects_fee(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="10", fee="0.5", nonce=0,
    )
    receipt = registry.transfer(envelope, signature)
    assert receipt.amount == Decimal("10")
    assert registry.account(addr_alice).balance == Decimal("89.5")
    assert registry.account(addr_bob).balance == Decimal("10")
    assert registry.account(addr_alice).next_nonce == 1
    assert registry.fees_collected == Decimal("0.5")
    registry.check_supply()


def test_envelope_is_exactly_107_bytes(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, _ = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1", fee="0.000001", nonce=0,
    )
    raw = envelope.to_bytes()
    assert len(raw) == 107
    assert TransferEnvelope.from_bytes(raw) == envelope
    # Non-canonical input: trailing bytes must be rejected, not ignored.
    with pytest.raises(canonical.CanonicalError):
        TransferEnvelope.from_bytes(raw + b"\x00")


def test_replayed_nonce_is_rejected(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1", fee="0.000001", nonce=0,
    )
    registry.transfer(envelope, signature)
    with pytest.raises(BadNonce):
        registry.transfer(envelope, signature)


def test_mutated_amount_breaks_the_signature(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1", fee="0.000001", nonce=0,
    )
    forged = TransferEnvelope(
        sender=envelope.sender, recipient=envelope.recipient,
        amount=Decimal("99"), fee=envelope.fee, nonce=envelope.nonce,
        expiry_height=envelope.expiry_height, key_version=envelope.key_version,
    )
    with pytest.raises(InvalidSignature):
        registry.transfer(forged, signature)


def test_missing_mldsa_signature_is_not_a_fallback(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1", fee="0.000001", nonce=0,
    )
    only_ed25519 = HybridSignature(ed25519=signature.ed25519, ml_dsa=b"\x00" * 2420)
    with pytest.raises(InvalidSignature):
        registry.transfer(envelope, only_ed25519)


def test_cross_network_replay_is_rejected(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1", fee="0.000001", nonce=0, chain_id=0xDEAD0001,
    )
    with pytest.raises(WrongChain):
        registry.transfer(envelope, signature)


def test_expired_transaction_is_rejected(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1", fee="0.000001", nonce=0, expiry=5,
    )
    with pytest.raises(ExpiredTransaction):
        registry.transfer(envelope, signature, height=6)


def test_insufficient_balance(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1000", fee="0.000001", nonce=0,
    )
    with pytest.raises(InsufficientBalance):
        registry.transfer(envelope, signature)


def test_rotation_keeps_the_identifier_and_retires_the_old_key(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    old_pair = alice.key_pair(1)
    new_pair = alice.key_pair(2)
    rotation = RotationEnvelope(
        sender=addr_alice,
        new_public_key=new_pair.public_key,
        old_key_version=1,
        new_key_version=2,
        activation_height=10,
        nonce=0,
        expiry_height=100,
    )
    authorization = old_pair.sign(rotation.signing_message(), ctx=rotation.signing_ctx())
    possession = new_pair.sign(
        rotation_possession_message(
            addr_alice,
            new_pair.public_key,
            network=registry.network,
            new_key_version=2,
            activation_height=10,
        ),
        ctx=canonical.MLDSA_CTX_ROTATION,
    )
    registry.rotate(rotation, authorization, possession)
    assert registry.account(addr_alice).pending_rotation.new_key_version == 2

    registry.advance_to(10)
    account = registry.account(addr_alice)
    assert account.key_version == 2
    assert [record.key_version for record in account.key_history] == [1, 2]
    assert account.key_history[0].retired_at == 10

    stale_envelope, stale_signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1", fee="0.000001", nonce=1, key_version=1,
    )
    with pytest.raises(StaleKeyVersion):
        registry.transfer(stale_envelope, stale_signature)

    fresh_envelope, fresh_signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1", fee="0.000001", nonce=1, key_version=2,
    )
    registry.transfer(fresh_envelope, fresh_signature)
    assert registry.account(addr_alice).next_nonce == 2
    registry.check_supply()


def test_rotation_requires_new_key_possession(chain):
    registry, alice, _, addr_alice, _addr_bob = chain
    old_pair = alice.key_pair(1)
    impostor = Wallet.generate(account="mallory").key_pair(1)
    rotation = RotationEnvelope(
        sender=addr_alice,
        new_public_key=impostor.public_key,
        old_key_version=1,
        new_key_version=2,
        activation_height=10,
        nonce=0,
        expiry_height=100,
    )
    authorization = old_pair.sign(rotation.signing_message(), ctx=rotation.signing_ctx())
    wrong_proof = old_pair.sign(b"nope", ctx=canonical.MLDSA_CTX_ROTATION)
    with pytest.raises(InvalidProofOfPossession):
        registry.rotate(rotation, authorization, wrong_proof)


def test_revoked_account_cannot_transact(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="1", fee="0.000001", nonce=0,
    )
    registry.revoke(addr_alice)
    with pytest.raises(Exception) as excinfo:
        registry.transfer(envelope, signature)
    assert "revoked" in str(excinfo.value).lower()


def test_supply_reconciliation(chain):
    registry, alice, _, addr_alice, addr_bob = chain
    envelope, signature = signed(
        registry, alice, sender=addr_alice, recipient=addr_bob,
        amount="10", fee="0.25", nonce=0,
    )
    registry.transfer(envelope, signature)
    registry.check_supply()
    assert registry.supply() + registry.fees_collected == registry.minted - registry.burned
    assert units.format_amount(registry.minted) == "100.000000000000"


def test_locked_bonds_are_not_double_counted_in_supply(chain):
    registry, _, _, addr_alice, _ = chain
    registry.set_locked({addr_alice: Decimal("20")})
    assert registry.locked_total() == Decimal("20")
    assert registry.supply() == Decimal("100")
    registry.check_supply()
