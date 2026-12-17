"""Transfer security: double-spend, replay, expiry, wrong chain, bad sig, self-send."""

from __future__ import annotations

from decimal import Decimal

import pytest

from yuki import CHAIN_ID
from yuki.accounts import (
    AccountRegistry,
    BadNonce,
    ExpiredTransaction,
    InsufficientBalance,
    InvalidSignature,
    WrongChain,
    AccountError,
    TransferEnvelope,
)
from yuki.crypto import HybridSignature, Wallet

from .conftest import register_into


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def wallets():
    return Wallet.generate(account="alice"), Wallet.generate(account="bob")


@pytest.fixture()
def chain(wallets):
    alice, bob = wallets
    registry = AccountRegistry()
    addr_alice = register_into(registry, alice)
    addr_bob   = register_into(registry, bob)
    registry.mint(addr_alice, Decimal("50"))
    return registry, alice, bob, addr_alice, addr_bob


def _signed(registry, wallet, *, sender, recipient, amount, nonce,
            fee="0.000001", expiry=100_000, key_version=1, chain_id=CHAIN_ID):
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
    kp = wallet.key_pair(key_version)
    return envelope, kp.sign(envelope.signing_message(), ctx=envelope.signing_ctx())


# ---------------------------------------------------------------------------
# 1. same nonce reuse — second transfer with same nonce must be rejected
# ---------------------------------------------------------------------------

def test_same_nonce_rejected(chain):
    registry, alice, bob, addr_alice, addr_bob = chain
    env1, sig1 = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                         amount="1", nonce=0)
    registry.transfer(env1, sig1)

    # Different amount, same nonce — must fail
    env2, sig2 = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                         amount="2", nonce=0)
    with pytest.raises(BadNonce):
        registry.transfer(env2, sig2)


def test_replay_of_same_envelope_rejected(chain):
    registry, alice, bob, addr_alice, addr_bob = chain
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                       amount="1", nonce=0)
    registry.transfer(env, sig)
    with pytest.raises(BadNonce):
        registry.transfer(env, sig)


# ---------------------------------------------------------------------------
# 2. expired transfer — expiry_height < current height must be rejected
# ---------------------------------------------------------------------------

def test_expired_transfer_rejected(chain):
    registry, alice, bob, addr_alice, addr_bob = chain
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                       amount="1", nonce=0, expiry=5)
    with pytest.raises(ExpiredTransaction):
        registry.transfer(env, sig, height=6)


def test_exactly_at_expiry_is_rejected(chain):
    """expiry_height is the last *valid* height; height == expiry+1 must fail."""
    registry, alice, bob, addr_alice, addr_bob = chain
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                       amount="1", nonce=0, expiry=10)
    with pytest.raises(ExpiredTransaction):
        registry.transfer(env, sig, height=11)


# ---------------------------------------------------------------------------
# 3. wrong chain_id — must be rejected with WrongChain
# ---------------------------------------------------------------------------

def test_wrong_chain_id_rejected(chain):
    registry, alice, bob, addr_alice, addr_bob = chain
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                       amount="1", nonce=0, chain_id=0xDEAD0001)
    with pytest.raises(WrongChain):
        registry.transfer(env, sig)


# ---------------------------------------------------------------------------
# 4. insufficient balance
# ---------------------------------------------------------------------------

def test_insufficient_balance_rejected(chain):
    registry, alice, bob, addr_alice, addr_bob = chain
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                       amount="9999", nonce=0)
    with pytest.raises(InsufficientBalance):
        registry.transfer(env, sig)


def test_exactly_zero_balance_after_fee_rejected(chain):
    """amount + fee > balance must fail even if amount alone would fit."""
    registry, alice, bob, addr_alice, addr_bob = chain
    # alice has 50; amount=49, fee=2 → total=51 > 50
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                       amount="49", fee="2", nonce=0)
    with pytest.raises(InsufficientBalance):
        registry.transfer(env, sig)


# ---------------------------------------------------------------------------
# 5. invalid / tampered signature
# ---------------------------------------------------------------------------

def test_tampered_signature_rejected(chain):
    registry, alice, bob, addr_alice, addr_bob = chain
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                       amount="1", nonce=0)
    # flip one byte in ml_dsa component
    bad_mldsa = bytearray(sig.ml_dsa)
    bad_mldsa[0] ^= 0xFF
    bad_sig = HybridSignature(ed25519=sig.ed25519, ml_dsa=bytes(bad_mldsa))
    with pytest.raises(InvalidSignature):
        registry.transfer(env, bad_sig)


def test_wrong_key_signature_rejected(chain, wallets):
    """Signing with bob's key for alice's address must fail."""
    registry, alice, bob, addr_alice, addr_bob = chain
    env = TransferEnvelope(
        sender=addr_alice,
        recipient=addr_bob,
        amount=Decimal("1"),
        fee=Decimal("0.000001"),
        nonce=0,
        expiry_height=100_000,
        key_version=1,
        chain_id=CHAIN_ID,
    )
    # sign with bob's key — wrong for alice's registered public key
    bob_kp = bob.key_pair(1)
    wrong_sig = bob_kp.sign(env.signing_message(), ctx=env.signing_ctx())
    with pytest.raises(InvalidSignature):
        registry.transfer(env, wrong_sig)


def test_mutated_amount_breaks_signature(chain):
    registry, alice, bob, addr_alice, addr_bob = chain
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                       amount="1", nonce=0)
    forged = TransferEnvelope(
        sender=env.sender, recipient=env.recipient,
        amount=Decimal("99"), fee=env.fee, nonce=env.nonce,
        expiry_height=env.expiry_height, key_version=env.key_version,
        chain_id=env.chain_id,
    )
    with pytest.raises(InvalidSignature):
        registry.transfer(forged, sig)


# ---------------------------------------------------------------------------
# 6. self-transfer — this prototype explicitly disallows it
# ---------------------------------------------------------------------------

def test_self_transfer_rejected(chain):
    """The prototype raises AccountError for self-transfers."""
    registry, alice, _, addr_alice, _ = chain
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_alice,
                       amount="1", nonce=0)
    with pytest.raises(AccountError, match="self-transfer"):
        registry.transfer(env, sig)


# ---------------------------------------------------------------------------
# 7. nonce must advance sequentially
# ---------------------------------------------------------------------------

def test_nonce_must_be_sequential(chain):
    registry, alice, bob, addr_alice, addr_bob = chain
    # skip nonce 0, try nonce 1 first
    env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                       amount="1", nonce=1)
    with pytest.raises(BadNonce):
        registry.transfer(env, sig)


def test_valid_sequential_nonces_accepted(chain):
    registry, alice, bob, addr_alice, addr_bob = chain
    for nonce in range(3):
        env, sig = _signed(registry, alice, sender=addr_alice, recipient=addr_bob,
                           amount="1", nonce=nonce)
        registry.transfer(env, sig)
    assert registry.account(addr_alice).next_nonce == 3
