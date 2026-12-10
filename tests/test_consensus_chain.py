"""Executable ledger and chain tests for the native-consensus prototype."""
from __future__ import annotations

import hashlib

import pytest

from yuki.consensus.chain import Chain, ChainError, ChainParams, params_hash
from yuki.consensus.native_bridge import settlement_payload_from_manifest
from yuki.consensus.ledger import Ledger, LedgerError
from yuki.consensus.types import Block, Transaction
from yuki.consensus.signing import TX_CTX
from yuki.crypto.hybrid import HybridKeyPair


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def tx(chain_id: int, sender: str, to: str, amount: int, nonce: int = 0,
       signature: str = "") -> Transaction:
    return Transaction(
        tx_type="TRANSFER", chain_id=chain_id, nonce=nonce, sender=sender,
        payload={"to": to, "amount": amount}, signature=signature)


def params() -> ChainParams:
    return ChainParams(chain_id=7, validators=tuple(digest(f"val{i}") for i in range(4)))


def test_ledger_transfer_and_nonce_rules():
    alice, bob = digest("alice"), digest("bob")
    ledger = Ledger()
    ledger.credit(alice, 100)
    before = ledger.root_hex()
    ledger.apply(tx(7, alice, bob, 25))
    assert ledger.balance(alice) == 75
    assert ledger.balance(bob) == 25
    assert ledger.nonce(alice) == 1
    assert ledger.root_hex() != before
    with pytest.raises(LedgerError):
        ledger.apply(tx(7, alice, bob, 25))  # stale nonce
    with pytest.raises(LedgerError):
        ledger.apply(tx(7, alice, bob, 100, nonce=1))  # insufficient
    with pytest.raises(LedgerError):
        ledger.apply(tx(7, alice, alice, 1, nonce=1))  # self transfer
    assert ledger.balance(alice) == 75


def test_ledger_root_is_deterministic_and_source_independent():
    alice, bob = digest("alice"), digest("bob")
    one = Ledger()
    one.credit(alice, 10)
    one.credit(bob, 20)
    two = Ledger()
    two.credit(bob, 20)
    two.credit(alice, 10)
    assert one.root_hex() == two.root_hex()
    assert one.root_hex() != Ledger().root_hex()


def test_genesis_and_block_application_are_deterministic():
    alice, bob = digest("alice"), digest("bob")
    chain = Chain.genesis(params(), {alice: 100}, require_signatures=False)
    block = chain.produce_block(
        (tx(7, alice, bob, 25),), timestamp=1, proposer=params().validators[0])
    assert block.header.height == 1
    assert chain.ledger.balance(bob) == 25
    other = Chain.genesis(params(), {alice: 100}, require_signatures=False)
    other.apply_block(block)
    assert other.head.header.hash_hex() == chain.head.header.hash_hex()
    assert other.ledger.root_hex() == chain.ledger.root_hex()


def test_chain_rejects_wrong_previous_hash_and_timestamp():
    alice = digest("alice")
    chain = Chain.genesis(params(), {alice: 100}, require_signatures=False)
    chain.produce_block(
        (tx(7, alice, digest("bob"), 1),), timestamp=1,
        proposer=params().validators[0])
    with pytest.raises(ChainError):
        chain.produce_block((), timestamp=1, proposer=params().validators[0])
    with pytest.raises(ChainError):
        chain.produce_block((), timestamp=2, proposer=digest("not-validator"))
    # A block from another genesis cannot be applied.
    other = Chain.genesis(params(), {alice: 100}, require_signatures=False)
    foreign = other.produce_block((), timestamp=1,
                                  proposer=params().validators[0])
    with pytest.raises(ChainError):
        chain.apply_block(foreign)


def test_chain_rejects_transaction_from_other_chain():
    alice = digest("alice")
    chain = Chain.genesis(params(), {alice: 100}, require_signatures=False)
    with pytest.raises(ChainError):
        chain.produce_block(
            (tx(8, alice, digest("bob"), 1),), timestamp=1,
            proposer=params().validators[0])


def test_chain_rejects_non_validator_proposer_and_wrong_version():
    alice = digest("alice")
    p = params()
    chain = Chain.genesis(p, {alice: 100}, require_signatures=False)
    block = chain.build_block((), timestamp=1, proposer=p.validators[1])
    from dataclasses import replace
    bad_proposer = Block(
        replace(block.header, proposer=digest("attacker")), block.transactions)
    with pytest.raises(ChainError):
        chain.validate_block(bad_proposer)
    bad_version = Block(
        replace(block.header, version=99), block.transactions)
    with pytest.raises(ChainError):
        chain.validate_block(bad_version)


def test_native_manifest_bridges_to_executable_settlement():
    authority = HybridKeyPair.generate()
    sender = digest("bridge-authority")
    worker, treasury, audit, founder = (digest("bridge-worker"),
                                        digest("bridge-treasury"),
                                        digest("bridge-audit"),
                                        digest("bridge-founder"))
    manifest = {
        "manifest_digest": "a" * 64,
        "entries": [{"allocation": "9.4"}],
        "treasury": "0.1",
        "audit": "0.1",
        "founder": "0.01",
    }
    payload = settlement_payload_from_manifest(
        manifest, worker=worker, treasury_account=treasury,
        audit_account=audit, founder_account=founder)
    assert payload["work"] == 9_400_000_000_000
    assert payload["treasury"] == 100_000_000_000
    assert payload["audit"] == 100_000_000_000
    assert payload["founder"] == 10_000_000_000
    total = sum(payload[key] for key in ("work", "treasury", "audit", "founder"))
    p = ChainParams(chain_id=7, validators=params().validators,
                    settlement_authority=sender, treasury_account=treasury,
                    audit_account=audit, founder_account=founder,
                    settlement_cap=total)
    chain = Chain.genesis(
        p, {sender: total}, account_keys={sender: authority.public_key},
        require_signatures=True)
    unsigned = Transaction(tx_type="SETTLE", chain_id=7, nonce=0,
                           sender=sender, payload=payload)
    signed = Transaction(
        tx_type="SETTLE", chain_id=7, nonce=0, sender=sender, payload=payload,
        signature=authority.sign(
            unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    chain.apply_block(chain.build_block((signed,), timestamp=1,
                                        proposer=p.validators[1]))
    assert chain.ledger.balance(worker) == 9_400_000_000_000
    assert chain.ledger.balance(treasury) == 100_000_000_000
    assert chain.ledger.balance(audit) == 100_000_000_000
    assert chain.ledger.balance(founder) == 10_000_000_000
    assert chain.ledger.balance(sender) == 0


def test_chain_executes_work_treasury_audit_founder_settlement():
    authority = HybridKeyPair.generate()
    sender = digest("settlement-authority")
    worker, treasury, audit, founder = (digest("worker"), digest("treasury"),
                                        digest("audit"), digest("founder"))
    p = ChainParams(chain_id=7, validators=params().validators,
                    settlement_authority=sender, treasury_account=treasury,
                    audit_account=audit, founder_account=founder,
                    settlement_cap=10000)
    chain = Chain.genesis(
        p, {sender: 10000}, account_keys={sender: authority.public_key},
        require_signatures=True)
    payload = {"work_id": "a" * 64, "manifest_digest": "a" * 64,
               "worker": worker, "work": 9800,
               "treasury_account": treasury, "treasury": 100,
               "audit_account": audit, "audit": 90,
               "founder_account": founder, "founder": 10}
    unsigned = Transaction(tx_type="SETTLE", chain_id=7, nonce=0,
                           sender=sender, payload=payload)
    signed = Transaction(tx_type="SETTLE", chain_id=7, nonce=0,
                         sender=sender, payload=payload,
                         signature=authority.sign(
                             unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    block = chain.build_block((signed,), timestamp=1,
                              proposer=p.validators[1])
    chain.apply_block(block)
    assert chain.ledger.balance(worker) == 9800
    assert chain.ledger.balance(treasury) == 100
    assert chain.ledger.balance(audit) == 90
    assert chain.ledger.balance(founder) == 10
    assert chain.ledger.balance(sender) == 0


def test_settle_requires_canonical_authority_and_accounts():
    authority = HybridKeyPair.generate()
    sender = digest("settlement-authority")
    worker, treasury, audit, founder = (digest("worker"), digest("treasury"),
                                        digest("audit"), digest("founder"))
    p = ChainParams(chain_id=7, validators=params().validators,
                    settlement_authority=sender, treasury_account=treasury,
                    audit_account=audit, founder_account=founder,
                    settlement_cap=10000)
    chain = Chain.genesis(p, {sender: 10000}, account_keys={sender: authority.public_key},
                          require_signatures=True)
    payload = {"work_id": "b" * 64, "manifest_digest": "b" * 64,
               "worker": worker, "work": 9800,
               "treasury_account": digest("other-treasury"), "treasury": 100,
               "audit_account": audit, "audit": 90,
               "founder_account": founder, "founder": 10}
    unsigned = Transaction(tx_type="SETTLE", chain_id=7, nonce=0,
                           sender=sender, payload=payload)
    signed = Transaction(tx_type="SETTLE", chain_id=7, nonce=0, sender=sender,
                         payload=payload, signature=authority.sign(
                             unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    with pytest.raises(ChainError):
        chain.build_block((signed,), timestamp=1, proposer=p.validators[1])


def test_chain_requires_and_verifies_transaction_signatures():
    alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
    alice, bob = digest("alice"), digest("bob")
    p = params()
    chain = Chain.genesis(
        p, {alice: 100}, account_keys={alice: alice_key.public_key},
        require_signatures=True)
    unsigned = tx(7, alice, bob, 10)
    with pytest.raises(ChainError):
        chain.build_block((unsigned,), timestamp=1, proposer=p.validators[1])
    signed = Transaction(
        tx_type="TRANSFER", chain_id=7, nonce=0, sender=alice,
        payload={"to": bob, "amount": 10},
        signature=alice_key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    block = chain.build_block((signed,), timestamp=1,
                              proposer=p.validators[1])
    chain.apply_block(block)
    assert chain.ledger.balance(bob) == 10
    forged = Transaction(
        tx_type="TRANSFER", chain_id=7, nonce=1, sender=alice,
        payload={"to": bob, "amount": 1},
        signature=bob_key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    with pytest.raises(ChainError):
        chain.build_block((forged,), timestamp=2, proposer=p.validators[2])


def test_chain_params_include_model_root_and_validators():
    p = params()
    assert params_hash(p.chain_id, p.validators, p.model_root) == p.params_hash
    other = ChainParams(chain_id=7, validators=p.validators,
                        model_root=digest("model"))
    assert other.params_hash != p.params_hash
    with pytest.raises(ChainError):
        ChainParams(chain_id=7, validators=(p.validators[0], p.validators[0]))
