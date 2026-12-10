"""Executable ledger and chain tests for the native-consensus prototype."""
from __future__ import annotations

import hashlib

import pytest

from yuki.consensus.chain import Chain, ChainError, ChainParams, params_hash
from yuki.consensus.native_bridge import (
    audit_settlement_payloads_from_manifest,
    BridgeError,
    derive_work_id,
    settlement_payload_from_manifest,
    settlement_payloads_from_manifest,
)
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


def test_multiworker_manifest_bridges_and_executes_conserving_pools():
    authority = HybridKeyPair.generate()
    sender = digest("mw-authority")
    workers = [digest(f"mw-worker-{i}") for i in range(3)]
    treasury, audit, founder = (digest("mw-treasury"),
                                digest("mw-audit"),
                                digest("mw-founder"))
    manifest_digest = digest("mw-manifest-window-1")
    manifest = {
        "digest": manifest_digest,
        "entries": [
            {"work_unit_id": "wu-0", "account": workers[0], "amount": "5.25"},
            {"work_unit_id": "wu-1", "account": workers[1], "allocation": "3.5"},
            {"work_unit_id": "wu-2", "account": workers[2], "amount": "1.25"},
        ],
        "treasury": {"amount": "0.2"},
        "audit": "0.1",
        "surcharge": "0.05",
        "founder": {"amount": "0.01"},
    }
    payloads = settlement_payloads_from_manifest(
        manifest,
        treasury_account=treasury,
        audit_account=audit,
        founder_account=founder,
    )
    assert len(payloads) == 3
    # Same output when explicit worker_accounts mapping matches manifest entries.
    mapped = settlement_payloads_from_manifest(
        manifest,
        worker_accounts={f"wu-{i}": workers[i] for i in range(3)},
        treasury_account=treasury,
        audit_account=audit,
        founder_account=founder,
    )
    assert mapped == payloads

    work_ids = [pl["work_id"] for pl in payloads]
    assert len(set(work_ids)) == 3
    for i, pl in enumerate(payloads):
        assert pl["manifest_digest"] == manifest_digest
        assert pl["worker"] == workers[i]
        assert pl["work_id"] == derive_work_id(manifest_digest, f"wu-{i}", workers[i])
        assert len(pl["work_id"]) == 64 and pl["work_id"] == pl["work_id"].lower()

    assert [pl["work"] for pl in payloads] == [
        5_250_000_000_000,
        3_500_000_000_000,
        1_250_000_000_000,
    ]
    # Pool totals charged exactly once, in the first payload only.
    assert payloads[0]["treasury"] == 200_000_000_000
    assert payloads[0]["audit"] == 150_000_000_000
    assert payloads[0]["founder"] == 10_000_000_000
    for pl in payloads[1:]:
        assert pl["treasury"] == 0
        assert pl["audit"] == 0
        assert pl["founder"] == 0

    total = sum(
        pl[key]
        for pl in payloads
        for key in ("work", "treasury", "audit", "founder")
    )
    assert total == 10_360_000_000_000

    p = ChainParams(
        chain_id=7,
        validators=params().validators,
        settlement_authority=sender,
        treasury_account=treasury,
        audit_account=audit,
        founder_account=founder,
        settlement_cap=total,
    )
    chain = Chain.genesis(
        p, {sender: total}, account_keys={sender: authority.public_key},
        require_signatures=True,
    )
    signed_txs = []
    for nonce, pl in enumerate(payloads):
        unsigned = Transaction(
            tx_type="SETTLE", chain_id=7, nonce=nonce, sender=sender, payload=pl)
        signed_txs.append(Transaction(
            tx_type="SETTLE", chain_id=7, nonce=nonce, sender=sender, payload=pl,
            signature=authority.sign(
                unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex()))

    block = chain.build_block(tuple(signed_txs), timestamp=1,
                              proposer=p.validators[1])
    chain.apply_block(block)

    assert chain.ledger.balance(workers[0]) == 5_250_000_000_000
    assert chain.ledger.balance(workers[1]) == 3_500_000_000_000
    assert chain.ledger.balance(workers[2]) == 1_250_000_000_000
    assert chain.ledger.balance(treasury) == 200_000_000_000
    assert chain.ledger.balance(audit) == 150_000_000_000
    assert chain.ledger.balance(founder) == 10_000_000_000
    assert chain.ledger.balance(sender) == 0
    assert chain.ledger.settled_total == total
    assert chain.ledger.settled_works == set(work_ids)


def test_multiworker_manifest_rejects_duplicates_and_invalid_fields():
    w0, w1 = digest("rej-w0"), digest("rej-w1")
    treasury, audit, founder = (digest("rej-treasury"),
                                digest("rej-audit"),
                                digest("rej-founder"))
    pools = dict(treasury_account=treasury, audit_account=audit,
                 founder_account=founder)
    valid_digest = digest("rej-manifest")

    def base_manifest(entries, **extra):
        m = {
            "manifest_digest": valid_digest,
            "entries": entries,
            "treasury": "0.1",
            "audit": "0.1",
            "founder": "0.01",
        }
        m.update(extra)
        return m

    # Duplicate work_unit_id
    with pytest.raises(BridgeError):
        settlement_payloads_from_manifest(
            base_manifest([
                {"work_unit_id": "dup", "account": w0, "amount": "1"},
                {"work_unit_id": "dup", "account": w1, "amount": "2"},
            ]),
            **pools,
        )

    # A worker may have multiple work units in one window; work ids stay unique.
    repeated = settlement_payloads_from_manifest(
        base_manifest([
            {"work_unit_id": "wu-0", "account": w0, "amount": "1"},
            {"work_unit_id": "wu-1", "account": w0, "amount": "2"},
        ]),
        **pools,
    )
    assert len(repeated) == 2
    assert repeated[0]["worker"] == repeated[1]["worker"] == w0
    assert repeated[0]["work_id"] != repeated[1]["work_id"]

    # Zero, negative, sub-unit, non-decimal, and missing allocations
    for bad_amount in ("0", "-1", "0.0000000000001", "nan", "abc"):
        with pytest.raises(BridgeError):
            settlement_payloads_from_manifest(
                base_manifest([
                    {"work_unit_id": "wu-0", "account": w0, "amount": bad_amount},
                ]),
                **pools,
            )
    with pytest.raises(BridgeError):
        settlement_payloads_from_manifest(
            base_manifest([{"work_unit_id": "wu-0", "account": w0}]),
            **pools,
        )
    with pytest.raises(BridgeError):
        settlement_payloads_from_manifest(
            base_manifest([{
                "work_unit_id": "wu-0",
                "account": w0,
                "allocation": "1",
                "amount": "2",
            }]),
            **pools,
        )

    # Pools-only manifest (no positive worker entries)
    with pytest.raises(BridgeError):
        settlement_payloads_from_manifest(base_manifest([]), **pools)

    # Missing or invalid digest
    for bad_digest in (None, "", "a" * 63, "A" * 64, "g" * 64, "  " + "a" * 62):
        m = base_manifest([{"work_unit_id": "wu-0", "account": w0, "amount": "1"}])
        if bad_digest is None:
            del m["manifest_digest"]
        else:
            m["manifest_digest"] = bad_digest
        with pytest.raises(BridgeError):
            settlement_payloads_from_manifest(m, **pools)

    # Disagreement between digest and manifest_digest
    with pytest.raises(BridgeError):
        settlement_payloads_from_manifest(
            base_manifest(
                [{"work_unit_id": "wu-0", "account": w0, "amount": "1"}],
                digest=digest("other-manifest"),
            ),
            **pools,
        )

    # Invalid or missing entry account (not 64 lowercase hex)
    for bad_account in (None, "", "A" * 64, "b" * 63, "z" * 64):
        entry = {"work_unit_id": "wu-0", "amount": "1"}
        if bad_account is not None:
            entry["account"] = bad_account
        with pytest.raises(BridgeError):
            settlement_payloads_from_manifest(base_manifest([entry]), **pools)

    # worker_accounts mismatch and missing key
    with pytest.raises(BridgeError):
        settlement_payloads_from_manifest(
            base_manifest([{"work_unit_id": "wu-0", "account": w0, "amount": "1"}]),
            worker_accounts={"wu-0": w1},
            **pools,
        )
    with pytest.raises(BridgeError):
        settlement_payloads_from_manifest(
            base_manifest([{"work_unit_id": "wu-0", "account": w0, "amount": "1"}]),
            worker_accounts={},
            **pools,
        )

    # Worker account colliding with a pool account
    with pytest.raises(BridgeError):
        settlement_payloads_from_manifest(
            base_manifest([{"work_unit_id": "wu-0", "account": treasury, "amount": "1"}]),
            **pools,
        )

    # Missing or empty work_unit_id
    for bad_wu in (None, "", "   "):
        entry = {"account": w0, "amount": "1"}
        if bad_wu is not None:
            entry["work_unit_id"] = bad_wu
        with pytest.raises(BridgeError):
            settlement_payloads_from_manifest(base_manifest([entry]), **pools)

    # Negative pool amount
    with pytest.raises(BridgeError):
        settlement_payloads_from_manifest(
            base_manifest(
                [{"work_unit_id": "wu-0", "account": w0, "amount": "1"}],
                treasury="-0.1",
            ),
            **pools,
        )

    # Single-worker wrapper rejects multi-worker manifests and mismatched worker
    with pytest.raises(BridgeError):
        settlement_payload_from_manifest(
            base_manifest([
                {"work_unit_id": "wu-0", "account": w0, "amount": "1"},
                {"work_unit_id": "wu-1", "account": w1, "amount": "2"},
            ]),
            worker=w0,
            **pools,
        )
    with pytest.raises(BridgeError):
        settlement_payload_from_manifest(
            base_manifest([{"work_unit_id": "wu-0", "account": w0, "amount": "1"}]),
            worker=w1,
            **pools,
        )


def test_multi_auditor_manifest_splits_audit_pool_and_executes():
    authority = HybridKeyPair.generate()
    sender = digest("audit-authority")
    worker = digest("audit-worker")
    treasury, audit_pool, founder = (digest("audit-treasury"),
                                     digest("audit-pool"),
                                     digest("audit-founder"))
    auditors = (digest("auditor-1"), digest("auditor-2"))
    manifest = {
        "manifest_digest": "d" * 64,
        "entries": [{"work_unit_id": "wu-audit", "account": worker,
                     "amount": "5"}],
        "treasury": "0.2",
        "audit": "0.1",
        "surcharge": "0.05",
        "founder": "0.01",
    }
    worker_payload = settlement_payloads_from_manifest(
        manifest, treasury_account=treasury, audit_account=audit_pool,
        founder_account=founder, include_audit_pool=False)[0]
    audit_payloads = audit_settlement_payloads_from_manifest(
        manifest, {auditors[0]: "0.1", auditors[1]: "0.05"})
    assert worker_payload["audit"] == 0
    assert [p["amount"] for p in audit_payloads] == [100_000_000_000,
                                                     50_000_000_000]
    total = (worker_payload["work"] + worker_payload["treasury"]
             + worker_payload["founder"]
             + sum(p["amount"] for p in audit_payloads))
    p = ChainParams(
        chain_id=7, validators=params().validators,
        settlement_authority=sender, treasury_account=treasury,
        audit_account=audit_pool, founder_account=founder,
        settlement_cap=total, auditor_accounts=auditors,
    )
    chain = Chain.genesis(p, {sender: total},
                          account_keys={sender: authority.public_key},
                          require_signatures=True)
    txs = []
    for nonce, payload in enumerate([worker_payload, *audit_payloads]):
        unsigned = Transaction(
            tx_type="SETTLE" if payload is worker_payload else "AUDIT_SETTLE",
            chain_id=7, nonce=nonce, sender=sender, payload=payload)
        txs.append(Transaction(
            tx_type=unsigned.tx_type, chain_id=7, nonce=nonce, sender=sender,
            payload=payload,
            signature=authority.sign(unsigned.signing_digest(),
                                     ctx=TX_CTX).to_bytes().hex()))
    chain.apply_block(chain.build_block(tuple(txs), timestamp=1,
                                        proposer=p.validators[1]))
    assert chain.ledger.balance(worker) == 5_000_000_000_000
    assert chain.ledger.balance(treasury) == 200_000_000_000
    assert chain.ledger.balance(founder) == 10_000_000_000
    assert chain.ledger.balance(auditors[0]) == 100_000_000_000
    assert chain.ledger.balance(auditors[1]) == 50_000_000_000
    assert chain.ledger.settled_total == total
    assert chain.ledger.settled_audits == {
        pl["audit_id"] for pl in audit_payloads}

    with pytest.raises(BridgeError):
        audit_settlement_payloads_from_manifest(
            manifest, {auditors[0]: "0.1"})


def test_params_hash_commits_settlement_cap_and_auditors():
    base = params()
    settlement = dict(
        settlement_authority=digest("ph-authority"),
        treasury_account=digest("ph-treasury"),
        audit_account=digest("ph-audit"),
        founder_account=digest("ph-founder"),
        settlement_cap=1000,
        auditor_accounts=(digest("ph-auditor-1"),),
    )
    p1 = ChainParams(chain_id=7, validators=base.validators, **settlement)
    p2 = ChainParams(chain_id=7, validators=base.validators,
                     **{**settlement, "settlement_cap": 2000})
    p3 = ChainParams(chain_id=7, validators=base.validators,
                     **{**settlement,
                        "auditor_accounts": (digest("ph-auditor-2"),)})
    assert p1.params_hash != p2.params_hash
    assert p1.params_hash != p3.params_hash


def test_settle_and_audit_settle_cannot_double_pay_one_manifest():
    authority, worker = digest("mode-authority"), digest("mode-worker")
    treasury, audit_pool, founder = (digest("mode-treasury"),
                                     digest("mode-audit"),
                                     digest("mode-founder"))
    auditor = digest("mode-auditor")
    manifest = "e" * 64
    base = dict(require_signatures=False, settlement_cap=10000)

    ledger = Ledger(**base)
    ledger.credit(authority, 10000)
    settle = Transaction(
        tx_type="SETTLE", chain_id=7, nonce=0, sender=authority,
        payload={"work_id": "f" * 64, "manifest_digest": manifest,
                 "worker": worker, "work": 1000,
                 "treasury_account": treasury, "treasury": 0,
                 "audit_account": audit_pool, "audit": 100,
                 "founder_account": founder, "founder": 0})
    ledger.apply(settle)
    audit = Transaction(
        tx_type="AUDIT_SETTLE", chain_id=7, nonce=1, sender=authority,
        payload={"manifest_digest": manifest, "audit_id": "1" * 64,
                 "auditor": auditor, "amount": 100})
    with pytest.raises(LedgerError):
        ledger.apply(audit)
    assert ledger.balance(authority) == 8900
    assert ledger.balance(audit_pool) == 100

    reverse = Ledger(**base)
    reverse.credit(authority, 10000)
    reverse.apply(Transaction(
        tx_type="AUDIT_SETTLE", chain_id=7, nonce=0, sender=authority,
        payload={"manifest_digest": manifest, "audit_id": "2" * 64,
                 "auditor": auditor, "amount": 100}))
    with pytest.raises(LedgerError):
        reverse.apply(Transaction(
            tx_type="SETTLE", chain_id=7, nonce=1, sender=authority,
            payload={"work_id": "a" * 64, "manifest_digest": manifest,
                     "worker": worker, "work": 1000,
                     "treasury_account": treasury, "treasury": 0,
                     "audit_account": audit_pool, "audit": 100,
                     "founder_account": founder, "founder": 0}))
