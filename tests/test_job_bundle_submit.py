"""Submit signed job bundles into native consensus.

Covers the VPS-side hop in :mod:`yuki.job_bundle_submit`: build and sign a
``NATIVE_JOB_BUNDLE`` transaction, place it in a ``ConsensusNode`` mempool or
apply it directly through a ``Chain``, drive one block, and verify ledger state
(bundle digest, signer account, ledger root, nonce) plus tamper / wrong-signer /
duplicate / missing-registration / bad-nonce rejection.

A driven block is a local ledger state transition.  These tests do not claim BFT
finality: with four validators a single node has no peers and therefore cannot
collect a 2/3 precommit quorum.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib

import pytest

from yuki import SIGNATURE_SUITE
from yuki.consensus.chain import Chain, ChainError, ChainParams
from yuki.consensus.native_bridge import (
    native_register_address,
    native_register_payload,
)
from yuki.consensus.node import ConsensusNode, NodeError
from yuki.consensus.signing import TX_CTX, verify_signature
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair
from yuki.job_bundle import bundle_digest, sign_bundle
from yuki.job_bundle_submit import (
    BundleSubmitError,
    build_signed_bundle_transaction,
    submit_signed_bundle,
)

CHAIN_ID = 7
NETWORK = "yuki-testnet"
DATASET_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt")


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def make_job(index: int) -> dict:
    return {
        "job_id": digest(f"submit-job-{index}"),
        "source_url": DATASET_URL,
        "byte_start": index * 131072,
        "byte_length": 131072,
        "slice_sha256": digest(f"submit-slice-{index}"),
        "config": {
            "context": 64, "n_layer": 1, "n_head": 2, "d_model": 64,
            "d_ff": 128, "batch": 4, "eval_batch": 4,
            "lr": "0.01", "weight_decay": "0.0", "seed": 20261212,
            "precision": "float32",
        },
        "baseline": {
            "baseline_file_sha256": digest(f"submit-baseline-{index}"),
            "baseline_weights_digest": digest(f"submit-baseline-weights-{index}"),
        },
        "steps": 2,
        "baseline_steps": 2,
    }


def make_bundle(count: int = 2) -> dict:
    return {
        "bundle_id": digest("submit-bundle-id"),
        "jobs": [make_job(index) for index in range(count)],
        "expires_height": 999999,
    }


def address_of(key: HybridKeyPair) -> str:
    return native_register_address(
        key.public_key, network=NETWORK, suite=SIGNATURE_SUITE)


def register_transaction(key: HybridKeyPair, address: str) -> Transaction:
    payload = native_register_payload(
        key.public_key, network=NETWORK, suite=SIGNATURE_SUITE)
    unsigned = Transaction(
        tx_type="NATIVE_REGISTER", chain_id=CHAIN_ID, nonce=0,
        sender=address, payload=payload)
    return Transaction(
        tx_type="NATIVE_REGISTER", chain_id=CHAIN_ID, nonce=0,
        sender=address, payload=payload,
        signature=key.sign(
            unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def make_chain(key: HybridKeyPair, *, registered: bool = True):
    """Genesis a 4-validator chain, minting the signer at height 1 if asked."""
    validators = tuple(digest(f"submit-val-{index}") for index in range(4))
    chain = Chain.genesis(
        ChainParams(chain_id=CHAIN_ID, validators=validators), {},
        require_signatures=True)
    address = address_of(key)
    if registered:
        chain.produce_block(
            (register_transaction(key, address),),
            timestamp=1, proposer=validators[1])
    return chain, address, validators


def submit(target, envelope, key, address, *, nonce: int = 1,
           drive_block: bool = True):
    return asyncio.run(submit_signed_bundle(
        target, envelope, signer_key=key, signer_address=address,
        chain_id=CHAIN_ID, nonce=nonce, drive_block=drive_block))


def test_node_mempool_receives_signed_transaction():
    key = HybridKeyPair.generate()
    chain, address, _ = make_chain(key)
    node = ConsensusNode(chain, 1, port=0, tls_required=False)
    envelope = sign_bundle(make_bundle(2), key)
    expected = build_signed_bundle_transaction(
        envelope, signer_key=key, signer_address=address,
        chain_id=CHAIN_ID, nonce=1)

    result = submit(node, envelope, key, address, drive_block=False)

    assert result["mode"] == "node"
    assert result["mempool_contains"] is True
    assert result["txid"] == expected.digest_hex()
    assert result["bundle_digest"] == bundle_digest(envelope["bundle"])
    assert result["block_height"] is None
    assert result["ledger_root"] == chain.ledger.root_hex()
    assert [tx.digest() for tx in node.mempool] == [expected.digest()]
    in_mempool = node.mempool[0]
    assert in_mempool.tx_type == "NATIVE_JOB_BUNDLE"
    assert in_mempool.payload["bundle_digest"] == result["bundle_digest"]
    assert verify_signature(
        key.public_key, in_mempool.signing_digest(), in_mempool.signature,
        ctx=TX_CTX)
    # Nothing is applied to ledger state until a block is produced.
    assert chain.head.header.height == 1
    assert chain.ledger.native_job_bundles == {}
    assert chain.ledger.nonce(address) == 1
    with pytest.raises(NodeError):
        node.submit_transaction(expected)


def test_node_block_production_applies_bundle_and_ledger_has_it():
    key = HybridKeyPair.generate()
    chain, address, _ = make_chain(key)
    node = ConsensusNode(chain, 1, port=0, tls_required=False)
    envelope = sign_bundle(make_bundle(2), key)
    pre_root = chain.ledger.root_hex()

    result = submit(node, envelope, key, address)

    assert result["mode"] == "node"
    assert result["block_height"] == 2
    assert result["ledger_root"] != pre_root
    assert result["ledger_root"] == chain.ledger.root_hex()
    block = chain.block_by_height(result["block_height"])
    assert [tx.digest_hex() for tx in block.transactions] == [result["txid"]]
    record = chain.ledger.native_job_bundles[result["bundle_digest"]]
    assert record["signer"] == address
    assert list(record["jobs"]) == sorted(
        job["job_id"] for job in envelope["bundle"]["jobs"])
    assert chain.ledger.nonce(address) == 2
    assert node.mempool == []


def test_chain_target_produces_block_and_registers_bundle():
    key = HybridKeyPair.generate()
    chain, address, _ = make_chain(key)
    envelope = sign_bundle(make_bundle(1), key)
    pre_root = chain.ledger.root_hex()

    result = submit(chain, envelope, key, address)

    assert result["mode"] == "chain"
    assert result["block_height"] == 2
    assert result["ledger_root"] != pre_root
    block = chain.block_by_height(2)
    assert [tx.digest_hex() for tx in block.transactions] == [result["txid"]]
    record = chain.ledger.native_job_bundles[result["bundle_digest"]]
    assert record["signer"] == address
    assert chain.ledger.nonce(address) == 2


def test_tampered_bundle_is_rejected():
    key = HybridKeyPair.generate()
    chain, address, _ = make_chain(key)
    envelope = sign_bundle(make_bundle(2), key)
    tampered = copy.deepcopy(envelope)
    tampered["bundle"]["jobs"][0]["byte_start"] += 1
    pre_root = chain.ledger.root_hex()

    with pytest.raises(ChainError):
        submit(chain, tampered, key, address)

    assert chain.ledger.native_job_bundles == {}
    assert chain.ledger.nonce(address) == 1
    assert chain.ledger.root_hex() == pre_root
    assert chain.head.header.height == 1


def test_node_rejects_tampered_bundle_and_rolls_back_mempool():
    key = HybridKeyPair.generate()
    chain, address, _ = make_chain(key)
    node = ConsensusNode(chain, 1, port=0, tls_required=False)
    envelope = sign_bundle(make_bundle(2), key)
    tampered = copy.deepcopy(envelope)
    tampered["bundle"]["jobs"][1]["byte_length"] = 1

    with pytest.raises(ChainError):
        submit(node, tampered, key, address)

    assert node.mempool == []
    assert chain.ledger.native_job_bundles == {}
    assert chain.head.header.height == 1


def test_wrong_signer_key_is_rejected():
    key = HybridKeyPair.generate()
    chain, address, _ = make_chain(key)
    outsider = HybridKeyPair.generate()
    envelope = sign_bundle(make_bundle(1), key)

    with pytest.raises(BundleSubmitError) as excinfo:
        submit(chain, envelope, outsider, address_of(outsider))

    assert "signer_key" in str(excinfo.value)
    assert chain.ledger.native_job_bundles == {}
    assert chain.head.header.height == 1


def test_duplicate_replay_is_rejected():
    key = HybridKeyPair.generate()
    chain, address, _ = make_chain(key)
    envelope = sign_bundle(make_bundle(2), key)
    first = submit(chain, envelope, key, address)
    post_root = chain.ledger.root_hex()

    # Identical replay: the stale nonce is rejected before a block is attempted.
    with pytest.raises(BundleSubmitError) as stale:
        submit(chain, envelope, key, address, nonce=1)
    assert "nonce" in str(stale.value).lower()

    # Re-signed registration of the same digest with a fresh nonce: the ledger
    # itself rejects the duplicate bundle.
    with pytest.raises(ChainError):
        submit(chain, envelope, key, address, nonce=2)

    assert len(chain.ledger.native_job_bundles) == 1
    assert chain.ledger.nonce(address) == 2
    assert chain.ledger.root_hex() == post_root
    assert chain.head.header.height == first["block_height"]


def test_signer_account_must_be_registered():
    key = HybridKeyPair.generate()
    chain, address, _ = make_chain(key, registered=False)
    envelope = sign_bundle(make_bundle(1), key)

    with pytest.raises(BundleSubmitError) as excinfo:
        submit(chain, envelope, key, address)

    assert "not registered" in str(excinfo.value)
    assert chain.ledger.native_job_bundles == {}
    assert chain.head.header.height == 0


def test_nonce_must_match_ledger():
    key = HybridKeyPair.generate()
    chain, address, _ = make_chain(key)
    envelope = sign_bundle(make_bundle(1), key)

    for wrong in (0, 2):
        with pytest.raises(BundleSubmitError) as excinfo:
            submit(chain, envelope, key, address, nonce=wrong)
        assert "nonce" in str(excinfo.value).lower()

    assert chain.ledger.native_job_bundles == {}
    assert chain.ledger.nonce(address) == 1
    assert chain.head.header.height == 1


def test_target_must_be_chain_or_node():
    key = HybridKeyPair.generate()
    envelope = sign_bundle(make_bundle(1), key)
    with pytest.raises(TypeError):
        asyncio.run(submit_signed_bundle(
            object(), envelope, signer_key=key,
            signer_address=address_of(key), chain_id=CHAIN_ID, nonce=1))
