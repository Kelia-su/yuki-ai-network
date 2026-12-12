"""Submit a signed ``yuki-job-bundle/v1`` as a native consensus transaction.

The VPS signs a job bundle with :mod:`yuki.job_bundle`; the native ledger then
registers its digest through ``NATIVE_JOB_BUNDLE``.  This module is the missing
VPS-side hop: it builds and signs the consensus transaction, submits it to a
:class:`~yuki.consensus.node.ConsensusNode` mempool (or applies it directly to
a :class:`~yuki.consensus.chain.Chain`), optionally drives one block, and
verifies that ledger state contains the bundle digest and the signer account.

Scope: a driven block is a *local ledger state transition*.  This helper does
not run BFT/P2P finality.  On a chain with more than one validator a single
node cannot reach a 2/3 precommit quorum, so a returned ``block_height`` must
not be read as a finality proof.
"""
from __future__ import annotations

from typing import Mapping

from .consensus.chain import Chain
from .consensus.native_bridge import native_job_bundle_payload
from .consensus.node import ConsensusNode
from .consensus.signing import TX_CTX
from .consensus.types import Transaction
from .crypto.hybrid import HybridKeyPair


class BundleSubmitError(ValueError):
    """Raised when a signed bundle cannot be submitted into consensus state."""


def build_signed_bundle_transaction(
    envelope: Mapping,
    *,
    signer_key: HybridKeyPair,
    signer_address: str,
    chain_id: int,
    nonce: int,
) -> Transaction:
    """Build the ``NATIVE_JOB_BUNDLE`` transaction and sign it with ``TX_CTX``.

    ``signer_key`` must be the key that signed the bundle envelope: the ledger
    binds ``tx.sender`` to a registered account whose public key equals the
    bundle's ``signer_public_key`` and re-verifies the bundle signature.
    """
    if not isinstance(signer_key, HybridKeyPair):
        raise BundleSubmitError("signer_key must be a HybridKeyPair")
    payload = native_job_bundle_payload(envelope)
    signer_hex = signer_key.public_key.to_bytes().hex()
    if payload["signer_public_key"] != signer_hex:
        raise BundleSubmitError(
            "signer_key does not match the envelope signer_public_key")
    unsigned = Transaction(
        tx_type="NATIVE_JOB_BUNDLE", chain_id=int(chain_id), nonce=int(nonce),
        sender=signer_address, payload=payload)
    signature = signer_key.sign(
        unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex()
    return Transaction(
        tx_type="NATIVE_JOB_BUNDLE", chain_id=int(chain_id), nonce=int(nonce),
        sender=signer_address, payload=payload, signature=signature)


def _resolve_target(chain_or_node):
    if isinstance(chain_or_node, ConsensusNode):
        return chain_or_node.chain, chain_or_node
    if isinstance(chain_or_node, Chain):
        return chain_or_node, None
    raise TypeError("chain_or_node must be a Chain or ConsensusNode")


def _check_submittable(chain: Chain, payload: Mapping, *, signer_address: str,
                       nonce: int) -> None:
    """Fail fast on ledger preconditions before touching the mempool/chain."""
    account = chain.ledger.accounts.get(signer_address)
    if account is None:
        raise BundleSubmitError(
            "signer account is not registered on the chain; submit a "
            "NATIVE_REGISTER transaction first")
    if account.public_key != payload["signer_public_key"]:
        raise BundleSubmitError(
            "registered account public key does not match the bundle signer")
    allowlisted = chain.params.native_bundle_signer
    if allowlisted and signer_address != allowlisted:
        raise BundleSubmitError(
            "signer is not the configured native_bundle_signer")
    if nonce != account.nonce:
        raise BundleSubmitError(
            f"bad nonce: ledger expects {account.nonce}, got {nonce}")


def _verify_ledger_registration(chain: Chain, payload: Mapping, *,
                                signer_address: str, nonce: int,
                                ledger_root_before: str) -> dict:
    """Assert that the applied block registered this bundle for this signer."""
    bundle_digest = payload["bundle_digest"]
    record = chain.ledger.native_job_bundles.get(bundle_digest)
    if record is None:
        raise BundleSubmitError(
            "bundle digest is missing from ledger state after the block")
    if record.get("signer") != signer_address:
        raise BundleSubmitError(
            "ledger bundle signer does not match the transaction sender")
    expected_jobs = tuple(
        sorted(job["job_id"] for job in payload["bundle"]["jobs"]))
    if tuple(record.get("jobs", ())) != expected_jobs:
        raise BundleSubmitError(
            "ledger job ids do not match the signed bundle")
    if chain.ledger.nonce(signer_address) != nonce + 1:
        raise BundleSubmitError("signer nonce was not advanced by the block")
    account = chain.ledger.accounts.get(signer_address)
    if account is None or account.public_key != payload["signer_public_key"]:
        raise BundleSubmitError(
            "ledger signer account is missing or has a different public key")
    if chain.ledger.root_hex() == ledger_root_before:
        raise BundleSubmitError(
            "ledger root did not change after the registration block")
    return record


async def submit_signed_bundle(
    chain_or_node,
    envelope: Mapping,
    *,
    signer_key,
    signer_address: str,
    chain_id: int,
    nonce: int,
    drive_block: bool = True,
    timestamp: int | None = None,
    proposer: str | None = None,
) -> dict:
    """Submit a signed job bundle into native consensus state.

    ``chain_or_node`` is a :class:`~yuki.consensus.node.ConsensusNode` or a
    :class:`~yuki.consensus.chain.Chain`:

    * node: the signed transaction is submitted through
      :meth:`ConsensusNode.submit_transaction` and asserted present in the
      mempool.  When ``drive_block`` is true the pending transaction is applied
      by producing one block through ``node.chain`` (the canonical next
      proposer/height), then removed from the mempool.  This is deliberately
      not ``node.propose``: without peers a single node cannot reach a 2/3
      precommit quorum, so no BFT finality is claimed.
    * chain: the transaction is applied directly with ``Chain.produce_block``.

    When ``drive_block`` is false nothing is applied; the mempool placement is
    still checked for a node target and ``block_height`` is ``None``.

    Returns ``{"txid", "bundle_digest", "block_height", "ledger_root", ...}``.
    Raises :class:`BundleSubmitError` for preconditions and ledger-state
    mismatches; ledger/chain validation errors (tampered bundle, duplicate
    registration, bad nonce, wrong account key) propagate as
    :class:`~yuki.consensus.chain.ChainError`.
    """
    chain, node = _resolve_target(chain_or_node)
    if int(chain_id) != chain.params.chain_id:
        raise BundleSubmitError(
            f"chain_id {chain_id} does not match chain {chain.params.chain_id}")
    transaction = build_signed_bundle_transaction(
        envelope, signer_key=signer_key, signer_address=signer_address,
        chain_id=chain_id, nonce=nonce)
    payload = transaction.payload
    _check_submittable(chain, payload, signer_address=signer_address,
                       nonce=int(nonce))
    ledger_root_before = chain.ledger.root_hex()

    mempool_verified = False
    if node is not None:
        node.submit_transaction(transaction)
        mempool_verified = any(
            candidate.digest() == transaction.digest()
            for candidate in node.mempool)
        if not mempool_verified:
            raise BundleSubmitError(
                "the node mempool does not contain the submitted transaction")

    if not drive_block:
        return {
            "txid": transaction.digest_hex(),
            "bundle_digest": payload["bundle_digest"],
            "block_height": None,
            "ledger_root": chain.ledger.root_hex(),
            "signer": signer_address,
            "nonce": int(nonce),
            "mode": "node" if node is not None else "chain",
            "mempool_contains": mempool_verified,
        }

    height = chain.head.header.height + 1
    validators = chain.params.validators
    block_proposer = (proposer if proposer is not None
                      else validators[height % len(validators)])
    block_timestamp = (timestamp if timestamp is not None
                       else chain.head.header.timestamp + 1)
    try:
        block = chain.produce_block(
            (transaction,), timestamp=block_timestamp, proposer=block_proposer)
    except Exception:
        if node is not None:
            node.mempool = [candidate for candidate in node.mempool
                            if candidate.digest() != transaction.digest()]
        raise
    if node is not None:
        node.mempool = [candidate for candidate in node.mempool
                        if candidate.digest() != transaction.digest()]
    if not any(candidate.digest() == transaction.digest()
               for candidate in block.transactions):
        raise BundleSubmitError("the produced block does not contain the transaction")
    _verify_ledger_registration(
        chain, payload, signer_address=signer_address, nonce=int(nonce),
        ledger_root_before=ledger_root_before)
    return {
        "txid": transaction.digest_hex(),
        "bundle_digest": payload["bundle_digest"],
        "block_height": block.header.height,
        "ledger_root": chain.ledger.root_hex(),
        "block_hash": block.header.hash_hex(),
        "signer": signer_address,
        "nonce": int(nonce),
        "mode": "node" if node is not None else "chain",
        "mempool_contains": mempool_verified,
    }
