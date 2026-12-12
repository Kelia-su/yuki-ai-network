"""Submit a signed ``yuki-job-bundle/v1`` as a native consensus transaction.

The VPS signs a job bundle with :mod:`yuki.job_bundle`; the native ledger then
registers its digest through ``NATIVE_JOB_BUNDLE``.  This module is the missing
VPS-side hop: it builds and signs the consensus transaction, submits it to a
:class:`~yuki.consensus.node.ConsensusNode` mempool (or applies it directly to
a :class:`~yuki.consensus.chain.Chain`), optionally drives one block, and
verifies that ledger state contains the bundle digest and the signer account.

The signed envelope is always re-verified in-process before a transaction is
signed or placed in a mempool, and a bundle digest that is already registered
in ledger state is rejected at the same point (also for ``drive_block=False``).
Driving a block through a node is only allowed for a node that was never
started, is offline and non-persistent, has no peers / store / background tasks
/ round-timeout task / pending proposals, and whose BFT engine is exactly one
height ahead of the chain.  Anything else raises :class:`BundleSubmitError`
instead of silently desyncing the node, its mempool, its engine or its store.

Scope: a driven block is a *local ledger state transition*.  This helper does
not run BFT/P2P finality.  On a chain with more than one validator a single
node cannot reach a 2/3 precommit quorum, so a returned ``block_height`` must
not be read as a finality proof.
"""
from __future__ import annotations

import asyncio
from typing import Mapping

from . import job_bundle
from .consensus.chain import Chain
from .consensus.native_bridge import native_job_bundle_payload
from .consensus.node import ConsensusNode
from .consensus.signing import TX_CTX
from .consensus.types import Transaction
from .crypto.hybrid import HybridKeyPair


class BundleSubmitError(ValueError):
    """Raised when a signed bundle cannot be submitted into consensus state."""


def _signer_public_key_hex(signer_key) -> str:
    if not isinstance(signer_key, HybridKeyPair):
        raise BundleSubmitError("signer_key must be a HybridKeyPair")
    return signer_key.public_key.to_bytes().hex()


def _verify_envelope_signature(envelope: Mapping, signer_hex: str) -> None:
    """Re-verify the bundle signature with the pinned signer before signing."""
    try:
        job_bundle.verify_bundle(envelope, expected_signer_hex=signer_hex)
    except job_bundle.BundleSignatureError as exc:
        raise BundleSubmitError(f"job bundle signature rejected: {exc}") from exc


def _check_bundle_not_registered(chain: Chain, payload: Mapping) -> None:
    """Reject a bundle digest that ledger state already registered."""
    digest = payload["bundle_digest"]
    if digest in chain.ledger.native_job_bundles:
        raise BundleSubmitError(
            f"job bundle {digest} is already registered in ledger state; "
            "refusing a duplicate submission")


def build_signed_bundle_transaction(
    envelope: Mapping,
    *,
    signer_key: HybridKeyPair,
    signer_address: str,
    chain_id: int,
    nonce: int,
    network: str | None = None,
    chain: Chain | None = None,
) -> Transaction:
    """Build the ``NATIVE_JOB_BUNDLE`` transaction and sign it with ``TX_CTX``.

    The envelope must be bound to ``chain_id`` (and to ``network`` when given)
    inside the signed bundle; a mismatch is rejected here, before the
    transaction reaches a mempool.  ``signer_key`` must be the key that signed
    the envelope: the ledger binds ``tx.sender`` to a registered account whose
    public key equals the bundle's ``signer_public_key`` and re-verifies the
    bundle signature and chain/network binding.

    The envelope signature is re-verified here (a tampered/garbled envelope is
    rejected as :class:`BundleSubmitError`) before the transaction is signed.
    When ``chain`` is given, a bundle digest already present in
    ``chain.ledger.native_job_bundles`` is also rejected before signing.
    """
    signer_hex = _signer_public_key_hex(signer_key)
    payload = native_job_bundle_payload(envelope)
    if payload["signer_public_key"] != signer_hex:
        raise BundleSubmitError(
            "signer_key does not match the envelope signer_public_key")
    try:
        job_bundle.verify_bundle(
            envelope, expected_signer_hex=signer_hex,
            expected_chain_id=int(chain_id), expected_network=network)
    except job_bundle.BundleSignatureError as exc:
        raise BundleSubmitError(
            f"signed bundle chain/network binding rejected: {exc}") from exc
    if chain is not None:
        if not isinstance(chain, Chain):
            raise TypeError("chain must be a Chain")
        _check_bundle_not_registered(chain, payload)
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


def _check_node_can_drive_block(chain: Chain, node: ConsensusNode) -> None:
    """Refuse to advance a node's chain behind a live or persistent node.

    ``submit_signed_bundle`` applies a block with ``Chain.produce_block``
    directly (no BFT quorum), so it cannot transactionally update the node's
    BFT engine, persistence store, timers, peers or background tasks.  Driving
    a block is therefore only safe for a node that was never started: it owns
    no listener, peers, store, timeout loop, background task or pending
    proposal, and its engine is exactly one height ahead of the chain.  Any
    other node state would silently desync, so it raises instead.
    """
    violations: list[str] = []
    if node._server is not None:
        violations.append("a P2P server is running")
    if node._stopping:
        violations.append("the node is stopping")
    if node._store is not None:
        violations.append("an open persistence store is attached")
    if node.store_path is not None:
        violations.append("store_path persistence is configured")
    if node._vote_journal is not None:
        violations.append("an open vote journal is attached")
    if node.peers:
        violations.append(f"{len(node.peers)} peer(s) are configured")
    if node._clients:
        violations.append(f"{len(node._clients)} P2P client(s) are open")
    if node._timeout_task is not None:
        violations.append("a round-timeout task is running")
    if node._background:
        violations.append(
            f"{len(node._background)} background task(s) are running")
    if node._pending_proposals:
        violations.append("pending proposals are buffered")
    expected_height = chain.head.header.height + 1
    if node.engine.height != expected_height:
        violations.append(
            f"BFT engine height {node.engine.height} is not chain head + 1 "
            f"({expected_height})")
    if violations:
        raise BundleSubmitError(
            "drive_block=True on a ConsensusNode is only allowed for a "
            "never-started, offline, non-persistent node with no peers or "
            "background tasks; refusing to desync this node: "
            + "; ".join(violations))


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


def _submit_signed_bundle_sync(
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
    """Synchronous submission core (signs, mutates mempool/chain).

    Pre-flight rejects a signed bundle whose ``chain_id`` differs from the
    transaction chain, and (when the chain configures ``native_network``)
    one whose signed network differs; both checks happen before the mempool.

    This is CPU-heavy (hybrid signing plus ledger execution) and mutates
    synchronous chain/node state, so :func:`submit_signed_bundle` runs it in
    a worker thread instead of blocking the event loop.

    Returns ``{"txid", "bundle_digest", "block_height", "ledger_root", ...}``.
    Raises :class:`BundleSubmitError` for preconditions and ledger-state
    mismatches; ledger/chain validation errors (bad nonce, wrong account key)
    propagate as :class:`~yuki.consensus.chain.ChainError`.
    """
    chain, node = _resolve_target(chain_or_node)
    if int(chain_id) != chain.params.chain_id:
        raise BundleSubmitError(
            f"chain_id {chain_id} does not match chain {chain.params.chain_id}")
    # Fail before signing or touching the mempool: a node whose engine/store/
    # peers are live cannot be updated by a directly produced block.
    if drive_block and node is not None:
        _check_node_can_drive_block(chain, node)
    signer_hex = _signer_public_key_hex(signer_key)
    payload = native_job_bundle_payload(envelope)
    if payload["signer_public_key"] != signer_hex:
        raise BundleSubmitError(
            "signer_key does not match the envelope signer_public_key")
    # Nonce/account checks stay ahead of the duplicate-digest check so a stale
    # identical replay reports the more actionable bad-nonce error.
    _check_submittable(chain, payload, signer_address=signer_address,
                       nonce=int(nonce))
    transaction = build_signed_bundle_transaction(
        envelope, signer_key=signer_key, signer_address=signer_address,
        chain_id=chain_id, nonce=nonce,
        network=chain.params.native_network or None, chain=chain)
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
        # The chain advanced outside the BFT engine, so resync the engine to
        # the new head.  No store/journal exists on the allowed (never
        # started) node, so there is nothing else to persist.
        node._reset_engine(chain.head.header.height + 1, 0)
        if node.engine.height != chain.head.header.height + 1:
            raise BundleSubmitError(
                "the node BFT engine was not resynchronized after driving a "
                "block; refusing to leave it silently desynced")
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

    * node: the envelope is re-verified, a duplicate digest already in ledger
      state is rejected, and the signed transaction is submitted through
      :meth:`ConsensusNode.submit_transaction` and asserted present in the
      mempool.  When ``drive_block`` is true the pending transaction is applied
      by producing one block through ``node.chain`` (the canonical next
      proposer/height), then removed from the mempool and the node's BFT
      engine is resynced to the new head.  This is deliberately not
      ``node.propose``: without peers a single node cannot reach a 2/3
      precommit quorum, so no BFT finality is claimed.
    * chain: the transaction is applied directly with ``Chain.produce_block``.

    When ``drive_block`` is false nothing is applied; the mempool placement is
    still checked for a node target and ``block_height`` is ``None``.  A bundle
    whose digest is already registered in ledger state is rejected in both
    modes, and a tampered envelope is rejected before signing.

    ``drive_block=True`` on a node target is only allowed when the node was
    never started and is offline, non-persistent, peerless, has no store,
    background/timer tasks or pending proposals, and its BFT engine is one
    height ahead of the chain; see :func:`_check_node_can_drive_block`.  This
    prevents a directly produced block from silently desyncing node state.

    Returns ``{"txid", "bundle_digest", "block_height", "ledger_root", ...}``.
    Raises :class:`BundleSubmitError` for preconditions, tampered/duplicate
    bundles, unsafe node state, and ledger-state mismatches.  Structural chain
    validation errors (bad timestamp step, invalid proposer, ...) from the block
    path still propagate as :class:`~yuki.consensus.chain.ChainError`.
    """
    return await asyncio.to_thread(
        _submit_signed_bundle_sync,
        chain_or_node, envelope,
        signer_key=signer_key,
        signer_address=signer_address,
        chain_id=chain_id,
        nonce=nonce,
        drive_block=drive_block,
        timestamp=timestamp,
        proposer=proposer,
    )
