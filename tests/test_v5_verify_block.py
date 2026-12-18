"""Integration test: v5 NativeBlock with real CommitCertificate.

Design note — proposal hash vs certificate
------------------------------------------
Validators vote on the *proposal hash*: the hash of block content WITHOUT
the commit certificate.  ``NativeBlock.payload()`` for v5 excludes
``commit_cert_json``, so ``block.hash`` equals the proposal hash regardless
of which certificate is attached.  The production flow this mirrors:

  1. The proposer produces the block once with a placeholder certificate
     purely to learn the deterministic content hash (cert does not affect it).
  2. Every validator signs a precommit Vote on that hash; the real
     CommitCertificate is assembled from those votes.
  3. The proposer rolls back and produces the final v5 block carrying the
     real certificate.  Block content (state roots, txids, rewards) is
     deterministic, so the hash matches what validators signed.
  4. ``_verify_block`` accepts the block; tampered certificates are rejected.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from yuki import CHAIN_ID
from yuki.consensus.signing import VOTE_CTX, Validator, validator_id
from yuki.consensus.types import CommitCertificate, Vote
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import (
    NATIVE_BLOCK_VERSION_V5,
    BlockValidationError,
    NativeBlock,
    NativeNode,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_cluster(n: int = 3) -> tuple[list[HybridKeyPair], list[str]]:
    keys = [HybridKeyPair.generate() for _ in range(n)]
    hexes = [k.public_key.to_bytes().hex() for k in keys]
    return keys, hexes


def _open_node(db: Path, proposer_key: HybridKeyPair,
               validators: list[str]) -> NativeNode:
    return NativeNode(
        db,
        network="yuki-testnet",
        producer_key=proposer_key,
        validators=validators,
        clock_day=0,
    )


_PLACEHOLDER_CERT = {
    "chain_id": 0,
    "height": 0,
    "round": 0,
    "block_hash": "0" * 64,
    "votes": [],
}


def _build_cert(block_hash: str, height: int, chain_id: int,
                signer_keys: list[HybridKeyPair],
                signer_ids: list[str]) -> dict:
    """Create a CommitCertificate dict with real signatures from every signer."""
    votes = []
    for key, vid in zip(signer_keys, signer_ids):
        unsigned = Vote(
            chain_id=chain_id,
            validator=vid,
            height=height,
            block_hash=block_hash,
            round=0,
            phase="precommit",
            signature="00" * 32,  # placeholder — overwritten below
        )
        real_sig = key.sign(unsigned.signing_digest(), ctx=VOTE_CTX)
        signed = Vote(
            chain_id=chain_id,
            validator=vid,
            height=height,
            block_hash=block_hash,
            round=0,
            phase="precommit",
            signature=real_sig.to_bytes().hex(),
        )
        votes.append(signed.to_dict())
    return {
        "chain_id": chain_id,
        "height": height,
        "round": 0,
        "block_hash": block_hash,
        "votes": votes,
    }


def _tamper_vote(cert: dict, index: int) -> None:
    sig = cert["votes"][index]["signature"]
    bad_last = "00" if sig[-2:] != "00" else "ff"
    cert["votes"][index] = {
        **cert["votes"][index], "signature": sig[:-2] + bad_last,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_v5_produce_and_verify(tmp_path: Path):
    """Full round-trip: produce v5 block with real cert, verify passes."""
    keys, hexes = _make_cluster(3)
    # Height 1 → proposer index = 1 % 3 = 1
    proposer_key = keys[1]
    validator_ids = [validator_id(k.public_key) for k in keys]

    node = _open_node(tmp_path / "node.db", proposer_key, hexes)
    try:
        # Step 1: placeholder-cert production reveals the proposal hash.
        draft = node.produce_block(commit_cert=dict(_PLACEHOLDER_CERT))
        proposal_hash = draft["hash"]
        height = draft["height"]
        assert height == 1
        assert draft["version"] == NATIVE_BLOCK_VERSION_V5

        # Step 2: build the real certificate signing that hash.
        cert = _build_cert(proposal_hash, height, CHAIN_ID, keys, validator_ids)

        # Pre-flight: the certificate carries a real >2/3 quorum.
        vset = {vid: Validator(vid, k.public_key)
                for vid, k in zip(validator_ids, keys)}
        cc = CommitCertificate(
            chain_id=cert["chain_id"],
            height=cert["height"],
            round=cert["round"],
            block_hash=cert["block_hash"],
            votes=tuple(Vote.from_dict(v) for v in cert["votes"]),
        )
        assert cc.has_threshold(3, validator_ids, verify_sigs=True,
                                validator_public_keys=vset), \
            "pre-flight cert check failed"

        # Step 3: roll back the draft and produce the final v5 block.
        node.rollback_to(0)
        v5_block = node.produce_block(commit_cert=cert)
    finally:
        node.store.close()

    # Step 4: assertions on the final block.
    assert v5_block["version"] == NATIVE_BLOCK_VERSION_V5
    assert v5_block["hash"] == proposal_hash, (
        "v5 block hash diverged from the proposal hash validators signed"
    )
    stored_cert = json.loads(v5_block["commit_cert_json"])
    assert stored_cert["block_hash"] == proposal_hash

    # Step 5: a separate reader node with the same validator set verifies it.
    reader = _open_node(tmp_path / "reader.db", proposer_key, hexes)
    try:
        block_obj = NativeBlock.from_dict(v5_block)
        reader._verify_block(block_obj)   # must not raise
    finally:
        reader.store.close()


def test_v5_tampered_cert_rejected(tmp_path: Path):
    """A certificate whose votes fail signature verification is rejected.

    Three validators, two tampered signatures → only one valid vote remains,
    below the strict >2/3 quorum, so _verify_block must refuse the block.
    """
    keys, hexes = _make_cluster(3)
    proposer_key = keys[1]
    validator_ids = [validator_id(k.public_key) for k in keys]

    node = _open_node(tmp_path / "node.db", proposer_key, hexes)
    try:
        draft = node.produce_block(commit_cert=dict(_PLACEHOLDER_CERT))
        proposal_hash = draft["hash"]
        height = draft["height"]

        cert = _build_cert(proposal_hash, height, CHAIN_ID, keys, validator_ids)
        node.rollback_to(0)
        v5_block = node.produce_block(commit_cert=cert)
    finally:
        node.store.close()

    _tamper_vote(cert, 0)
    _tamper_vote(cert, 1)
    tampered_block = {**v5_block,
                      "commit_cert_json": json.dumps(cert, sort_keys=True)}

    reader = _open_node(tmp_path / "reader.db", proposer_key, hexes)
    try:
        # The block hash still validates (cert excluded from payload), so
        # the rejection must come from quorum verification.
        block_obj = NativeBlock.from_dict(tampered_block)
        with pytest.raises(BlockValidationError, match="quorum"):
            reader._verify_block(block_obj)
    finally:
        reader.store.close()


def test_v5_wrong_proposer_rejected(tmp_path: Path):
    """A node whose key is not the round-robin proposer cannot produce v5."""
    keys, hexes = _make_cluster(3)
    # Height 1 proposer is keys[1]; pass keys[0] as the local producer key.
    wrong_proposer_key = keys[0]

    node = _open_node(tmp_path / "node.db", wrong_proposer_key, hexes)
    try:
        with pytest.raises(BlockValidationError, match="proposer"):
            node.produce_block(commit_cert=dict(_PLACEHOLDER_CERT))
    finally:
        node.store.close()
