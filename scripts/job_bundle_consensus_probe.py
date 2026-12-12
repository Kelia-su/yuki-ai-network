#!/usr/bin/env python3
"""Probe: submit a signed job bundle to native consensus and prove ledger state.

Deterministic and offline (no network, no P2P): builds a small
``yuki-job-bundle/v1``, registers the VPS signer account as a native account,
submits a ``NATIVE_JOB_BUNDLE`` transaction, produces exactly one block, and
asserts that:

* the published ``bundle_digest`` is registered in ledger state with the right
  signer and job ids,
* the transaction is inside the produced block,
* the ledger root changed,
* a duplicate replay of the same bundle is rejected and leaves ledger state
  untouched.

With ``--submit-node`` the transaction is first submitted through a real
``ConsensusNode.submit_transaction`` (mempool, no P2P) and the block is then
produced through that node's chain.  This is a single-node local ledger
state-transition proof, **not** BFT finality: a single node on a
multi-validator chain cannot collect a 2/3 precommit quorum.  No P2P gossip or
commit certificate is claimed.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json

from yuki import SIGNATURE_SUITE
from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.native_bridge import (
    native_register_address,
    native_register_payload,
)
from yuki.consensus.node import ConsensusNode
from yuki.consensus.signing import TX_CTX
from yuki.consensus.types import ConsensusError, Transaction
from yuki.crypto.hybrid import HybridKeyPair
from yuki.job_bundle import bundle_digest, sign_bundle
from yuki.job_bundle_submit import BundleSubmitError, submit_signed_bundle

CHAIN_ID = 7
NETWORK = "yuki-testnet"
DATASET_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt")
VALIDATOR_COUNT = 4


def sha256(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def deterministic_key(label: str) -> HybridKeyPair:
    """A reproducible throwaway key so probe output is stable across runs."""
    return HybridKeyPair.from_seeds(
        hashlib.sha256(f"{label}/ed25519-seed".encode()).digest(),
        hashlib.sha256(f"{label}/ml-dsa-seed".encode()).digest())


def make_job(index: int) -> dict:
    """A small deterministic job descriptor; ledger structural validation only."""
    return {
        "job_id": sha256(f"consensus-probe-job-{index}"),
        "source_url": DATASET_URL,
        "byte_start": index * 131072,
        "byte_length": 131072,
        "slice_sha256": sha256(f"consensus-probe-slice-{index}"),
        "config": {
            "context": 64, "n_layer": 1, "n_head": 2, "d_model": 64,
            "d_ff": 128, "batch": 4, "eval_batch": 4,
            "lr": "0.01", "weight_decay": "0.0", "seed": 20261212,
            "precision": "float32",
        },
        "baseline": {
            "baseline_file_sha256": sha256(f"consensus-probe-baseline-{index}"),
            "baseline_weights_digest": sha256(
                f"consensus-probe-weights-{index}"),
        },
        "steps": 2,
        "baseline_steps": 2,
    }


def make_bundle(count: int) -> dict:
    return {
        "bundle_id": sha256("consensus-probe-bundle"),
        "chain_id": CHAIN_ID,
        "network": NETWORK,
        "jobs": [make_job(index) for index in range(count)],
        "expires_height": 999999,
    }


def signed_register_transaction(key: HybridKeyPair,
                                address: str) -> Transaction:
    payload = native_register_payload(
        key.public_key, network=NETWORK, suite=SIGNATURE_SUITE)
    unsigned = Transaction(
        tx_type="NATIVE_REGISTER", chain_id=CHAIN_ID, nonce=0,
        sender=address, payload=payload)
    return Transaction(
        tx_type="NATIVE_REGISTER", chain_id=CHAIN_ID, nonce=0,
        sender=address, payload=payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def build_chain(key: HybridKeyPair,
                address: str) -> tuple[Chain, Transaction, int]:
    """Genesis a chain and mint the signer account at height 1."""
    validators = tuple(
        sha256(f"consensus-probe-validator-{index}")
        for index in range(VALIDATOR_COUNT))
    chain = Chain.genesis(
        ChainParams(chain_id=CHAIN_ID, validators=validators,
                    native_network=NETWORK), {},
        require_signatures=True)
    registration = signed_register_transaction(key, address)
    block = chain.produce_block(
        (registration,), timestamp=1, proposer=validators[1])
    return chain, registration, block.header.height


class ProbeError(RuntimeError):
    pass


def check(checks: dict, name: str, condition: bool, detail: str = "") -> None:
    ok = bool(condition)
    checks[name] = {"ok": ok}
    if not ok:
        checks[name]["detail"] = detail
        raise ProbeError(f"probe check failed: {name}" + (
            f" ({detail})" if detail else ""))


async def run_probe(*, submit_node: bool, jobs: int) -> dict:
    if jobs < 1:
        raise ProbeError("--jobs must be at least 1")
    signer_key = deterministic_key("vps-signer")
    signer_address = native_register_address(
        signer_key.public_key, network=NETWORK, suite=SIGNATURE_SUITE)
    bundle = make_bundle(jobs)
    envelope = sign_bundle(bundle, signer_key)
    expected_digest = bundle_digest(bundle)
    expected_jobs = sorted(job["job_id"] for job in bundle["jobs"])

    chain, registration, registration_height = build_chain(
        signer_key, signer_address)
    pre_root = chain.ledger.root_hex()

    node = None
    if submit_node:
        # One real node object; never started, so no listener and no peers.
        node = ConsensusNode(chain, validator_index=1, port=0,
                             tls_required=False)
        target = node
        mode = "consensus-node-mempool"
    else:
        target = chain
        mode = "chain-direct"

    checks: dict = {}
    result = await submit_signed_bundle(
        target, envelope,
        signer_key=signer_key, signer_address=signer_address,
        chain_id=CHAIN_ID, nonce=1)
    check(checks, "bundle_digest_matches",
          result["bundle_digest"] == expected_digest)
    check(checks, "txid_is_transaction_digest",
          result["txid"] == chain.block_by_height(
              result["block_height"]).transactions[0].digest_hex())
    check(checks, "block_height_advances",
          result["block_height"] == registration_height + 1,
          f"{result['block_height']} != {registration_height + 1}")

    block = chain.block_by_height(result["block_height"])
    record = chain.ledger.native_job_bundles.get(expected_digest)
    check(checks, "ledger_has_bundle", record is not None)
    check(checks, "ledger_bundle_signer_matches",
          record is not None and record["signer"] == signer_address)
    check(checks, "ledger_bundle_jobs_match",
          record is not None and list(record["jobs"]) == expected_jobs)
    check(checks, "tx_in_block",
          any(tx.digest_hex() == result["txid"] for tx in block.transactions))
    check(checks, "ledger_root_changed", result["ledger_root"] != pre_root,
          f"{pre_root} -> {result['ledger_root']}")
    check(checks, "ledger_root_is_head_state",
          result["ledger_root"] == chain.ledger.root_hex())
    check(checks, "signer_nonce_advanced",
          chain.ledger.nonce(signer_address) == 2,
          f"nonce={chain.ledger.nonce(signer_address)}")
    if node is not None:
        check(checks, "mempool_accepted_tx", result["mempool_contains"])
        check(checks, "mempool_drained_after_block", node.mempool == [],
              f"mempool size {len(node.mempool)}")

    # Duplicate replay: same bundle, fresh signed nonce, same signer account.
    root_before_replay = chain.ledger.root_hex()
    duplicate_error = None
    before_count = len(chain.ledger.native_job_bundles)
    try:
        await submit_signed_bundle(
            target, envelope,
            signer_key=signer_key, signer_address=signer_address,
            chain_id=CHAIN_ID, nonce=2)
    except (BundleSubmitError, ConsensusError) as exc:
        duplicate_error = f"{type(exc).__name__}: {exc}"
    check(checks, "duplicate_replay_rejected",
          duplicate_error is not None and "already registered"
          in duplicate_error.lower(), duplicate_error or "replay was accepted")
    check(checks, "duplicate_replay_left_state_unchanged",
          len(chain.ledger.native_job_bundles) == before_count == 1
          and chain.ledger.nonce(signer_address) == 2
          and chain.ledger.root_hex() == root_before_replay)
    if node is not None:
        check(checks, "mempool_clean_after_rejected_replay",
              node.mempool == [], f"mempool size {len(node.mempool)}")

    return {
        "ok": all(item["ok"] for item in checks.values()),
        "mode": mode,
        "network": NETWORK,
        "chain_id": CHAIN_ID,
        "jobs": jobs,
        "bundle_bytes": len(json.dumps(envelope).encode("utf-8")),
        "bundle_digest": expected_digest,
        "signer_address": signer_address,
        "registration_txid": registration.digest_hex(),
        "registration_height": registration_height,
        "pre_submit_ledger_root": pre_root,
        "txid": result["txid"],
        "block_height": result["block_height"],
        "block_hash": result["block_hash"],
        "block_txids": [tx.digest_hex() for tx in block.transactions],
        "ledger_root": result["ledger_root"],
        "ledger_root_changed": result["ledger_root"] != pre_root,
        "ledger_bundle_signer": record["signer"],
        "ledger_bundle_jobs": list(record["jobs"]),
        "signer_nonce": chain.ledger.nonce(signer_address),
        "mempool_contains_tx": result["mempool_contains"],
        "duplicate_rejected": duplicate_error is not None,
        "duplicate_error": duplicate_error,
        "bundle_count": len(chain.ledger.native_job_bundles),
        "checks": checks,
        "finality": "single-node local ledger only; no BFT commit certificate "
                    "and no P2P gossip claimed",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Submit a signed job bundle to native consensus "
                    "(local, deterministic, no network).")
    parser.add_argument(
        "--submit-node", action="store_true",
        help="submit through ConsensusNode.submit_transaction mempool first "
             "(single node, no P2P) before producing the block locally")
    parser.add_argument(
        "--jobs", type=int, default=2,
        help="number of deterministic job descriptors in the bundle (default 2)")
    args = parser.parse_args(argv)
    try:
        report = asyncio.run(run_probe(
            submit_node=args.submit_node, jobs=args.jobs))
    except (ProbeError, BundleSubmitError, ConsensusError, OSError) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                         indent=2))
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
