"""Signed job bundles in native consensus.

A ``NATIVE_JOB_BUNDLE`` transaction registers a ``yuki-job-bundle/v1`` signed
descriptor in ledger state.  A ``NATIVE_REPLICA_GROUP`` may then reference the
registered digest, binding it into the group signature.  These tests cover both
the registration rules and the optional group binding, including the legacy
group message that must stay byte-for-byte unchanged.
"""
from __future__ import annotations

import copy
import hashlib

import pytest

from yuki import SIGNATURE_SUITE, canonical
from yuki.consensus.chain import Chain, ChainError, ChainParams, params_hash
from yuki.consensus.ledger import Ledger
from yuki.consensus.native_bridge import (
    BridgeError,
    native_job_bundle_payload,
    native_job_bundle_transaction,
    native_register_address,
    native_register_payload,
    native_replica_group_message,
    native_replica_group_payload,
)
from yuki.consensus.signing import TX_CTX, verify_signature
from yuki.consensus.types import Transaction
from yuki.crypto.hybrid import HybridKeyPair
from yuki.job_bundle import CTX as BUNDLE_CTX
from yuki.job_bundle import DOMAIN as BUNDLE_DOMAIN
from yuki.job_bundle import bundle_digest, sign_bundle

CHAIN_ID = 7
NETWORK = "yuki-testnet"
DATASET_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt")


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def make_job(index: int) -> dict:
    return {
        "job_id": digest(f"bundle-job-{index}"),
        "source_url": DATASET_URL,
        "byte_start": index * 131072,
        "byte_length": 131072,
        "slice_sha256": digest(f"bundle-slice-{index}"),
        "config": {
            "context": 64, "n_layer": 1, "n_head": 2, "d_model": 64,
            "d_ff": 128, "batch": 4, "eval_batch": 4,
            "lr": "0.01", "weight_decay": "0.0", "seed": 20261212,
            "precision": "float32",
        },
        "baseline": {
            "baseline_file_sha256": digest(f"bundle-baseline-file-{index}"),
            "baseline_weights_digest": digest(f"bundle-baseline-weights-{index}"),
        },
        "steps": 2,
        "baseline_steps": 2,
    }


def make_bundle(count: int = 2) -> dict:
    return {
        "bundle_id": digest("bundle-id"),
        "chain_id": CHAIN_ID,
        "network": NETWORK,
        "jobs": [make_job(index) for index in range(count)],
        "expires_height": 999999,
    }


def _address(key: HybridKeyPair) -> str:
    return native_register_address(
        key.public_key, network=NETWORK, suite=SIGNATURE_SUITE)


def _sign(key: HybridKeyPair, *, tx_type: str, nonce: int, sender: str,
          payload: dict) -> Transaction:
    unsigned = Transaction(
        tx_type=tx_type, chain_id=CHAIN_ID, nonce=nonce, sender=sender,
        payload=payload)
    return Transaction(
        tx_type=tx_type, chain_id=CHAIN_ID, nonce=nonce, sender=sender,
        payload=payload,
        signature=key.sign(unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())


def _make_chain(keys: list[HybridKeyPair], *,
                native_bundle_signer: str = "",
                native_network: str = "") -> tuple[Chain, list[str], tuple[str, ...]]:
    """Genesis a chain and register every key as a native account."""
    addresses = [_address(key) for key in keys]
    validators = tuple(digest(f"bundle-val-{index}") for index in range(4))
    params = ChainParams(chain_id=CHAIN_ID, validators=validators,
                         native_bundle_signer=native_bundle_signer,
                         native_network=native_network)
    chain = Chain.genesis(params, {}, require_signatures=True)
    for index, key in enumerate(keys):
        chain.produce_block(
            (_sign(key, tx_type="NATIVE_REGISTER", nonce=0,
                   sender=addresses[index],
                   payload=native_register_payload(
                       key.public_key, network=NETWORK,
                       suite=SIGNATURE_SUITE)),),
            timestamp=index + 1, proposer=validators[1])
    return chain, addresses, validators


def _bundle_tx(key: HybridKeyPair, address: str, envelope: dict,
               nonce: int) -> Transaction:
    payload = native_job_bundle_payload(envelope)
    return _sign(key, tx_type="NATIVE_JOB_BUNDLE", nonce=nonce,
                 sender=address, payload=payload)


_SAME_BUNDLE = object()


def _group_tx(key: HybridKeyPair, address: str, *, coordinate: str,
              assignment: str, replicas: list[str], nonce: int,
              bundle_digest_value: str | None = None,
              message_bundle_digest=_SAME_BUNDLE) -> Transaction:
    """Sign a replica group; the signed message and payload digests may differ."""
    if message_bundle_digest is _SAME_BUNDLE:
        message_bundle_digest = bundle_digest_value
    message = native_replica_group_message(
        coordinate, assignment, replicas, chain_id=CHAIN_ID, nonce=nonce,
        bundle_digest=message_bundle_digest)
    signature = key.sign(message, ctx=TX_CTX).to_bytes().hex()
    payload = native_replica_group_payload(
        key.public_key, coordinate_digest=coordinate,
        assignment_id=assignment, replicas=replicas, network=NETWORK,
        suite=SIGNATURE_SUITE, group_signature=signature,
        bundle_digest=bundle_digest_value)
    return _sign(key, tx_type="NATIVE_REPLICA_GROUP", nonce=nonce,
                 sender=address, payload=payload)


def test_valid_signed_bundle_registers_and_group_binds_digest():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    bundle = make_bundle(2)
    envelope = sign_bundle(bundle, keys[0])
    expected_digest = bundle_digest(bundle)

    chain.produce_block((_bundle_tx(keys[0], addresses[0], envelope, 1),),
                        timestamp=4, proposer=validators[1])
    record = chain.ledger.native_job_bundles[expected_digest]
    assert record["signer"] == addresses[0]
    assert record["jobs"] == tuple(
        sorted(job["job_id"] for job in bundle["jobs"]))
    assert chain.ledger.nonce(addresses[0]) == 2

    coordinate = digest("bundle-coordinate")
    assignment = bundle["jobs"][1]["job_id"]
    replicas = sorted(addresses[1:])
    message = native_replica_group_message(
        coordinate, assignment, replicas, chain_id=CHAIN_ID, nonce=2,
        bundle_digest=expected_digest)
    legacy_message = native_replica_group_message(
        coordinate, assignment, replicas, chain_id=CHAIN_ID, nonce=2)
    signature = keys[0].sign(message, ctx=TX_CTX).to_bytes().hex()
    # The signature binds bundle_digest: the legacy preimage no longer verifies.
    assert verify_signature(keys[0].public_key, message, signature,
                            ctx=TX_CTX) is True
    assert verify_signature(keys[0].public_key, legacy_message, signature,
                            ctx=TX_CTX) is False

    chain.produce_block(
        (_group_tx(keys[0], addresses[0], coordinate=coordinate,
                   assignment=assignment, replicas=replicas, nonce=2,
                   bundle_digest_value=expected_digest),),
        timestamp=5, proposer=validators[1])
    group = chain.ledger.native_replica_groups[coordinate]
    assert group["assignment_id"] == assignment
    assert group["creator"] == addresses[0]
    assert group["bundle_digest"] == expected_digest
    assert chain.ledger.nonce(addresses[0]) == 3


def test_group_signature_must_bind_the_bundle_digest():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    envelope = sign_bundle(make_bundle(2), keys[0])
    bundle_id = bundle_digest(envelope["bundle"])
    chain.produce_block((_bundle_tx(keys[0], addresses[0], envelope, 1),),
                        timestamp=4, proposer=validators[1])
    # Claim the digest in the payload but sign the legacy preimage: rejected.
    bad = _group_tx(keys[0], addresses[0],
                    coordinate=digest("unbound-coordinate"),
                    assignment=envelope["bundle"]["jobs"][0]["job_id"],
                    replicas=sorted(addresses[1:]), nonce=2,
                    bundle_digest_value=bundle_id,
                    message_bundle_digest=None)
    with pytest.raises(ChainError):
        chain.produce_block((bad,), timestamp=5, proposer=validators[1])
    assert chain.ledger.native_replica_groups == {}


def test_tampered_bundle_is_rejected():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    envelope = sign_bundle(make_bundle(2), keys[0])
    tampered = copy.deepcopy(envelope)
    tampered["bundle"]["jobs"][0]["byte_start"] += 1
    # The claimed digest is recomputed for the tampered bundle, so only the
    # bundle signature can catch the edit.
    payload = native_job_bundle_payload(tampered)
    tx = _sign(keys[0], tx_type="NATIVE_JOB_BUNDLE", nonce=1,
               sender=addresses[0], payload=payload)
    with pytest.raises(ChainError):
        chain.produce_block((tx,), timestamp=4, proposer=validators[1])
    assert chain.ledger.native_job_bundles == {}


def test_wrong_bundle_signature_is_rejected():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    bundle = make_bundle(2)
    payload = native_job_bundle_payload(sign_bundle(bundle, keys[0]))
    payload["signature"] = keys[1].sign(
        canonical.canonical_json(bundle),
        ctx=BUNDLE_CTX).to_bytes().hex()
    tx = _sign(keys[0], tx_type="NATIVE_JOB_BUNDLE", nonce=1,
               sender=addresses[0], payload=payload)
    with pytest.raises(ChainError):
        chain.produce_block((tx,), timestamp=4, proposer=validators[1])
    assert chain.ledger.native_job_bundles == {}


def test_wrong_claimed_digest_is_rejected():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    payload = native_job_bundle_payload(sign_bundle(make_bundle(2), keys[0]))
    payload["bundle_digest"] = digest("not-the-bundle")
    tx = _sign(keys[0], tx_type="NATIVE_JOB_BUNDLE", nonce=1,
               sender=addresses[0], payload=payload)
    with pytest.raises(ChainError):
        chain.produce_block((tx,), timestamp=4, proposer=validators[1])
    assert chain.ledger.native_job_bundles == {}


def test_duplicate_bundle_registration_and_replay_are_rejected():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    envelope = sign_bundle(make_bundle(2), keys[0])
    first = _bundle_tx(keys[0], addresses[0], envelope, 1)
    chain.produce_block((first,), timestamp=4, proposer=validators[1])
    # Identical transaction replay (stale nonce / same digest).
    with pytest.raises(ChainError):
        chain.produce_block((first,), timestamp=5, proposer=validators[1])
    # A re-signed registration of the same digest with a fresh nonce.
    replay = _bundle_tx(keys[0], addresses[0], envelope, 2)
    with pytest.raises(ChainError):
        chain.produce_block((replay,), timestamp=5, proposer=validators[1])
    assert len(chain.ledger.native_job_bundles) == 1
    assert chain.ledger.nonce(addresses[0]) == 2


def test_group_with_unknown_bundle_digest_is_rejected():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    unknown = digest("never-registered-bundle")
    tx = _group_tx(keys[0], addresses[0],
                   coordinate=digest("unknown-coordinate"),
                   assignment=digest("unknown-assignment"),
                   replicas=sorted(addresses[1:]), nonce=1,
                   bundle_digest_value=unknown)
    with pytest.raises(ChainError):
        chain.produce_block((tx,), timestamp=4, proposer=validators[1])
    assert chain.ledger.native_replica_groups == {}


def test_group_assignment_not_in_bundle_is_rejected():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    envelope = sign_bundle(make_bundle(2), keys[0])
    bundle_id = bundle_digest(envelope["bundle"])
    chain.produce_block((_bundle_tx(keys[0], addresses[0], envelope, 1),),
                        timestamp=4, proposer=validators[1])
    tx = _group_tx(keys[0], addresses[0],
                   coordinate=digest("assignment-coordinate"),
                   assignment=digest("assignment-not-a-job"),
                   replicas=sorted(addresses[1:]), nonce=2,
                   bundle_digest_value=bundle_id)
    with pytest.raises(ChainError):
        chain.produce_block((tx,), timestamp=5, proposer=validators[1])
    assert chain.ledger.native_replica_groups == {}


def test_configured_native_bundle_signer_allows_only_that_signer():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    addresses = [_address(key) for key in keys]
    chain, chain_addresses, validators = _make_chain(
        keys, native_bundle_signer=addresses[1])
    assert chain_addresses == addresses

    outsider_envelope = sign_bundle(make_bundle(2), keys[0])
    outsider = _bundle_tx(keys[0], addresses[0], outsider_envelope, 1)
    with pytest.raises(ChainError):
        chain.produce_block((outsider,), timestamp=4, proposer=validators[1])

    allowed_envelope = sign_bundle(make_bundle(2), keys[1])
    allowed = _bundle_tx(keys[1], addresses[1], allowed_envelope, 1)
    chain.produce_block((allowed,), timestamp=4, proposer=validators[1])
    assert bundle_digest(allowed_envelope["bundle"]) in (
        chain.ledger.native_job_bundles)
    assert chain.ledger.native_job_bundles[
        bundle_digest(allowed_envelope["bundle"])]["signer"] == addresses[1]


def test_native_bundle_signer_changes_params_hash_only_when_set():
    validators = tuple(digest(f"hash-val-{index}") for index in range(4))
    base = ChainParams(chain_id=CHAIN_ID, validators=validators)
    explicit_empty = ChainParams(chain_id=CHAIN_ID, validators=validators,
                                 native_bundle_signer="")
    assert base.params_hash == explicit_empty.params_hash
    # Empty field is omitted from the committed params payload, so a chain
    # configured before this field existed keeps its params_hash.
    assert base.params_hash == params_hash(CHAIN_ID, validators)

    signer = digest("hash-bundle-signer")
    configured = ChainParams(chain_id=CHAIN_ID, validators=validators,
                             native_bundle_signer=signer)
    assert configured.params_hash != base.params_hash
    assert configured.params_hash == params_hash(
        CHAIN_ID, validators, native_bundle_signer=signer)
    with pytest.raises(ChainError):
        ChainParams(chain_id=CHAIN_ID, validators=validators,
                    native_bundle_signer="not-hex")
    with pytest.raises(ChainError):
        ChainParams(chain_id=CHAIN_ID, validators=validators,
                    native_bundle_signer=signer.upper())


def test_bundle_chain_id_is_required_and_must_match_the_transaction():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)

    # A bundle signed without a chain binding cannot be registered.
    missing = make_bundle(2)
    del missing["chain_id"]
    envelope = sign_bundle(missing, keys[0])
    with pytest.raises(ChainError):
        chain.produce_block((_bundle_tx(keys[0], addresses[0], envelope, 1),),
                            timestamp=4, proposer=validators[1])
    assert chain.ledger.native_job_bundles == {}
    assert chain.ledger.nonce(addresses[0]) == 1

    # A bundle signed for another chain is rejected even with a valid signature.
    wrong_chain = make_bundle(2)
    wrong_chain["chain_id"] = CHAIN_ID + 1
    envelope = sign_bundle(wrong_chain, keys[0])
    with pytest.raises(ChainError):
        chain.produce_block((_bundle_tx(keys[0], addresses[0], envelope, 1),),
                            timestamp=4, proposer=validators[1])
    assert chain.ledger.native_job_bundles == {}

    # The matching chain binding registers normally.
    envelope = sign_bundle(make_bundle(2), keys[0])
    chain.produce_block((_bundle_tx(keys[0], addresses[0], envelope, 1),),
                        timestamp=4, proposer=validators[1])
    assert bundle_digest(envelope["bundle"]) in chain.ledger.native_job_bundles
    assert chain.ledger.nonce(addresses[0]) == 2


def test_configured_native_network_is_enforced():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys, native_network=NETWORK)

    # A bundle for another network is rejected even though chain_id matches.
    foreign = make_bundle(2)
    foreign["network"] = "other-testnet"
    envelope = sign_bundle(foreign, keys[0])
    with pytest.raises(ChainError):
        chain.produce_block((_bundle_tx(keys[0], addresses[0], envelope, 1),),
                            timestamp=4, proposer=validators[1])

    # The network binding is required once the chain configures one.
    missing = make_bundle(2)
    del missing["network"]
    envelope = sign_bundle(missing, keys[0])
    with pytest.raises(ChainError):
        chain.produce_block((_bundle_tx(keys[0], addresses[0], envelope, 1),),
                            timestamp=4, proposer=validators[1])
    assert chain.ledger.native_job_bundles == {}
    assert chain.ledger.nonce(addresses[0]) == 1

    # The matching network binding registers.
    envelope = sign_bundle(make_bundle(2), keys[0])
    chain.produce_block((_bundle_tx(keys[0], addresses[0], envelope, 1),),
                        timestamp=4, proposer=validators[1])
    assert bundle_digest(envelope["bundle"]) in chain.ledger.native_job_bundles


def test_ledger_clone_preserves_native_network():
    ledger = Ledger(native_network=NETWORK)
    clone = ledger.clone()
    assert clone.native_network == NETWORK
    # An unset network is threaded through the clone unchanged as well.
    assert Ledger().clone().native_network == ""


def test_native_network_changes_params_hash_only_when_set():
    validators = tuple(digest(f"net-hash-val-{index}") for index in range(4))
    base = ChainParams(chain_id=CHAIN_ID, validators=validators)
    explicit_empty = ChainParams(chain_id=CHAIN_ID, validators=validators,
                                 native_network="")
    assert base.params_hash == explicit_empty.params_hash
    # Empty field is omitted from the committed params payload, so a chain
    # configured before this field existed keeps its params_hash.
    assert base.params_hash == params_hash(CHAIN_ID, validators)

    configured = ChainParams(chain_id=CHAIN_ID, validators=validators,
                             native_network=NETWORK)
    assert configured.params_hash != base.params_hash
    assert configured.params_hash == params_hash(
        CHAIN_ID, validators, native_network=NETWORK)
    with pytest.raises(ChainError):
        ChainParams(chain_id=CHAIN_ID, validators=validators, native_network=7)


def test_legacy_replica_group_without_bundle_digest_is_unchanged():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    coordinate = digest("legacy-coordinate")
    assignment = digest("legacy-assignment")
    replicas = sorted(addresses[1:])
    message = native_replica_group_message(
        coordinate, assignment, replicas, chain_id=CHAIN_ID, nonce=1)
    assert message == canonical.canonical_json({
        "domain": "yuki-native-replica-group/v1",
        "chain_id": CHAIN_ID,
        "nonce": 1,
        "coordinate_digest": coordinate,
        "assignment_id": assignment,
        "replicas": replicas,
    })
    signature = keys[0].sign(message, ctx=TX_CTX).to_bytes().hex()
    payload = native_replica_group_payload(
        keys[0].public_key, coordinate_digest=coordinate,
        assignment_id=assignment, replicas=replicas, network=NETWORK,
        suite=SIGNATURE_SUITE, group_signature=signature)
    assert "bundle_digest" not in payload
    tx = _sign(keys[0], tx_type="NATIVE_REPLICA_GROUP", nonce=1,
               sender=addresses[0], payload=payload)
    chain.produce_block((tx,), timestamp=4, proposer=validators[1])
    record = chain.ledger.native_replica_groups[coordinate]
    assert record.get("bundle_digest", "") == ""
    assert record["assignment_id"] == assignment
    assert record["creator"] == addresses[0]


def test_bundle_job_descriptors_are_validated():
    keys = [HybridKeyPair.generate() for _ in range(3)]
    chain, addresses, validators = _make_chain(keys)
    cases = []

    bad_http = make_bundle(1)
    bad_http["jobs"][0]["source_url"] = "http://example.com/input.txt"
    cases.append(bad_http)

    bad_userinfo = make_bundle(1)
    bad_userinfo["jobs"][0]["source_url"] = (
        "https://user:secret@example.com/input.txt")
    cases.append(bad_userinfo)

    bad_fragment = make_bundle(1)
    bad_fragment["jobs"][0]["source_url"] = (
        "https://example.com/input.txt#fragment")
    cases.append(bad_fragment)

    missing_slice = make_bundle(1)
    del missing_slice["jobs"][0]["slice_sha256"]
    cases.append(missing_slice)

    bad_length = make_bundle(1)
    bad_length["jobs"][0]["byte_length"] = 0
    cases.append(bad_length)

    missing_baseline = make_bundle(1)
    del missing_baseline["jobs"][0]["baseline"]
    cases.append(missing_baseline)

    duplicate_ids = make_bundle(2)
    duplicate_ids["jobs"][1]["job_id"] = duplicate_ids["jobs"][0]["job_id"]
    cases.append(duplicate_ids)

    for bundle in cases:
        envelope = sign_bundle(bundle, keys[0])
        tx = _bundle_tx(keys[0], addresses[0], envelope, 1)
        with pytest.raises(ChainError):
            chain.produce_block((tx,), timestamp=4, proposer=validators[1])
    assert chain.ledger.native_job_bundles == {}


def test_job_bundle_payload_format_is_strict():
    key = HybridKeyPair.generate()
    envelope = sign_bundle(make_bundle(1), key)
    tx = native_job_bundle_transaction(
        envelope, sender=digest("unregistered-sender"), chain_id=CHAIN_ID,
        nonce=1)
    assert tx.tx_type == "NATIVE_JOB_BUNDLE"
    assert set(tx.payload) == {"bundle_digest", "signer_public_key",
                               "bundle", "signature"}
    assert tx.payload["bundle_digest"] == bundle_digest(envelope["bundle"])
    assert tx.body()["payload"]["bundle"] == envelope["bundle"]
    assert "domain" not in tx.payload

    # The alternate envelope-shaped payload is not accepted.
    with pytest.raises(BridgeError):
        native_job_bundle_payload({"domain": "not-the-bundle-domain"})
    with pytest.raises(BridgeError):
        native_job_bundle_payload({"domain": BUNDLE_DOMAIN, "bundle": {}})

    keys = [HybridKeyPair.generate() for _ in range(2)]
    chain, addresses, validators = _make_chain(keys)
    payload = dict(tx.payload)
    payload["domain"] = BUNDLE_DOMAIN
    extra = _sign(keys[0], tx_type="NATIVE_JOB_BUNDLE", nonce=1,
                  sender=addresses[0], payload=payload)
    with pytest.raises(ChainError):
        chain.produce_block((extra,), timestamp=3, proposer=validators[1])
