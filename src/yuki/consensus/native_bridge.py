"""Bridge from a NativeNode settlement manifest to SETTLE transaction payloads.

Supports single- and multi-worker settlement windows while conserving work and
pool totals (charging treasury/audit/surcharge/founder pools exactly once). The
live NativeNode database write path is intentionally not claimed here.
"""
from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal, ROUND_FLOOR
import hashlib

from .. import canonical, job_bundle
from ..crypto.address import address_commitment
from ..crypto.hybrid import HybridPublicKey
from ..replica_beacon import SpotBeacon
from ..replica_referee import RefereeAttestation
from .types import Transaction

UNIT = 10 ** 12
DOMAIN_SETTLE_WORK_ID = b"YUKI/consensus/settle-work-id/v1"
DOMAIN_AUDIT_ID = b"YUKI/consensus/audit-id/v1"
_HEX_LOWER = frozenset("0123456789abcdef")


class BridgeError(ValueError):
    pass


def _hex64(value, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise BridgeError(f"{field} must be 64 lowercase hex characters")
    if any(ch not in _HEX_LOWER for ch in value):
        raise BridgeError(f"{field} must be 64 lowercase hex characters")
    return value


def _hex_bytes(value, field: str) -> str:
    """Validate non-empty lowercase hex of even length (keys/signatures)."""
    if not isinstance(value, str) or not value:
        raise BridgeError(f"{field} must be a non-empty lowercase hex string")
    if len(value) % 2 or any(ch not in _HEX_LOWER for ch in value):
        raise BridgeError(
            f"{field} must be lowercase hex with an even number of characters")
    return value


def _plain(value):
    """Thaw a frozen transaction-payload value into plain JSON types."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _units(value, field: str, *, allow_zero: bool = False) -> int:
    try:
        amount = Decimal(str(value))
    except Exception as exc:
        raise BridgeError(f"{field} is not a decimal amount") from exc
    if not amount.is_finite() or amount < 0 or (amount == 0 and not allow_zero):
        raise BridgeError(f"{field} must be {'non-negative' if allow_zero else 'positive'}")
    units = int((amount * UNIT).to_integral_value(rounding=ROUND_FLOOR))
    if units == 0 and not allow_zero:
        raise BridgeError(f"{field} rounds to zero units")
    return units


def _amount(value, field: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, dict):
        value = value.get("amount")
    if value is None:
        if allow_zero:
            return 0
        raise BridgeError(f"{field} is missing")
    return _units(value, field, allow_zero=allow_zero)


def _entry_allocation(entry: dict) -> int:
    has_allocation = "allocation" in entry and entry["allocation"] is not None
    has_amount = "amount" in entry and entry["amount"] is not None
    if not has_allocation and not has_amount:
        raise BridgeError("manifest entry has no allocation/amount")
    if has_allocation and has_amount:
        alloc_units = _units(entry["allocation"], "allocation")
        amount_units = _units(entry["amount"], "amount")
        if alloc_units != amount_units:
            raise BridgeError("manifest entry allocation and amount do not match")
        return alloc_units
    if has_allocation:
        return _units(entry["allocation"], "allocation")
    return _units(entry["amount"], "amount")


def native_register_payload(public_key, *, network: str, suite: str) -> dict:
    """Build a NATIVE_REGISTER payload and its address-commitment sender."""
    if not isinstance(public_key, HybridPublicKey):
        raise BridgeError("public_key must be a HybridPublicKey")
    if not isinstance(network, str) or not network:
        raise BridgeError("network must be a non-empty string")
    if not isinstance(suite, str) or not suite:
        raise BridgeError("suite must be a non-empty string")
    return {"public_key": public_key.to_bytes().hex(),
            "network": network, "suite": suite}


def native_register_address(public_key, *, network: str, suite: str) -> str:
    return address_commitment(
        public_key, network=network, suite=suite).hex()


def native_job_bundle_payload(envelope) -> dict:
    """Build a NATIVE_JOB_BUNDLE payload from a ``job_bundle.sign_bundle`` envelope.

    The consensus transaction uses explicit fields instead of the envelope's
    ``domain`` key: the ``yuki-job-bundle/v1`` domain is implied by the
    transaction type.  The resulting payload is::

        {"bundle_digest": <64 hex>, "signer_public_key": <hex>,
         "bundle": {...}, "signature": <hex>}

    ``bundle_digest`` is ``job_bundle.bundle_digest(bundle)`` and ``signature``
    is the envelope signature over the canonical bundle bytes (the ledger
    re-verifies the signature plus the chain/network binding fields with
    ``job_bundle.verify_bundle``).  Chain/network bindings are not top-level
    payload fields: they live inside the signed bundle so the digest covers
    them too.
    """
    if not isinstance(envelope, Mapping):
        raise BridgeError("signed bundle must be an object")
    if envelope.get("domain") != job_bundle.DOMAIN:
        raise BridgeError("signed bundle has the wrong domain")
    bundle = envelope.get("bundle")
    if not isinstance(bundle, Mapping):
        raise BridgeError("signed bundle is missing its bundle object")
    signer = _hex_bytes(envelope.get("signer_public_key"), "signer_public_key")
    signature = _hex_bytes(envelope.get("signature"), "signature")
    plain = _plain(bundle)
    try:
        digest = job_bundle.bundle_digest(plain)
    except job_bundle.BundleSignatureError as exc:
        raise BridgeError(f"bundle is not canonical JSON: {exc}") from exc
    return {
        "bundle_digest": digest,
        "signer_public_key": signer,
        "bundle": plain,
        "signature": signature,
    }


def native_job_bundle_transaction(envelope, *, sender: str, chain_id: int,
                                  nonce: int, signature: str = "") -> Transaction:
    """Create a signed-ready NATIVE_JOB_BUNDLE transaction (signature optional)."""
    payload = native_job_bundle_payload(envelope)
    return Transaction(
        tx_type="NATIVE_JOB_BUNDLE", chain_id=int(chain_id), nonce=int(nonce),
        sender=_hex64(sender, "sender"), payload=payload, signature=signature)


def native_replica_group_message(coordinate_digest: str,
                                 assignment_id: str,
                                 replicas, *, chain_id: int,
                                 nonce: int,
                                 bundle_digest: str | None = None) -> bytes:
    """Canonical bytes signed by a replica-group creator.

    ``bundle_digest`` is included only when the group references a registered
    job bundle, so the legacy message (no bundle) is byte-for-byte unchanged.
    """
    cleaned = sorted(_hex64(item, "replica") for item in replicas)
    message = {
        "domain": "yuki-native-replica-group/v1",
        "chain_id": int(chain_id),
        "nonce": int(nonce),
        "coordinate_digest": _hex64(coordinate_digest, "coordinate_digest"),
        "assignment_id": _hex64(assignment_id, "assignment_id"),
        "replicas": cleaned,
    }
    if bundle_digest is not None:
        message["bundle_digest"] = _hex64(bundle_digest, "bundle_digest")
    return canonical.canonical_json(message)


def native_replica_group_payload(public_key, *, coordinate_digest: str,
                                 assignment_id: str, replicas,
                                 network: str, suite: str,
                                 group_signature: str,
                                 bundle_digest: str | None = None) -> dict:
    if not isinstance(public_key, HybridPublicKey):
        raise BridgeError("public_key must be a HybridPublicKey")
    if not isinstance(network, str) or not network:
        raise BridgeError("network must be a non-empty string")
    if not isinstance(suite, str) or not suite:
        raise BridgeError("suite must be a non-empty string")
    payload = {
        "coordinate_digest": coordinate_digest,
        "assignment_id": assignment_id,
        "replicas": sorted(_hex64(item, "replica") for item in replicas),
        "network": network,
        "suite": suite,
        "requester_public_key": public_key.to_bytes().hex(),
        "group_signature": group_signature,
    }
    if bundle_digest is not None:
        payload["bundle_digest"] = _hex64(bundle_digest, "bundle_digest")
    return payload


def native_beacon_payload(beacon: SpotBeacon, *, public_key: HybridPublicKey,
                          suite: str, signature: bytes) -> dict:
    """Build a NATIVE_BEACON payload from a signed ``SpotBeacon`` body.

    ``chain_id`` and ``network`` are copied from the signed beacon instead of
    being supplied separately, so the transaction payload cannot claim a
    different chain/network than the signature covers.  The ledger requires the
    payload ``chain_id`` to equal the transaction's and, when the chain
    configures ``native_network``, the payload network to equal it.
    """
    if not isinstance(beacon, SpotBeacon):
        raise BridgeError("beacon must be a SpotBeacon")
    if not isinstance(public_key, HybridPublicKey):
        raise BridgeError("public_key must be a HybridPublicKey")
    if not isinstance(suite, str) or not suite:
        raise BridgeError("suite must be a non-empty string")
    if not isinstance(signature, bytes) or not signature:
        raise BridgeError("signature must be non-empty bytes")
    return {
        "height": beacon.height,
        "value": beacon.value.hex(),
        "chain_id": beacon.chain_id,
        "network": beacon.network,
        "suite": suite,
        "public_key": public_key.to_bytes().hex(),
        "beacon_signature": signature.hex(),
    }


def native_referee_attestation_payload(
    attestation: RefereeAttestation,
    *,
    referee_public_key: HybridPublicKey,
    suite: str,
    signature: bytes,
) -> dict:
    """Build a NATIVE_REFEREE_ATTESTATION payload from a signed attestation.

    The ``chain_id``/``network`` expected by the ledger live inside the signed
    attestation body; the builder refuses a body whose ``referee`` field is not
    the commitment of ``referee_public_key`` under that network and suite.
    """
    if not isinstance(attestation, RefereeAttestation):
        raise BridgeError("attestation must be a RefereeAttestation")
    if not isinstance(referee_public_key, HybridPublicKey):
        raise BridgeError("referee_public_key must be a HybridPublicKey")
    if not isinstance(suite, str) or not suite:
        raise BridgeError("suite must be a non-empty string")
    if not isinstance(signature, bytes) or not signature:
        raise BridgeError("signature must be non-empty bytes")
    expected_referee = address_commitment(
        referee_public_key, network=attestation.network, suite=suite)
    if expected_referee != attestation.referee:
        raise BridgeError(
            "referee address is not the public key/network/suite commitment")
    return {
        "coordinate_digest": attestation.coordinate_digest,
        "slot": attestation.slot,
        "evidence_digest": attestation.evidence_digest,
        "checkpoint_sha256": attestation.checkpoint_sha256,
        "result_digest": attestation.result_digest,
        "passed": attestation.passed,
        "replay_digest": attestation.replay_digest,
        "referee_public_key": referee_public_key.to_bytes().hex(),
        "network": attestation.network,
        "chain_id": attestation.chain_id,
        "suite": suite,
        "attestation_signature": signature.hex(),
    }


def native_anchor_payload(export: dict) -> dict:
    """Build a NATIVE_ANCHOR payload from a native_export result."""
    if not isinstance(export, dict):
        raise BridgeError("export must be an object")
    digest = _hex64(export.get("state_digest"), "state_digest")
    anchor_id = hashlib.sha256(
        canonical.tagged(b"YUKI/consensus/native-anchor-id/v1",
                         digest.encode())).hexdigest()
    return {"anchor_id": anchor_id, "digest": digest}


def native_anchor_transaction(export: dict, *, sender: str, chain_id: int,
                              nonce: int, signature: str = "") -> Transaction:
    """Create a signed-ready NATIVE_ANCHOR transaction (signature optional)."""
    payload = native_anchor_payload(export)
    return Transaction(
        tx_type="NATIVE_ANCHOR", chain_id=int(chain_id), nonce=int(nonce),
        sender=_hex64(sender, "sender"), payload=payload, signature=signature)


def derive_work_id(manifest_digest: str, work_unit_id: str, account: str) -> str:
    """Derive a deterministic 64-lowercase-hex SETTLE work_id."""
    digest = _hex64(manifest_digest, "manifest digest")
    if not isinstance(work_unit_id, str) or not work_unit_id.strip():
        raise BridgeError("work_unit_id must be a non-empty string")
    worker = _hex64(account, "account")
    payload = canonical.canonical_json({
        "manifest_digest": digest,
        "work_unit_id": work_unit_id,
        "account": worker,
    })
    return hashlib.sha256(
        canonical.tagged(DOMAIN_SETTLE_WORK_ID, payload)
    ).hexdigest()


def settlement_payloads_from_manifest(
    manifest: dict,
    *,
    worker_accounts: Mapping[str, str] | None = None,
    treasury_account: str,
    audit_account: str,
    founder_account: str,
    include_audit_pool: bool = True,
) -> list[dict]:
    """Build one SETTLE payload per positive worker allocation in a manifest."""
    if not isinstance(manifest, dict):
        raise BridgeError("manifest must be an object")
    if worker_accounts is not None and not isinstance(worker_accounts, Mapping):
        raise BridgeError("worker_accounts must be a mapping")

    treasury_addr = _hex64(treasury_account, "treasury_account")
    audit_addr = _hex64(audit_account, "audit_account")
    founder_addr = _hex64(founder_account, "founder_account")
    pool_accounts = {treasury_addr, audit_addr, founder_addr}
    if len(pool_accounts) != 3:
        raise BridgeError("pool accounts must be distinct")

    raw_digest = manifest.get("digest")
    raw_manifest_digest = manifest.get("manifest_digest")
    if (raw_digest is not None and raw_manifest_digest is not None
            and raw_digest != raw_manifest_digest):
        raise BridgeError("manifest digest and manifest_digest do not match")
    manifest_digest = _hex64(
        raw_digest if raw_digest is not None else raw_manifest_digest,
        "manifest digest",
    )

    entries = manifest.get("entries")
    if not isinstance(entries, (list, tuple)) or not entries:
        raise BridgeError("manifest must contain at least one positive worker entry")

    treasury_units = _amount(manifest.get("treasury"), "treasury", allow_zero=True)
    audit_units = (
        _amount(manifest.get("audit"), "audit", allow_zero=True)
        + _amount(manifest.get("surcharge"), "surcharge", allow_zero=True)
    )
    founder_units = _amount(manifest.get("founder"), "founder", allow_zero=True)

    payloads: list[dict] = []
    seen_work_unit_ids: set[str] = set()
    seen_work_ids: set[str] = set()

    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise BridgeError("manifest entry is malformed")

        work_unit_id = entry.get("work_unit_id")
        if not isinstance(work_unit_id, str) or not work_unit_id.strip():
            raise BridgeError("manifest entry work_unit_id must be a non-empty string")
        if work_unit_id in seen_work_unit_ids:
            raise BridgeError(f"duplicate work_unit_id: {work_unit_id!r}")

        work_units = _entry_allocation(entry)

        entry_account = entry.get("account")
        if worker_accounts is not None:
            if work_unit_id not in worker_accounts:
                raise BridgeError(f"missing worker account for work_unit_id {work_unit_id!r}")
            mapped_account = _hex64(worker_accounts[work_unit_id], "worker account")
            if entry_account is not None:
                entry_addr = _hex64(entry_account, "entry account")
                if entry_addr != mapped_account:
                    raise BridgeError("worker account does not match manifest entry account")
                worker_addr = entry_addr
            else:
                worker_addr = mapped_account
        else:
            worker_addr = _hex64(entry_account, "entry account")

        if worker_addr in pool_accounts:
            raise BridgeError("worker account must be distinct from pool accounts")

        work_id = derive_work_id(manifest_digest, work_unit_id, worker_addr)
        if work_id in seen_work_ids:
            raise BridgeError(f"duplicate work_id: {work_id}")

        seen_work_unit_ids.add(work_unit_id)
        seen_work_ids.add(work_id)

        payloads.append({
            "work_id": work_id,
            "manifest_digest": manifest_digest,
            "worker": worker_addr,
            "work": work_units,
            "treasury_account": treasury_addr,
            "treasury": treasury_units if index == 0 else 0,
            "audit_account": audit_addr,
            "audit": (audit_units if index == 0 and include_audit_pool else 0),
            "founder_account": founder_addr,
            "founder": founder_units if index == 0 else 0,
        })

    if not payloads:
        raise BridgeError("manifest must contain at least one positive worker entry")
    return payloads


def derive_audit_id(manifest_digest: str, auditor: str) -> str:
    digest = _hex64(manifest_digest, "manifest digest")
    account = _hex64(auditor, "auditor account")
    return hashlib.sha256(canonical.tagged(
        DOMAIN_AUDIT_ID,
        canonical.canonical_json({
            "manifest_digest": digest,
            "auditor": account,
        }),
    )).hexdigest()


def audit_settlement_payloads_from_manifest(
    manifest: dict,
    auditor_allocations: Mapping[str, str | int],
) -> list[dict]:
    """Split the manifest audit pool into canonical auditor payouts."""
    if not isinstance(manifest, dict):
        raise BridgeError("manifest must be an object")
    raw_digest = manifest.get("digest")
    raw_manifest_digest = manifest.get("manifest_digest")
    if (raw_digest is not None and raw_manifest_digest is not None
            and raw_digest != raw_manifest_digest):
        raise BridgeError("manifest digest and manifest_digest do not match")
    manifest_digest = _hex64(
        raw_digest if raw_digest is not None else raw_manifest_digest,
        "manifest digest",
    )
    if not isinstance(auditor_allocations, Mapping) or not auditor_allocations:
        raise BridgeError("auditor_allocations must be a non-empty mapping")
    total_units = (
        _amount(manifest.get("audit"), "audit", allow_zero=True)
        + _amount(manifest.get("surcharge"), "surcharge", allow_zero=True)
    )
    payloads = []
    allocated = 0
    seen_ids = set()
    seen_accounts = set()
    for auditor, value in auditor_allocations.items():
        account = _hex64(auditor, "auditor account")
        if account in seen_accounts:
            raise BridgeError("duplicate auditor account")
        seen_accounts.add(account)
        amount = _units(value, "auditor allocation")
        allocated += amount
        audit_id = derive_audit_id(manifest_digest, account)
        if audit_id in seen_ids:
            raise BridgeError("duplicate audit_id")
        seen_ids.add(audit_id)
        payloads.append({
            "manifest_digest": manifest_digest,
            "audit_id": audit_id,
            "auditor": account,
            "amount": amount,
        })
    if allocated != total_units:
        raise BridgeError(
            f"auditor allocations ({allocated}) do not match audit pool ({total_units})")
    return payloads


def settlement_payload_from_manifest(
    manifest: dict, *, worker: str, treasury_account: str,
    audit_account: str, founder_account: str,
) -> dict:
    """Build one SETTLE payload for a single-worker sealed manifest."""
    if not isinstance(manifest, dict):
        raise BridgeError("manifest must be an object")
    entries = manifest.get("entries")
    if not isinstance(entries, (list, tuple)) or len(entries) != 1:
        raise BridgeError("only single-worker manifests are supported")
    entry = entries[0]
    if not isinstance(entry, dict):
        raise BridgeError("manifest entry is malformed")
    worker_addr = _hex64(worker, "worker")
    work_unit_id = entry.get("work_unit_id")
    normalized_manifest = manifest
    if work_unit_id is None:
        work_unit_id = "single-worker"
        normalized_entry = dict(entry)
        normalized_entry["work_unit_id"] = work_unit_id
        normalized_manifest = dict(manifest)
        normalized_manifest["entries"] = [normalized_entry]
    elif not isinstance(work_unit_id, str) or not work_unit_id.strip():
        raise BridgeError("manifest entry work_unit_id must be a non-empty string")
    payloads = settlement_payloads_from_manifest(
        normalized_manifest,
        worker_accounts={work_unit_id: worker_addr},
        treasury_account=treasury_account,
        audit_account=audit_account,
        founder_account=founder_account,
    )
    return payloads[0]
