"""Deterministic account ledger for the native-consensus prototype.

This is intentionally small: integer balances, per-account nonces, transfers and
a canonical Merkle root over sorted account entries. It is the first executable
state machine behind the block types; it is not yet wired into ``NativeNode`` or
the Yuki reward ledger.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Mapping
from urllib.parse import urlsplit

from .. import SIGNATURE_SUITE, canonical, job_bundle, merkle
from ..crypto.address import address_commitment
from ..datafetch import MAX_SLICE_BYTES
from ..replica_beacon import SpotBeacon, verify_beacon
from ..replica_referee import RefereeAttestation, verify_attestation
from ..crypto.hybrid import HybridPublicKey
from .signing import TX_CTX, verify_signature
from .types import ConsensusError, Transaction

DOMAIN_LEDGER_EMPTY = b"YUKI/consensus/ledger-empty/v1"
DOMAIN_NATIVE_REPLICA_COMMIT = b"YUKI/consensus/native-replica-commit/v1"
EMPTY_LEDGER_ROOT = hashlib.sha256(
    canonical.tagged(DOMAIN_LEDGER_EMPTY, b"empty")).digest()
MAX_BALANCE = 2**63 - 1
_HEX_LOWER = frozenset("0123456789abcdef")


class LedgerError(ConsensusError):
    pass


def _account(value: str, field_name: str = "account") -> str:
    if not isinstance(value, str):
        raise LedgerError(f"{field_name} must be a string")
    if len(value) != 64:
        raise LedgerError(f"{field_name} must be a 64-character digest")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise LedgerError(f"{field_name} must be valid hex") from exc
    if value != value.lower():
        raise LedgerError(f"{field_name} must be lowercase")
    return value


def _amount(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerError("amount must be an integer")
    if value <= 0 or value > MAX_BALANCE:
        raise LedgerError("amount must be in [1, 2^63-1]")
    return value


def _amount_or_zero(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerError("amount must be an integer")
    if value < 0 or value > MAX_BALANCE:
        raise LedgerError("amount must be in [0, 2^63-1]")
    return value


def _lower_hex(value, field_name: str) -> str:
    """Validate a non-empty lowercase hex string of even length."""
    if not isinstance(value, str) or not value:
        raise LedgerError(f"{field_name} must be a non-empty lowercase hex string")
    if len(value) % 2 or any(char not in _HEX_LOWER for char in value):
        raise LedgerError(
            f"{field_name} must be lowercase hex with an even number of characters")
    return value


def _payload_chain_id(value, field_name: str = "chain_id") -> int:
    """Validate a payload chain id that must equal the transaction chain id."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LedgerError(f"{field_name} must be a non-negative integer")
    return value


def _payload_text(value, field_name: str) -> str:
    """Validate a non-empty string payload field used in signed bindings."""
    if not isinstance(value, str) or not value:
        raise LedgerError(f"{field_name} must be a non-empty string")
    return value


def _plain_value(value):
    """Thaw a frozen transaction-payload value into plain JSON types.

    ``Transaction`` stores payloads as ``MappingProxyType``/tuples (see
    :mod:`yuki.consensus.types`); the job-bundle helpers expect ordinary dicts
    and lists because they re-encode the value canonically.
    """
    if isinstance(value, Mapping):
        return {key: _plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    return value


def _job_source_url(value) -> str:
    """Structural URL policy for a signed bundle job (never resolves DNS)."""
    if not isinstance(value, str) or not value:
        raise LedgerError("job source_url must be a non-empty string")
    if any(ord(char) <= 0x20 or ord(char) == 0x7F for char in value):
        raise LedgerError(
            "job source_url must not contain whitespace or control characters")
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        raise LedgerError(f"job source_url is not a valid URL: {exc}") from exc
    if parts.scheme != "https":
        raise LedgerError("job source_url must use the https scheme")
    if not parts.hostname:
        raise LedgerError("job source_url must include a hostname")
    if parts.username is not None or parts.password is not None:
        raise LedgerError("job source_url must not contain userinfo")
    if parts.fragment:
        raise LedgerError("job source_url must not contain a fragment")
    return value


def _job_bundle_job_ids(bundle: Mapping) -> tuple[str, ...]:
    """Validate the job descriptors of a signed bundle and return their ids."""
    jobs = bundle.get("jobs")
    if not isinstance(jobs, (list, tuple)) or not jobs:
        raise LedgerError("job bundle must contain a non-empty jobs list")
    job_ids: list[str] = []
    seen: set[str] = set()
    for index, job in enumerate(jobs):
        if not isinstance(job, Mapping):
            raise LedgerError(f"job bundle job {index} must be an object")
        job_id = _account(job.get("job_id"), "job_id")
        _account(job.get("slice_sha256"), "slice_sha256")
        _job_source_url(job.get("source_url"))
        byte_start = job.get("byte_start")
        if (isinstance(byte_start, bool) or not isinstance(byte_start, int)
                or byte_start < 0):
            raise LedgerError("job byte_start must be a non-negative integer")
        byte_length = job.get("byte_length")
        if (isinstance(byte_length, bool) or not isinstance(byte_length, int)
                or not 1 <= byte_length <= MAX_SLICE_BYTES):
            raise LedgerError(
                "job byte_length must be an integer in [1, MAX_SLICE_BYTES]")
        config = job.get("config")
        if not isinstance(config, Mapping) or not config:
            raise LedgerError("job config must be a non-empty object")
        baseline = job.get("baseline")
        if not isinstance(baseline, Mapping):
            raise LedgerError("job baseline must be an object")
        _account(baseline.get("baseline_file_sha256"), "baseline_file_sha256")
        _account(baseline.get("baseline_weights_digest"),
                 "baseline_weights_digest")
        if job_id in seen:
            raise LedgerError("job bundle contains duplicate job ids")
        seen.add(job_id)
        job_ids.append(job_id)
    return tuple(job_ids)


@dataclass
class Account:
    balance: int = 0
    nonce: int = 0
    public_key: str = ""

    def entry(self) -> dict:
        return {"balance": self.balance, "nonce": self.nonce,
                "public_key": self.public_key}


class Ledger:
    """Mutable ledger state with an immutable snapshot method."""

    def __init__(self, accounts: Mapping[str, Account] | None = None, *,
                 require_signatures: bool = False,
                 settlement_cap: int | None = None,
                 native_referee_accounts: tuple[str, ...] = (),
                 native_arbitrator: str = "",
                 native_treasury: str = "",
                 native_beacon_operator: str = "",
                 native_bundle_signer: str = "",
                 native_network: str = "") -> None:
        self.accounts: dict[str, Account] = {}
        self.settled_works: set[str] = set()
        self.settled_audits: set[str] = set()
        self.manifest_audit_modes: dict[str, str] = {}
        self.native_anchors: dict[str, str] = {}
        self.native_beacons: dict[int, str] = {}
        self.native_job_bundles: dict[str, dict] = {}
        self.native_replica_groups: dict[str, dict] = {}
        self.native_challenges: dict[tuple[str, str], dict] = {}
        self.native_replica_commits: dict[tuple[str, int], dict] = {}
        self.native_replica_reveals: dict[tuple[str, int], dict] = {}
        self.native_referee_attestations: dict[tuple[str, int, str], dict] = {}
        self.native_replica_weights: dict[str, dict] = {}
        self.native_replica_finalized: dict[str, dict] = {}
        self.native_replica_works: dict[str, dict] = {}
        self.native_replica_sealed: dict[str, dict] = {}
        self.native_replica_settlements: dict[str, dict] = {}
        self.native_replica_slashes: dict[tuple[str, int], dict] = {}
        self.settled_total = 0
        if settlement_cap is not None and (
                isinstance(settlement_cap, bool)
                or not isinstance(settlement_cap, int)
                or settlement_cap < 0):
            raise LedgerError("settlement_cap must be a non-negative integer")
        self.settlement_cap = settlement_cap
        self.require_signatures = bool(require_signatures)
        self.native_referee_accounts = tuple(native_referee_accounts)
        self.native_arbitrator = native_arbitrator
        self.native_treasury = native_treasury
        self.native_beacon_operator = native_beacon_operator
        self.native_bundle_signer = native_bundle_signer
        if not isinstance(native_network, str):
            raise LedgerError("native_network must be a string")
        self.native_network = native_network
        if accounts:
            for key, value in accounts.items():
                self.accounts[_account(key)] = Account(
                    balance=int(value.balance), nonce=int(value.nonce),
                    public_key=str(value.public_key))

    def clone(self) -> "Ledger":
        clone = Ledger(
            self.accounts, require_signatures=self.require_signatures,
            settlement_cap=self.settlement_cap,
            native_referee_accounts=self.native_referee_accounts,
            native_arbitrator=self.native_arbitrator,
            native_treasury=self.native_treasury,
            native_beacon_operator=self.native_beacon_operator,
            native_bundle_signer=self.native_bundle_signer,
            native_network=self.native_network)
        clone.settled_works = set(self.settled_works)
        clone.settled_audits = set(self.settled_audits)
        clone.manifest_audit_modes = dict(self.manifest_audit_modes)
        clone.native_anchors = dict(self.native_anchors)
        clone.native_beacons = dict(self.native_beacons)
        clone.native_job_bundles = {
            key: dict(value) for key, value in self.native_job_bundles.items()}
        clone.native_replica_groups = {
            key: dict(value) for key, value in self.native_replica_groups.items()}
        clone.native_challenges = {
            key: dict(value) for key, value in self.native_challenges.items()}
        clone.native_replica_commits = {
            key: dict(value) for key, value in self.native_replica_commits.items()}
        clone.native_replica_reveals = {
            key: dict(value) for key, value in self.native_replica_reveals.items()}
        clone.native_referee_attestations = {
            key: dict(value)
            for key, value in self.native_referee_attestations.items()}
        clone.native_replica_weights = {
            key: dict(value) for key, value in self.native_replica_weights.items()}
        clone.native_replica_finalized = {
            key: dict(value) for key, value in self.native_replica_finalized.items()}
        clone.native_replica_works = {
            key: dict(value) for key, value in self.native_replica_works.items()}
        clone.native_replica_sealed = {
            key: dict(value) for key, value in self.native_replica_sealed.items()}
        clone.native_replica_settlements = {
            key: dict(value) for key, value in self.native_replica_settlements.items()}
        clone.native_replica_slashes = {
            key: dict(value) for key, value in self.native_replica_slashes.items()}
        clone.settled_total = self.settled_total
        return clone

    def balance(self, account: str) -> int:
        return self.accounts.get(_account(account), Account()).balance

    def nonce(self, account: str) -> int:
        return self.accounts.get(_account(account), Account()).nonce

    def credit(self, account: str, amount: int,
               public_key: HybridPublicKey | None = None) -> None:
        """Trusted genesis/faucet primitive; not a transaction type."""
        address = _account(account)
        value = _amount(amount)
        current = self.accounts.get(address, Account())
        if current.balance + value > MAX_BALANCE:
            raise LedgerError("balance overflow")
        key_hex = current.public_key
        if public_key is not None:
            if not isinstance(public_key, HybridPublicKey):
                raise LedgerError("public_key must be a HybridPublicKey")
            key_hex = public_key.to_bytes().hex()
        self.accounts[address] = Account(
            current.balance + value, current.nonce, key_hex)

    def root(self) -> bytes:
        if not self.accounts:
            return EMPTY_LEDGER_ROOT
        items = []
        for account in sorted(self.accounts):
            state = self.accounts[account]
            if state.balance < 0 or state.nonce < 0:
                raise LedgerError("negative account state")
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-account/v1",
                "account": account,
                "balance": state.balance,
                "nonce": state.nonce,
                "public_key": state.public_key,
            }))
        for work_id in sorted(self.settled_works):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-settled-work/v1",
                "work_id": work_id,
            }))
        for audit_id in sorted(self.settled_audits):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-settled-audit/v1",
                "audit_id": audit_id,
            }))
        for digest, mode in sorted(self.manifest_audit_modes.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-manifest-audit-mode/v1",
                "manifest_digest": digest,
                "mode": mode,
            }))
        for anchor_id, digest in sorted(self.native_anchors.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-anchor/v1",
                "anchor_id": anchor_id,
                "digest": digest,
            }))
        for height, value in sorted(self.native_beacons.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-beacon/v1",
                "height": height,
                "value": value,
            }))
        for bundle_digest, record in sorted(self.native_job_bundles.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-job-bundle/v1",
                "bundle_digest": bundle_digest,
                "signer": record["signer"],
                "jobs": list(record["jobs"]),
            }))
        for coordinate, record in sorted(self.native_replica_groups.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-replica-group/v1",
                "coordinate_digest": coordinate,
                "assignment_id": record["assignment_id"],
                "replicas": list(record["replicas"]),
                "creator": record["creator"],
                "bundle_digest": record.get("bundle_digest", ""),
            }))
        for (coordinate, challenger), record in sorted(
                self.native_challenges.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-challenge/v1",
                "coordinate_digest": coordinate,
                "challenger": challenger,
                "reason": record["reason"],
                "bond_amount": record["bond_amount"],
                "status": record.get("status", "pending"),
            }))
        for (coordinate, slot), record in sorted(
                self.native_replica_commits.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-replica-commit/v1",
                "coordinate_digest": coordinate,
                "slot": slot,
                "worker": record["worker"],
                "commitment": record["commitment"],
            }))
        for (coordinate, slot), record in sorted(
                self.native_replica_reveals.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-replica-reveal/v1",
                "coordinate_digest": coordinate,
                "slot": slot,
                "worker": record["worker"],
                "delta_digest": record["delta_digest"],
                "nonce": record["nonce"],
            }))
        for (coordinate, slot, referee), record in sorted(
                self.native_referee_attestations.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-referee/v1",
                "coordinate_digest": coordinate,
                "slot": slot,
                "referee": referee,
                "passed": record["passed"],
                "replay_digest": record["replay_digest"],
                "evidence_digest": record["evidence_digest"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "result_digest": record["result_digest"],
            }))
        for coordinate, record in sorted(self.native_replica_weights.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-replica-weights/v1",
                "coordinate_digest": coordinate,
                "total_weight": record["total_weight"],
                "shares": list(record["shares"]),
            }))
        for coordinate, record in sorted(self.native_replica_finalized.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-replica-finalized/v1",
                "coordinate_digest": coordinate,
                "total_weight": record["total_weight"],
            }))
        for coordinate, record in sorted(self.native_replica_works.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-replica-works/v1",
                "coordinate_digest": coordinate,
                "work_ids": list(record["work_ids"]),
                "shares": list(record["shares"]),
            }))
        for coordinate, record in sorted(self.native_replica_sealed.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-replica-sealed/v1",
                "coordinate_digest": coordinate,
                "work_ids": list(record["work_ids"]),
                "shares": list(record["shares"]),
            }))
        for coordinate, record in sorted(
                self.native_replica_settlements.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-replica-settlement/v1",
                "coordinate_digest": coordinate,
                "total": record["total"],
                "reserve": record["reserve"],
            }))
        for (coordinate, slot), record in sorted(
                self.native_replica_slashes.items()):
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-native-replica-slash/v1",
                "coordinate_digest": coordinate,
                "slot": slot,
                "worker": record["worker"],
                "amount": record["amount"],
            }))
        if self.settled_total:
            items.append(canonical.canonical_json({
                "domain": "yuki-consensus-settled-total/v1",
                "total": self.settled_total,
            }))
        return merkle.root_of_data(items)

    def root_hex(self) -> str:
        return self.root().hex()

    @staticmethod
    def replica_commitment(coordinate: str, slot: int, worker: str,
                          delta_digest: str, nonce: str) -> str:
        return hashlib.sha256(canonical.tagged(
            DOMAIN_NATIVE_REPLICA_COMMIT,
            canonical.canonical_json({
                "coordinate_digest": coordinate,
                "slot": slot,
                "worker": worker,
                "delta_digest": delta_digest,
                "nonce": nonce,
            }))).hexdigest()

    def apply(self, tx: Transaction) -> None:
        if tx.tx_type not in ("TRANSFER", "SETTLE", "AUDIT_SETTLE",
                              "NATIVE_ANCHOR", "NATIVE_REGISTER",
                              "NATIVE_BEACON", "NATIVE_JOB_BUNDLE",
                              "NATIVE_REPLICA_GROUP",
                              "NATIVE_CHALLENGE", "NATIVE_REPLICA_COMMIT",
                              "NATIVE_REPLICA_REVEAL",
                              "NATIVE_REFEREE_ATTESTATION",
                              "NATIVE_REPLICA_WEIGHTS",
                              "NATIVE_CHALLENGE_RESOLVE",
                              "NATIVE_REPLICA_FINALIZE",
                              "NATIVE_REPLICA_MATERIALIZE",
                              "NATIVE_REPLICA_SEAL",
                              "NATIVE_REPLICA_SETTLE",
                              "NATIVE_REPLICA_SLASH"):
            raise LedgerError(f"unsupported transaction type: {tx.tx_type}")
        payload = tx.payload
        if tx.tx_type == "NATIVE_REPLICA_SLASH":
            if set(payload) != {"coordinate_digest", "slot"}:
                raise LedgerError(
                    "NATIVE_REPLICA_SLASH requires coordinate_digest,slot")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            group = self.native_replica_groups.get(coordinate)
            if group is None:
                raise LedgerError("replica group does not exist")
            slot = payload["slot"]
            if (isinstance(slot, bool) or not isinstance(slot, int)
                    or not 0 <= slot < len(group["replicas"])):
                raise LedgerError("slash slot is out of range")
            if (coordinate, slot) in self.native_replica_slashes:
                raise LedgerError("slot was already slashed")
            if coordinate in self.native_replica_settlements:
                raise LedgerError("replica group is already settled")
            if not any(
                    coord == coordinate and record.get("status") == "upheld"
                    for (coord, _challenger), record
                    in self.native_challenges.items()):
                raise LedgerError("no upheld challenge for this group")
            weights = self.native_replica_weights.get(coordinate)
            if weights is None:
                raise LedgerError("replica weights are not set")
            amount = int(weights["shares"][slot])
            if amount <= 0:
                raise LedgerError("slot share is zero")
            worker = group["replicas"][slot]
            sender = _account(tx.sender, "sender")
            expected_resolver = self.native_arbitrator or group["creator"]
            if sender != expected_resolver:
                raise LedgerError("only the configured arbitrator can slash")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("creator account does not exist")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not account.public_key or not tx.signature:
                raise LedgerError("slash must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid creator public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid slash signature")
            account.nonce += 1
            self.native_replica_slashes[(coordinate, slot)] = {
                "worker": worker, "amount": amount}
            return
        if tx.tx_type == "NATIVE_REPLICA_SETTLE":
            if set(payload) != {"coordinate_digest"}:
                raise LedgerError(
                    "NATIVE_REPLICA_SETTLE requires coordinate_digest")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            group = self.native_replica_groups.get(coordinate)
            if group is None:
                raise LedgerError("replica group does not exist")
            if coordinate not in self.native_replica_sealed:
                raise LedgerError("replica works are not sealed")
            if coordinate in self.native_replica_settlements:
                raise LedgerError("replica works are already settled")
            if not self.native_treasury:
                raise LedgerError("no native settlement reserve is configured")
            reserve = self.native_treasury
            reserve_account = self.accounts.get(reserve)
            if reserve_account is None:
                raise LedgerError("settlement reserve account does not exist")
            weights = self.native_replica_weights.get(coordinate)
            if weights is None:
                raise LedgerError("replica weights are not set")
            shares = tuple(weights["shares"])
            slashed_slots = {
                slot for (coord, slot) in self.native_replica_slashes
                if coord == coordinate}
            paid_shares = [
                share if slot not in slashed_slots else 0
                for slot, share in enumerate(shares)]
            total = sum(paid_shares)
            if reserve_account.balance < total:
                raise LedgerError("settlement reserve balance is insufficient")
            sender = _account(tx.sender, "sender")
            if sender != group["creator"]:
                raise LedgerError("only the roster creator can settle")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("creator account does not exist")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not account.public_key or not tx.signature:
                raise LedgerError("settle must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid creator public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid settle signature")
            for slot, share in enumerate(paid_shares):
                if share <= 0:
                    continue
                worker = group["replicas"][slot]
                worker_account = self.accounts.get(worker)
                if worker_account is None:
                    raise LedgerError("replica worker account does not exist")
                if worker_account.balance + share > MAX_BALANCE:
                    raise LedgerError("settlement balance overflow")
                worker_account.balance += share
            reserve_account.balance -= total
            account.nonce += 1
            self.native_replica_settlements[coordinate] = {
                "total": total, "reserve": reserve,
                "paid_shares": tuple(paid_shares)}
            return
        if tx.tx_type == "NATIVE_REPLICA_SEAL":
            if set(payload) != {"coordinate_digest"}:
                raise LedgerError(
                    "NATIVE_REPLICA_SEAL requires coordinate_digest")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            group = self.native_replica_groups.get(coordinate)
            if group is None:
                raise LedgerError("replica group does not exist")
            if coordinate not in self.native_replica_works:
                raise LedgerError("replica works are not materialized")
            if coordinate in self.native_replica_sealed:
                raise LedgerError("replica works are already sealed")
            sender = _account(tx.sender, "sender")
            if sender != group["creator"]:
                raise LedgerError("only the roster creator can seal")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("creator account does not exist")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not account.public_key or not tx.signature:
                raise LedgerError("seal must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid creator public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid seal signature")
            account.nonce += 1
            works = self.native_replica_works[coordinate]
            self.native_replica_sealed[coordinate] = {
                "work_ids": tuple(works["work_ids"]),
                "shares": tuple(works["shares"])}
            return
        if tx.tx_type == "NATIVE_REPLICA_MATERIALIZE":
            if set(payload) != {"coordinate_digest"}:
                raise LedgerError(
                    "NATIVE_REPLICA_MATERIALIZE requires coordinate_digest")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            group = self.native_replica_groups.get(coordinate)
            if group is None:
                raise LedgerError("replica group does not exist")
            if coordinate not in self.native_replica_finalized:
                raise LedgerError("replica group is not finalized")
            if coordinate in self.native_replica_works:
                raise LedgerError("replica works are already materialized")
            weights = self.native_replica_weights.get(coordinate)
            if weights is None:
                raise LedgerError("replica weights are not set")
            sender = _account(tx.sender, "sender")
            if sender != group["creator"]:
                raise LedgerError("only the roster creator can materialize")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("creator account does not exist")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not account.public_key or not tx.signature:
                raise LedgerError("materialize must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid creator public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid materialize signature")
            shares = tuple(weights["shares"])
            work_ids = []
            for slot, share in enumerate(shares):
                if share <= 0:
                    continue
                work_ids.append(hashlib.sha256(canonical.tagged(
                    b"YUKI/consensus/native-replica-work/v1",
                    canonical.canonical_json({
                        "coordinate_digest": coordinate,
                        "slot": slot,
                        "share": share,
                    }))).hexdigest())
            account.nonce += 1
            self.native_replica_works[coordinate] = {
                "work_ids": tuple(work_ids), "shares": shares}
            return
        if tx.tx_type == "NATIVE_REPLICA_FINALIZE":
            if set(payload) != {"coordinate_digest"}:
                raise LedgerError(
                    "NATIVE_REPLICA_FINALIZE requires coordinate_digest")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            group = self.native_replica_groups.get(coordinate)
            if group is None:
                raise LedgerError("replica group does not exist")
            if coordinate in self.native_replica_finalized:
                raise LedgerError("replica group is already finalized")
            for (challenge_coord, _challenger), challenge in self.native_challenges.items():
                if (challenge_coord == coordinate
                        and challenge.get("status") in ("pending", "upheld")):
                    raise LedgerError(
                        "replica group has a pending/upheld challenge")
            weights = self.native_replica_weights.get(coordinate)
            if weights is None:
                raise LedgerError("replica weights are not set")
            sender = _account(tx.sender, "sender")
            if sender != group["creator"]:
                raise LedgerError("only the roster creator can finalize")
            for slot in range(len(group["replicas"])):
                if (coordinate, slot) not in self.native_replica_commits:
                    raise LedgerError("slot has no commit")
                if (coordinate, slot) not in self.native_replica_reveals:
                    raise LedgerError("slot has no reveal")
                attestations = [
                    (referee, record)
                    for (coord, att_slot, referee), record
                    in self.native_referee_attestations.items()
                    if coord == coordinate and att_slot == slot
                ]
                if not attestations:
                    raise LedgerError("slot has no referee attestation")
                passed = [record for _referee, record in attestations
                          if record["passed"]]
                if not passed:
                    raise LedgerError("slot has no passed referee attestation")
                failed = [record for referee, record in attestations
                          if not record["passed"]]
                if self.native_referee_accounts:
                    blocking = [
                        record for referee, record in attestations
                        if (not record["passed"]
                            and referee in self.native_referee_accounts)]
                    if blocking:
                        raise LedgerError(
                            "slot has a failed allowlisted referee attestation")
                elif len(failed) >= 2:
                    raise LedgerError("slot has threshold failed attestations")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("creator account does not exist")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not account.public_key or not tx.signature:
                raise LedgerError("finalize must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid creator public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid finalize signature")
            account.nonce += 1
            self.native_replica_finalized[coordinate] = {
                "total_weight": weights["total_weight"]}
            return
        if tx.tx_type == "NATIVE_REPLICA_WEIGHTS":
            if set(payload) != {"coordinate_digest", "total_weight", "shares"}:
                raise LedgerError(
                    "NATIVE_REPLICA_WEIGHTS requires coordinate_digest,"
                    "total_weight,shares")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            if coordinate in self.native_replica_finalized:
                raise LedgerError("replica group is already finalized")
            group = self.native_replica_groups.get(coordinate)
            if group is None:
                raise LedgerError("replica group does not exist")
            sender = _account(tx.sender, "sender")
            if sender != group["creator"]:
                raise LedgerError("only the roster creator can set weights")
            total = payload["total_weight"]
            if (isinstance(total, bool) or not isinstance(total, int)
                    or not 1 <= total <= MAX_BALANCE):
                raise LedgerError("total_weight must be a positive integer")
            shares = payload["shares"]
            if not isinstance(shares, (list, tuple)) or len(shares) != len(group["replicas"]):
                raise LedgerError("shares must match the roster length")
            cleaned = []
            for value in shares:
                if (isinstance(value, bool) or not isinstance(value, int)
                        or not 0 <= value <= total):
                    raise LedgerError("each share must be an integer in range")
                cleaned.append(value)
            if sum(cleaned) != total:
                raise LedgerError("shares must sum to total_weight")
            if coordinate in self.native_replica_weights:
                raise LedgerError("replica weights were already set")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("creator account does not exist")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not account.public_key or not tx.signature:
                raise LedgerError("weights transaction must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid creator public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid weights signature")
            account.nonce += 1
            self.native_replica_weights[coordinate] = {
                "total_weight": total, "shares": tuple(cleaned)}
            return
        if tx.tx_type == "NATIVE_REFEREE_ATTESTATION":
            required = {"coordinate_digest", "slot", "evidence_digest",
                        "checkpoint_sha256", "result_digest", "passed",
                        "replay_digest", "referee_public_key", "network",
                        "chain_id", "suite", "attestation_signature"}
            if set(payload) != required:
                raise LedgerError(
                    "NATIVE_REFEREE_ATTESTATION requires coordinate_digest,"
                    "slot,evidence_digest,checkpoint_sha256,result_digest,"
                    "passed,replay_digest,referee_public_key,network,chain_id,"
                    "suite,attestation_signature")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            if coordinate in self.native_replica_finalized:
                raise LedgerError("replica group is already finalized")
            group = self.native_replica_groups.get(coordinate)
            if group is None:
                raise LedgerError("replica group does not exist")
            slot = payload["slot"]
            if (isinstance(slot, bool) or not isinstance(slot, int)
                    or not 0 <= slot < len(group["replicas"])):
                raise LedgerError("referee slot is out of range")
            network = _payload_text(payload["network"], "referee network")
            suite = _payload_text(payload["suite"], "referee suite")
            attestation_chain_id = _payload_chain_id(
                payload["chain_id"], "referee chain_id")
            if attestation_chain_id != tx.chain_id:
                raise LedgerError("referee chain_id mismatch")
            if self.native_network and network != self.native_network:
                raise LedgerError(
                    "referee network does not match the native network")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(str(payload["referee_public_key"])))
                attestation = RefereeAttestation(
                    coordinate_digest=coordinate,
                    slot=slot,
                    evidence_digest=str(payload["evidence_digest"]),
                    checkpoint_sha256=str(payload["checkpoint_sha256"]),
                    result_digest=str(payload["result_digest"]),
                    passed=payload["passed"],
                    replay_digest=str(payload["replay_digest"]),
                    referee=address_commitment(
                        public_key, network=network, suite=suite),
                    chain_id=attestation_chain_id,
                    network=network,
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise LedgerError("invalid referee attestation payload") from exc
            referee = attestation.referee.hex()
            sender = _account(tx.sender, "sender")
            if sender != referee:
                raise LedgerError("referee sender does not match address")
            if referee == group["creator"] or referee in group["replicas"]:
                raise LedgerError(
                    "referee must be independent of creator/replicas")
            if (self.native_referee_accounts
                    and referee not in self.native_referee_accounts):
                raise LedgerError("referee is not in the allowlist")
            account = self.accounts.get(referee)
            if account is None:
                raise LedgerError("referee account does not exist")
            if account.public_key != public_key.to_bytes().hex():
                raise LedgerError("referee key does not match account")
            if (coordinate, slot, referee) in self.native_referee_attestations:
                raise LedgerError("referee already attested this slot")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            try:
                verify_attestation(
                    attestation, bytes.fromhex(str(payload["attestation_signature"])),
                    public_key, chain_id=tx.chain_id,
                    network=self.native_network or network, suite=suite)
            except Exception as exc:  # noqa: BLE001
                raise LedgerError(f"invalid referee signature: {exc}") from exc
            if not tx.signature:
                raise LedgerError(
                    "referee attestation transaction must be signed")
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError(
                    "invalid referee attestation transaction signature")
            account.nonce += 1
            self.native_referee_attestations[(coordinate, slot, referee)] = {
                "passed": bool(attestation.passed),
                "replay_digest": attestation.replay_digest,
                "evidence_digest": attestation.evidence_digest,
                "checkpoint_sha256": attestation.checkpoint_sha256,
                "result_digest": attestation.result_digest,
            }
            return
        if tx.tx_type == "NATIVE_REPLICA_COMMIT":
            if set(payload) != {"coordinate_digest", "slot", "commitment"}:
                raise LedgerError(
                    "NATIVE_REPLICA_COMMIT requires coordinate_digest,slot,commitment")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            group = self.native_replica_groups.get(coordinate)
            if group is None:
                raise LedgerError("replica group does not exist")
            slot = payload["slot"]
            if (isinstance(slot, bool) or not isinstance(slot, int)
                    or not 0 <= slot < len(group["replicas"])):
                raise LedgerError("replica slot is out of range")
            commitment = _account(payload["commitment"], "commitment")
            sender = _account(tx.sender, "sender")
            if sender != group["replicas"][slot]:
                raise LedgerError("commit sender is not the slot worker")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("worker account does not exist")
            if (coordinate, slot) in self.native_replica_commits:
                raise LedgerError("replica slot was already committed")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not account.public_key or not tx.signature:
                raise LedgerError("replica commit must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid worker public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid replica commit signature")
            account.nonce += 1
            self.native_replica_commits[(coordinate, slot)] = {
                "worker": sender, "commitment": commitment}
            return
        if tx.tx_type == "NATIVE_REPLICA_REVEAL":
            required = {"coordinate_digest", "slot", "delta_digest", "nonce"}
            if set(payload) != required:
                raise LedgerError(
                    "NATIVE_REPLICA_REVEAL requires coordinate_digest,slot,"
                    "delta_digest,nonce")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            if coordinate in self.native_replica_finalized:
                raise LedgerError("replica group is already finalized")
            slot = payload["slot"]
            if (isinstance(slot, bool) or not isinstance(slot, int)
                    or slot < 0):
                raise LedgerError("replica slot must be a non-negative integer")
            commitment_record = self.native_replica_commits.get((coordinate, slot))
            if commitment_record is None:
                raise LedgerError("replica slot has no commitment")
            if (coordinate, slot) in self.native_replica_reveals:
                raise LedgerError("replica slot was already revealed")
            sender = _account(tx.sender, "sender")
            if sender != commitment_record["worker"]:
                raise LedgerError("reveal sender is not the commit worker")
            delta_digest = _account(payload["delta_digest"], "delta_digest")
            nonce = payload["nonce"]
            if (not isinstance(nonce, str) or not 1 <= len(nonce) <= 128
                    or nonce != nonce.strip()):
                raise LedgerError("reveal nonce must be 1..128 characters")
            expected = self.replica_commitment(
                coordinate, slot, sender, delta_digest, nonce)
            if expected != commitment_record["commitment"]:
                raise LedgerError("reveal does not match its commitment")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("worker account does not exist")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not account.public_key or not tx.signature:
                raise LedgerError("replica reveal must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid worker public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid replica reveal signature")
            account.nonce += 1
            self.native_replica_reveals[(coordinate, slot)] = {
                "worker": sender, "delta_digest": delta_digest, "nonce": nonce}
            return
        if tx.tx_type == "NATIVE_CHALLENGE":
            if set(payload) != {"coordinate_digest", "reason", "bond_amount"}:
                raise LedgerError(
                    "NATIVE_CHALLENGE requires coordinate_digest,reason,bond_amount")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            if coordinate in self.native_replica_finalized:
                raise LedgerError("replica group is already finalized")
            reason = payload["reason"]
            if (not isinstance(reason, str) or not reason.strip()
                    or len(reason) > 256):
                raise LedgerError("challenge reason must be 1..256 characters")
            bond_amount = payload["bond_amount"]
            if (isinstance(bond_amount, bool) or not isinstance(bond_amount, int)
                    or bond_amount < 0 or bond_amount > MAX_BALANCE):
                raise LedgerError("bond_amount must be a non-negative integer")
            if bond_amount == 0:
                raise LedgerError("challenge bond must be positive")
            sender = _account(tx.sender, "sender")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("challenger account does not exist")
            if coordinate not in self.native_replica_groups:
                raise LedgerError("replica group does not exist")
            if (coordinate, sender) in self.native_challenges:
                raise LedgerError("challenger already challenged this group")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not account.public_key or not tx.signature:
                raise LedgerError("challenge transaction must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid challenger public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid challenge signature")
            if bond_amount and account.balance < bond_amount:
                raise LedgerError("challenger balance cannot cover the bond")
            account.nonce += 1
            if bond_amount:
                self.accounts[sender] = Account(
                    account.balance - bond_amount, account.nonce,
                    account.public_key)
            self.native_challenges[(coordinate, sender)] = {
                "reason": reason.strip(),
                "bond_amount": bond_amount,
                "status": "pending",
            }
            return
        if tx.tx_type == "NATIVE_CHALLENGE_RESOLVE":
            required = {"coordinate_digest", "challenger", "upheld"}
            if set(payload) != required:
                raise LedgerError(
                    "NATIVE_CHALLENGE_RESOLVE requires coordinate_digest,"
                    "challenger,upheld")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            if coordinate in self.native_replica_finalized:
                raise LedgerError("replica group is already finalized")
            challenger = _account(payload["challenger"], "challenger")
            upheld = payload["upheld"]
            if type(upheld) is not bool:
                raise LedgerError("upheld must be boolean")
            group = self.native_replica_groups.get(coordinate)
            if group is None:
                raise LedgerError("replica group does not exist")
            record = self.native_challenges.get((coordinate, challenger))
            if record is None:
                raise LedgerError("challenge does not exist")
            if record.get("status") != "pending":
                raise LedgerError("challenge is already resolved")
            sender = _account(tx.sender, "sender")
            expected_resolver = self.native_arbitrator or group["creator"]
            if sender != expected_resolver:
                raise LedgerError("only the configured arbitrator can resolve")
            resolver = self.accounts.get(sender)
            if resolver is None:
                raise LedgerError("resolver account does not exist")
            if tx.nonce != resolver.nonce:
                raise LedgerError("bad nonce")
            if not resolver.public_key or not tx.signature:
                raise LedgerError("resolution must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(resolver.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid resolver public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid resolution signature")
            bond = record["bond_amount"]
            challenger_account = self.accounts.get(challenger)
            if challenger_account is None:
                raise LedgerError("challenger account does not exist")
            resolver.nonce += 1
            if upheld:
                challenger_account.balance += bond
                record["status"] = "upheld"
            else:
                beneficiary = self.native_treasury or sender
                beneficiary_account = self.accounts.get(beneficiary)
                if beneficiary_account is None:
                    raise LedgerError("bond beneficiary account does not exist")
                beneficiary_account.balance += bond
                record["status"] = "rejected"
            return
        if tx.tx_type == "NATIVE_JOB_BUNDLE":
            # Payload format (explicit fields; the job_bundle envelope is
            # flattened so the fixed "yuki-job-bundle/v1" domain is implied by
            # the transaction type):
            #
            #   bundle_digest       job_bundle.bundle_digest(bundle)
            #   signer_public_key   hybrid public key that signed the bundle
            #   bundle              the canonical job descriptor object
            #   signature           hybrid signature over the canonical bundle
            #                       bytes with ctx job_bundle.CTX
            #
            # The signed bundle must carry ``chain_id == tx.chain_id``; when
            # this ledger has a configured ``native_network`` it must carry that
            # network too.  The transaction must come from the registered
            # account that owns the signer key (so ``tx.sender`` is the signer's
            # address commitment); the transaction signature and nonce then
            # make an identical replay fail even before the duplicate-digest
            # check.
            required = {"bundle_digest", "signer_public_key", "bundle",
                        "signature"}
            if set(payload) != required:
                raise LedgerError(
                    "NATIVE_JOB_BUNDLE requires bundle_digest,signer_public_key,"
                    "bundle,signature")
            claimed_digest = _account(payload["bundle_digest"], "bundle_digest")
            signer_hex = _lower_hex(
                payload["signer_public_key"], "signer_public_key")
            signature_hex = _lower_hex(payload["signature"], "signature")
            bundle = _plain_value(payload["bundle"])
            if not isinstance(bundle, dict):
                raise LedgerError("job bundle must be a JSON object")
            try:
                computed_digest = job_bundle.bundle_digest(bundle)
            except job_bundle.BundleSignatureError as exc:
                raise LedgerError(
                    f"job bundle is not canonical JSON: {exc}") from exc
            if computed_digest != claimed_digest:
                raise LedgerError("job bundle digest does not match the bundle")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(signer_hex))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid job bundle signer key") from exc
            try:
                job_bundle.verify_bundle(
                    {"domain": job_bundle.DOMAIN, "bundle": bundle,
                     "signer_public_key": signer_hex,
                     "signature": signature_hex},
                    expected_signer_hex=signer_hex,
                    expected_chain_id=tx.chain_id,
                    expected_network=self.native_network or None)
            except job_bundle.BundleSignatureError as exc:
                raise LedgerError(
                    f"invalid job bundle signature or chain/network binding: "
                    f"{exc}") from exc
            job_ids = _job_bundle_job_ids(bundle)
            sender = _account(tx.sender, "sender")
            if self.native_bundle_signer and sender != self.native_bundle_signer:
                raise LedgerError("job bundle signer is not allowlisted")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("job bundle signer account does not exist")
            if account.public_key != signer_hex:
                raise LedgerError("job bundle signer key does not match account")
            if claimed_digest in self.native_job_bundles:
                raise LedgerError("job bundle was already registered")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not tx.signature or not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid job bundle transaction signature")
            account.nonce += 1
            self.native_job_bundles[claimed_digest] = {
                "signer": sender,
                "jobs": tuple(sorted(job_ids)),
            }
            return
        if tx.tx_type == "NATIVE_REPLICA_GROUP":
            required = {"coordinate_digest", "assignment_id", "replicas",
                        "network", "suite", "requester_public_key",
                        "group_signature"}
            allowed = required | {"bundle_digest"}
            if not required <= set(payload) or set(payload) - allowed:
                raise LedgerError(
                    "NATIVE_REPLICA_GROUP requires coordinate_digest,"
                    "assignment_id,replicas,network,suite,"
                    "requester_public_key,group_signature"
                    " (optional bundle_digest)")
            coordinate = _account(payload["coordinate_digest"], "coordinate_digest")
            assignment = _account(payload["assignment_id"], "assignment_id")
            replicas = payload["replicas"]
            if (not isinstance(replicas, (list, tuple)) or len(replicas) < 2
                    or len(replicas) > 8):
                raise LedgerError("replicas must contain 2..8 accounts")
            cleaned = [_account(item, "replica") for item in replicas]
            if len(set(cleaned)) != len(cleaned):
                raise LedgerError("replicas must be unique")
            if cleaned != sorted(cleaned):
                raise LedgerError("replicas must be sorted")
            for replica in cleaned:
                if replica not in self.accounts:
                    raise LedgerError("replica account does not exist")
            network = _payload_text(payload["network"], "replica group network")
            suite = _payload_text(payload["suite"], "replica group suite")
            if suite != SIGNATURE_SUITE:
                raise LedgerError(
                    "replica group suite is not the supported signature suite")
            if self.native_network and network != self.native_network:
                raise LedgerError(
                    "replica group network does not match the native network")
            sender = _account(tx.sender, "sender")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(str(payload["requester_public_key"])))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid requester_public_key") from exc
            expected = address_commitment(
                public_key, network=network, suite=suite).hex()
            if expected != sender:
                raise LedgerError("requester address does not match public key")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("requester account does not exist")
            if account.public_key != public_key.to_bytes().hex():
                raise LedgerError("requester key does not match account")
            bundle_digest: str | None = payload.get("bundle_digest")
            if bundle_digest is not None:
                bundle_digest = _account(bundle_digest, "bundle_digest")
                bundle_record = self.native_job_bundles.get(bundle_digest)
                if bundle_record is None:
                    raise LedgerError(
                        "replica group references an unregistered job bundle")
                if bundle_record["jobs"].count(assignment) != 1:
                    raise LedgerError(
                        "replica group assignment_id is not a job in the job bundle")
            if coordinate in self.native_replica_groups:
                raise LedgerError("replica group already exists")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not tx.signature or not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid replica group transaction signature")
            message_fields = {
                "domain": "yuki-native-replica-group/v1",
                "chain_id": tx.chain_id,
                "nonce": tx.nonce,
                "coordinate_digest": coordinate,
                "assignment_id": assignment,
                "replicas": cleaned,
            }
            if bundle_digest is not None:
                message_fields["bundle_digest"] = bundle_digest
            message = canonical.canonical_json(message_fields)
            if not verify_signature(
                    public_key, message, str(payload["group_signature"]),
                    ctx=TX_CTX):
                raise LedgerError("invalid replica group signature")
            account.nonce += 1
            self.native_replica_groups[coordinate] = {
                "assignment_id": assignment,
                "replicas": tuple(cleaned),
                "creator": sender,
                "bundle_digest": bundle_digest or "",
            }
            return
        if tx.tx_type == "NATIVE_BEACON":
            required = {"height", "value", "chain_id", "network",
                        "suite", "public_key", "beacon_signature"}
            if set(payload) != required:
                raise LedgerError(
                    "NATIVE_BEACON requires height,value,chain_id,network,"
                    "suite,public_key,beacon_signature")
            sender = _account(tx.sender, "sender")
            beacon_chain_id = _payload_chain_id(payload["chain_id"], "beacon chain_id")
            if beacon_chain_id != tx.chain_id:
                raise LedgerError("beacon chain_id mismatch")
            network = _payload_text(payload["network"], "beacon network")
            suite = _payload_text(payload["suite"], "beacon suite")
            if self.native_network and network != self.native_network:
                raise LedgerError(
                    "beacon network does not match the native network")
            try:
                beacon = SpotBeacon.from_body({
                    "domain": "yuki-spot-beacon/v1",
                    "height": int(payload["height"]),
                    "value": str(payload["value"]),
                    "chain_id": beacon_chain_id,
                    "network": network,
                })
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(str(payload["public_key"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise LedgerError("invalid native beacon payload") from exc
            expected = address_commitment(
                public_key, network=beacon.network, suite=suite).hex()
            if (self.native_beacon_operator
                    and expected != self.native_beacon_operator):
                raise LedgerError("beacon operator is not allowlisted")
            account = self.accounts.get(expected)
            if account is None:
                raise LedgerError("beacon operator account does not exist")
            if account.public_key != public_key.to_bytes().hex():
                raise LedgerError("beacon operator key does not match account")
            if int(beacon.height) in self.native_beacons:
                raise LedgerError("beacon height was already recorded")
            try:
                verify_beacon(beacon, bytes.fromhex(str(payload["beacon_signature"])),
                              public_key)
            except Exception as exc:  # noqa: BLE001
                raise LedgerError(f"invalid beacon signature: {exc}") from exc
            if sender != expected:
                raise LedgerError("beacon sender does not match operator account")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if not tx.signature:
                raise LedgerError("beacon transaction must be signed")
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid beacon transaction signature")
            account.nonce += 1
            self.native_beacons[int(beacon.height)] = beacon.value.hex()
            return
        if tx.tx_type == "NATIVE_REGISTER":
            if set(payload) != {"public_key", "network", "suite"}:
                raise LedgerError(
                    "NATIVE_REGISTER requires public_key,network,suite")
            sender = _account(tx.sender, "sender")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(payload["public_key"]))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid registration public_key") from exc
            if not isinstance(payload["network"], str) or not payload["network"]:
                raise LedgerError("network must be a non-empty string")
            if not isinstance(payload["suite"], str) or not payload["suite"]:
                raise LedgerError("suite must be a non-empty string")
            if self.native_network and payload["network"] != self.native_network:
                raise LedgerError(
                    "registration network does not match the native network")
            try:
                expected = address_commitment(
                    public_key, network=payload["network"],
                    suite=payload["suite"]).hex()
            except Exception as exc:  # noqa: BLE001
                raise LedgerError("registration address cannot be derived") from exc
            if expected != sender:
                raise LedgerError("registration sender does not match address")
            if sender in self.accounts:
                raise LedgerError("account already registered")
            if tx.nonce != 0:
                raise LedgerError("registration nonce must be 0")
            if not tx.signature or not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid registration signature")
            self.accounts[sender] = Account(
                balance=0, nonce=1, public_key=public_key.to_bytes().hex())
            return
        if tx.tx_type == "NATIVE_ANCHOR":
            required = {"anchor_id", "digest"}
            if set(payload) != required:
                raise LedgerError(
                    "NATIVE_ANCHOR requires anchor_id,digest")
            anchor_id = _account(payload["anchor_id"], "anchor_id")
            digest = _account(payload["digest"], "digest")
            sender = _account(tx.sender, "sender")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("sender account does not exist")
            if self.native_arbitrator and sender != self.native_arbitrator:
                raise LedgerError("native anchor authority is not allowlisted")
            if tx.nonce != account.nonce:
                raise LedgerError("bad nonce")
            if anchor_id in self.native_anchors:
                raise LedgerError("anchor_id was already recorded")
            if not account.public_key or not tx.signature:
                raise LedgerError("native anchor must be signed")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(account.public_key))
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid anchor public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid native anchor signature")
            account.nonce += 1
            self.native_anchors[anchor_id] = digest
            return
        if tx.tx_type == "AUDIT_SETTLE":
            required = {"manifest_digest", "audit_id", "auditor", "amount"}
            if set(payload) != required:
                raise LedgerError(
                    "AUDIT_SETTLE requires manifest_digest,audit_id,auditor,amount")
            audit_id = payload["audit_id"]
            manifest_digest = payload["manifest_digest"]
            for label, digest in (("audit_id", audit_id),
                                  ("manifest_digest", manifest_digest)):
                if (not isinstance(digest, str) or len(digest) != 64
                        or digest != digest.lower()):
                    raise LedgerError(
                        f"{label} must be 64 lowercase hex characters")
                try:
                    bytes.fromhex(digest)
                except ValueError as exc:
                    raise LedgerError(f"{label} must be valid hex") from exc
            if audit_id in self.settled_audits:
                raise LedgerError("audit_id was already settled")
            recipient = _account(payload["auditor"], "auditor")
            amount = _amount(payload["amount"])
            sender = _account(tx.sender, "sender")
            if sender == recipient:
                raise LedgerError("audit payout to self is not allowed")
            if self.settlement_cap is None or self.settlement_cap == 0:
                raise LedgerError("AUDIT_SETTLE is disabled without a settlement cap")
            if self.settled_total + amount > self.settlement_cap:
                raise LedgerError("AUDIT_SETTLE exceeds the cumulative settlement cap")
            prior_mode = self.manifest_audit_modes.get(manifest_digest)
            if prior_mode == "pool":
                raise LedgerError(
                    "manifest audit pool was already paid through SETTLE")
            account = self.accounts.get(sender)
            if account is None:
                raise LedgerError("sender account does not exist")
            if tx.nonce != account.nonce:
                raise LedgerError(
                    f"nonce mismatch: expected {account.nonce}, got {tx.nonce}")
            if self.require_signatures:
                if not account.public_key:
                    raise LedgerError("sender has no bound transaction public key")
                if not tx.signature:
                    raise LedgerError("unsigned transaction")
                try:
                    public_key = HybridPublicKey.from_bytes(
                        bytes.fromhex(account.public_key))
                except (ValueError, TypeError) as exc:
                    raise LedgerError("invalid bound transaction public key") from exc
                if not verify_signature(
                        public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                    raise LedgerError("invalid transaction signature")
            if account.balance < amount:
                raise LedgerError("insufficient balance")
            receiver = self.accounts.get(recipient, Account())
            if receiver.balance + amount > MAX_BALANCE:
                raise LedgerError("balance overflow")
            self.accounts[sender] = Account(
                account.balance - amount, account.nonce + 1, account.public_key)
            self.accounts[recipient] = Account(
                receiver.balance + amount, receiver.nonce, receiver.public_key)
            self.manifest_audit_modes[manifest_digest] = "direct"
            self.settled_audits.add(audit_id)
            self.settled_total += amount
            return
        if tx.tx_type == "TRANSFER":
            if "to" not in payload or "amount" not in payload:
                raise LedgerError("TRANSFER requires to and amount")
            recipient = _account(payload["to"], "to")
            amount = _amount(payload["amount"])
            sender = _account(tx.sender, "sender")
        else:
            required = {"work_id", "manifest_digest", "worker", "work",
                        "treasury_account", "treasury", "audit_account", "audit",
                        "founder_account", "founder"}
            if set(payload) != required:
                raise LedgerError(
                    "SETTLE requires work_id,manifest_digest,worker,work,"
                    "treasury_account,treasury,audit_account,audit,"
                    "founder_account,founder")
            work_id = payload["work_id"]
            if (not isinstance(work_id, str) or not work_id
                    or len(work_id) > 128):
                raise LedgerError("work_id must be a non-empty string <= 128 chars")
            if work_id in self.settled_works:
                raise LedgerError("work_id was already settled")
            manifest_digest = payload["manifest_digest"]
            for label, digest in (("work_id", work_id),
                                  ("manifest_digest", manifest_digest)):
                if (not isinstance(digest, str) or len(digest) != 64
                        or digest != digest.lower()):
                    raise LedgerError(
                        f"{label} must be 64 lowercase hex characters")
                try:
                    bytes.fromhex(digest)
                except ValueError as exc:
                    raise LedgerError(f"{label} must be valid hex") from exc
            worker = _account(payload["worker"], "worker")
            allocations = {
                worker: _amount(payload["work"]),
                _account(payload["treasury_account"], "treasury_account"):
                    _amount_or_zero(payload["treasury"]),
                _account(payload["audit_account"], "audit_account"):
                    _amount_or_zero(payload["audit"]),
                _account(payload["founder_account"], "founder_account"):
                    _amount_or_zero(payload["founder"]),
            }
            sender = _account(tx.sender, "sender")
            if len(allocations) != 4:
                raise LedgerError("SETTLE recipient addresses must be distinct")
            if sender in allocations:
                raise LedgerError("SETTLE sender must not be a recipient")
            audit_amount = allocations[_account(payload["audit_account"], "audit_account")]
            if audit_amount > 0:
                prior_mode = self.manifest_audit_modes.get(manifest_digest)
                if prior_mode in ("pool", "direct"):
                    raise LedgerError(
                        "manifest audit pool was already paid for this digest")
            amount = sum(allocations.values())
            if amount <= 0:
                raise LedgerError("SETTLE total must be positive")
            if self.settlement_cap is None or self.settlement_cap == 0:
                raise LedgerError("SETTLE is disabled without a settlement cap")
            if self.settled_total + amount > self.settlement_cap:
                raise LedgerError("SETTLE exceeds the cumulative settlement cap")
            recipient = worker
        if sender == recipient:
            raise LedgerError("self-transfer is not allowed")
        account = self.accounts.get(sender)
        if account is None:
            raise LedgerError("sender account does not exist")
        if tx.nonce != account.nonce:
            raise LedgerError(
                f"nonce mismatch: expected {account.nonce}, got {tx.nonce}")
        if self.require_signatures:
            if not account.public_key:
                raise LedgerError("sender has no bound transaction public key")
            if not tx.signature:
                raise LedgerError("unsigned transaction")
            try:
                public_key = HybridPublicKey.from_bytes(
                    bytes.fromhex(account.public_key))
            except (ValueError, TypeError) as exc:
                raise LedgerError("invalid bound transaction public key") from exc
            if not verify_signature(
                    public_key, tx.signing_digest(), tx.signature, ctx=TX_CTX):
                raise LedgerError("invalid transaction signature")
        if account.balance < amount:
            raise LedgerError("insufficient balance")
        if tx.tx_type == "SETTLE":
            for target, value in allocations.items():
                receiver = self.accounts.get(target, Account())
                if receiver.balance + value > MAX_BALANCE:
                    raise LedgerError("balance overflow")
            self.accounts[sender] = Account(
                account.balance - amount, account.nonce + 1, account.public_key)
            for target, value in allocations.items():
                receiver = self.accounts.get(target, Account())
                self.accounts[target] = Account(
                    receiver.balance + value, receiver.nonce, receiver.public_key)
            if audit_amount > 0:
                self.manifest_audit_modes[manifest_digest] = "pool"
            self.settled_works.add(work_id)
            self.settled_total += amount
            return
        receiver = self.accounts.get(recipient, Account())
        if receiver.balance + amount > MAX_BALANCE:
            raise LedgerError("balance overflow")
        self.accounts[sender] = Account(
            account.balance - amount, account.nonce + 1, account.public_key)
        self.accounts[recipient] = Account(
            receiver.balance + amount, receiver.nonce, receiver.public_key)

    def apply_all(self, transactions: Iterable[Transaction]) -> None:
        for tx in transactions:
            self.apply(tx)
