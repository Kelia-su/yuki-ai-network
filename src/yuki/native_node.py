"""Restartable native testnet node: accounts, transfers, work and blocks.

Scope and honesty
-----------------
This is a **single-producer testnode**.  It is not consensus, not mainnet, not a
production issuance system, and not a proof that useful training happened.
SQLite provides crash atomicity; the producer key is the only block authority.
The clock is advanced only through :meth:`NativeNode.advance_test_clock` and is
reported as ``manual-test-clock``.  The seven-day dispute window and the four
subsequent blocks used for confirmation are separate checks and never consult
wall time.

Blocks use explicit v2/v3 native formats with versioned domains.  v3 adds
full ledger/model/params commitments and a composite app hash; v2 blocks remain
parseable and verifiable.  The existing ``BlockHeader``/whitepaper format is not
silently changed.

Rollback is intentionally controlled: only a canonical prefix can be restored,
the old blocks are marked non-canonical, included/transactions accepted after
the target are reverted, and reward credits above the target become pending or
frozen again.  A transfer that depended on reverted issuance is therefore
reverted too; it can be resubmitted after its issuance is re-confirmed.  This is
not a general fork-choice protocol.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import Iterable

from . import CHAIN_ID, MAINNET_CHAIN_ID, SIGNATURE_SUITE, canonical, issuance, native_state, replication, text_work, units
from .anchors import EMPTY_MODEL_ROOT
from .native_commit import (
    assignment_key as _assignment_key,
    sha256_tagged as _sha256,
    state_root as _state_root,
    tx_root as _tx_root,
)
from .audit_economy import AUDIT_CU_RATE, audit_cu, split_audit_payment
from .accounts import AccountRegistry, BadNonce, TransferEnvelope
from .chain import BLOCKS_PER_DAY
from .credits import CONFIRMATIONS
from .crypto.address import address_commitment
from .crypto.hybrid import (
    HybridCryptoError,
    HybridKeyPair,
    HybridPublicKey,
    HybridSignature,
    verify,
)
from .consensus.signing import Validator, validator_id as _consensus_validator_id
from .node_store import NodeStore
from . import replica_protocol
from .replica_assignment import ReplicaAssignment, verify_assignment
from .replica_beacon import SpotBeacon, verify_beacon
from .replica_referee import RefereeAttestation, verify_attestation
from .replica_protocol import make_commitment
from .settlement import (
    APPEAL_WINDOW_DAYS,
    POOL_TRAINING,
    ContributionEvent,
    SettlementEngine,
    VALID_POOLS,
)

GENESIS_PREVIOUS = "0" * 64
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
MAX_REPLICA_WEIGHT = (1 << 63) - 1
#: Hard cap on the number of float values one replica evidence file may carry.
#: The stage-3 CPU acceptance model has 478,976 parameters (~3.8 MiB as float64);
#: 4 Mi elements (32 MiB of tensors) leaves >8x headroom while preventing a
#: malformed reveal from being flattened into a multi-gigabyte Python float list.
MAX_REPLICA_EVIDENCE_ELEMENTS = 4_194_304
#: Hard cap on the loss-trace entries in replica evidence.  Replica groups are
#: fixed to at most 128 steps, so even a generous future segment fits easily.
MAX_REPLICA_EVIDENCE_LOSSES = 4096
INSECURE_REPLICA_TEST_MODE_ENV = "YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE"
NATIVE_BLOCK_VERSION = 4
NATIVE_BLOCK_VERSION_V3 = 3
SNAPSHOT_RETENTION = 256
NATIVE_BLOCK_VERSION_V2 = 2
NATIVE_BLOCK_VERSION_V5 = 5
DOMAIN_NATIVE_BLOCK_V2 = b"YUKI/native/v2/block"
DOMAIN_NATIVE_BLOCK_SIGN_V2 = b"YUKI/native/v2/block-sign"
DOMAIN_NATIVE_BLOCK_V3 = b"YUKI/native/v3/block"
DOMAIN_NATIVE_BLOCK_SIGN_V3 = b"YUKI/native/v3/block-sign"
DOMAIN_NATIVE_BLOCK = b"YUKI/native/v4/block"
DOMAIN_NATIVE_BLOCK_SIGN = b"YUKI/native/v4/block-sign"
DOMAIN_NATIVE_BLOCK_V5 = b"YUKI/native/v5/block"
DOMAIN_NATIVE_BLOCK_SIGN_V5 = b"YUKI/native/v5/block-sign"
DOMAIN_REWARD_REF = b"YUKI/native/v4/reward-ref"
DOMAIN_NATIVE_TX = b"YUKI/native/v2/transfer"


class NativeNodeError(ValueError):
    """Base class for node-level rejections."""


class BlockValidationError(NativeNodeError):
    pass


class UnknownLedgerObject(NativeNodeError):
    pass


class TaskExists(NativeNodeError):
    pass


class AssignmentExists(NativeNodeError):
    pass


class DuplicateWork(NativeNodeError):
    pass


class DuplicateReward(NativeNodeError):
    pass


class NonceConflict(NativeNodeError):
    pass


class BudgetExceeded(NativeNodeError):
    pass


class FreezeNotAllowed(NativeNodeError):
    pass


class DisputeOpen(NativeNodeError):
    pass


class RollbackRefused(NativeNodeError):
    pass


class ReplicaEvidenceError(NativeNodeError):
    """A replica reveal could not be verified against its committed digests.

    This is distinct from caller errors (unknown group, wrong reveal count, ...):
    the stored reveal is itself unusable, so the group must not stay in
    ``revealing`` forever.  It is marked ``disputed`` and can be resolved by
    referee arbitration instead.
    """


def _digest32(value: bytes | str, *, field: str) -> bytes:
    if isinstance(value, str):
        try:
            value = bytes.fromhex(value)
        except ValueError as exc:
            raise NativeNodeError(f"{field} must be 32-byte hex or bytes") from exc
    value = bytes(value)
    if len(value) != 32:
        raise NativeNodeError(f"{field} must be exactly 32 bytes")
    return value


def _window_id(value: str) -> str:
    text = str(value)
    if not text or len(text) > 128:
        raise NativeNodeError("window_id must be 1..128 characters")
    return text


def _reward_ref(work_id: str, account: bytes, amount: str) -> str:
    if not isinstance(work_id, str) or not work_id or work_id != work_id.strip():
        raise BlockValidationError("reward row has malformed work_id")
    if not isinstance(account, (bytes, bytearray, memoryview)):
        raise BlockValidationError(f"reward row for {work_id} has malformed account")
    account_bytes = bytes(account)
    if len(account_bytes) != 32:
        raise BlockValidationError(
            f"reward row for {work_id} has invalid account length"
        )
    if not isinstance(amount, str) or not amount or amount != amount.strip():
        raise BlockValidationError(f"reward row for {work_id} has malformed amount")
    try:
        amount_value = units.parse(amount, field="reward amount")
    except Exception as exc:  # noqa: BLE001 - normalise malformed DB row
        raise BlockValidationError(
            f"reward row for {work_id} has malformed amount: {exc}"
        ) from exc
    if amount_value <= units.ZERO:
        raise BlockValidationError(f"reward row for {work_id} has non-positive amount")
    return _sha256(
        DOMAIN_REWARD_REF,
        canonical.canonical_json({
            "work_id": work_id,
            "account": account_bytes.hex(),
            "amount": amount,
        }),
    )


def compute_reward_refs(
    conn: sqlite3.Connection, reward_ids: Iterable[int]
) -> list[str]:
    """Compute canonical v4 reward_refs for ``reward_ids`` sorted by ``work_id``.

    Validates that every id is a unique integer matching an existing, well-formed
    row in ``rewards``.  Raises :class:`BlockValidationError` on duplicate ids,
    non-integer ids, missing rows, or malformed reward rows.
    """
    ids = list(reward_ids)
    for rid in ids:
        if isinstance(rid, bool) or not isinstance(rid, int) or rid < 0:
            raise BlockValidationError(f"invalid reward id: {rid!r}")
    if len(set(ids)) != len(ids):
        raise BlockValidationError("duplicate reward ids")
    if not ids:
        return []

    rows = []
    chunk_size = 500
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start:start + chunk_size]
        placeholders = ",".join("?" for _ in chunk)
        rows.extend(
            conn.execute(
                f"SELECT id, work_id, account, amount FROM rewards "
                f"WHERE id IN ({placeholders})",
                chunk,
            ).fetchall()
        )

    found_ids: set[int] = set()
    entries: list[tuple[str, str]] = []
    for row in rows:
        rid, work_id, raw_account, raw_amount = row[0], row[1], row[2], row[3]
        if isinstance(rid, bool) or not isinstance(rid, int):
            raise BlockValidationError("reward row has malformed id")
        if rid in found_ids:
            raise BlockValidationError(f"duplicate reward row for id {rid}")
        found_ids.add(rid)
        entries.append((work_id, _reward_ref(work_id, raw_account, raw_amount)))

    expected_ids = set(ids)
    if found_ids != expected_ids:
        missing = sorted(expected_ids - found_ids)
        extra = sorted(found_ids - expected_ids)
        raise BlockValidationError(
            f"reward rows mismatch for block reward_ids (missing={missing}, extra={extra})"
        )

    entries.sort(key=lambda item: item[0])
    work_ids = [work_id for work_id, _ in entries]
    if len(set(work_ids)) != len(work_ids):
        raise BlockValidationError("reward rows contain duplicate work_id")
    refs = [ref for _, ref in entries]
    if len(set(refs)) != len(refs):
        raise BlockValidationError("computed reward_refs contain duplicates")
    return refs


@dataclass(frozen=True)
class NativeBlock:
    height: int
    previous_hash: str
    state_root: str
    tx_root: str
    txids: tuple[str, ...]
    reward_ids: tuple[int, ...]
    producer: str
    signature: str = ""
    version: int = NATIVE_BLOCK_VERSION
    ledger_root: str = ""
    model_root: str = ""
    params_hash: str = ""
    app_hash: str = ""
    reward_refs: tuple[str, ...] = ()
    commit_cert_json: str = ""

    def __post_init__(self) -> None:
        if self.height < 0:
            raise BlockValidationError("block height must not be negative")
        if self.version not in (NATIVE_BLOCK_VERSION_V2, NATIVE_BLOCK_VERSION_V3,
                                NATIVE_BLOCK_VERSION, NATIVE_BLOCK_VERSION_V5):
            raise BlockValidationError(f"unsupported native block version: {self.version}")
        for name in ("previous_hash", "state_root", "tx_root"):
            if not isinstance(getattr(self, name), str) or not _HEX64.fullmatch(
                    getattr(self, name)):
                raise BlockValidationError(
                    f"{name} must be 64 lowercase hex characters")
        if self.version in (NATIVE_BLOCK_VERSION_V3, NATIVE_BLOCK_VERSION,
                            NATIVE_BLOCK_VERSION_V5):
            for name in ("ledger_root", "model_root", "params_hash", "app_hash"):
                value = getattr(self, name)
                if not isinstance(value, str) or not _HEX64.fullmatch(value):
                    raise BlockValidationError(
                        f"{name} must be 64 lowercase hex characters for v3")
            expected = native_state.app_commitment(
                self.ledger_root, self.model_root, self.params_hash)
            if self.app_hash != expected:
                raise BlockValidationError("v3 app_hash does not match commitments")
            if self.version >= NATIVE_BLOCK_VERSION:
                if any(not isinstance(item, str) or not _HEX64.fullmatch(item)
                       for item in self.reward_refs):
                    raise BlockValidationError(
                        "v4 reward_refs must be 64 lowercase hex")
                if len(set(self.reward_refs)) != len(self.reward_refs):
                    raise BlockValidationError("v4 reward_refs contain duplicates")
            if self.version == NATIVE_BLOCK_VERSION_V5:
                if not isinstance(self.commit_cert_json, str) or not self.commit_cert_json:
                    raise BlockValidationError(
                        "v5 block must carry a commit certificate")
            elif self.commit_cert_json:
                raise BlockValidationError(
                    "pre-v5 block must not carry a commit certificate")
            if self.version < NATIVE_BLOCK_VERSION and self.reward_refs:
                raise BlockValidationError("pre-v4 block must not carry reward_refs")
        elif any((self.ledger_root, self.model_root,
                  self.params_hash, self.app_hash, self.reward_refs,
                  self.commit_cert_json)):
            raise BlockValidationError("v2 block must not carry v3 commitments")
        if len(set(self.txids)) != len(self.txids):
            raise BlockValidationError("block contains duplicate transaction ids")
        if any(isinstance(item, bool) or not isinstance(item, int)
               for item in self.reward_ids):
            raise BlockValidationError("block reward_ids must be integers")
        if len(set(self.reward_ids)) != len(self.reward_ids):
            raise BlockValidationError("block contains duplicate reward ids")

    def payload(self) -> dict:
        if self.version == NATIVE_BLOCK_VERSION_V2:
            return {
                "domain": "yuki-native-block/v2",
                "version": NATIVE_BLOCK_VERSION_V2,
                "height": self.height,
                "previous_hash": self.previous_hash,
                "state_root": self.state_root,
                "tx_root": self.tx_root,
                "txids": list(self.txids),
                "reward_ids": list(self.reward_ids),
                "producer": self.producer,
            }
        if self.version == NATIVE_BLOCK_VERSION_V3:
            return {
                "domain": "yuki-native-block/v3",
                "version": NATIVE_BLOCK_VERSION_V3,
                "height": self.height,
                "previous_hash": self.previous_hash,
                "state_root": self.state_root,
                "ledger_root": self.ledger_root,
                "model_root": self.model_root,
                "params_hash": self.params_hash,
                "app_hash": self.app_hash,
                "tx_root": self.tx_root,
                "txids": list(self.txids),
                "reward_ids": list(self.reward_ids),
                "producer": self.producer,
            }
        if self.version == NATIVE_BLOCK_VERSION_V5:
            # commit_cert_json is intentionally EXCLUDED from the payload used
            # for hashing.  Validators vote on the block content hash *before*
            # the certificate exists; including the cert in the hash would create
            # a circular dependency (cert.block_hash == block.hash == hash(cert)).
            # The cert is stored on the block for auditability but does not affect
            # the canonical block id that validators signed.
            return {
                "domain": "yuki-native-block/v5",
                "version": NATIVE_BLOCK_VERSION_V5,
                "height": self.height,
                "previous_hash": self.previous_hash,
                "state_root": self.state_root,
                "ledger_root": self.ledger_root,
                "model_root": self.model_root,
                "params_hash": self.params_hash,
                "app_hash": self.app_hash,
                "tx_root": self.tx_root,
                "txids": list(self.txids),
                "reward_ids": list(self.reward_ids),
                "reward_refs": list(self.reward_refs),
                "producer": self.producer,
            }
        return {
            "domain": "yuki-native-block/v4",
            "version": NATIVE_BLOCK_VERSION,
            "height": self.height,
            "previous_hash": self.previous_hash,
            "state_root": self.state_root,
            "ledger_root": self.ledger_root,
            "model_root": self.model_root,
            "params_hash": self.params_hash,
            "app_hash": self.app_hash,
            "tx_root": self.tx_root,
            "txids": list(self.txids),
            "reward_refs": list(self.reward_refs),
            "producer": self.producer,
        }

    @property
    def hash(self) -> str:
        domain = (DOMAIN_NATIVE_BLOCK_V2
                  if self.version == NATIVE_BLOCK_VERSION_V2
                  else DOMAIN_NATIVE_BLOCK_V3
                  if self.version == NATIVE_BLOCK_VERSION_V3
                  else DOMAIN_NATIVE_BLOCK_V5
                  if self.version == NATIVE_BLOCK_VERSION_V5
                  else DOMAIN_NATIVE_BLOCK)
        return hashlib.sha256(
            canonical.tagged(
                domain,
                canonical.canonical_json(self.payload()),
            )
        ).hexdigest()

    def signing_message(self) -> bytes:
        domain = (DOMAIN_NATIVE_BLOCK_SIGN_V2
                  if self.version == NATIVE_BLOCK_VERSION_V2
                  else DOMAIN_NATIVE_BLOCK_SIGN_V3
                  if self.version == NATIVE_BLOCK_VERSION_V3
                  else DOMAIN_NATIVE_BLOCK_SIGN_V5
                  if self.version == NATIVE_BLOCK_VERSION_V5
                  else DOMAIN_NATIVE_BLOCK_SIGN)
        return canonical.tagged(domain, self.hash.encode())

    def to_dict(self) -> dict:
        result = {**self.payload(), "signature": self.signature, "hash": self.hash}
        if self.version >= NATIVE_BLOCK_VERSION_V3:
            result["reward_ids"] = list(self.reward_ids)
        if self.version == NATIVE_BLOCK_VERSION_V5:
            # commit_cert_json is excluded from payload() (and thus from the
            # canonical hash) but must be present in the serialised form so
            # that readers can verify the certificate.
            result["commit_cert_json"] = self.commit_cert_json
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "NativeBlock":
        if not isinstance(data, dict):
            raise BlockValidationError("native block must be an object")
        version = data.get("version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise BlockValidationError("native block version must be an integer")
        if version not in (NATIVE_BLOCK_VERSION_V2, NATIVE_BLOCK_VERSION_V3,
                            NATIVE_BLOCK_VERSION, NATIVE_BLOCK_VERSION_V5):
            raise BlockValidationError("unsupported native block version")
        expected_domain = ("yuki-native-block/v2"
                           if version == NATIVE_BLOCK_VERSION_V2
                           else "yuki-native-block/v3"
                           if version == NATIVE_BLOCK_VERSION_V3
                           else "yuki-native-block/v5"
                           if version == NATIVE_BLOCK_VERSION_V5
                           else "yuki-native-block/v4")
        if data.get("domain") != expected_domain:
            raise BlockValidationError("native block domain/version mismatch")
        try:
            required = ("height", "previous_hash", "state_root", "tx_root",
                        "producer")
            for name in required:
                if name not in data:
                    raise BlockValidationError(f"native block is missing {name}")
            height = data["height"]
            if isinstance(height, bool) or not isinstance(height, int) or height < 0:
                raise BlockValidationError("height must be a non-negative integer")
            txids = data.get("txids", [])
            reward_ids = data.get("reward_ids", [])
            reward_refs = data.get("reward_refs", [])
            if (not isinstance(txids, list) or not isinstance(reward_ids, list)
                    or not isinstance(reward_refs, list)):
                raise BlockValidationError("txids/reward_ids/reward_refs must be lists")
            if any(not isinstance(item, str) for item in txids):
                raise BlockValidationError("txids must be strings")
            if any(isinstance(item, bool) or not isinstance(item, int)
                   for item in reward_ids):
                raise BlockValidationError("reward_ids must be integers")
            if version >= NATIVE_BLOCK_VERSION:
                if any(not isinstance(item, str) or not _HEX64.fullmatch(item)
                       for item in reward_refs):
                    raise BlockValidationError("reward_refs must be 64 lowercase hex")
            elif reward_refs:
                raise BlockValidationError("pre-v4 block must not carry reward_refs")
            producer = data["producer"]
            signature = data.get("signature", "")
            if not isinstance(producer, str) or not isinstance(signature, str):
                raise BlockValidationError("producer/signature must be strings")
            if version == NATIVE_BLOCK_VERSION_V2:
                for name in ("ledger_root", "model_root", "params_hash", "app_hash"):
                    if data.get(name) not in (None, ""):
                        raise BlockValidationError(
                            "v2 block must not carry v3 commitments")
                commitments = {name: "" for name in (
                    "ledger_root", "model_root", "params_hash", "app_hash")}
            else:
                commitments = {}
                for name in ("ledger_root", "model_root", "params_hash", "app_hash"):
                    value = data.get(name)
                    if not isinstance(value, str):
                        raise BlockValidationError(
                            f"v3/v4 block requires {name}")
                    commitments[name] = value
                if version >= NATIVE_BLOCK_VERSION:
                    commitments["reward_refs"] = tuple(reward_refs)
                if version == NATIVE_BLOCK_VERSION_V5:
                    commitments["commit_cert_json"] = data.get("commit_cert_json", "")
            block = cls(
                height=height,
                previous_hash=data["previous_hash"],
                state_root=data["state_root"],
                tx_root=data["tx_root"],
                txids=tuple(txids),
                reward_ids=tuple(reward_ids),
                producer=producer,
                signature=signature,
                version=version,
                **commitments,
            )
        except KeyError as exc:
            raise BlockValidationError(f"native block is missing {exc}") from exc
        if data.get("hash") != block.hash:
            raise BlockValidationError("native block hash does not match its contents")
        return block


def _replica_evidence_values(header, delta) -> tuple[list[float], list | None]:
    """Flatten parsed replica evidence under a hard protocol cap.

    Both the reveal path (commitment recomputation) and the evaluation path
    (plausibility + comparison) need the evidence as a flat float sequence.  The
    evidence is untrusted, so the element and loss counts are checked *before*
    the list comprehension: without the cap a single malformed reveal could turn
    a few hundred MiB of tensor bytes into a multi-gigabyte Python float list.
    """
    total = 0
    for name in sorted(delta):
        total += int(delta[name].size)
        if total > MAX_REPLICA_EVIDENCE_ELEMENTS:
            raise ReplicaEvidenceError(
                "replica evidence exceeds the "
                f"{MAX_REPLICA_EVIDENCE_ELEMENTS}-element protocol limit")
    losses = header.get("losses")
    if losses is not None:
        if not isinstance(losses, list):
            raise ReplicaEvidenceError("replica evidence loss trace is malformed")
        if len(losses) > MAX_REPLICA_EVIDENCE_LOSSES:
            raise ReplicaEvidenceError(
                "replica evidence loss trace exceeds the "
                f"{MAX_REPLICA_EVIDENCE_LOSSES}-entry protocol limit")
    values = [float(value) for name in sorted(delta)
              for value in delta[name].reshape(-1)]
    return values, losses


class NativeNode:
    """A single-producer native testnode backed by one SQLite database."""

    def __init__(
        self,
        db_path,
        *,
        network: str,
        producer_key: HybridKeyPair | None = None,
        clock_day: int = 0,
        window_cap: Decimal | None = None,
        treasury_account: bytes | None = None,
        founder_account: bytes | None = None,
        referee_key: HybridKeyPair | None = None,
        operator_allowlist: set[str] | None = None,
        assignment_issuer_allowlist: set[str] | None = None,
        referee_allowlist: set[str] | None = None,
        replica_spot_check_rate: float | None = None,
        operator_bond_amount: Decimal | None = None,
        spot_beacon_public_key: bytes | None = None,
        genesis_utc: datetime | None = None,
        validators: list[str] | None = None,
    ) -> None:
        if producer_key is not None and not isinstance(producer_key, HybridKeyPair):
            raise NativeNodeError("producer_key must be a HybridKeyPair or None")
        if producer_key is None and not (validators or []):
            raise NativeNodeError(
                "producer_key or a non-empty validators list is required")
        if clock_day < 0:
            raise NativeNodeError("clock_day must not be negative")
        self.store = NodeStore(db_path, network=network)
        self.network = network
        # Mainnet nodes bind the distinct mainnet chain id so testnet-signed
        # envelopes (CHAIN_ID = testnet marker) fail the chain_id check on
        # replay instead of being accepted cross-network.
        self.chain_id = MAINNET_CHAIN_ID if network == "yuki-mainnet" else CHAIN_ID
        # Hard-disable testnet escape hatches on the mainnet network.  These
        # flags exist to make drills and soak tests cheap on testnet; a mainnet
        # process started with any of them present must fail fast rather than
        # silently accept unsampled or CPU-registered work.
        if network == "yuki-mainnet":
            import os as _os
            _forbidden = {
                "YUKI_TRUST_UNSAMPLED": "trust-unsampled skips replay audits",
                "YUKI_TRUST_CROSS_BACKEND": "cross-backend trust skips referee attestation",
                "YUKI_ALLOW_CPU_TRAINING": "CPU task registration is testnet/drill only",
                "YUKI_ALLOW_INSECURE_TRUST": "insecure-trust guard may not be lifted",
            }
            _set = {name: why for name, why in _forbidden.items()
                    if _os.environ.get(name, "0") == "1"}
            if _set:
                raise NativeNodeError(
                    "refusing to start yuki-mainnet with testnet flags: "
                    + ", ".join(f"{k} ({v})" for k, v in sorted(_set.items())))
        self.producer_key = producer_key
        self.producer_public = (
            producer_key.public_key.to_bytes().hex()
            if producer_key is not None else "")
        if validators is not None:
            if (not isinstance(validators, list) or not validators
                    or any(not isinstance(item, str) or not item
                           for item in validators)):
                raise NativeNodeError("validators must be a non-empty list of hex keys")
            if len(set(validators)) != len(validators):
                raise NativeNodeError("validators must be unique")
            self.validators: list[str] = list(validators)
            self.validator_set_hash = native_state.validator_set_hash(self.validators)
            # Cache Validator objects keyed by validator_id (SHA-256 of pubkey)
            # so _verify_block can pass them directly to has_threshold(verify_sigs=True).
            self._validator_pubkeys: dict[str, Validator] = {}
            for _hex in self.validators:
                try:
                    _pk = HybridPublicKey.from_bytes(bytes.fromhex(_hex))
                    _vid = _consensus_validator_id(_pk)
                    self._validator_pubkeys[_vid] = Validator(_vid, _pk)
                except (ValueError, Exception) as exc:
                    raise NativeNodeError(
                        f"invalid validator public key {_hex[:16]}…: {exc}") from exc
        else:
            self.validators = []
            self.validator_set_hash = None
            self._validator_pubkeys = {}
        self.treasury_account = (
            None if treasury_account is None else canonical.fixed(
                bytes(treasury_account), 32, field="treasury_account"
            )
        )
        self.founder_account = (
            None if founder_account is None else canonical.fixed(
                bytes(founder_account), 32, field="founder_account"
            )
        )
        if referee_key is not None and not isinstance(referee_key, HybridKeyPair):
            raise NativeNodeError("referee_key must be a HybridKeyPair")
        self.referee_key = referee_key
        if operator_allowlist is not None:
            if (not isinstance(operator_allowlist, set)
                    or any(not isinstance(item, str) or not item
                           for item in operator_allowlist)):
                raise NativeNodeError("operator_allowlist must be a set of names")
            self.operator_allowlist = set(operator_allowlist)
        else:
            self.operator_allowlist = None
        if assignment_issuer_allowlist is not None:
            if (not isinstance(assignment_issuer_allowlist, set)
                    or any(not isinstance(item, str) or not item
                           for item in assignment_issuer_allowlist)):
                raise NativeNodeError("assignment_issuer_allowlist must be a set of names")
            self.assignment_issuer_allowlist = {
                item.lower() for item in assignment_issuer_allowlist}
        else:
            self.assignment_issuer_allowlist = None
        if referee_allowlist is not None:
            if (not isinstance(referee_allowlist, set)
                    or any(not isinstance(item, str) or not item
                           for item in referee_allowlist)):
                raise NativeNodeError("referee_allowlist must be a set of names")
            self.referee_allowlist = {item.lower() for item in referee_allowlist}
        else:
            self.referee_allowlist = None
        if replica_spot_check_rate is not None:
            rate = float(replica_spot_check_rate)
            if not 0.0 <= rate <= 1.0:
                raise NativeNodeError("replica_spot_check_rate must be in [0, 1]")
            if (rate == 0.0
                    and os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1"):
                raise NativeNodeError("production replica_spot_check_rate must be positive")
            if 0.0 < rate < replica_protocol.MIN_REPLICA_SPOT_CHECK_RATE:
                raise NativeNodeError("replica_spot_check_rate is below the protocol minimum")
            self.replica_spot_check_rate = rate
        else:
            self.replica_spot_check_rate = None
        if operator_bond_amount is not None:
            bond = units.floor8(units.parse(operator_bond_amount, field="operator_bond_amount"))
            if bond <= units.ZERO:
                raise NativeNodeError("operator_bond_amount must be positive")
            self.operator_bond_amount = bond
        else:
            self.operator_bond_amount = None
        if spot_beacon_public_key is not None:
            if not isinstance(spot_beacon_public_key, bytes):
                raise NativeNodeError("spot_beacon_public_key must be bytes")
            self.spot_beacon_public_key = HybridPublicKey.from_bytes(spot_beacon_public_key)
        else:
            self.spot_beacon_public_key = None
        if window_cap is not None:
            cap = units.floor8(units.parse(window_cap, field="window_cap"))
            if cap <= units.ZERO:
                raise NativeNodeError("window_cap must be positive")
            self.window_cap = cap
        else:
            self.window_cap = None
        if genesis_utc is not None:
            if (not isinstance(genesis_utc, datetime)
                    or genesis_utc.tzinfo is None):
                raise NativeNodeError("genesis_utc must be timezone-aware")
            self.genesis_utc = genesis_utc.astimezone(timezone.utc)
            self.clock_mode = "utc-clock"
        else:
            self.genesis_utc = None
            self.clock_mode = "manual-test-clock"
        self.clock_is_manual = self.genesis_utc is None
        with self.store.transaction() as conn:
            self._bootstrap(conn, clock_day)

    # -- bootstrap / validation -------------------------------------------

    def _check_or_set(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            conn.execute("INSERT INTO meta(key, value) VALUES(?, ?)", (key, value))
        elif row["value"] != value:
            raise BlockValidationError(
                f"database {key}={row['value']!r} does not match {value!r}"
            )

    def _bootstrap(self, conn: sqlite3.Connection, clock_day: int) -> None:
        self._check_or_set(conn, "chain_id", str(self.chain_id))
        if self.producer_public:
            self._check_or_set(conn, "producer_public", self.producer_public)
        if self.validators:
            self._check_or_set(conn, "validator_set_hash", self.validator_set_hash)
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES('validator_set_json', ?)",
                (canonical.canonical_json(self.validators).decode("utf-8"),))
        stored_window = conn.execute(
            "SELECT value FROM meta WHERE key = 'window_cap'"
        ).fetchone()
        if stored_window is None:
            value = "auto" if self.window_cap is None else units.format_amount(self.window_cap)
            conn.execute("INSERT INTO meta(key, value) VALUES('window_cap', ?)", (value,))
        else:
            stored_text = str(stored_window["value"])
            if stored_text == "auto":
                if self.window_cap is not None:
                    raise BlockValidationError(
                        "database window_cap=auto does not match an explicitly configured cap"
                    )
                self.window_cap = None
            else:
                stored_cap = units.floor8(units.parse(stored_text, field="window_cap"))
                if self.window_cap is None:
                    self.window_cap = stored_cap
                elif self.window_cap != stored_cap:
                    raise BlockValidationError(
                        f"database window_cap={stored_text!r} does not match "
                        f"{units.format_amount(self.window_cap)!r}"
                    )
        stored_treasury = conn.execute(
            "SELECT value FROM meta WHERE key = 'treasury_account'"
        ).fetchone()
        if stored_treasury is None:
            value = "" if self.treasury_account is None else self.treasury_account.hex()
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('treasury_account', ?)", (value,)
            )
        else:
            treasury_text = str(stored_treasury["value"])
            if treasury_text:
                try:
                    stored_account = bytes.fromhex(treasury_text)
                except ValueError as exc:
                    raise BlockValidationError(
                        "persisted treasury account is not valid hex"
                    ) from exc
                if len(stored_account) != 32:
                    raise BlockValidationError(
                        "persisted treasury account is not 32 bytes"
                    )
                if self.treasury_account is None:
                    self.treasury_account = stored_account
                elif self.treasury_account != stored_account:
                    raise BlockValidationError(
                        "database treasury_account does not match the requested treasury"
                    )
            elif self.treasury_account is not None:
                raise BlockValidationError(
                    "database treasury_account is unset but a treasury was supplied"
                )
        stored_founder = conn.execute(
            "SELECT value FROM meta WHERE key = 'founder_account'"
        ).fetchone()
        if stored_founder is None:
            value = "" if self.founder_account is None else self.founder_account.hex()
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('founder_account', ?)", (value,)
            )
        else:
            founder_text = str(stored_founder["value"])
            if founder_text:
                try:
                    stored_founder_account = bytes.fromhex(founder_text)
                except ValueError as exc:
                    raise BlockValidationError(
                        "persisted founder account is not valid hex"
                    ) from exc
                if len(stored_founder_account) != 32:
                    raise BlockValidationError(
                        "persisted founder account is not 32 bytes"
                    )
                if self.founder_account is None:
                    self.founder_account = stored_founder_account
                elif self.founder_account != stored_founder_account:
                    raise BlockValidationError(
                        "database founder_account does not match the requested founder"
                    )
            elif self.founder_account is not None:
                raise BlockValidationError(
                    "database founder_account is unset but a founder was supplied"
                )
        state = conn.execute("SELECT * FROM node_state WHERE id = 1").fetchone()
        if state is None:
            existing = conn.execute(
                "SELECT COUNT(*) AS n FROM blocks WHERE canonical = 1"
            ).fetchone()["n"]
            if existing:
                raise BlockValidationError("blocks exist without a node state snapshot")
            registry = AccountRegistry(
                network=self.network, chain_id=self.chain_id, height=0
            )
            registry_json = canonical.canonical_json(registry.export_state()).decode("utf-8")
            conn.execute(
                "INSERT INTO node_state(id, registry_json, state_root, height, current_day) "
                "VALUES(1, ?, ?, 0, ?)",
                (registry_json, _state_root(registry_json), clock_day),
            )
            self._write_block(
                conn,
                registry,
                height=0,
                previous_hash=GENESIS_PREVIOUS,
                txids=[],
                reward_ids=[],
            )
        else:
            if int(state["current_day"]) < 0:
                raise BlockValidationError("persisted current day is negative")
            self._validate_chain(conn)
        if conn.execute("SELECT 1 FROM meta WHERE key = 'mint_source_ledger'").fetchone() is None:
            # A database created before faucet mints were recorded cannot
            # attribute its historical supply; say so instead of guessing.
            _, current = self._load(conn)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('mint_source_ledger', ?)",
                ("complete" if current.minted == units.ZERO else "legacy",),
            )

    def _verify_block(self, block: NativeBlock, *,
                      skip_cert_quorum: bool = False) -> None:
        # v5 multi-producer path
        if block.version == NATIVE_BLOCK_VERSION_V5:
            if not self.validators:
                raise BlockValidationError("v5 block requires a configured validators list")
            if block.producer not in self.validators:
                raise BlockValidationError(
                    f"v5 block {block.height} proposer not in validator set: "
                    f"{block.producer[:16]}…")
            try:
                public_key = HybridPublicKey.from_bytes(bytes.fromhex(block.producer))
                signature = HybridSignature.from_bytes(bytes.fromhex(block.signature))
                verify(public_key, block.signing_message(), signature,
                       ctx=DOMAIN_NATIVE_BLOCK_SIGN_V5)
            except (HybridCryptoError, ValueError) as exc:
                raise BlockValidationError(
                    f"v5 block {block.height} proposer signature rejected: {exc}") from exc
            try:
                cert_data = json.loads(block.commit_cert_json)
                from .consensus.types import CommitCertificate, Vote
                votes = tuple(
                    Vote.from_dict(v) for v in cert_data.get("votes", [])
                )
                cert = CommitCertificate(
                    chain_id=cert_data["chain_id"],
                    height=cert_data["height"],
                    round=cert_data["round"],
                    block_hash=cert_data["block_hash"],
                    votes=votes,
                )
                # Always verify the certificate commits to the correct block.
                if cert.block_hash != block.hash:
                    raise BlockValidationError(
                        f"v5 block {block.height} certificate block_hash mismatch")
                if not skip_cert_quorum:
                    if cert.height != block.height:
                        raise BlockValidationError(
                            f"v5 block {block.height} commit certificate height mismatch: "
                            f"cert.height={cert.height}")
                    if cert.chain_id != self.chain_id:
                        raise BlockValidationError(
                            f"v5 block {block.height} commit certificate chain_id mismatch: "
                            f"cert.chain_id={cert.chain_id!r}")
                    _validator_public_keys = self._validator_pubkeys
                    if not cert.has_threshold(len(self.validators), verify_sigs=True,
                                              validator_public_keys=_validator_public_keys):
                        raise BlockValidationError(
                            f"v5 block {block.height} commit certificate lacks 2/3 quorum")
            except (KeyError, TypeError, ValueError) as exc:
                raise BlockValidationError(
                    f"v5 block {block.height} commit_cert_json invalid: {exc}") from exc
            return
        # single-producer path (v2/v3/v4)
        if block.producer != self.producer_public:
            raise BlockValidationError(
                f"block {block.height} producer does not match the configured producer key"
            )
        try:
            public_key = HybridPublicKey.from_bytes(bytes.fromhex(block.producer))
            signature = HybridSignature.from_bytes(bytes.fromhex(block.signature))
            verify(
                public_key,
                block.signing_message(),
                signature,
                ctx=(DOMAIN_NATIVE_BLOCK_SIGN_V2
                     if block.version == NATIVE_BLOCK_VERSION_V2
                     else DOMAIN_NATIVE_BLOCK_SIGN_V3
                     if block.version == NATIVE_BLOCK_VERSION_V3
                     else DOMAIN_NATIVE_BLOCK_SIGN),
            )
        except (HybridCryptoError, ValueError) as exc:
            raise BlockValidationError(
                f"block {block.height} signature rejected: {exc}"
            ) from exc

    def _registry_from_json(self, registry_json: str) -> AccountRegistry:
        try:
            registry = AccountRegistry.import_state(json.loads(registry_json))
        except Exception as exc:  # noqa: BLE001 - normalise snapshot corruption
            raise BlockValidationError(f"state snapshot is invalid: {exc}") from exc
        if registry.network != self.network or registry.chain_id != self.chain_id:
            raise BlockValidationError("state snapshot belongs to another network")
        registry.check_supply()
        return registry

    def _validate_chain(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT * FROM blocks WHERE canonical = 1 ORDER BY height"
        ).fetchall()
        if not rows:
            raise BlockValidationError("canonical chain is empty")
        previous_hash = GENESIS_PREVIOUS
        seen_v3 = False
        seen_v4 = False
        seen_v5 = False
        for expected, row in enumerate(rows):
            if int(row["height"]) != expected:
                raise BlockValidationError("canonical block heights are not contiguous")
            try:
                keys = set(row.keys())
                version = (int(row["version"]) if "version" in keys
                           else NATIVE_BLOCK_VERSION_V2)
                txids_raw = json.loads(row["txids_json"])
                reward_ids_raw = json.loads(row["reward_ids_json"])
                if not isinstance(txids_raw, list) or not isinstance(reward_ids_raw, list):
                    raise BlockValidationError(
                        "txids_json and reward_ids_json must be JSON lists")
                if any(isinstance(item, bool) or not isinstance(item, int)
                       for item in reward_ids_raw):
                    raise BlockValidationError("reward_ids_json must contain integers")
                if "reward_refs_json" in keys and row["reward_refs_json"] is not None:
                    if row["reward_refs_json"] == "":
                        if version >= NATIVE_BLOCK_VERSION:
                            raise BlockValidationError(
                                "v4 block is missing reward_refs_json")
                        reward_refs_raw = []
                    else:
                        reward_refs_raw = json.loads(row["reward_refs_json"])
                        if not isinstance(reward_refs_raw, list):
                            raise BlockValidationError(
                                "reward_refs_json must be a JSON list")
                else:
                    if version >= NATIVE_BLOCK_VERSION:
                        raise BlockValidationError(
                            "v4 block is missing reward_refs_json")
                    reward_refs_raw = []
                block = NativeBlock(
                    height=int(row["height"]),
                    previous_hash=str(row["previous_hash"]),
                    state_root=str(row["state_root"]),
                    tx_root=str(row["tx_root"]),
                    txids=tuple(txids_raw),
                    reward_ids=tuple(reward_ids_raw),
                    producer=str(row["producer"]),
                    signature=str(row["signature"]),
                    version=version,
                    ledger_root=(str(row["ledger_root"] or "")
                                 if "ledger_root" in keys else ""),
                    model_root=(str(row["model_root"] or "")
                                if "model_root" in keys else ""),
                    params_hash=(str(row["params_hash"] or "")
                                 if "params_hash" in keys else ""),
                    app_hash=(str(row["app_hash"] or "")
                              if "app_hash" in keys else ""),
                    reward_refs=tuple(reward_refs_raw),
                    commit_cert_json=(str(row["commit_cert_json"])
                                      if "commit_cert_json" in keys
                                      and row["commit_cert_json"] is not None
                                      else None),
                )
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise BlockValidationError(f"block {expected} is malformed: {exc}") from exc
            if block.hash != str(row["hash"]):
                raise BlockValidationError(f"block {expected} hash mismatch")
            if block.version >= NATIVE_BLOCK_VERSION_V3:
                if seen_v4 and block.version < NATIVE_BLOCK_VERSION:
                    raise BlockValidationError(
                        f"block {expected} downgrades a v4 chain")
                if block.app_hash != native_state.app_commitment(
                        block.ledger_root, block.model_root, block.params_hash):
                    raise BlockValidationError(
                        f"block {expected} v3 app_hash mismatch")
                if block.version == NATIVE_BLOCK_VERSION_V5:
                    # v5 blocks commit to the validator set, not one producer.
                    expected_params = native_state.params_hash(
                        self.chain_id, self.network,
                        validator_set_hash=self.validator_set_hash)
                else:
                    expected_params = native_state.params_hash(
                        self.chain_id, self.network, block.producer)
                if block.params_hash != expected_params:
                    raise BlockValidationError(
                        f"block {expected} v3 params_hash mismatch")
                seen_v3 = True
                if block.version >= NATIVE_BLOCK_VERSION:
                    if len(block.reward_refs) != len(block.reward_ids):
                        raise BlockValidationError(
                            f"block {expected} v4 reward_refs count "
                            f"({len(block.reward_refs)}) does not match "
                            f"reward_ids count ({len(block.reward_ids)})"
                        )
                    expected_refs = tuple(compute_reward_refs(conn, block.reward_ids))
                    if block.reward_refs != expected_refs:
                        raise BlockValidationError(
                            f"block {expected} v4 reward_refs do not match rewards table"
                        )
                    seen_v4 = True
                    if block.version == NATIVE_BLOCK_VERSION_V5:
                        seen_v5 = True
            elif seen_v4 or seen_v3:
                raise BlockValidationError(
                    f"block {expected} downgrades a v3 chain to v2")
            if seen_v5 and block.version < NATIVE_BLOCK_VERSION_V5:
                raise BlockValidationError(
                    f"block {expected} downgrades a v5 chain")
            if block.previous_hash != previous_hash:
                raise BlockValidationError(f"block {expected} does not link to its predecessor")
            if block.tx_root != _tx_root(block.txids):
                raise BlockValidationError(f"block {expected} transaction root mismatch")
            if block.state_root != _state_root(str(row["state_json"])):
                raise BlockValidationError(f"block {expected} state root mismatch")
            self._registry_from_json(str(row["state_json"]))
            self._verify_block(block, skip_cert_quorum=True)
            for txid in block.txids:
                tx = conn.execute(
                    "SELECT block_height, status FROM transactions WHERE txid = ?",
                    (txid,),
                ).fetchone()
                if (tx is None or int(tx["block_height"] or -1) != expected
                        or str(tx["status"]) != "active"):
                    raise BlockValidationError(
                        f"block {expected} references missing/non-canonical transaction {txid}"
                    )
            previous_hash = block.hash
        state = conn.execute("SELECT * FROM node_state WHERE id = 1").fetchone()
        if state is None:
            raise BlockValidationError("missing node state")
        if int(state["height"]) != int(rows[-1]["height"]):
            raise BlockValidationError("node height does not match the canonical tip")
        if str(state["state_root"]) != _state_root(str(state["registry_json"])):
            raise BlockValidationError("current state root mismatch")
        self._registry_from_json(str(state["registry_json"]))

    # -- state helpers -----------------------------------------------------

    def _write_block(
        self,
        conn: sqlite3.Connection,
        registry: AccountRegistry,
        *,
        height: int,
        previous_hash: str,
        txids: list[str],
        reward_ids: list[int],
        reward_refs: list[str] | None = None,
        commit_cert: dict | None = None,
        _draft: bool = False,
    ) -> NativeBlock:
        registry_json = canonical.canonical_json(registry.export_state()).decode("utf-8")
        ledger_root = native_state.ledger_root_hex(conn)
        model_root = EMPTY_MODEL_ROOT.hex()
        if commit_cert is not None:
            # v5 multi-producer block
            params_root = native_state.params_hash(
                self.chain_id, self.network,
                validator_set_hash=self.validator_set_hash)
        else:
            params_root = native_state.params_hash(
                self.chain_id, self.network, self.producer_public)
        app_hash = native_state.app_commitment(
            ledger_root, model_root, params_root)
        snapshot_json = canonical.canonical_json(
            native_state.export_snapshot(conn)).decode("utf-8")
        reward_refs_tuple = tuple(reward_refs or ())
        if commit_cert is not None:
            # v5 path
            if len(reward_refs_tuple) != len(reward_ids):
                raise BlockValidationError(
                    "v5 block reward_refs count must match reward_ids count"
                )
            if not self.validators:
                raise BlockValidationError(
                    "commit_cert requires a configured validators list")
            if self.producer_key is None:
                raise BlockValidationError(
                    "commit_cert requires a local producer_key to sign as proposer")
            # coordinator mode: local key must be in the validator set (any slot)
            if self.producer_public not in self.validators:
                raise BlockValidationError(
                    "commit_cert requires the local key to be in the validator set")
            proposer = self.producer_public
            cert_json = json.dumps(commit_cert, sort_keys=True)
            # Fail-closed: the certificate commits validators to a specific
            # block hash.  If the assembled block's own hash differs (content
            # drifted between proposal and production), refuse to write rather
            # than store a block whose stored certificate contradicts it.
            cert_block_hash = str(commit_cert.get("block_hash", ""))
            unsigned_probe = NativeBlock(
                height=height,
                previous_hash=previous_hash,
                state_root=_state_root(registry_json),
                tx_root=_tx_root(txids),
                txids=tuple(txids),
                reward_ids=tuple(reward_ids),
                producer=proposer,
                version=NATIVE_BLOCK_VERSION_V5,
                reward_refs=reward_refs_tuple,
                ledger_root=ledger_root,
                model_root=model_root,
                params_hash=params_root,
                app_hash=app_hash,
                commit_cert_json=cert_json,
            )
            if not _draft and cert_block_hash and unsigned_probe.hash != cert_block_hash:
                raise BlockValidationError(
                    f"v5 block {height} certificate block_hash mismatch: "
                    f"assembled hash {unsigned_probe.hash[:16]}… != cert "
                    f"{cert_block_hash[:16]}…; refusing to commit")
            # unsigned_probe already has the correct fields; reuse it.
            unsigned = unsigned_probe
            signature = self.producer_key.sign(
                unsigned.signing_message(), ctx=DOMAIN_NATIVE_BLOCK_SIGN_V5
            )
            block = replace(unsigned, signature=signature.to_bytes().hex())
            conn.execute(
                "INSERT INTO blocks(height, hash, previous_hash, state_root, tx_root, "
                "txids_json, reward_ids_json, producer, signature, state_json, canonical, "
                "version, ledger_root, model_root, params_hash, app_hash, reward_refs_json, "
                "commit_cert_json) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)",
                (
                    block.height, block.hash, block.previous_hash,
                    block.state_root, block.tx_root,
                    canonical.canonical_json(list(block.txids)).decode("utf-8"),
                    canonical.canonical_json(list(block.reward_ids)).decode("utf-8"),
                    block.producer, block.signature,
                    registry_json, block.version,
                    block.ledger_root, block.model_root,
                    block.params_hash, block.app_hash,
                    canonical.canonical_json(list(block.reward_refs)).decode("utf-8"),
                    block.commit_cert_json,
                ),
            )
        else:
            # v4 single-producer path (unchanged)
            if len(reward_refs_tuple) != len(reward_ids):
                raise BlockValidationError(
                    "v4 block reward_refs count must match reward_ids count"
                )
            unsigned = NativeBlock(
                height=height,
                previous_hash=previous_hash,
                state_root=_state_root(registry_json),
                tx_root=_tx_root(txids),
                txids=tuple(txids),
                reward_ids=tuple(reward_ids),
                producer=self.producer_public,
                version=NATIVE_BLOCK_VERSION,
                reward_refs=reward_refs_tuple,
                ledger_root=ledger_root,
                model_root=model_root,
                params_hash=params_root,
                app_hash=app_hash,
            )
            signature = self.producer_key.sign(
                unsigned.signing_message(), ctx=DOMAIN_NATIVE_BLOCK_SIGN
            )
            block = replace(unsigned, signature=signature.to_bytes().hex())
            conn.execute(
                "INSERT INTO blocks(height, hash, previous_hash, state_root, tx_root, "
                "txids_json, reward_ids_json, producer, signature, state_json, canonical, "
                "version, ledger_root, model_root, params_hash, app_hash, reward_refs_json) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)",
                (
                    block.height, block.hash, block.previous_hash,
                    block.state_root, block.tx_root,
                    canonical.canonical_json(list(block.txids)).decode("utf-8"),
                    canonical.canonical_json(list(block.reward_ids)).decode("utf-8"),
                    block.producer, block.signature,
                    registry_json, block.version,
                    block.ledger_root, block.model_root,
                    block.params_hash, block.app_hash,
                    canonical.canonical_json(list(block.reward_refs)).decode("utf-8"),
                ),
            )
        conn.execute(
            "INSERT OR REPLACE INTO app_snapshots(height, ledger_root, app_hash, snapshot_json) "
            "VALUES(?, ?, ?, ?)",
            (block.height, block.ledger_root, block.app_hash, snapshot_json),
        )
        # Bound snapshot growth: keep genesis plus the recent rollback window.
        conn.execute(
            "DELETE FROM app_snapshots WHERE height > 0 AND height < ?",
            (max(1, block.height - SNAPSHOT_RETENTION),),
        )
        return block

    def _save_state(
        self,
        conn: sqlite3.Connection,
        registry: AccountRegistry,
        *,
        height: int,
        day: int,
    ) -> str:
        registry_json = canonical.canonical_json(registry.export_state()).decode("utf-8")
        conn.execute(
            "UPDATE node_state SET registry_json = ?, state_root = ?, height = ?, "
            "current_day = ? WHERE id = 1",
            (registry_json, _state_root(registry_json), height, day),
        )
        return registry_json

    def _load(self, conn: sqlite3.Connection) -> tuple[sqlite3.Row, AccountRegistry]:
        state = conn.execute("SELECT * FROM node_state WHERE id = 1").fetchone()
        if state is None:
            raise NativeNodeError("node state is missing")
        registry_json = str(state["registry_json"])
        if _state_root(registry_json) != str(state["state_root"]):
            raise BlockValidationError("current state root mismatch")
        return state, self._registry_from_json(registry_json)

    @staticmethod
    def _block_row_to_object(row: sqlite3.Row) -> NativeBlock:
        keys = set(row.keys())
        return NativeBlock(
            height=int(row["height"]),
            previous_hash=str(row["previous_hash"]),
            state_root=str(row["state_root"]),
            tx_root=str(row["tx_root"]),
            txids=tuple(json.loads(row["txids_json"])),
            reward_ids=tuple(json.loads(row["reward_ids_json"])),
            producer=str(row["producer"]),
            signature=str(row["signature"]),
            version=(int(row["version"]) if "version" in keys
                     else NATIVE_BLOCK_VERSION_V2),
            ledger_root=(str(row["ledger_root"] or "") if "ledger_root" in keys else ""),
            model_root=(str(row["model_root"] or "") if "model_root" in keys else ""),
            params_hash=(str(row["params_hash"] or "") if "params_hash" in keys else ""),
            app_hash=(str(row["app_hash"] or "") if "app_hash" in keys else ""),
            reward_refs=(tuple(json.loads(row["reward_refs_json"]))
                         if "reward_refs_json" in keys
                         and row["reward_refs_json"] else ()),
            commit_cert_json=(str(row["commit_cert_json"] or "")
                              if "commit_cert_json" in keys else ""),
        )

    # -- registration and testnet funding ---------------------------------

    def register(self, public_key: HybridPublicKey, proof: HybridSignature) -> bytes:
        """Register with the existing proof-of-possession scheme."""
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            address = registry.register(public_key, proof, activation_height=int(state["height"]))
            self._save_state(
                conn, registry, height=int(state["height"]), day=int(state["current_day"])
            )
            return address

    def testnet_faucet(self, address: bytes, amount: Decimal) -> dict:
        """Explicit test-only funding; never a settlement reward or mainnet mint."""
        if self.network not in ("yuki-testnet", "yuki-devnet"):
            raise NativeNodeError("faucet is testnet/devnet only")
        value = units.floor8(units.parse(amount, field="faucet amount"))
        if value <= units.ZERO:
            raise NativeNodeError("faucet amount must be positive")
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            registry.mint(address, value, reason="testnet faucet")
            conn.execute(
                "INSERT INTO faucet_mints(account, amount, height) VALUES(?, ?, ?)",
                (bytes(address), units.format_amount(value), int(state["height"])),
            )
            self._save_state(
                conn, registry, height=int(state["height"]), day=int(state["current_day"])
            )
            return {
                "kind": "testnet-faucet",
                "network": self.network,
                "address": bytes(address).hex(),
                "amount": units.format_amount(value),
                "height": int(state["height"]),
            }


    # -- challenge bonds ---------------------------------------------------

    @classmethod
    def _locked_map(cls, conn) -> dict[bytes, Decimal]:
        """Per-account open bond totals, for spend admission."""
        locked: dict[bytes, Decimal] = {}
        for row in conn.execute(
            "SELECT account, amount FROM bonds WHERE status = 'locked'"
        ).fetchall():
            account = bytes(row["account"])
            locked[account] = locked.get(account, units.ZERO) + Decimal(str(row["amount"]))
        return locked

    @staticmethod
    def _open_bond_total(conn, account: bytes):
        total = units.ZERO
        for row in conn.execute(
            "SELECT amount FROM bonds WHERE status = 'locked' AND account = ?", (bytes(account),)
        ):
            total += Decimal(str(row["amount"]))
        return total

    def lock_bond(self, account: bytes, work_id: str, amount) -> dict:
        """Restrict spendable balance without moving coins.

        The balance is untouched because block validation recomputes supply from the
        block's state, which has no bonds table; a debit here would make every later
        block fail that check.  Instead the open bonds are subtracted when a spend is
        admitted, and coins move only when the bond resolves.
        """
        value = units.floor8(units.parse(amount, field="bond amount"))
        if value <= units.ZERO:
            raise NativeNodeError("bond amount must be positive")
        if not isinstance(work_id, str) or not work_id.strip():
            raise NativeNodeError("bond requires a work id")
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            account = bytes(account)
            if not registry.exists(account):
                raise NativeNodeError("bond account is not registered")
            available = registry.account(account).balance - self._open_bond_total(conn, account)
            if available < value:
                raise NativeNodeError(
                    f"available balance {units.format_amount(available)} < bond "
                    f"{units.format_amount(value)}")
            try:
                cursor = conn.execute(
                    "INSERT INTO bonds(account, work_id, amount, status, created_height) "
                    "VALUES(?, ?, ?, 'locked', ?)",
                    (account, work_id.strip(), units.format_amount(value), int(state["height"])))
            except sqlite3.IntegrityError as exc:
                raise NativeNodeError("this work already has an open bond") from exc
            return {"bond_id": int(cursor.lastrowid), "work_id": work_id.strip(),
                    "account": account.hex(), "amount": units.format_amount(value),
                    "status": "locked", "height": int(state["height"])}

    def revert_work(self, work_id: str, *, reason: str = "challenge upheld") -> dict:
        """Take an audited work out of settlement before it is paid.

        Sealing only pays works whose status is still ``audited``, so this is the one
        way to punish a failed challenge without touching a committed payout.  It is
        refused once a reward exists, because by then the amount is either committed
        by a sealed manifest or already in the worker's balance.
        """
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            row = conn.execute("SELECT * FROM works WHERE work_id = ?", (work_id,)).fetchone()
            if row is None:
                raise NativeNodeError("unknown work")
            if row["status"] != "audited":
                raise NativeNodeError(f"work is already {row['status']}")
            if conn.execute("SELECT 1 FROM rewards WHERE work_id = ?", (work_id,)).fetchone():
                raise NativeNodeError("work already has a reward; the amount is committed")
            if conn.execute(
                "SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ? "
                "AND pool = ? AND status = 'sealed'",
                (int(row["settlement_day"]), str(row["window_id"]),
                 str(row["pool"]))).fetchone():
                # A sealed manifest is final; changing a work row afterwards would make
                # the stored state disagree with the digest that was signed.
                raise NativeNodeError("settlement window is already sealed")
            conn.execute("UPDATE works SET status = 'reverted' WHERE work_id = ?", (work_id,))
            return {"work_id": work_id, "status": "reverted", "reason": reason,
                    "height": int(state["height"])}

    def revert_pending_reward(self, work_id: str, *, reason: str = "challenge upheld") -> dict:
        """Withdraw a reward that has not been frozen yet.

        Before a day is frozen the reward is not supply and no balance was minted, so
        reverting it changes no committed amount.  After the freeze the sealed
        manifest already commits to the payout, and after confirmation the coins are
        in the worker's balance; neither can be undone without breaking the block
        state, so both are refused here rather than half-applied.
        """
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            row = conn.execute("SELECT * FROM rewards WHERE work_id = ?", (work_id,)).fetchone()
            if row is None:
                raise NativeNodeError("this work has no reward")
            if row["status"] != "pending":
                raise NativeNodeError(
                    f"reward is {row['status']}; only a pending reward can be reverted")
            if conn.execute(
                "SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ? "
                "AND pool = ? AND status = 'sealed'",
                (int(row["day"]), str(row["window_id"]), str(row["pool"]))).fetchone():
                raise NativeNodeError("settlement window is already sealed")
            conn.execute("UPDATE rewards SET status = 'reverted' WHERE id = ?", (int(row["id"]),))
            return {"work_id": work_id, "reward_id": int(row["id"]),
                    "amount": str(row["amount"]), "status": "reverted",
                    "reason": reason, "height": int(state["height"])}

    def record_work_share(self, work_id: str, share_digest: str) -> None:
        """Record where a work's signed share lives, for a later challenge replay."""
        if not isinstance(share_digest, str) or len(share_digest) != 64 or any(
            c not in "0123456789abcdef" for c in share_digest
        ):
            raise NativeNodeError("share digest must be a lowercase SHA-256")
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            row = conn.execute("SELECT * FROM works WHERE work_id = ?", (work_id,)).fetchone()
            if row is None:
                raise NativeNodeError("unknown work")
            # A resend signs the same share again, and ML-DSA signatures are
            # randomised, so the bytes differ even though the content is pinned by
            # the evidence digest already checked against the work row.  Keep the
            # latest signature rather than rejecting the resend.
            conn.execute(
                "INSERT INTO work_shares(work_id, share_digest, height) VALUES(?, ?, ?) "
                "ON CONFLICT(work_id) DO UPDATE SET share_digest = excluded.share_digest, "
                "height = excluded.height",
                (work_id, share_digest, int(state["height"])),
            )

    def work_share(self, work_id: str) -> str:
        with self.store.read() as conn:
            row = conn.execute(
                "SELECT share_digest FROM work_shares WHERE work_id = ?", (work_id,)
            ).fetchone()
        if row is None:
            raise LookupError("no recorded share for this work")
        return str(row["share_digest"])

    def bond(self, bond_id: int) -> dict:
        with self.store.read() as conn:
            row = conn.execute("SELECT * FROM bonds WHERE id = ?", (int(bond_id),)).fetchone()
        if row is None:
            raise LookupError("unknown bond")
        return self._bond_dict(row)

    def bonds(self, account: bytes | None = None, status: str | None = None) -> list[dict]:
        query = "SELECT * FROM bonds"
        clauses, params = [], []
        if account is not None:
            clauses.append("account = ?")
            params.append(bytes(account))
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        with self.store.read() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._bond_dict(row) for row in rows]

    @staticmethod
    def _bond_dict(row) -> dict:
        return {
            "bond_id": int(row["id"]),
            "account": bytes(row["account"]).hex(),
            "work_id": str(row["work_id"]),
            "amount": str(row["amount"]),
            "status": str(row["status"]),
            "created_height": int(row["created_height"]),
            "resolved_height": None if row["resolved_height"] is None else int(row["resolved_height"]),
            "beneficiary": None if row["beneficiary"] is None else bytes(row["beneficiary"]).hex(),
        }

    def release_bond(self, bond_id: int) -> dict:
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            row = conn.execute("SELECT * FROM bonds WHERE id = ?", (int(bond_id),)).fetchone()
            if row is None:
                raise NativeNodeError("unknown bond")
            if row["status"] != "locked":
                raise NativeNodeError("bond is not open")
            conn.execute("UPDATE bonds SET status = 'released', resolved_height = ? WHERE id = ?",
                         (int(state["height"]), int(bond_id)))
            return {"bond_id": int(bond_id), "status": "released",
                    "amount": str(row["amount"]), "height": int(state["height"])}

    def slash_bond(self, bond_id: int, beneficiary: bytes) -> dict:
        """Pay a slashed bond to the challenger.  Nothing is minted."""
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            row = conn.execute("SELECT * FROM bonds WHERE id = ?", (int(bond_id),)).fetchone()
            if row is None:
                raise NativeNodeError("unknown bond")
            if row["status"] != "locked":
                raise NativeNodeError("bond is not open")
            beneficiary = bytes(beneficiary)
            if not registry.exists(beneficiary):
                raise NativeNodeError("bond beneficiary is not registered")
            value = Decimal(str(row["amount"]))
            registry.move(bytes(row["account"]), beneficiary, value)
            conn.execute(
                "UPDATE bonds SET status = 'slashed', resolved_height = ?, beneficiary = ? "
                "WHERE id = ?", (int(state["height"]), beneficiary, int(bond_id)))
            self._save_state(conn, registry, height=int(state["height"]),
                             day=int(state["current_day"]))
            return {"bond_id": int(bond_id), "status": "slashed",
                    "amount": units.format_amount(value), "beneficiary": beneficiary.hex(),
                    "height": int(state["height"])}

    def rotate(self, envelope, signature, possession_proof) -> dict:
        """Persist an immediate key rotation authorized by the old key.

        Phase 1 stores no future ``pending_rotation`` in the snapshot, so a
        non-immediate activation height is refused rather than silently lost on
        restart.  The proof still has to cover the new key, sender, network,
        version and activation height via the existing rotation scheme.
        """
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            height = int(state["height"])
            if int(envelope.activation_height) != height:
                raise NativeNodeError(
                    "phase-1 native node supports immediate key rotation only "
                    "(activation_height must equal the current height)"
                )
            receipt = registry.rotate(
                envelope,
                signature,
                possession_proof,
                height=height,
            )
            self._save_state(
                conn, registry, height=height, day=int(state["current_day"])
            )
            return {
                "status": "accepted",
                "tx_type": "rotation",
                "address": receipt.address.hex(),
                "nonce": receipt.nonce,
                "height": height,
                "key_version": envelope.new_key_version,
                "activation_height": envelope.activation_height,
            }

    # -- native transfers --------------------------------------------------

    @staticmethod
    def transaction_id(
        envelope: TransferEnvelope, signature: HybridSignature
    ) -> str:
        return _sha256(DOMAIN_NATIVE_TX, envelope.to_bytes() + signature.to_bytes())

    def _receipt(
        self, txid: str, envelope: TransferEnvelope, height: int
    ) -> dict:
        return {
            "txid": txid,
            "status": "accepted",
            "height": height,
            "sender": envelope.sender.hex(),
            "recipient": envelope.recipient.hex(),
            "amount": units.format_amount(envelope.amount),
            "fee": units.format_amount(envelope.fee),
            "nonce": envelope.nonce,
            "key_version": envelope.key_version,
            "chain_id": envelope.chain_id,
        }

    def transfer(
        self, envelope: TransferEnvelope, signature: HybridSignature
    ) -> dict:
        """Validate and atomically apply a signed transfer; idempotent by txid."""
        txid = self.transaction_id(envelope, signature)
        with self.store.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM transactions WHERE txid = ?", (txid,)
            ).fetchone()
            if existing is not None and existing["status"] == "active":
                return json.loads(existing["receipt_json"])
            conflict = conn.execute(
                "SELECT txid FROM transactions WHERE sender = ? AND nonce = ? "
                "AND status = 'active'",
                (bytes(envelope.sender), envelope.nonce),
            ).fetchone()
            if conflict is not None and conflict["txid"] != txid:
                raise NonceConflict(
                    f"nonce {envelope.nonce} already consumed by {conflict['txid']}"
                )
            state, registry = self._load(conn)
            height = int(state["height"])
            # Bonded coins are not spendable: without this a worker could
            # move a bond away and leave nothing to slash.
            registry.set_locked(self._locked_map(conn))
            try:
                registry.transfer(envelope, signature, height=height)
            except BadNonce as exc:
                raise NonceConflict(str(exc)) from exc
            receipt_json = canonical.canonical_json(
                self._receipt(txid, envelope, height)
            ).decode("utf-8")
            envelope_bytes = envelope.to_bytes()
            signature_bytes = signature.to_bytes()
            if existing is None:
                conn.execute(
                    "INSERT INTO transactions(txid, sender, nonce, recipient, envelope, "
                    "signature, receipt_json, status, block_height, accepted_height) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?)",
                    (
                        txid,
                        bytes(envelope.sender),
                        envelope.nonce,
                        bytes(envelope.recipient),
                        envelope_bytes,
                        signature_bytes,
                        receipt_json,
                        height,
                    ),
                )
            else:
                conn.execute(
                    "UPDATE transactions SET envelope = ?, signature = ?, receipt_json = ?, "
                    "status = 'active', block_height = NULL, accepted_height = ? "
                    "WHERE txid = ?",
                    (envelope_bytes, signature_bytes, receipt_json, height, txid),
                )
            self._save_state(
                conn, registry, height=height, day=int(state["current_day"])
            )
            return json.loads(receipt_json)

    # -- fixed work assignments and audited evidence -----------------------

    def register_task(
        self,
        task_id: str,
        *,
        account: bytes,
        round_no: int,
        shard: int,
        step_start: int,
        step_end: int,
        base_digest: bytes | str,
        units_per_step: int,
        kind: str = "training",
    ) -> dict:
        """Bind a fixed work range to exactly one beneficiary.

        ``task_id`` is only a label.  The uniqueness key is the pool-fixed
        ``(kind, round, shard, step_start, step_end, base_digest)`` tuple, so
        renaming a task or switching accounts cannot create a second reward.
        Weight is derived from the range and ``units_per_step``; callers cannot
        supply a different claimed weight.
        """
        if not str(task_id).strip():
            raise NativeNodeError("task_id must not be empty")
        if kind not in ("training", "verification"):
            raise NativeNodeError("task kind must be training or verification")
        if any(
            not isinstance(item, int) or isinstance(item, bool) or item < 0
            for item in (round_no, shard, step_start, step_end)
        ):
            raise NativeNodeError("round/shard/step coordinates must be non-negative integers")
        if step_end < step_start:
            raise NativeNodeError("step_end must not precede step_start")
        if not isinstance(units_per_step, int) or isinstance(units_per_step, bool) or units_per_step <= 0:
            raise NativeNodeError("units_per_step must be a positive integer")
        normalized_digest = _digest32(base_digest, field="base_digest")
        assignment_key = _assignment_key(
            kind=kind,
            round_no=round_no,
            shard=shard,
            step_start=step_start,
            step_end=step_end,
            base_digest=normalized_digest,
        )
        weight = (step_end - step_start + 1) * units_per_step
        with self.store.transaction() as conn:
            _, registry = self._load(conn)
            if not registry.exists(bytes(account)):
                raise NativeNodeError("beneficiary account is not registered")
            try:
                conn.execute(
                    "INSERT INTO tasks(task_id, kind, account, round, shard, step_start, "
                    "step_end, base_digest, units_per_step, assignment_key, work_id, weight) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        str(task_id),
                        kind,
                        bytes(account),
                        round_no,
                        shard,
                        step_start,
                        step_end,
                        normalized_digest.hex(),
                        units_per_step,
                        assignment_key,
                        f"wu-{assignment_key}",
                        str(weight),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                exists = conn.execute(
                    "SELECT task_id FROM tasks WHERE task_id = ?", (str(task_id),)
                ).fetchone()
                if exists is not None:
                    raise TaskExists(f"task {task_id} already exists") from exc
                raise AssignmentExists(
                    "this fixed work range is already assigned to another beneficiary"
                ) from exc
            return {
                "task_id": str(task_id),
                "kind": kind,
                "account": bytes(account).hex(),
                "assignment_key": assignment_key,
                "work_id": f"wu-{assignment_key}",
                "weight": str(weight),
                "domain": "yuki-native-assignment/v2",
            }

    def submit_audited_work(
        self,
        task_id: str,
        *,
        account: bytes,
        result_digest: bytes | str,
        audit_digest: bytes | str,
        settlement_day: int,
        window_id: str,
    ) -> dict:
        """Trusted internal/testing primitive: persist caller-supplied evidence.

        This does **not** replay training and must not be exposed over HTTP.
        Production ingestion goes through :meth:`submit_text_work_result`, which
        runs the independent replay auditor first and then calls the same
        persistence path.
        """
        result = _digest32(result_digest, field="result_digest")
        audit = _digest32(audit_digest, field="audit_digest")
        window = _window_id(window_id)
        if settlement_day < 0:
            raise NativeNodeError("settlement_day must not be negative")
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            if settlement_day > int(state["current_day"]):
                raise NativeNodeError("settlement day is in the future of the test clock")
            if conn.execute(
                "SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ? "
                "AND pool = ? AND status = 'sealed'",
                (settlement_day, window, POOL_TRAINING),
            ).fetchone() is not None:
                raise FreezeNotAllowed(
                    "the settlement window is already sealed; late work cannot "
                    "alter its denominator"
                )
            task = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (str(task_id),)).fetchone()
            if task is None:
                raise UnknownLedgerObject(f"unknown task {task_id}")
            if bytes(task["account"]) != bytes(account):
                raise NativeNodeError("work beneficiary does not match the fixed assignment")
            try:
                conn.execute(
                    "INSERT INTO works(work_id, assignment_key, task_id, account, weight, "
                    "result_digest, audit_digest, settlement_day, window_id, accepted_height, "
                    "status, audit_mode) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'audited', 'replayed')",
                    (
                        str(task["work_id"]),
                        str(task["assignment_key"]),
                        str(task_id),
                        bytes(account),
                        str(task["weight"]),
                        result.hex(),
                        audit.hex(),
                        settlement_day,
                        window,
                        int(state["height"]),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateWork(
                    "this fixed work range already has a recorded audited result"
                ) from exc
            row = conn.execute(
                "SELECT * FROM works WHERE work_id = ?", (str(task["work_id"]),)
            ).fetchone()
            return self._work_dict(row)

    def issue_signed_assignment(self, body: dict, signature: bytes,
                                requester_public_key: bytes) -> dict:
        """Verify and persist a signed replica assignment envelope."""
        try:
            assignment = ReplicaAssignment.from_body(body)
        except (KeyError, TypeError, ValueError) as exc:
            raise NativeNodeError(f"invalid replica assignment: {exc}") from exc
        if not isinstance(signature, bytes) or not isinstance(requester_public_key, bytes):
            raise NativeNodeError("assignment signature/key must be bytes")
        try:
            verify_assignment(
                assignment, signature, HybridPublicKey.from_bytes(requester_public_key),
                chain_id=self.chain_id, network=self.network,
                suite=SIGNATURE_SUITE)
        except Exception as exc:  # noqa: BLE001 - auth failure is a refusal
            raise NativeNodeError(f"assignment signature rejected: {exc}") from exc
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            height = int(state["height"])
            if assignment.expires_height <= height:
                raise NativeNodeError("replica assignment has expired")
            if not registry.exists(assignment.requester):
                raise NativeNodeError("assignment requester is not registered")
            if registry.is_revoked(assignment.requester):
                raise NativeNodeError("assignment requester is revoked")
            if (self.assignment_issuer_allowlist is not None
                    and assignment.requester.hex() not in self.assignment_issuer_allowlist):
                raise NativeNodeError("assignment requester is not an authorized issuer")
            if registry.account(assignment.requester).public_key.to_bytes() != requester_public_key:
                raise NativeNodeError("assignment requester key does not match the active key")
            if not registry.exists(assignment.account):
                raise NativeNodeError("assignment account is not registered")
            if assignment.chain_id != self.chain_id:
                raise NativeNodeError("assignment chain_id does not match this node")
            if assignment.network != self.network:
                raise NativeNodeError("assignment network does not match this node")
            if assignment.requester_key_version != registry.account(assignment.requester).key_version:
                raise NativeNodeError("assignment requester key version is stale")
            if conn.execute(
                    "SELECT 1 FROM replica_assignment_envelopes WHERE work_key=? "
                    "OR work_fingerprint=?",
                    (assignment.work_key, assignment.work_fingerprint)).fetchone() is not None:
                raise NativeNodeError(
                    "assignment work_key/work fingerprint is already issued")
            try:
                conn.execute(
                    "INSERT INTO replica_assignment_envelopes("
                    "assignment_id, work_key, coordinate_digest, requester, account, steps, "
                    "work_units, config_digest, corpus_sha256, baseline_digest, layout_digest, "
                    "expires_height, nonce, chain_id, network, requester_key_version, "
                    "work_fingerprint, signature, status, created_height) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'issued', ?)",
                    (assignment.assignment_id, assignment.work_key,
                     assignment.coordinate_digest,
                     assignment.requester, assignment.account, assignment.steps,
                     str(assignment.work_units), assignment.config_digest,
                     assignment.corpus_sha256, assignment.baseline_digest,
                     assignment.layout_digest, assignment.expires_height, assignment.nonce,
                     assignment.chain_id, assignment.network,
                     assignment.requester_key_version, assignment.work_fingerprint,
                     signature, height))
            except sqlite3.IntegrityError as exc:
                raise NativeNodeError("assignment_id or work_key already exists") from exc
            return {"assignment_id": assignment.assignment_id,
                    "coordinate_digest": assignment.coordinate_digest,
                    "work_key": assignment.work_key, "status": "issued",
                    "steps": assignment.steps, "work_units": assignment.work_units}

    def create_replica_group(
        self,
        coordinate_digest: str,
        *,
        steps: int,
        settlement_day: int,
        window_id: str,
        slots: list[dict],
        total_weight: str | int,
        assignment_work_units: int | None = None,
        assignment_account: bytes = b"",

        allow_unregistered_workers: bool = False,
        require_commitment: bool = True,
        spot_check_rate: float | None = None,
        _pool_selected: bool = False,
        _assignment_id: str | None = None,
    ) -> dict:
        """Create a replica group without creating work or rewards.

        total_weight is an integer in [1, 2**63 - 1], or an ASCII decimal
        string of 1..19 digits. Earlier slots receive the remainder; zero shares are allowed
        when total_weight is smaller than the slot count.
        Workers must match active registry keys unless explicitly allowed to be
        unregistered. An optional worker_account must match the key-derived address.
        assignment_account binds evidence headers independently of payout accounts.
        """
        if not isinstance(assignment_account, bytes) or len(assignment_account) != 32:
            raise NativeNodeError("assignment_account must be 32 bytes")
        if type(allow_unregistered_workers) is not bool:
            raise NativeNodeError("allow_unregistered_workers must be a boolean")
        if type(require_commitment) is not bool:
            raise NativeNodeError("require_commitment must be a boolean")
        if (allow_unregistered_workers or not require_commitment) and (
            os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1"
        ):
            raise NativeNodeError("insecure replica test mode is disabled")
        if not _pool_selected and os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1":
            raise NativeNodeError(
                "manual replica roster requires YUKI_ALLOW_INSECURE_REPLICA_TEST_MODE=1; "
                "use create_replica_group_from_assignment in production")
        if _assignment_id is None and os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1":
            raise NativeNodeError(
                "legacy replica group creation is disabled in production; "
                "use create_replica_group_from_assignment")
        if _assignment_id is not None and not _HEX64.fullmatch(str(_assignment_id)):
            raise NativeNodeError("assignment_id must be 64 lowercase hex")
        if _assignment_id is not None:
            with self.store.read() as check_conn:
                envelope = check_conn.execute(
                    "SELECT * FROM replica_assignment_envelopes WHERE assignment_id=?",
                    (str(_assignment_id),)).fetchone()
                state_row = check_conn.execute(
                    "SELECT height FROM node_state WHERE id=1").fetchone()
            if envelope is None:
                raise NativeNodeError("unknown replica assignment")
            if str(envelope["status"]) not in ("issued", "active"):
                raise NativeNodeError("replica assignment is not consumable")
            if (state_row is not None
                    and int(envelope["expires_height"]) <= int(state_row["height"])):
                raise NativeNodeError("replica assignment has expired")
            if (str(envelope["coordinate_digest"]) != str(coordinate_digest)
                    or int(envelope["steps"]) != int(steps)
                    or int(envelope["work_units"]) != int(total_weight)
                    or bytes(envelope["account"]) != bytes(assignment_account)):
                raise NativeNodeError("group parameters do not match the signed assignment")
        if isinstance(total_weight, str):
            if not re.fullmatch(r"[0-9]{1,19}", total_weight):
                raise NativeNodeError("total_weight must be a positive integer <= 2**63 - 1")
            weight = int(total_weight)
        elif isinstance(total_weight, int) and not isinstance(total_weight, bool):
            weight = total_weight
        else:
            raise NativeNodeError("total_weight must be a positive integer <= 2**63 - 1")
        if not 1 <= weight <= MAX_REPLICA_WEIGHT:
            raise NativeNodeError("total_weight must be a positive integer <= 2**63 - 1")
        if assignment_work_units is not None:
            if (type(assignment_work_units) is not int or assignment_work_units < 1
                    or assignment_work_units != weight):
                raise NativeNodeError(
                    "assignment_work_units must equal total_weight")
        elif require_commitment:
            raise NativeNodeError(
                "assignment_work_units is required when require_commitment is true")
        if not _HEX64.fullmatch(str(coordinate_digest)):
            raise NativeNodeError("coordinate_digest must be 64 lowercase hex")
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 128:
            raise NativeNodeError("replica steps must be in [1, 128]")
        if not isinstance(settlement_day, int) or isinstance(settlement_day, bool) or settlement_day < 0:
            raise NativeNodeError("settlement_day must be a non-negative integer")
        if not isinstance(window_id, str) or not window_id or len(window_id) > 128:
            raise NativeNodeError("window_id is required")
        if not isinstance(slots, list) or not 2 <= len(slots) <= 8:
            raise NativeNodeError("a replica group needs 2..8 slots")
        quotient, remainder = divmod(weight, len(slots))
        accounts = set()
        worker_keys = set()
        worker_accounts = set()
        normalized = []
        for index, slot in enumerate(slots):
            if not isinstance(slot, dict):
                raise NativeNodeError("replica slot must be an object")
            account = slot.get("account")
            backend = slot.get("backend_hash")
            commitment = slot.get("commitment")
            if not isinstance(account, bytes) or len(account) != 32:
                raise NativeNodeError(f"slot {index} account must be 32 bytes")
            if not isinstance(backend, str) or not _HEX64.fullmatch(backend):
                raise NativeNodeError(f"slot {index} backend_hash must be 64 hex")
            if not isinstance(commitment, str) or not _HEX64.fullmatch(commitment):
                raise NativeNodeError(f"slot {index} commitment must be 64 hex")
            if account in accounts:
                raise NativeNodeError("replica accounts must be distinct")
            worker_key = slot.get("worker_public_key")
            if not isinstance(worker_key, bytes):
                raise NativeNodeError(f"slot {index} worker_public_key must be combined key bytes")
            try:
                public_key = HybridPublicKey.from_bytes(worker_key)
                worker_account = address_commitment(
                    public_key, network=self.network, suite=SIGNATURE_SUITE)
            except ValueError as exc:
                raise NativeNodeError(f"slot {index} invalid worker_public_key: {exc}") from exc
            if "worker_account" in slot:
                supplied_worker = slot["worker_account"]
                if not isinstance(supplied_worker, bytes) or len(supplied_worker) != 32:
                    raise NativeNodeError(f"slot {index} worker_account must be 32 bytes")
                if supplied_worker != worker_account:
                    raise NativeNodeError(f"slot {index} worker_account does not match worker key")
            if worker_key in worker_keys or worker_account in worker_accounts:
                raise NativeNodeError("replica worker keys/accounts must be distinct")
            worker_keys.add(worker_key)
            worker_accounts.add(worker_account)
            accounts.add(account)
            normalized.append((index, account, backend, commitment, worker_key, worker_account))
        if accounts & worker_accounts:
            raise NativeNodeError("replica payout accounts must be distinct from all worker accounts")
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            for index, _, _, _, worker_key, worker_account in normalized:
                if registry.exists(worker_account):
                    if registry.is_revoked(worker_account):
                        raise NativeNodeError(f"slot {index} worker account is revoked")
                    if registry.account(worker_account).public_key.to_bytes() != worker_key:
                        raise NativeNodeError(f"slot {index} worker key does not match active registry key")
                elif not allow_unregistered_workers:
                    raise NativeNodeError(f"slot {index} worker account is not registered")
            if settlement_day > int(state["current_day"]):
                raise NativeNodeError("settlement day is in the future of the test clock")
            if conn.execute("SELECT 1 FROM replica_groups WHERE coordinate_digest=?",
                            (coordinate_digest,)).fetchone():
                raise NativeNodeError("replica group already exists")
            if conn.execute(
                    "SELECT 1 FROM sealed_windows WHERE day=? AND window_id=? "
                    "AND pool=? AND status='sealed'",
                    (settlement_day, window_id, POOL_TRAINING)).fetchone():
                raise NativeNodeError("settlement window is sealed")
            conn.execute(
                "INSERT INTO replica_groups(coordinate_digest, steps, slot_count, "
                "status, verdict_json, created_height, settlement_day, window_id, total_weight, "
                "require_commitment, spot_check_rate, spot_check_height, "
                    "reveal_deadline_height, assignment_id, "
                    "assignment_account, allow_unregistered_workers) "
                "VALUES(?, ?, ?, 'collecting', NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (coordinate_digest, steps, len(normalized), int(state["height"]),
                 settlement_day, window_id, str(weight), 1 if require_commitment else 0,
                 None if spot_check_rate is None else repr(float(spot_check_rate)),
                 int(state["height"]) + 1, int(state["height"]) + 3,
                 _assignment_id, assignment_account, int(allow_unregistered_workers)))
            for index, account, backend, commitment, worker_key, worker_account in normalized:
                conn.execute(
                    "INSERT INTO replica_slots(coordinate_digest, slot, account, "
                    "backend_hash, commitment, evidence_digest, checkpoint_sha256, "
                    "result_digest, status, share_weight, worker_public_key, worker_account) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'committed', ?, ?, ?)",
                    (coordinate_digest, index, account, backend, commitment, "", "", "",
                     str(quotient + (index < remainder)), worker_key, worker_account))
            return {"coordinate_digest": coordinate_digest, "steps": steps,
                    "slots": len(normalized), "status": "collecting"}

    def bond_operator(self, account: bytes, operator_id: str,
                      amount: Decimal | None = None) -> dict:
        """Lock the operator admission bond from a registered account."""
        value = amount if amount is not None else self.operator_bond_amount
        if value is None:
            raise NativeNodeError("operator bond is not configured")
        return self.lock_bond(account, f"operator:{operator_id}", value)

    def enroll_replica_worker(self, account: bytes, *,
                              worker_public_key: bytes,
                              backend_hash: str,
                              operator_id: str = "unassigned",
                              operator_account: bytes | None = None,
                              operator_signature: bytes | None = None) -> dict:
        """Enroll a registered worker under an auditable operator identity."""
        if not isinstance(account, bytes) or len(account) != 32:
            raise NativeNodeError("worker account must be 32 bytes")
        if not isinstance(worker_public_key, bytes):
            raise NativeNodeError("worker_public_key must be bytes")
        if not isinstance(backend_hash, str) or not _HEX64.fullmatch(backend_hash):
            raise NativeNodeError("backend_hash must be 64 lowercase hex")
        if (not isinstance(operator_id, str) or not operator_id
                or len(operator_id) > 64
                or not all(c.isalnum() or c in "._:-" for c in operator_id)):
            raise NativeNodeError("operator_id must be 1..64 safe characters")
        if (self.operator_allowlist is not None
                and operator_id not in self.operator_allowlist):
            raise NativeNodeError("operator is not in the replica allowlist")
        production = (os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1")
        if production and self.operator_allowlist is not None:
            if operator_account is None or operator_signature is None:
                raise NativeNodeError("operator signature is required in production")
        if operator_account is not None:
            if not isinstance(operator_account, bytes) or len(operator_account) != 32:
                raise NativeNodeError("operator_account must be 32 bytes")
            if operator_account == account:
                raise NativeNodeError("operator and worker accounts must differ")
            if not isinstance(operator_signature, bytes):
                raise NativeNodeError("operator_signature must be bytes")
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            if not registry.exists(account):
                raise NativeNodeError("worker account is not registered")
            if registry.is_revoked(account):
                raise NativeNodeError("worker account is revoked")
            if registry.account(account).public_key.to_bytes() != worker_public_key:
                raise NativeNodeError("worker key does not match active registry key")
            if operator_account is not None:
                if (not registry.exists(operator_account)
                        or registry.is_revoked(operator_account)):
                    raise NativeNodeError("operator account is not active")
                message = canonical.canonical_json({
                    "domain": "yuki-replica-operator-enroll/v1",
                    "chain_id": self.chain_id,
                    "worker_account": account.hex(),
                    "backend_hash": backend_hash,
                    "operator_id": operator_id,
                    "operator_account": operator_account.hex(),
                })
                try:
                    public_key = registry.account(operator_account).public_key
                    if not canonical.verify(
                            public_key, message, HybridSignature.from_bytes(
                                operator_signature),
                            ctx=canonical.MLDSA_CTX_OPERATOR):
                        raise ValueError("signature is invalid")
                except Exception as exc:  # noqa: BLE001
                    raise NativeNodeError(
                        f"operator signature is invalid: {exc}") from exc
            if self.operator_bond_amount is not None:
                bond = conn.execute(
                    "SELECT amount FROM bonds WHERE account=? AND work_id=? "
                    "AND status='locked'", (account, f"operator:{operator_id}")).fetchone()
                if (bond is None
                        or Decimal(str(bond["amount"])) < self.operator_bond_amount):
                    raise NativeNodeError("operator bond is not locked")
            existing = conn.execute(
                "SELECT * FROM replica_workers WHERE account=?", (account,)).fetchone()
            if existing is not None and bytes(existing["worker_public_key"]) != worker_public_key:
                raise NativeNodeError("worker account is enrolled with a different key")
            conn.execute(
                "INSERT INTO replica_workers(account, worker_public_key, backend_hash, "
                "operator_id, operator_account, enrolled_height, active) VALUES(?, ?, ?, ?, ?, ?, 1) "
                "ON CONFLICT(account) DO UPDATE SET backend_hash=excluded.backend_hash, "
                "operator_id=excluded.operator_id, operator_account=excluded.operator_account, active=1",
                (account, worker_public_key, backend_hash, operator_id,
                 operator_account, int(state["height"])))
            return {"account": account.hex(), "backend_hash": backend_hash,
                    "operator_id": operator_id, "operator_account": (None if operator_account is None else operator_account.hex()), "active": True,
                    "enrolled_height": int(state["height"])}

    def create_replica_group_from_assignment(
        self,
        assignment_id: str,
        *,
        worker_metadata: dict[str, dict],
        replica_count: int,
        selection_seed: bytes,
        allow_unregistered_workers: bool = False,
        require_commitment: bool = True,
    ) -> dict:
        """Create a group from a stored signed assignment envelope."""
        with self.store.read() as conn:
            row = conn.execute(
                "SELECT * FROM replica_assignment_envelopes WHERE assignment_id=?",
                (assignment_id,)).fetchone()
            if row is None:
                raise NativeNodeError("unknown replica assignment")
            if str(row["status"]) not in ("issued", "active"):
                raise NativeNodeError("replica assignment is not consumable")
            state, registry = self._load(conn)
            if int(row["expires_height"]) <= int(state["height"]):
                raise NativeNodeError("replica assignment has expired")
            if conn.execute(
                    "SELECT 1 FROM replica_groups WHERE coordinate_digest=?",
                    (str(row["coordinate_digest"]),)).fetchone() is not None:
                raise NativeNodeError("replica group already exists for this assignment")
            try:
                assignment = ReplicaAssignment(
                    work_key=str(row["work_key"]),
                    coordinate_digest=str(row["coordinate_digest"]),
                    requester=bytes(row["requester"]),
                    account=bytes(row["account"]),
                    steps=int(row["steps"]),
                    work_units=int(row["work_units"]),
                    config_digest=str(row["config_digest"]),
                    corpus_sha256=str(row["corpus_sha256"]),
                    baseline_digest=str(row["baseline_digest"]),
                    layout_digest=str(row["layout_digest"]),
                    expires_height=int(row["expires_height"]),
                    nonce=int(row["nonce"]),
                    chain_id=int(row["chain_id"]),
                    network=str(row["network"]),
                    requester_key_version=int(row["requester_key_version"]),
                )
                if assignment.assignment_id != assignment_id:
                    raise ValueError("assignment digest does not match row")
                if (not registry.exists(assignment.requester)
                        or registry.is_revoked(assignment.requester)):
                    raise ValueError("assignment requester is not active")
                if (self.assignment_issuer_allowlist is not None
                        and assignment.requester.hex() not in self.assignment_issuer_allowlist):
                    raise ValueError("assignment requester is not an authorized issuer")
                verify_assignment(
                    assignment, bytes(row["signature"]),
                    registry.account(assignment.requester).public_key,
                    chain_id=self.chain_id, network=self.network,
                    suite=SIGNATURE_SUITE)
            except Exception as exc:  # noqa: BLE001
                raise NativeNodeError(f"assignment verification failed: {exc}") from exc
            issue_block = conn.execute(
                "SELECT hash FROM blocks WHERE canonical=1 AND height=?",
                (int(row["created_height"]),)).fetchone()
            selection_source = (
                str(issue_block["hash"]) if issue_block is not None
                else str(state["state_root"]))
            derived_seed = hashlib.sha256(
                b"YUKI/replica-selection/v1" + assignment_id.encode()
                + selection_source.encode()).digest()
            result = self.create_replica_group_from_registry(
                assignment.coordinate_digest,
                steps=assignment.steps,
                settlement_day=int(state["current_day"]),
                window_id=assignment.coordinate_digest,
                replica_count=replica_count,
                selection_seed=derived_seed,
                total_weight=assignment.work_units,
                assignment_account=assignment.account,
                worker_metadata=worker_metadata,
                assignment_work_units=assignment.work_units,
                allow_unregistered_workers=allow_unregistered_workers,
                require_commitment=require_commitment,
                assignment_id=assignment_id,
                require_distinct_operators=True,
                spot_check_rate=float(
                    self.replica_spot_check_rate
                    if self.replica_spot_check_rate is not None
                    else replica_protocol.MIN_REPLICA_SPOT_CHECK_RATE),
            )
            with self.store.transaction() as write_conn:
                write_conn.execute(
                    "UPDATE replica_assignment_envelopes SET status='active' "
                    "WHERE assignment_id=? AND status='issued'", (assignment_id,))
            return result

    def create_replica_group_from_pool(
        self,
        coordinate_digest: str,
        *,
        steps: int,
        settlement_day: int,
        window_id: str,
        slots: list[dict] | None = None,
        worker_pool: list[dict],
        replica_count: int,
        selection_seed: bytes,
        total_weight: str | int,
        assignment_account: bytes,
        assignment_work_units: int | None = None,
        allow_unregistered_workers: bool = False,
        require_commitment: bool = True,
    ) -> dict:
        """Select replicas from a registered pool, then create the group."""
        from .replica_selection import select_replica_workers

        if slots is not None:
            raise NativeNodeError("pool selection does not accept a manual slot list")
        selected = select_replica_workers(worker_pool, replica_count, selection_seed)
        built = []
        for worker in selected:
            if not isinstance(worker, dict):
                raise NativeNodeError("worker_pool entries must be objects")
            built.append({
                "account": worker["account"],
                "worker_public_key": worker["worker_public_key"],
                "backend_hash": worker["backend_hash"],
                "commitment": worker["commitment"],
            })
        return self.create_replica_group(
            coordinate_digest, steps=steps, settlement_day=settlement_day,
            window_id=window_id, slots=built, total_weight=total_weight,
            assignment_account=assignment_account,
            assignment_work_units=assignment_work_units,
            allow_unregistered_workers=allow_unregistered_workers,
            require_commitment=require_commitment, _pool_selected=True,
        )

    def create_replica_group_from_registry(
        self,
        coordinate_digest: str,
        *,
        steps: int,
        settlement_day: int,
        window_id: str,
        replica_count: int,
        selection_seed: bytes,
        total_weight: str | int,
        assignment_account: bytes,
        worker_metadata: dict[str, dict],
        assignment_work_units: int | None = None,
        allow_unregistered_workers: bool = False,
        require_commitment: bool = True,
        assignment_id: str | None = None,
        require_distinct_operators: bool = False,
        spot_check_rate: float | None = None,
    ) -> dict:
        """Select replicas from the active account registry.

        Callers provide only per-account commitment/backend metadata; they do not
        choose the selected roster. The public seed fixes the selection.
        """
        from .replica_selection import select_replica_workers

        with self.store.read() as conn:
            state, registry = self._load(conn)
            rows = conn.execute(
                "SELECT * FROM replica_workers WHERE active=1 ORDER BY account").fetchall()
            candidates = []
            for row in rows:
                account = bytes(row["account"])
                if registry.is_revoked(account):
                    continue
                active_key = registry.account(account).public_key.to_bytes()
                if active_key != bytes(row["worker_public_key"]):
                    continue
                operator_id = str(row["operator_id"])
                if (self.operator_allowlist is not None
                        and operator_id not in self.operator_allowlist):
                    continue
                if (self.operator_allowlist is not None
                        and os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1"
                        and row["operator_account"] is None):
                    continue
                if self.operator_bond_amount is not None:
                    bond = conn.execute(
                        "SELECT amount FROM bonds WHERE account=? AND work_id=? "
                        "AND status='locked'",
                        (account, f"operator:{operator_id}")).fetchone()
                    if (bond is None or Decimal(str(bond["amount"]))
                            < self.operator_bond_amount):
                        continue
                candidates.append({
                    "account": account,
                    "worker_public_key": active_key,
                    "backend_hash": str(row["backend_hash"]),
                    "operator_id": str(row["operator_id"]),
                    "commitment": "0" * 64,
                })
        if len(candidates) < replica_count:
            raise NativeNodeError("not enough enrolled replica workers")
        selected = select_replica_workers(candidates, replica_count, selection_seed)
        if require_distinct_operators:
            operators = {str(worker["operator_id"]) for worker in selected}
            if len(operators) != len(selected):
                raise NativeNodeError("selected replica workers are not operator-independent")
        slots = []
        for worker in selected:
            account_hex = bytes(worker["account"]).hex()
            meta = worker_metadata.get(account_hex)
            if meta is None:
                raise NativeNodeError(
                    f"missing metadata for selected worker {account_hex}")
            payout = meta.get("payout_account")
            if not isinstance(payout, bytes) or len(payout) != 32:
                raise NativeNodeError("worker metadata must include a 32-byte payout_account")
            slots.append({
                "account": payout,
                "worker_public_key": worker["worker_public_key"],
                "worker_account": bytes(worker["account"]),
                "backend_hash": worker["backend_hash"],
                "commitment": meta["commitment"],
            })
        return self.create_replica_group(
            coordinate_digest, steps=steps, settlement_day=settlement_day,
            window_id=window_id, slots=slots, total_weight=total_weight,
            assignment_account=assignment_account,
            assignment_work_units=assignment_work_units,
            allow_unregistered_workers=allow_unregistered_workers,
            require_commitment=require_commitment, _pool_selected=True,
            _assignment_id=assignment_id,
            spot_check_rate=spot_check_rate,
        )

    def disputed_replica_groups(self) -> list[dict]:
        """List groups waiting for signed referee arbitration."""
        with self.store.read() as conn:
            rows = conn.execute(
                "SELECT coordinate_digest, slot_count, created_height, assignment_id "
                "FROM replica_groups WHERE status='disputed' "
                "ORDER BY created_height, coordinate_digest").fetchall()
        return [{
            "coordinate_digest": str(row["coordinate_digest"]),
            "slot_count": int(row["slot_count"]),
            "created_height": int(row["created_height"]),
            "assignment_id": (None if row["assignment_id"] is None
                              else str(row["assignment_id"])),
        } for row in rows]

    def replica_group_audit_report(self) -> dict:
        """Classify groups by assignment binding for migration review."""
        with self.store.read() as conn:
            rows = conn.execute(
                "SELECT coordinate_digest, status, assignment_id, created_height, "
                "finalized_height FROM replica_groups ORDER BY created_height, coordinate_digest"
            ).fetchall()
        legacy = []
        bound = []
        for row in rows:
            item = {
                "coordinate_digest": str(row["coordinate_digest"]),
                "status": str(row["status"]),
                "created_height": int(row["created_height"]),
                "finalized_height": (None if row["finalized_height"] is None
                                     else int(row["finalized_height"])),
                "assignment_id": (None if row["assignment_id"] is None
                                  else str(row["assignment_id"])),
            }
            (legacy if row["assignment_id"] is None else bound).append(item)
        return {"legacy": legacy, "bound": bound}

    def replica_evidence(self, evidence_digest: str) -> bytes:
        """Return a persisted replica evidence blob."""
        if not isinstance(evidence_digest, str) or not _HEX64.fullmatch(evidence_digest):
            raise NativeNodeError("evidence_digest must be 64 lowercase hex")
        with self.store.read() as conn:
            row = conn.execute(
                "SELECT body FROM replica_evidence WHERE evidence_digest=?",
                (evidence_digest,)).fetchone()
        if row is None:
            raise NativeNodeError("unknown replica evidence")
        return bytes(row["body"])

    def replica_share_plan(self, coordinate_digest: str) -> dict:
        """Return persisted decimal weights and current slot statuses in slot order."""
        with self.store.read() as conn:
            group = conn.execute(
                "SELECT total_weight FROM replica_groups WHERE coordinate_digest=?",
                (coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            slots = conn.execute(
                "SELECT slot, account, share_weight, status FROM replica_slots "
                "WHERE coordinate_digest=? ORDER BY slot", (coordinate_digest,)).fetchall()
            return {"total_weight": str(group["total_weight"]),
                    "slots": [{"slot": int(slot["slot"]),
                               "account": bytes(slot["account"]).hex(),
                               "share_weight": str(slot["share_weight"]),
                               "status": str(slot["status"])} for slot in slots]}

    def record_replica_reveal(
        self,
        coordinate_digest: str,
        slot: int,
        *,
        evidence_digest: str,
        checkpoint_sha256: str,
        result_digest: str,
        worker_signature: bytes,
        evidence: bytes | None = None,
        reveal_nonce: str | None = None,
    ) -> dict:
        """Recheck worker authority and authenticate a committed replica result."""
        if not isinstance(coordinate_digest, str) or not _HEX64.fullmatch(coordinate_digest):
            raise NativeNodeError("coordinate_digest must be 64 lowercase hex")
        if type(slot) is not int or not 0 <= slot < 8:
            raise NativeNodeError("slot must be an integer in [0, 7]")
        if not isinstance(worker_signature, bytes):
            raise NativeNodeError("worker_signature must be combined signature bytes")
        for label, value in (
                ("evidence_digest", evidence_digest),
                ("checkpoint_sha256", checkpoint_sha256),
                ("result_digest", result_digest)):
            if not isinstance(value, str) or not _HEX64.fullmatch(value):
                raise NativeNodeError(f"{label} must be 64 lowercase hex")
        if evidence is not None or reveal_nonce is not None:
            if not isinstance(evidence, bytes) or not isinstance(reveal_nonce, str):
                raise NativeNodeError("evidence and reveal_nonce must be supplied together")
            if len(reveal_nonce) % 2 or not re.fullmatch(r"[0-9a-f]+", reveal_nonce):
                raise NativeNodeError("reveal_nonce must be lowercase hex")
            from .text_work import parse_evidence
            try:
                header, delta = parse_evidence(evidence)
                values, _ = _replica_evidence_values(header, delta)
            except Exception as exc:  # noqa: BLE001
                raise NativeNodeError(f"cannot verify replica commitment: {exc}") from exc
        with self.store.transaction() as conn:
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            if str(group["status"]) not in ("collecting", "revealing"):
                raise NativeNodeError("replica group is not collecting reveals")
            deadline = group["reveal_deadline_height"]
            height_row = conn.execute(
                "SELECT height FROM node_state WHERE id=1").fetchone()
            height = 0 if height_row is None else int(height_row["height"])
            if deadline is not None and height >= int(deadline):
                raise NativeNodeError("replica reveal deadline has passed")
            slot_row = conn.execute(
                "SELECT * FROM replica_slots WHERE coordinate_digest=? AND slot=?",
                (coordinate_digest, slot)).fetchone()
            if slot_row is None:
                raise NativeNodeError("unknown replica slot")
            if not slot_row["worker_public_key"] or not slot_row["worker_account"]:
                raise NativeNodeError("replica slot has no bound worker key (legacy slot)")
            if not group["assignment_account"]:
                raise NativeNodeError("replica group has no assignment account (legacy group)")
            if not bool(group["allow_unregistered_workers"]):
                _, registry = self._load(conn)
                worker_account = bytes(slot_row["worker_account"])
                if not registry.exists(worker_account):
                    raise NativeNodeError("worker account is not registered")
                if registry.is_revoked(worker_account):
                    raise NativeNodeError("worker account is revoked")
                if registry.account(worker_account).public_key.to_bytes() != bytes(slot_row["worker_public_key"]):
                    raise NativeNodeError("worker key does not match active registry key")
            if bool(group["require_commitment"]) and (
                    evidence is None or reveal_nonce is None):
                raise NativeNodeError("evidence and reveal_nonce are required for this replica group")
            if evidence is not None:
                if hashlib.sha256(evidence).hexdigest() != evidence_digest:
                    raise NativeNodeError("evidence bytes do not match the signed digest")
                if header.get("account") != bytes(group["assignment_account"]).hex():
                    raise NativeNodeError("replica evidence belongs to another assignment account")
                self._verify_assignment_evidence(conn, group, header)
                if header.get("coordinate_digest") != coordinate_digest:
                    raise NativeNodeError("replica evidence belongs to another coordinate")
                if bool(group["require_commitment"]):
                    if int(header.get("work_units", -1)) != int(group["total_weight"]):
                        raise NativeNodeError(
                            "replica evidence work_units does not match total_weight")
                    if int(header.get("steps", -1)) != int(group["steps"]):
                        raise NativeNodeError(
                            "replica evidence steps does not match group steps")
                    assignment_digest = str(header.get("assignment_digest", ""))
                    if not _HEX64.fullmatch(assignment_digest):
                        raise NativeNodeError("replica evidence has no valid assignment digest")
                    bound = conn.execute(
                        "SELECT * FROM replica_assignments WHERE assignment_digest=?",
                        (assignment_digest,)).fetchone()
                    if bound is not None:
                        if (str(bound["coordinate_digest"]) != coordinate_digest
                                or bytes(bound["account"]) != bytes(group["assignment_account"])
                                or int(bound["steps"]) != int(group["steps"])
                                or int(bound["work_units"]) != int(group["total_weight"])):
                            raise NativeNodeError(
                                "assignment digest is bound to a different replica group")
                    else:
                        try:
                            conn.execute(
                                "INSERT INTO replica_assignments(assignment_digest, "
                                "coordinate_digest, account, steps, work_units, bound_height) "
                                "VALUES(?, ?, ?, ?, ?, ?)",
                                (assignment_digest, coordinate_digest,
                                 bytes(group["assignment_account"]), int(group["steps"]),
                                 str(group["total_weight"]), int(group["created_height"])))
                        except sqlite3.IntegrityError as exc:
                            raise NativeNodeError(
                                "assignment digest is already bound to another coordinate") from exc
                backend = header.get("backend")
                if not isinstance(backend, dict):
                    raise NativeNodeError("replica evidence has no backend fingerprint")
                if hashlib.sha256(canonical.canonical_json(backend)).hexdigest() != str(slot_row["backend_hash"]):
                    raise NativeNodeError("replica evidence backend does not match the slot")
                if header.get("result_checkpoint_sha256") != checkpoint_sha256:
                    raise NativeNodeError("replica evidence checkpoint does not match the signed checkpoint")
                expected = make_commitment(bytes(slot_row["account"]).hex(),
                                           coordinate_digest, values, bytes.fromhex(reveal_nonce))
                if expected != str(slot_row["commitment"]):
                    raise NativeNodeError("replica reveal does not match its commitment")
                stored = conn.execute(
                    "SELECT body FROM replica_evidence WHERE evidence_digest=?",
                    (evidence_digest,)).fetchone()
                if stored is not None:
                    if bytes(stored["body"]) != evidence:
                        raise NativeNodeError("stored evidence digest collision")
                else:
                    conn.execute(
                        "INSERT INTO replica_evidence(evidence_digest, body, stored_height) "
                        "VALUES(?, ?, ?)",
                        (evidence_digest, evidence, int(group["created_height"])))
            message = canonical.canonical_json({
                "domain": "yuki-replica-reveal/v1",
                "chain_id": self.chain_id,
                "worker_account": bytes(slot_row["worker_account"]).hex(),
                "payout_account": bytes(slot_row["account"]).hex(),
                "coordinate_digest": coordinate_digest, "slot": slot,
                "evidence_digest": evidence_digest,
                "checkpoint_sha256": checkpoint_sha256, "result_digest": result_digest})
            try:
                public_key = HybridPublicKey.from_bytes(bytes(slot_row["worker_public_key"]))
                signature = HybridSignature.from_bytes(worker_signature)
                if not canonical.verify(public_key, message, signature,
                                        ctx=canonical.MLDSA_CTX_REPLICA):
                    raise NativeNodeError("invalid replica worker signature")
            except ValueError as exc:
                raise NativeNodeError(f"invalid replica worker signature: {exc}") from exc
            if str(slot_row["status"]) == "revealed":
                if (str(slot_row["evidence_digest"]) == evidence_digest
                        and str(slot_row["checkpoint_sha256"]) == checkpoint_sha256
                        and str(slot_row["result_digest"]) == result_digest):
                    return {"coordinate_digest": coordinate_digest, "slot": slot,
                            "status": "revealed", "idempotent": True}
                raise NativeNodeError("replica slot already revealed different bytes")
            conn.execute(
                "UPDATE replica_slots SET evidence_digest=?, checkpoint_sha256=?, "
                "result_digest=?, status='revealed' WHERE coordinate_digest=? AND slot=?",
                (evidence_digest, checkpoint_sha256, result_digest,
                 coordinate_digest, slot))
            revealed = conn.execute(
                "SELECT COUNT(*) AS n FROM replica_slots WHERE coordinate_digest=? "
                "AND status='revealed'", (coordinate_digest,)).fetchone()["n"]
            if int(revealed) == int(group["slot_count"]):
                conn.execute("UPDATE replica_groups SET status='revealing' "
                             "WHERE coordinate_digest=?", (coordinate_digest,))
            return {"coordinate_digest": coordinate_digest, "slot": slot,
                    "status": "revealed", "idempotent": False}

    def evaluate_replica_group(self, coordinate_digest: str,
                               evidences: list[bytes], *, spot_check_rate: float = 0.0,
                               seed: bytes = b"") -> dict:
        """Compare replica evidence; no work or reward is written by this step.

        Evidence that cannot be verified never leaves the group stuck in
        ``revealing``: the group is marked ``disputed`` (resolvable through
        referee arbitration) and the verification error is re-raised.
        """
        try:
            return self._evaluate_replica_group(
                coordinate_digest, evidences,
                spot_check_rate=spot_check_rate, seed=seed)
        except ReplicaEvidenceError as exc:
            self._mark_replica_group_disputed(coordinate_digest, str(exc))
            raise

    def _evaluate_replica_group(self, coordinate_digest: str,
                                evidences: list[bytes], *, spot_check_rate: float = 0.0,
                                seed: bytes = b"") -> dict:
        if not isinstance(evidences, list) or not all(isinstance(e, bytes) for e in evidences):
            raise NativeNodeError("evidences must be a list of bytes")
        if not 0.0 <= spot_check_rate <= 1.0:
            raise NativeNodeError("spot_check_rate must be in [0, 1]")
        if 0.0 < spot_check_rate < replica_protocol.MIN_REPLICA_SPOT_CHECK_RATE:
            raise NativeNodeError(
                f"spot_check_rate must be zero for arbitration or at least "
                f"{replica_protocol.MIN_REPLICA_SPOT_CHECK_RATE}")
        with self.store.transaction() as conn:
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            if not group["assignment_account"]:
                raise NativeNodeError("replica group has no assignment account (legacy group)")
            if group["finalized_height"] is not None:
                raise NativeNodeError("replica group is already finalized")
            if str(group["status"]) != "revealing":
                raise NativeNodeError("replica group is not ready for comparison")
            slots = conn.execute(
                "SELECT * FROM replica_slots WHERE coordinate_digest=? ORDER BY slot",
                (coordinate_digest,)).fetchall()
            if any(str(slot["status"]) not in ("revealed", "accepted", "outlier")
                   for slot in slots):
                raise NativeNodeError("all replica slots must be revealed")
            if len(evidences) != len(slots):
                raise NativeNodeError("evidence count does not match replica slots")
            for slot, evidence in zip(slots, evidences):
                if hashlib.sha256(evidence).hexdigest() != str(slot["evidence_digest"]):
                    raise ReplicaEvidenceError(
                        "evidence bytes do not match the signed digest")
                try:
                    header, delta = text_work.parse_evidence(evidence)
                except Exception as exc:
                    raise ReplicaEvidenceError(
                        f"replica evidence is malformed: {exc}") from exc
                # Cap the element/loss counts before the evidence is flattened:
                # a malformed reveal must not be able to allocate a huge float list.
                values, losses = _replica_evidence_values(header, delta)
                if header.get("account") != bytes(group["assignment_account"]).hex():
                    raise ReplicaEvidenceError(
                        "replica evidence belongs to another assignment account")
                self._verify_assignment_evidence(conn, group, header)
                if str(header.get("coordinate_digest")) != coordinate_digest:
                    raise ReplicaEvidenceError(
                        "replica evidence belongs to another coordinate")
                if bool(group["require_commitment"]):
                    try:
                        work_units = int(header.get("work_units", -1))
                        steps = int(header.get("steps", -1))
                    except (TypeError, ValueError) as exc:
                        raise ReplicaEvidenceError(
                            f"replica evidence has malformed counts: {exc}") from exc
                    if work_units != int(group["total_weight"]):
                        raise ReplicaEvidenceError(
                            "replica evidence work_units does not match total_weight")
                    if steps != int(group["steps"]):
                        raise ReplicaEvidenceError(
                            "replica evidence steps does not match group steps")
                backend = header.get("backend")
                if not isinstance(backend, dict):
                    raise ReplicaEvidenceError(
                        "replica evidence has no backend fingerprint")
                backend_hash = hashlib.sha256(
                    canonical.canonical_json(backend)).hexdigest()
                if backend_hash != str(slot["backend_hash"]):
                    raise ReplicaEvidenceError(
                        "replica evidence backend does not match the slot")
                try:
                    plausibility = replica_protocol.plausibility_check(
                        values, loss_trace=losses)
                except (TypeError, ValueError) as exc:
                    raise ReplicaEvidenceError(
                        f"replica evidence failed plausibility: {exc}") from exc
                if not plausibility.ok:
                    raise ReplicaEvidenceError(
                        f"replica evidence failed plausibility: {plausibility.reason}")
            try:
                verdict = replication.compare_replicas(
                    evidences, atol=replication.tolerance_for_steps(
                        int(group["steps"]))["atol"])
            except replication.ReplicationError as exc:
                raise ReplicaEvidenceError(
                    f"replica comparison failed: {exc}") from exc
            state = conn.execute(
                "SELECT height, state_root FROM node_state WHERE id=1").fetchone()
            height = 0 if state is None else int(state["height"])
            production = (os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1")
            stored_rate = group["spot_check_rate"]
            if production and stored_rate is not None:
                effective_rate = float(stored_rate)
                # Enforce protocol minimum: a stored zero or sub-minimum rate
                # (which IS NULL passes through as None and is handled above)
                # would bypass spot-checking for the group.
                if effective_rate < replica_protocol.MIN_REPLICA_SPOT_CHECK_RATE:
                    raise NativeNodeError(
                        "stored spot-check rate is below the production minimum")
            else:
                effective_rate = spot_check_rate
            accepted = bool(verdict.agree)
            spot_checked = 0
            # Production binds the sampling source to a canonical block hash
            # observed after commitments were fixed. Test mode keeps the
            # deterministic replay seed.
            if production:
                sampling_height = int(
                    group["spot_check_height"]
                    if group["spot_check_height"] is not None
                    else int(group["created_height"]) + 1)
                if height < sampling_height:
                    raise NativeNodeError("spot-check sampling height is not reached")
                tip = conn.execute(
                    "SELECT hash FROM blocks WHERE canonical=1 AND height=?",
                    (sampling_height,)).fetchone()
                if tip is None:
                    raise NativeNodeError("spot-check sampling block is missing")
                source = str(tip["hash"])
                if self.spot_beacon_public_key is not None:
                    beacon = conn.execute(
                        "SELECT value FROM replica_beacons WHERE height=?",
                        (sampling_height,)).fetchone()
                    if beacon is None:
                        raise NativeNodeError("spot beacon is missing for sampling height")
                    source += ":" + bytes(beacon["value"]).hex()
                seed_domain = b"YUKI/spot-check-seed-block/v1"
            else:
                source = str(int(group["created_height"]))
                seed_domain = b"YUKI/spot-check-seed/v1"
            protocol_seed = hashlib.sha256(
                seed_domain + coordinate_digest.encode() + source.encode()
                + b"".join(sorted(str(slot["commitment"]).encode() for slot in slots))
            ).digest()
            if accepted and effective_rate > 0:
                from .replica_protocol import spot_check_selected
                if spot_check_selected(coordinate_digest, effective_rate, protocol_seed):
                    accepted = False
                    verdict_dict = verdict.to_dict()
                    verdict_dict["spot_check"] = True
                    status = "disputed"
                else:
                    spot_checked = 1
                    verdict_dict = verdict.to_dict()
                    status = "accepted"
            else:
                verdict_dict = verdict.to_dict()
                status = "accepted" if accepted else "disputed"
            conn.execute(
                "UPDATE replica_groups SET status=?, verdict_json=?, spot_checked=? "
                "WHERE coordinate_digest=?",
                (status, json.dumps(verdict_dict, sort_keys=True), spot_checked, coordinate_digest))
            if status == "accepted":
                conn.execute(
                    "UPDATE replica_groups SET accepted_height=COALESCE(accepted_height, ?) "
                    "WHERE coordinate_digest=?", (height, coordinate_digest))
            for index, slot in enumerate(slots):
                slot_status = ("accepted" if accepted else
                               "outlier" if verdict.outlier == index else "revealed")
                conn.execute(
                    "UPDATE replica_slots SET status=? WHERE coordinate_digest=? AND slot=?",
                    (slot_status, coordinate_digest, int(slot["slot"])))
            # --- BFT delta aggregation (opt-in) --------------------------------
            # When the group is accepted and at least 2 slots have parsable
            # deltas, compute a coordinate-wise median/trimmed-mean aggregate
            # and store it in verdict_json under "aggregate_digest".  This does
            # NOT replace per-slot settlement; it is an additional field that
            # downstream callers (e.g. a model merge pipeline) can consume.
            # Previously there was NO aggregation step here — each accepted slot
            # settled its own result_digest independently.
            if status == "accepted":
                try:
                    from . import aggregate as _agg
                    from . import text_work as _tw
                    slot_deltas = []
                    for ev in evidences:
                        try:
                            _, delta = _tw.parse_evidence(ev)
                            slot_deltas.append(delta)
                        except Exception:  # noqa: BLE001
                            pass
                    if len(slot_deltas) >= 2:
                        agg_delta = _agg.aggregate(slot_deltas)
                        from . import audit as _audit
                        agg_digest = _audit.delta_digest(agg_delta)
                        verdict_dict["aggregate_digest"] = agg_digest
                        conn.execute(
                            "UPDATE replica_groups SET verdict_json=? "
                            "WHERE coordinate_digest=?",
                            (json.dumps(verdict_dict, sort_keys=True),
                             coordinate_digest))
                except Exception:  # noqa: BLE001
                    pass  # aggregation is best-effort; never block settlement
            # -------------------------------------------------------------------
            return {"coordinate_digest": coordinate_digest, "status": status,
                    "audit_mode": "replicated" if status == "accepted" else "pending",
                    "verdict": verdict_dict}

    def _mark_replica_group_disputed(self, coordinate_digest: str,
                                     reason: str) -> None:
        """Leave a group with unverifiable reveals retryable by arbitration.

        A malformed reveal used to raise out of evaluation while the group stayed
        in ``revealing``; every later evaluation failed on the same stored bytes,
        so one bad replica could wedge the group until the reveal deadline.  The
        status guard keeps a concurrent finalize/arbitration write authoritative.
        """
        verdict = {"referee": False,
                   "reason": f"replica evidence rejected: {reason}"}
        with self.store.transaction() as conn:
            conn.execute(
                "UPDATE replica_groups SET status='disputed', verdict_json=? "
                "WHERE coordinate_digest=? AND status='revealing'",
                (json.dumps(verdict, sort_keys=True), coordinate_digest))

    def replay_referee_slot(self, assignment, *, slot: int,
                            baseline_path, corpus_path, result_checkpoint_path,
                            auditor_dir, rtol: float = 1e-7, atol: float = 1e-4,
                            device_override: str = "cpu") -> dict:
        """Run a real CPU replay for a stored slot and record a signed attestation."""
        if self.referee_key is None:
            raise NativeNodeError("node has no referee key")
        with self.store.read() as conn:
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (assignment.coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            slot_row = conn.execute(
                "SELECT * FROM replica_slots WHERE coordinate_digest=? AND slot=?",
                (assignment.coordinate_digest, int(slot))).fetchone()
            if slot_row is None:
                raise NativeNodeError("unknown replica slot")
            if not group["assignment_id"]:
                raise NativeNodeError("replica group has no signed assignment")
            envelope = conn.execute(
                "SELECT * FROM replica_assignment_envelopes WHERE assignment_id=?",
                (str(group["assignment_id"]),)).fetchone()
            if envelope is None:
                raise NativeNodeError("assignment envelope is missing")
            if (bytes(envelope["account"]) != assignment.account
                    or int(envelope["steps"]) != assignment.steps
                    or int(envelope["work_units"]) != assignment.work_units
                    or str(envelope["coordinate_digest"]) != assignment.coordinate_digest):
                raise NativeNodeError("assignment does not match the signed envelope")
        evidence = self.replica_evidence(str(slot_row["evidence_digest"]))
        audit = text_work.audit_worker_result(
            assignment, evidence_bytes=evidence, signed_share=None, public_key=None,
            verify_share=False, baseline_path=baseline_path, corpus_path=corpus_path,
            auditor_dir=auditor_dir, result_checkpoint_path=result_checkpoint_path,
            rtol=rtol, atol=atol, device_override=device_override, referee=True)
        referee = address_commitment(
            self.referee_key.public_key, network=self.network, suite=SIGNATURE_SUITE)
        attestation = RefereeAttestation(
            coordinate_digest=assignment.coordinate_digest, slot=int(slot),
            evidence_digest=str(slot_row["evidence_digest"]),
            checkpoint_sha256=str(slot_row["checkpoint_sha256"]),
            result_digest=str(slot_row["result_digest"]),
            passed=bool(audit.passed), replay_digest=str(audit.audit_digest),
            referee=referee, chain_id=self.chain_id, network=self.network)
        return self.record_referee_attestation(
            attestation.body(), attestation.sign(self.referee_key),
            self.referee_key.public_key.to_bytes())

    def submit_spot_beacon(self, body: dict, signature: bytes) -> dict:
        """Store one signed external spot-check beacon."""
        if self.spot_beacon_public_key is None:
            raise NativeNodeError("node has no spot beacon public key")
        try:
            beacon = SpotBeacon.from_body(body)
            if (beacon.chain_id != self.chain_id
                    or beacon.network != self.network):
                raise ValueError("beacon chain/network does not match this node")
            verify_beacon(beacon, signature, self.spot_beacon_public_key)
        except Exception as exc:  # noqa: BLE001
            raise NativeNodeError(f"invalid spot beacon: {exc}") from exc
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            if beacon.height > int(state["height"]):
                raise NativeNodeError("beacon height is in the future")
            try:
                conn.execute(
                    "INSERT INTO replica_beacons(height, value, public_key, signature, "
                    "created_height) VALUES(?, ?, ?, ?, ?)",
                    (beacon.height, beacon.value,
                     self.spot_beacon_public_key.to_bytes(), signature,
                     int(state["height"])))
            except sqlite3.IntegrityError as exc:
                raise NativeNodeError("beacon height is already recorded") from exc
            return {"height": beacon.height, "value": beacon.value.hex()}

    def record_referee_attestation(self, body: dict, signature: bytes,
                                   referee_public_key: bytes) -> dict:
        """Verify and store one signed CPU-referee attestation."""
        try:
            attestation = RefereeAttestation.from_body(body)
        except (KeyError, TypeError, ValueError) as exc:
            raise NativeNodeError(f"invalid referee attestation: {exc}") from exc
        if not isinstance(signature, bytes) or not isinstance(referee_public_key, bytes):
            raise NativeNodeError("referee signature/key must be bytes")
        if attestation.chain_id != self.chain_id:
            raise NativeNodeError(
                "referee attestation chain_id does not match this node")
        if attestation.network != self.network:
            raise NativeNodeError(
                "referee attestation network does not match this node")
        try:
            verify_attestation(
                attestation, signature,
                HybridPublicKey.from_bytes(referee_public_key),
                chain_id=self.chain_id, network=self.network,
                suite=SIGNATURE_SUITE)
        except Exception as exc:  # noqa: BLE001
            raise NativeNodeError(f"referee signature rejected: {exc}") from exc
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            if not registry.exists(attestation.referee):
                raise NativeNodeError("referee account is not registered")
            if registry.is_revoked(attestation.referee):
                raise NativeNodeError("referee account is revoked")
            if registry.account(attestation.referee).public_key.to_bytes() != referee_public_key:
                raise NativeNodeError("referee key does not match active key")
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (attestation.coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            if group["finalized_height"] is not None:
                raise NativeNodeError("replica group is already finalized")
            production = (os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1")
            if production and self.referee_allowlist is None:
                raise NativeNodeError("referee allowlist is required in production")
            if (self.referee_allowlist is not None
                    and attestation.referee.hex() not in self.referee_allowlist):
                raise NativeNodeError("referee is not authorized")
            if conn.execute(
                    "SELECT 1 FROM replica_slots WHERE coordinate_digest=? "
                    "AND (worker_account=? OR account=?)",
                    (attestation.coordinate_digest, attestation.referee,
                     attestation.referee)).fetchone() is not None:
                raise NativeNodeError("referee is a replica participant")
            if group["assignment_id"]:
                requester = conn.execute(
                    "SELECT requester FROM replica_assignment_envelopes "
                    "WHERE assignment_id=?", (str(group["assignment_id"]),)).fetchone()
                if (requester is not None
                        and bytes(requester["requester"]) == attestation.referee):
                    raise NativeNodeError("referee is the assignment requester")
            slot = conn.execute(
                "SELECT * FROM replica_slots WHERE coordinate_digest=? AND slot=?",
                (attestation.coordinate_digest, attestation.slot)).fetchone()
            if slot is None:
                raise NativeNodeError("unknown replica slot")
            if str(slot["evidence_digest"]) != attestation.evidence_digest:
                raise NativeNodeError("referee evidence digest does not match slot")
            if str(slot["checkpoint_sha256"]) != attestation.checkpoint_sha256:
                raise NativeNodeError("referee checkpoint does not match slot")
            if str(slot["result_digest"]) != attestation.result_digest:
                raise NativeNodeError("referee result does not match slot")
            try:
                conn.execute(
                    "INSERT INTO replica_referee_attestations("
                    "attestation_id, coordinate_digest, slot, evidence_digest, "
                    "checkpoint_sha256, result_digest, passed, replay_digest, referee, "
                    "referee_public_key, signature, created_height) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (attestation.attestation_id, attestation.coordinate_digest,
                     attestation.slot, attestation.evidence_digest,
                     attestation.checkpoint_sha256, attestation.result_digest,
                     int(attestation.passed), attestation.replay_digest,
                     attestation.referee, referee_public_key, signature,
                     int(state["height"])))
            except sqlite3.IntegrityError as exc:
                raise NativeNodeError("referee already attested this slot") from exc
            result = {"attestation_id": attestation.attestation_id,
                      "slot": attestation.slot, "passed": attestation.passed}
        self.store.sync()
        return result

    def _referee_is_eligible(self, registry, referee: bytes) -> bool:
        """Whether an already-recorded attestation may count toward the threshold.

        Record-time checks are authoritative; this only re-checks that the
        referee is still active and still on the allowlist at apply time.
        """
        if not registry.exists(referee) or registry.is_revoked(referee):
            return False
        if (self.referee_allowlist is not None
                and referee.hex() not in self.referee_allowlist):
            return False
        return True

    def apply_referee_attestations(self, coordinate_digest: str, *,
                                   threshold: int = 2) -> dict:
        """Apply per-slot referee attestations with a distinct-referee threshold.

        A slot has a final verdict only when at least ``threshold`` distinct
        eligible referees attested and every one of those attestations agrees.
        Contradictory or too-few attestations leave the slot undecided.  The
        group is ``arbitrated`` only when every slot is decided and at least one
        slot passed; a decided failure marks that slot ``outlier`` and excludes
        it from settlement materialization, so a single bad replica cannot keep
        the honest replicas disputed forever.
        """
        if type(threshold) is not int or threshold < 1:
            raise NativeNodeError("referee threshold must be positive")
        self.store.sync()
        with self.store.transaction() as conn:
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            if group["finalized_height"] is not None:
                raise NativeNodeError("replica group is already finalized")
            production = (os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1")
            if production:
                if str(group["status"]) != "disputed":
                    raise NativeNodeError("referee arbitration requires a disputed group")
                if threshold < 2:
                    raise NativeNodeError("production referee threshold must be at least 2")
                if self.referee_allowlist is None:
                    raise NativeNodeError("referee allowlist is required in production")
                state, registry = self._load(conn)
            slots = conn.execute(
                "SELECT * FROM replica_slots WHERE coordinate_digest=? ORDER BY slot",
                (coordinate_digest,)).fetchall()
            verdicts = {}
            undecided = False
            any_passed = False
            for slot in slots:
                # A slot that never revealed before the deadline is already
                # marked ``missed`` by expire_replica_group.  It has no
                # referee attestations and can never reach the threshold, so
                # treat it as a decided failure rather than leaving the group
                # in disputed forever with undecided=True.
                if str(slot["status"]) == "missed":
                    key = str(slot["slot"])
                    verdicts[key] = False
                    # Already in the correct terminal state; no DB update needed.
                    continue
                attestations = conn.execute(
                    "SELECT referee, passed FROM replica_referee_attestations "
                    "WHERE coordinate_digest=? AND slot=?",
                    (coordinate_digest, int(slot["slot"]))).fetchall()
                # An attestation from a referee that is no longer eligible
                # (revoked, unregistered or dropped from the allowlist) must not
                # block arbitration: one ineligible referee could otherwise wedge
                # the group in ``disputed`` forever.  Ignore it for counting; the
                # authenticated rows stay recorded for audit.
                if production:
                    eligible = [
                        row for row in attestations
                        if self._referee_is_eligible(registry, bytes(row["referee"]))
                    ]
                else:
                    eligible = attestations
                votes: dict[bytes, bool] = {
                    bytes(row["referee"]): bool(int(row["passed"]))
                    for row in eligible}
                # A slot is decided only when the distinct eligible referees that
                # meet the threshold are unanimous.  A contradictory or too-small
                # set of attestations leaves the slot undecided instead of being
                # treated as a failure: a single conflicting referee must not be
                # able to deny a threshold pass.
                final = None
                if len(votes) >= threshold and len(set(votes.values())) == 1:
                    final = next(iter(votes.values()))
                key = str(slot["slot"])
                if final is None:
                    undecided = True
                    verdicts[key] = False
                    # H1 fix: an undecided slot (not enough eligible referee
                    # attestations, or contradictory ones) must stay settleable.
                    # Writing "outlier" here permanently blocked honest workers
                    # even when the group later reached the signature threshold.
                    # Downgrade any provisional "accepted" back to "revealed" so
                    # the slot is neither paid nor punished while awaiting more
                    # attestations; a later decided verdict overwrites it.
                    conn.execute(
                        "UPDATE replica_slots SET status='revealed' "
                        "WHERE coordinate_digest=? AND slot=? AND status='accepted'",
                        (coordinate_digest, int(slot["slot"])))
                else:
                    verdicts[key] = final
                    any_passed = any_passed or final
                    conn.execute(
                        "UPDATE replica_slots SET status=? "
                        "WHERE coordinate_digest=? AND slot=?",
                        ("accepted" if final else "outlier",
                         coordinate_digest, int(slot["slot"])))
            # The group settles only when every slot reached a final verdict and
            # at least one of them passed.  Outlier slots stay ``outlier`` and are
            # excluded by ``materialize_replica_works``.
            arbitrated = not undecided and any_passed
            status = "arbitrated" if arbitrated else "disputed"
            state = conn.execute("SELECT height FROM node_state WHERE id=1").fetchone()
            height = 0 if state is None else int(state["height"])
            conn.execute(
                "UPDATE replica_groups SET status=?, verdict_json=?, referee_verified=? "
                "WHERE coordinate_digest=?",
                (status, json.dumps({"referee": True, "verdicts": verdicts}, sort_keys=True),
                 int(arbitrated), coordinate_digest))
            if arbitrated:
                conn.execute(
                    "UPDATE replica_groups SET accepted_height=COALESCE(accepted_height, ?) "
                    "WHERE coordinate_digest=?", (height, coordinate_digest))
            return {"coordinate_digest": coordinate_digest, "status": status,
                    "referee_verified": int(arbitrated), "verdicts": verdicts}

    def record_replica_arbitration(self, coordinate_digest: str,
                                   verdicts: dict[int, bool]) -> dict:
        """Write external CPU-referee verdicts back to the replica group.

        This records arbitration only; it never creates a work or reward.
        """
        with self.store.transaction() as conn:
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            if group["finalized_height"] is not None:
                raise NativeNodeError("replica group is already finalized")
            slots = conn.execute(
                "SELECT * FROM replica_slots WHERE coordinate_digest=? ORDER BY slot",
                (coordinate_digest,)).fetchall()
            indexes = {int(slot["slot"]) for slot in slots}
            if set(verdicts) != indexes:
                raise NativeNodeError("arbitration must cover every replica slot")
            if any(not isinstance(value, bool) for value in verdicts.values()):
                raise NativeNodeError("arbitration verdicts must be booleans")
            for slot in slots:
                index = int(slot["slot"])
                status = "accepted" if verdicts[index] else "outlier"
                conn.execute(
                    "UPDATE replica_slots SET status=? WHERE coordinate_digest=? AND slot=?",
                    (status, coordinate_digest, index))
            accepted = all(verdicts.values())
            all_revealed = all(
                bool(str(slot["evidence_digest"])) and str(slot["status"]) in
                ("revealed", "accepted", "outlier")
                for slot in slots
            )
            status = "arbitrated" if accepted else "disputed"
            verdict = {"arbitration": True, "accepted": accepted,
                       "slots": {str(k): v for k, v in sorted(verdicts.items())}}
            conn.execute(
                "UPDATE replica_groups SET status=?, verdict_json=?, referee_verified=? "
                "WHERE coordinate_digest=?",
                (status, json.dumps(verdict, sort_keys=True),
                 int(accepted and all_revealed and
                     os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) == "1"),
                 coordinate_digest))
            if accepted:
                state = conn.execute("SELECT height FROM node_state WHERE id=1").fetchone()
                height = 0 if state is None else int(state["height"])
                conn.execute(
                    "UPDATE replica_groups SET accepted_height=COALESCE(accepted_height, ?) "
                    "WHERE coordinate_digest=?", (height, coordinate_digest))
            return {"coordinate_digest": coordinate_digest, "status": status,
                    "audit_mode": "replicated" if accepted else "pending",
                    "accepted": accepted}

    REPLICA_FINALITY_BLOCKS = 2

    def challenge_replica_group(self, coordinate_digest: str,
                                challenger: bytes, *, reason: str,
                                bond_amount=None) -> dict:
        """File a bonded group-level challenge in one transaction."""
        if not isinstance(challenger, bytes) or len(challenger) != 32:
            raise NativeNodeError("challenger must be 32 bytes")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 256:
            raise NativeNodeError("challenge reason is required (<=256 chars)")
        with self.store.transaction() as conn:
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            status = str(group["status"])
            if status not in ("accepted", "arbitrated"):
                raise NativeNodeError("only accepted/arbitrated groups can be challenged")
            if group["finalized_height"] is not None:
                raise NativeNodeError("replica group is already finalized")
            state, registry = self._load(conn)
            height = int(state["height"])
            accepted_height = group["accepted_height"]
            anchor = int(accepted_height if accepted_height is not None
                         else group["created_height"])
            if height >= anchor + self.REPLICA_FINALITY_BLOCKS:
                raise NativeNodeError("replica challenge window is closed")
            bond_id = None
            if bond_amount is not None:
                value = units.floor8(units.parse(bond_amount, field="bond amount"))
                if value <= units.ZERO:
                    raise NativeNodeError("bond amount must be positive")
                if not registry.exists(challenger):
                    raise NativeNodeError("bond account is not registered")
                available = (registry.account(challenger).balance
                             - self._open_bond_total(conn, challenger))
                if available < value:
                    raise NativeNodeError(
                        f"available balance {units.format_amount(available)} < bond "
                        f"{units.format_amount(value)}")
                try:
                    cursor = conn.execute(
                        "INSERT INTO bonds(account, work_id, amount, status, created_height) "
                        "VALUES(?, ?, ?, 'locked', ?)",
                        (challenger, f"replica:{coordinate_digest}",
                         units.format_amount(value), height))
                except sqlite3.IntegrityError as exc:
                    raise NativeNodeError("this work already has an open bond") from exc
                bond_id = int(cursor.lastrowid)
            try:
                conn.execute(
                    "INSERT INTO replica_challenges(coordinate_digest, challenger, reason, "
                    "status, created_height, resolved_height) "
                    "VALUES(?, ?, ?, 'pending', ?, NULL)",
                    (coordinate_digest, challenger, reason.strip(), height))
            except sqlite3.IntegrityError as exc:
                raise NativeNodeError("this challenger already challenged the group") from exc
            return {"coordinate_digest": coordinate_digest,
                    "challenger": challenger.hex(), "status": "pending",
                    "created_height": height, "bond_id": bond_id}

    def resolve_replica_challenge(self, coordinate_digest: str,
                                  challenger: bytes, *, upheld: bool,
                                  beneficiary: bytes | None = None) -> dict:
        """Resolve a pending group challenge; upheld blocks finality.

        A bonded challenge releases the challenger's bond when upheld and slashes
        it to ``beneficiary`` (default treasury) when rejected.
        """
        if not isinstance(challenger, bytes) or len(challenger) != 32:
            raise NativeNodeError("challenger must be 32 bytes")
        if not isinstance(upheld, bool):
            raise NativeNodeError("upheld must be boolean")
        if beneficiary is not None and (not isinstance(beneficiary, bytes)
                                        or len(beneficiary) != 32):
            raise NativeNodeError("beneficiary must be 32 bytes")
        payee = beneficiary if beneficiary is not None else self.treasury_account
        bond_id = None
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM replica_challenges WHERE coordinate_digest=? AND challenger=?",
                (coordinate_digest, challenger)).fetchone()
            if row is None:
                raise NativeNodeError("unknown replica challenge")
            if str(row["status"]) != "pending":
                raise NativeNodeError("replica challenge is already resolved")
            bond = conn.execute(
                "SELECT * FROM bonds WHERE work_id=? AND account=? AND status='locked'",
                (f"replica:{coordinate_digest}", challenger)).fetchone()
            if bond is not None:
                bond_id = int(bond["id"])
                if not upheld and payee is None:
                    raise NativeNodeError(
                        "rejected bonded challenge needs a treasury or beneficiary")
            state, registry = self._load(conn)
            height = int(state["height"])
            status = "upheld" if upheld else "rejected"
            conn.execute(
                "UPDATE replica_challenges SET status=?, resolved_height=? "
                "WHERE coordinate_digest=? AND challenger=?",
                (status, height, coordinate_digest, challenger))
            if upheld:
                conn.execute(
                    "UPDATE replica_groups SET status='disputed', verdict_json=? "
                    "WHERE coordinate_digest=?",
                    (json.dumps({"arbitration": False, "challenge_upheld": True},
                                sort_keys=True), coordinate_digest))
                # H2 fix: do NOT bulk-mark slots as outlier on upheld challenge.
                # The group is now "disputed" and each slot will be adjudicated
                # individually by referees via apply_referee_attestations.
                # Blanket outlier here would permanently block all honest workers
                # from settlement even after the referee clears them.
            if bond is not None:
                if upheld:
                    cursor = conn.execute(
                        "UPDATE bonds SET status = 'released', resolved_height = ? "
                        "WHERE id = ? AND status = 'locked'",
                        (height, bond_id))
                    if cursor.rowcount != 1:
                        raise NativeNodeError("bond is not open")
                else:
                    payee_bytes = bytes(payee)
                    if not registry.exists(payee_bytes):
                        raise NativeNodeError("bond beneficiary is not registered")
                    value = Decimal(str(bond["amount"]))
                    registry.move(bytes(bond["account"]), payee_bytes, value)
                    cursor = conn.execute(
                        "UPDATE bonds SET status = 'slashed', resolved_height = ?, "
                        "beneficiary = ? WHERE id = ? AND status = 'locked'",
                        (height, payee_bytes, bond_id))
                    if cursor.rowcount != 1:
                        raise NativeNodeError("bond is not open")
                    self._save_state(
                        conn, registry, height=height, day=int(state["current_day"]))
            return {"coordinate_digest": coordinate_digest,
                    "challenger": challenger.hex(), "status": status,
                    "bond_id": bond_id}

    def _verify_assignment_evidence(self, conn, group, header) -> None:
        assignment_id = group["assignment_id"]
        if not assignment_id:
            return
        row = conn.execute(
            "SELECT * FROM replica_assignment_envelopes WHERE assignment_id=?",
            (str(assignment_id),)).fetchone()
        if row is None:
            raise NativeNodeError("replica group has no assignment envelope")
        if str(header.get("config_digest")) != str(row["config_digest"]):
            raise ReplicaEvidenceError(
                "evidence config_digest does not match assignment")
        if str(header.get("corpus_sha256")) != str(row["corpus_sha256"]):
            raise ReplicaEvidenceError(
                "evidence corpus_sha256 does not match assignment")
        if str(header.get("baseline_file_sha256")) != str(row["baseline_digest"]):
            raise ReplicaEvidenceError(
                "evidence baseline does not match assignment")
        tensors = header.get("tensors")
        if not isinstance(tensors, (dict, list)):
            raise ReplicaEvidenceError("evidence has no tensor layout")
        layout = hashlib.sha256(canonical.canonical_json(tensors)).hexdigest()
        if layout != str(row["layout_digest"]):
            raise ReplicaEvidenceError(
                "evidence tensor layout does not match assignment")

    def _verify_replica_workers(
        self,
        conn: sqlite3.Connection,
        group: sqlite3.Row,
        slots: Iterable[sqlite3.Row],
    ) -> None:
        if bool(group["allow_unregistered_workers"]):
            return
        _, registry = self._load(conn)
        for slot in slots:
            index = int(slot["slot"])
            if not slot["worker_public_key"] or not slot["worker_account"]:
                raise NativeNodeError(f"slot {index} has no bound worker key (legacy slot)")
            worker_account = bytes(slot["worker_account"])
            if not registry.exists(worker_account):
                raise NativeNodeError(f"slot {index} worker account is not registered")
            if registry.is_revoked(worker_account):
                raise NativeNodeError(f"slot {index} worker account is revoked")
            if (
                registry.account(worker_account).public_key.to_bytes()
                != bytes(slot["worker_public_key"])
            ):
                raise NativeNodeError(
                    f"slot {index} worker key does not match active registry key"
                )

    def expire_replica_group(self, coordinate_digest: str) -> dict:
        """Fail a group that missed its reveal deadline; no work is materialized."""
        with self.store.transaction() as conn:
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            if str(group["status"]) not in ("collecting", "revealing"):
                return {"coordinate_digest": coordinate_digest,
                        "status": str(group["status"]), "expired": False}
            state, registry = self._load(conn)
            height = int(state["height"])
            deadline = group["reveal_deadline_height"]
            if deadline is None or height < int(deadline):
                raise NativeNodeError("replica reveal deadline is not reached")
            missed = conn.execute(
                "SELECT * FROM replica_slots WHERE coordinate_digest=? "
                "AND status != 'revealed' ORDER BY slot", (coordinate_digest,)).fetchall()
            slashed = []
            beneficiary = self.treasury_account
            for slot in missed:
                worker = conn.execute(
                    "SELECT * FROM replica_workers WHERE account=?",
                    (bytes(slot["worker_account"]),)).fetchone()
                if worker is None or beneficiary is None:
                    continue
                operator_id = str(worker["operator_id"])
                for work_id in (f"operator:{operator_id}",
                                (f"operator:{bytes(worker['operator_account']).hex()}"
                                 if worker["operator_account"] is not None else "")):
                    if not work_id:
                        continue
                    bond = conn.execute(
                        "SELECT * FROM bonds WHERE account=? AND work_id=? "
                        "AND status='locked'",
                        (bytes(slot["worker_account"]), work_id)).fetchone()
                    if bond is None:
                        continue
                    value = Decimal(str(bond["amount"]))
                    registry.move(bytes(bond["account"]), beneficiary, value)
                    conn.execute(
                        "UPDATE bonds SET status='slashed', resolved_height=?, "
                        "beneficiary=? WHERE id=?",
                        (height, beneficiary, int(bond["id"])))
                    slashed.append({"bond_id": int(bond["id"]),
                                    "amount": units.format_amount(value)})
                    break
            conn.execute(
                "UPDATE replica_slots SET status='missed' "
                "WHERE coordinate_digest=? AND status != 'revealed'",
                (coordinate_digest,))
            conn.execute(
                "UPDATE replica_groups SET status='disputed', "
                "verdict_json=? WHERE coordinate_digest=?",
                (json.dumps({"reason": "reveal deadline", "slashed": slashed},
                            sort_keys=True), coordinate_digest))
            if slashed:
                self._save_state(conn, registry, height=height,
                                 day=int(state["current_day"]))
            return {"coordinate_digest": coordinate_digest,
                    "status": "disputed", "expired": True, "slashed": slashed}

    def finalize_replica_group(self, coordinate_digest: str) -> dict:
        """Finalize an accepted group only after the challenge window."""
        with self.store.transaction() as conn:
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            state = conn.execute("SELECT height FROM node_state WHERE id=1").fetchone()
            height = 0 if state is None else int(state["height"])
            status = str(group["status"])
            if status not in ("accepted", "arbitrated"):
                raise NativeNodeError("only accepted/arbitrated replica groups can finalize")
            slots = conn.execute(
                "SELECT * FROM replica_slots WHERE coordinate_digest=? ORDER BY slot",
                (coordinate_digest,)).fetchall()
            if group["finalized_height"] is not None:
                self._verify_replica_workers(conn, group, slots)
                return {"coordinate_digest": coordinate_digest, "status": status,
                        "finalized_height": int(group["finalized_height"]),
                        "idempotent": True}
            challenge = conn.execute(
                "SELECT status FROM replica_challenges WHERE coordinate_digest=? "
                "AND status IN ('pending', 'upheld') LIMIT 1",
                (coordinate_digest,)).fetchone()
            if challenge is not None:
                raise NativeNodeError(
                    f"replica group has a {challenge['status']} challenge")
            accepted_height = group["accepted_height"]
            anchor = int(accepted_height if accepted_height is not None
                         else group["created_height"])
            if height < anchor + self.REPLICA_FINALITY_BLOCKS:
                raise NativeNodeError("replica group is still in its challenge window")
            self._verify_replica_workers(conn, group, slots)
            conn.execute(
                "UPDATE replica_groups SET finalized_height=? WHERE coordinate_digest=?",
                (height, coordinate_digest))
            return {"coordinate_digest": coordinate_digest, "status": status,
                    "finalized_height": height, "idempotent": False}

    def materialize_replica_works(self, coordinate_digest: str) -> dict:
        """Create replicated works from a finalized group; idempotent."""
        with self.store.transaction() as conn:
            group = conn.execute(
                "SELECT * FROM replica_groups WHERE coordinate_digest=?",
                (coordinate_digest,)).fetchone()
            if group is None:
                raise NativeNodeError("unknown replica group")
            if (group["assignment_id"] is None
                    and os.environ.get(INSECURE_REPLICA_TEST_MODE_ENV) != "1"):
                raise NativeNodeError(
                    "legacy replica group cannot settle in production")
            if group["finalized_height"] is None:
                raise NativeNodeError("replica group is not finalized")
            if str(group["status"]) not in ("accepted", "arbitrated"):
                raise NativeNodeError("replica group is not accepted")
            if group["referee_verified"] != 1 and group["spot_checked"] != 1:
                raise NativeNodeError("replica group requires referee verification or spot-check eligibility")
            challenge = conn.execute(
                "SELECT 1 FROM replica_challenges WHERE coordinate_digest=? "
                "AND status IN ('pending', 'upheld') LIMIT 1",
                (coordinate_digest,)).fetchone()
            if challenge is not None:
                raise NativeNodeError("replica group has an unresolved challenge")
            sealed = conn.execute(
                "SELECT 1 FROM sealed_windows WHERE day=? AND window_id=? "
                "AND pool=? AND status='sealed'",
                (int(group["settlement_day"]), str(group["window_id"]),
                 POOL_TRAINING)).fetchone()
            if sealed is not None:
                raise NativeNodeError("settlement window is already sealed")
            slots = conn.execute(
                "SELECT * FROM replica_slots WHERE coordinate_digest=? ORDER BY slot",
                (coordinate_digest,)).fetchall()
            # A disputed group that referees resolved may contain decided
            # outliers.  Only accepted slots become works, so an outlier is never
            # paid; it stays ``outlier`` and its operator bond stays slashable
            # instead of keeping the honest replicas from settling.
            if str(group["status"]) == "arbitrated":
                if any(str(slot["status"]) not in ("accepted", "outlier")
                       for slot in slots):
                    raise NativeNodeError(
                        "arbitrated replica group has undecided slots")
            elif any(str(slot["status"]) != "accepted" for slot in slots):
                raise NativeNodeError("all replica slots must be accepted")
            accepted = [slot for slot in slots
                        if str(slot["status"]) == "accepted"]
            self._verify_replica_workers(conn, group, accepted)
            total = sum(int(slot["share_weight"]) for slot in slots)
            if total != int(group["total_weight"]):
                raise NativeNodeError("replica share weights do not sum to total_weight")
            if not any(int(slot["share_weight"]) > 0 for slot in accepted):
                raise NativeNodeError("replica group has no payable accepted slot")
            created = []
            for slot in accepted:
                share = int(slot["share_weight"])
                if share <= 0:
                    continue
                if not _HEX64.fullmatch(str(slot["result_digest"])):
                    raise NativeNodeError("replica slot has malformed result digest")
                suffix = hashlib.sha256(
                    f"replica:{coordinate_digest}:{int(slot['slot'])}".encode()).hexdigest()
                task_id = "replica-" + coordinate_digest[:24] + f"-{int(slot['slot'])}"
                assignment_key = suffix
                work_id = "wu-" + assignment_key
                existing = conn.execute(
                    "SELECT * FROM works WHERE task_id=?", (task_id,)).fetchone()
                if existing is not None:
                    created.append(self._work_dict(existing))
                    continue
                conn.execute(
                    "INSERT INTO tasks(task_id, kind, account, round, shard, step_start, "
                    "step_end, base_digest, units_per_step, assignment_key, work_id, weight) "
                    "VALUES(?, 'training', ?, 0, ?, 0, ?, ?, 1, ?, ?, ?)",
                    (task_id, bytes(slot["account"]), int(slot["slot"]),
                     int(group["steps"]), coordinate_digest, assignment_key,
                     work_id, str(share)))
                audit_digest = hashlib.sha256(
                    f"replica-audit:{coordinate_digest}:{int(slot['slot'])}:"
                    f"{slot['result_digest']}".encode()).hexdigest()
                conn.execute(
                    "INSERT INTO works(work_id, assignment_key, task_id, account, weight, "
                    "result_digest, audit_digest, settlement_day, window_id, accepted_height, "
                    "status, audit_mode) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'audited', 'replicated')",
                    (work_id, assignment_key, task_id, bytes(slot["account"]), str(share),
                     str(slot["result_digest"]), audit_digest,
                     int(group["settlement_day"]), str(group["window_id"]),
                     int(group["finalized_height"])))
                created.append(self._work_dict(conn.execute(
                    "SELECT * FROM works WHERE work_id=?", (work_id,)).fetchone()))
            if group["assignment_id"]:
                conn.execute(
                    "UPDATE replica_assignment_envelopes SET status='settled', "
                    "settled_height=? WHERE assignment_id=? AND status != 'settled'",
                    (int(group["finalized_height"]), str(group["assignment_id"])))
            return {"coordinate_digest": coordinate_digest,
                    "total_weight": str(group["total_weight"]),
                    "works": created}

    @staticmethod
    def _work_dict(row: sqlite3.Row) -> dict:
        return {
            "work_id": str(row["work_id"]),
            "assignment_key": str(row["assignment_key"]),
            "task_id": str(row["task_id"]),
            "account": bytes(row["account"]).hex(),
            "weight": str(row["weight"]),
            "result_digest": str(row["result_digest"]),
            "audit_digest": str(row["audit_digest"]),
            "settlement_day": int(row["settlement_day"]),
            "window_id": str(row["window_id"]),
            "accepted_height": int(row["accepted_height"]),
            "status": str(row["status"]),
            "audit_mode": str(row["audit_mode"]),
        }

    # -- fixed window/day budget -------------------------------------------

    def _window_budget(self, day: int) -> tuple[Decimal, Decimal, Decimal]:
        """Return ``(fixed_cap, max_window_cap, day_cap)`` for this day.

        The fixed cap comes from the bootstrap setting (explicit or ``auto``).
        The per-window ceiling is the existing 100-windows-per-day schedule:
        ``day_cap / BLOCKS_PER_DAY``.  Nothing is clamped silently; a configured
        cap above the ceiling, or a requested cap that differs from the fixed
        setting, is an error for the caller to resolve.
        """
        day_cap = units.floor8(issuance.cap_for_day(day))
        max_window = units.floor8(day_cap / Decimal(BLOCKS_PER_DAY))
        if max_window <= units.ZERO:
            raise BudgetExceeded("daily cap is too small for a positive window budget")
        fixed = max_window if self.window_cap is None else units.floor8(self.window_cap)
        if fixed > max_window:
            raise BudgetExceeded(
                f"configured window cap {units.format_amount(fixed)} exceeds "
                f"day {day} maximum {units.format_amount(max_window)}"
            )
        return fixed, max_window, day_cap

    def _day_reserved(self, conn: sqlite3.Connection, day: int) -> Decimal:
        """Committed day budget from sealed caps plus trusted legacy claims.

        A sealed window reserves its full gross cap, which already covers its
        user rewards and treasury payout.  Rewards in windows that are not
        sealed are legacy ``claim_reward`` reservations and must be added
        separately.  ``max`` with actual reward+treasury rows keeps the check
        conservative if an older database has unusual rows.
        """
        sealed_caps = units.ZERO
        for row in conn.execute(
            "SELECT cap FROM sealed_windows WHERE day = ? AND status != 'reverted'",
            (day,),
        ).fetchall():
            sealed_caps += Decimal(str(row["cap"]))
        unsealed_rewards = units.ZERO
        for row in conn.execute(
            "SELECT r.amount FROM rewards r WHERE r.day = ? AND r.status != 'reverted' "
            "AND NOT EXISTS (SELECT 1 FROM sealed_windows s WHERE s.day = r.day "
            "AND s.window_id = r.window_id AND s.status != 'reverted')",
            (day,),
        ).fetchall():
            unsealed_rewards += Decimal(str(row["amount"]))
        actual = self._reward_sum(conn, "day = ?", (day,)) + self._treasury_sum(
            conn, "day = ?", (day,)
        )
        return units.parse(
            max(sealed_caps + unsealed_rewards, actual), field="reserved day budget"
        )

    # -- text-work coordinator and sealed settlement windows -----------------

    def submit_text_work_result(
        self,
        assignment,
        *,
        baseline_path,
        corpus_path,
        evidence_bytes: bytes,
        signed_share,
        public_key: HybridPublicKey,
        auditor_dir,
        settlement_day: int,
        window_id: str,
        result_checkpoint_path=None,
        rtol: float = 1e-7,
        atol: float = 1e-9,
    ) -> dict:
        """Replay a fixed text-LM segment, then persist the audited work.

        This is the trusted single-producer coordinator entry point.  The replay
        happens before the database transaction; only a passing verdict is
        persisted.  Callers cannot supply a pass flag or a free-form weight.
        """
        from .text_work import TextWorkAssignment, audit_worker_result

        if not isinstance(assignment, TextWorkAssignment):
            raise NativeNodeError("assignment must be a TextWorkAssignment")
        if result_checkpoint_path is None:
            raise NativeNodeError(
                "text replay audit rejected: worker result checkpoint is required"
            )
        verdict = audit_worker_result(
            assignment,
            evidence_bytes=evidence_bytes,
            signed_share=signed_share,
            public_key=public_key,
            baseline_path=baseline_path,
            corpus_path=corpus_path,
            auditor_dir=auditor_dir,
            result_checkpoint_path=result_checkpoint_path,
            rtol=rtol,
            atol=atol,
        )
        if not verdict.passed:
            raise NativeNodeError(f"text replay audit rejected: {verdict.reason}")

        window = _window_id(window_id)
        if settlement_day < 0:
            raise NativeNodeError("settlement_day must not be negative")
        base_digest = bytes.fromhex(assignment.coordinate_digest)
        assignment_key = _assignment_key(
            kind="training",
            round_no=0,
            shard=0,
            step_start=assignment.start_step,
            step_end=assignment.end_step - 1,
            base_digest=base_digest,
        )
        weight = Decimal(assignment.work_units)
        step_end = assignment.end_step - 1
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            if settlement_day > int(state["current_day"]):
                raise NativeNodeError("settlement day is in the future of the test clock")
            if conn.execute(
                "SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ? "
                "AND pool = ? AND status = 'sealed'",
                (settlement_day, window, POOL_TRAINING),
            ).fetchone() is not None:
                raise FreezeNotAllowed(
                    "the settlement window is already sealed; late work cannot "
                    "alter its denominator"
                )
            if not registry.exists(bytes(assignment.account)):
                raise NativeNodeError("text-work beneficiary is not registered")
            stored_key = registry.account(bytes(assignment.account)).public_key.to_bytes()
            if stored_key != public_key.to_bytes():
                raise NativeNodeError("share public key is not the registered account key")

            task = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (assignment.task_id,)
            ).fetchone()
            expected_task = {
                "kind": "training",
                "account": bytes(assignment.account),
                "round": 0,
                "shard": 0,
                "step_start": assignment.start_step,
                "step_end": step_end,
                "base_digest": base_digest.hex(),
                "units_per_step": assignment.config.batch * assignment.config.context,
                "assignment_key": assignment_key,
                "work_id": f"wu-{assignment_key}",
                "weight": str(weight),
            }
            if task is None:
                try:
                    conn.execute(
                        "INSERT INTO tasks(task_id, kind, account, round, shard, step_start, "
                        "step_end, base_digest, units_per_step, assignment_key, work_id, weight) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            assignment.task_id,
                            expected_task["kind"],
                            expected_task["account"],
                            expected_task["round"],
                            expected_task["shard"],
                            expected_task["step_start"],
                            expected_task["step_end"],
                            expected_task["base_digest"],
                            expected_task["units_per_step"],
                            expected_task["assignment_key"],
                            expected_task["work_id"],
                            expected_task["weight"],
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise AssignmentExists(
                        "this text-work coordinate is already assigned"
                    ) from exc
                task = conn.execute(
                    "SELECT * FROM tasks WHERE task_id = ?", (assignment.task_id,)
                ).fetchone()
            else:
                for key, value in expected_task.items():
                    if task[key] != value:
                        raise TaskExists(
                            f"task {assignment.task_id} exists with different fixed inputs"
                        )

            existing = conn.execute(
                "SELECT * FROM works WHERE work_id = ?", (str(task["work_id"]),)
            ).fetchone()
            if existing is not None:
                if (
                    bytes(existing["account"]) == bytes(assignment.account)
                    and str(existing["result_digest"]) == verdict.submitted_evidence_digest
                    and str(existing["audit_digest"]) == verdict.audit_digest
                    and int(existing["settlement_day"]) == settlement_day
                    and str(existing["window_id"]) == window
                ):
                    return {
                        "work": self._work_dict(existing),
                        "audit": verdict.to_dict(),
                        "auditor_leaf_data": [],
                        "idempotent": True,
                    }
                raise DuplicateWork("this fixed text-work coordinate already has a result")
            try:
                conn.execute(
                    "INSERT INTO works(work_id, assignment_key, task_id, account, weight, "
                    "result_digest, audit_digest, settlement_day, window_id, accepted_height, "
                    "status, audit_mode) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'audited', 'replayed')",
                    (
                        str(task["work_id"]),
                        str(task["assignment_key"]),
                        assignment.task_id,
                        bytes(assignment.account),
                        str(task["weight"]),
                        verdict.submitted_evidence_digest,
                        verdict.audit_digest,
                        settlement_day,
                        window,
                        int(state["height"]),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateWork("this fixed text-work coordinate already has a result") from exc
            # Store auditor leaf digest so challenges can fast-path via sub-root queries.
            if verdict.auditor_leaf_data:
                from .text_work import serialise_leaf_data as _serialise_leaves
                _leaf_bytes = _serialise_leaves(list(verdict.auditor_leaf_data))
                _leaf_sha = hashlib.sha256(_leaf_bytes).hexdigest()
                conn.execute(
                    "UPDATE works SET step_leaf_digest = ? WHERE work_id = ?",
                    (_leaf_sha, str(task["work_id"]))
                )
            row = conn.execute(
                "SELECT * FROM works WHERE work_id = ?", (str(task["work_id"]),)
            ).fetchone()
            return {
                "work": self._work_dict(row),
                "audit": verdict.to_dict(),
                "auditor_leaf_data": list(verdict.auditor_leaf_data),
                "idempotent": False,
            }

    def record_pending_review_work(
        self,
        assignment,
        *,
        evidence_bytes: bytes,
        signed_share,
        public_key,
        settlement_day: int,
        window_id: str,
        reason: str,
        trusted: bool = False,
    ) -> dict:
        """Persist a result whose backend this node cannot replay.

        The share is verified so the stored row is attributable to a signature, but no
        audit verdict is claimed and no reward exists.  Settlement reads only
        ``audited`` rows, so this work simply waits for an auditor that shares the
        worker's backend; it is never treated as a failure.

        With ``trusted=True`` the coordinator has already checked the commitment and
        cheap evidence shape and deliberately skipped the replay.  The row is stored as
        ``audited`` with a digest that identifies the trusted path, so a later challenge
        can still replay it and revert it.
        """
        import hashlib as _hashlib

        from .text_work import TextWorkAssignment

        if not isinstance(assignment, TextWorkAssignment):
            raise NativeNodeError("assignment must be a TextWorkAssignment")
        share = signed_share.share
        if share.account != assignment.account:
            raise NativeNodeError("share account does not match the assignment")
        if share.task_id != assignment.task_id:
            raise NativeNodeError("share task_id does not match the assignment")
        if share.spec_digest != assignment.digest:
            raise NativeNodeError("share spec_digest does not match the assignment")
        if share.work_unit_id != assignment.work_unit_id:
            raise NativeNodeError("share work_unit_id does not match the coordinate")
        if share.tokens != assignment.work_units:
            raise NativeNodeError("share token count does not match fixed work units")
        evidence_digest = _hashlib.sha256(evidence_bytes).hexdigest()
        if bytes(share.evidence_digest).hex() != evidence_digest:
            raise NativeNodeError("share evidence digest does not match the result bytes")
        signed_share.verify(public_key)

        window = _window_id(window_id)
        if settlement_day < 0:
            raise NativeNodeError("settlement_day must not be negative")
        base_digest = bytes.fromhex(assignment.coordinate_digest)
        assignment_key = _assignment_key(
            kind="training", round_no=0, shard=0,
            step_start=assignment.start_step, step_end=assignment.end_step - 1,
            base_digest=base_digest,
        )
        weight = Decimal(assignment.work_units)
        expected_task = {
            "kind": "training",
            "account": bytes(assignment.account),
            "round": 0,
            "shard": 0,
            "step_start": assignment.start_step,
            "step_end": assignment.end_step - 1,
            "base_digest": base_digest.hex(),  # TEXT column, not BLOB
            "units_per_step": assignment.targets_per_step,
            "assignment_key": assignment_key,
            "work_id": f"wu-{assignment_key}",
            "weight": str(weight),
        }
        prefix = b"trusted-sample:" if trusted else b"pending-review:"
        audit_digest = _hashlib.sha256(prefix + bytes.fromhex(evidence_digest)).hexdigest()
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            if settlement_day > int(state["current_day"]):
                raise NativeNodeError("settlement day is in the future of the test clock")
            if conn.execute(
                "SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ? "
                "AND pool = ? AND status = 'sealed'",
                (settlement_day, window, POOL_TRAINING)).fetchone() is not None:
                raise FreezeNotAllowed("the settlement window is already sealed")
            if not registry.exists(bytes(assignment.account)):
                raise NativeNodeError("text-work beneficiary is not registered")
            stored_key = registry.account(bytes(assignment.account)).public_key.to_bytes()
            if stored_key != public_key.to_bytes():
                raise NativeNodeError("share public key is not the registered account key")
            task = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (assignment.task_id,)).fetchone()
            if task is None:
                conn.execute(
                    "INSERT INTO tasks(task_id, kind, account, round, shard, step_start, "
                    "step_end, base_digest, units_per_step, assignment_key, work_id, weight) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (assignment.task_id, expected_task["kind"], expected_task["account"],
                     expected_task["round"], expected_task["shard"],
                     expected_task["step_start"], expected_task["step_end"],
                     expected_task["base_digest"], expected_task["units_per_step"],
                     expected_task["assignment_key"], expected_task["work_id"],
                     expected_task["weight"]))
                task = conn.execute(
                    "SELECT * FROM tasks WHERE task_id = ?", (assignment.task_id,)).fetchone()
            else:
                for key, value in expected_task.items():
                    if task[key] != value:
                        raise TaskExists(
                            f"task {assignment.task_id} exists with different fixed inputs")
            existing = conn.execute(
                "SELECT * FROM works WHERE work_id = ?", (str(task["work_id"]),)).fetchone()
            if existing is not None:
                same_result = str(existing["result_digest"]) == evidence_digest
                if (same_result and str(existing["status"]) == "pending_review"):
                    return {"work": self._work_dict(existing),
                            "review_reason": reason, "idempotent": True}
                if same_result and trusted and str(existing["status"]) == "audited":
                    return {"work": self._work_dict(existing),
                            "review_reason": reason, "idempotent": True}
                raise DuplicateWork("this fixed text-work coordinate already has a result")
            status = "audited" if trusted else "pending_review"
            audit_mode = "trusted" if trusted else "pending"
            stored_weight = "0" if trusted else str(task["weight"])
            conn.execute(
                "INSERT INTO works(work_id, assignment_key, task_id, account, weight, "
                "result_digest, audit_digest, settlement_day, window_id, accepted_height, "
                "status, audit_mode) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(task["work_id"]), str(task["assignment_key"]), assignment.task_id,
                 bytes(assignment.account), stored_weight, evidence_digest,
                 audit_digest, settlement_day, window, int(state["height"]), status,
                 audit_mode))
            row = conn.execute(
                "SELECT * FROM works WHERE work_id = ?", (str(task["work_id"]),)).fetchone()
            return {"work": self._work_dict(row), "review_reason": reason, "idempotent": False}

    def promote_pending_review_work(
        self,
        work_id: str,
        *,
        assignment,
        evidence_bytes: bytes,
        signed_share,
        public_key,
        baseline_path,
        corpus_path,
        auditor_dir,
        result_checkpoint_path,
        rtol: float = 1e-7,
        atol: float = 1e-9,
        cpu_referee: bool = True,
    ) -> dict:
        """Replay a stored pending work and promote it to audited when it passes.

        When ``cpu_referee=True`` (default), a ``BackendMismatch`` from the
        same-backend audit is automatically retried with a CPU fp32 referee
        replay using the calibrated cross-backend tolerance envelope.  This
        lets GPU-produced evidence settle on a coordinator that runs a
        different GPU or only a CPU, without requiring a matching-fingerprint
        auditor to be online.  Set ``cpu_referee=False`` to disable the
        fallback and keep the old same-backend-only behaviour.
        """
        from .text_work import (
            TextWorkAssignment, BackendMismatch,
            audit_worker_result, audit_worker_result_cpu_referee,
        )

        if not isinstance(assignment, TextWorkAssignment):
            raise NativeNodeError("assignment must be a TextWorkAssignment")
        with self.store.read() as conn:
            work = conn.execute(
                "SELECT * FROM works WHERE work_id = ?", (work_id,)).fetchone()
            if work is None:
                raise NativeNodeError("unknown work")
            if str(work["status"]) == "audited":
                return {"work": self._work_dict(work), "promoted": False,
                        "reason": "already audited"}
            if str(work["status"]) != "pending_review":
                raise NativeNodeError(f"work is {work['status']}, not pending review")
        # Try same-backend audit first; fall back to CPU referee on mismatch.
        referee_used = False
        try:
            verdict = audit_worker_result(
                assignment,
                evidence_bytes=evidence_bytes,
                signed_share=signed_share,
                public_key=public_key,
                baseline_path=baseline_path,
                corpus_path=corpus_path,
                auditor_dir=auditor_dir,
                result_checkpoint_path=result_checkpoint_path,
                rtol=rtol,
                atol=atol,
            )
        except BackendMismatch:
            if not cpu_referee:
                raise
            # Same-backend auditor unavailable; try CPU referee path.
            verdict = audit_worker_result_cpu_referee(
                assignment,
                evidence_bytes=evidence_bytes,
                signed_share=signed_share,
                public_key=public_key,
                baseline_path=baseline_path,
                corpus_path=corpus_path,
                auditor_dir=auditor_dir,
                result_checkpoint_path=result_checkpoint_path,
            )
            referee_used = True
        if not verdict.passed:
            raise NativeNodeError(f"pending work replay rejected: {verdict.reason}")
        with self.store.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM works WHERE work_id = ?", (work_id,)).fetchone()
            if row is None:
                raise NativeNodeError("unknown work")
            if str(row["status"]) == "audited":
                return {"work": self._work_dict(row), "promoted": False,
                        "reason": "already audited"}
            if str(row["status"]) != "pending_review":
                raise NativeNodeError(f"work is {row['status']}, not pending review")
            if conn.execute(
                "SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ? "
                "AND pool = ? AND status = 'sealed'",
                (int(row["settlement_day"]), str(row["window_id"]),
                 str(row["pool"]))).fetchone() is not None:
                raise FreezeNotAllowed(
                    "the settlement window is sealed; promotion would change a fixed denominator")
            height_row = conn.execute(
                "SELECT height FROM node_state WHERE id = 1").fetchone()
            accepted_height = 0 if height_row is None else int(height_row["height"])
            # Promotion is the moment this backend accepts the work.  Reset the
            # challenge clock to that height; otherwise a 5060 work that waited
            # for a matching auditor would lose its challenge window while it was
            # still pending.
            conn.execute(
                "UPDATE works SET status = 'audited', audit_mode = 'replayed', "
                "audit_digest = ?, accepted_height = ? WHERE work_id = ?",
                (verdict.audit_digest, accepted_height, work_id))
            promoted = conn.execute(
                "SELECT * FROM works WHERE work_id = ?", (work_id,)).fetchone()
            return {"work": self._work_dict(promoted), "promoted": True,
                    "referee": referee_used, "audit": verdict.to_dict()}

    def seal_training_window(
        self,
        day: int,
        window_id: str,
        *,
        window_cap: Decimal,
        manifest_version: int = 1,
        min_age_days: int = 0,
        pool: str = POOL_TRAINING,
    ) -> dict:
        """Seal one training window from stored weights and the 99%/1% rules.

        The cap is a budget cap, not a reward amount.  It must match the window
        setting persisted at bootstrap and may not exceed ``day_cap /
        BLOCKS_PER_DAY``.  It is persisted before allocation and can never exceed
        the original day cap or the combined sealed/legacy reservations for that
        day.  Entries, user rewards and the treasury payout are written in one
        transaction.  Retrying the same inputs returns the stored receipt;
        changing cap/version after sealing is rejected.

        The pool parameter determines which pool to seal (training or deployment).
        Two pools can seal the same (day, window_id) independently.
        """
        from .issuance import PoolShares

        # Validate pool
        if pool not in ("training", "deployment"):
            raise NativeNodeError(f"pool must be 'training' or 'deployment', got {pool!r}")

        window = _window_id(window_id)
        if day < 0:
            raise NativeNodeError("day must not be negative")
        cap = units.floor8(units.parse(window_cap, field="window_cap"))
        if cap <= units.ZERO:
            raise NativeNodeError("window_cap must be positive")
        if manifest_version < 1:
            raise NativeNodeError("manifest_version starts at 1")
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            current_day = int(state["current_day"])
            if current_day < day + 1 + APPEAL_WINDOW_DAYS:
                raise FreezeNotAllowed(
                    f"day {day} cannot be sealed before test day "
                    f"{day + 1 + APPEAL_WINDOW_DAYS} (current manual day {current_day})"
                )
            if conn.execute("SELECT 1 FROM disputes WHERE day = ?", (day,)).fetchone() is None:
                raise DisputeOpen(f"day {day} still has unresolved disputes")

            existing = conn.execute(
                "SELECT * FROM sealed_windows WHERE day = ? AND window_id = ? AND pool = ?",
                (day, window, pool),
            ).fetchone()
            if existing is not None:
                if (
                    Decimal(str(existing["cap"])) != cap
                    or int(existing["manifest_version"]) != manifest_version
                ):
                    raise NativeNodeError(
                        "sealed window retry supplied a different cap or manifest version"
                    )
                manifest = json.loads(str(existing["manifest_json"]))
                stored_works = sorted(
                    str(entry["work_unit_id"]) for entry in manifest.get("entries", [])
                )
                # P0.5 fix: add status = 'audited' so the idempotent retry
                # denominator matches the primary seal query at line ~3902.
                # Without it, a 'reverted' or 'pending_review' row with
                # audit_mode='replayed' (created then reverted within the same
                # window) would appear in the retry set but not in the manifest,
                # causing a spurious "denominator changed" error.
                current_works = sorted(
                    str(row["work_id"])
                    for row in conn.execute(
                        "SELECT work_id FROM works WHERE settlement_day = ? AND window_id = ? "
                        "AND pool = ? AND status = 'audited' "
                        "AND audit_mode IN ('replayed', 'replicated')",
                        (day, window, pool),
                    ).fetchall()
                )
                if stored_works != current_works:
                    raise NativeNodeError(
                        "sealed window denominator changed; late work is not allowed"
                    )
                treasury = conn.execute(
                    "SELECT * FROM treasury_payouts WHERE day = ? AND window_id = ? AND pool = ?",
                    (day, window, pool),
                ).fetchone()
                founder = conn.execute(
                    "SELECT * FROM treasury_payouts WHERE day = ? AND window_id = ? AND pool = ?",
                    (day, window, f"founder:{pool}"),
                ).fetchone()
                return {
                    "day": day,
                    "window_id": window,
                    "pool": pool,
                    "cap": units.format_amount(cap),
                    "manifest_version": manifest_version,
                    "manifest_digest": str(existing["manifest_digest"]),
                    "sealed_digest": str(existing["sealed_digest"]),
                    "manifest": manifest,
                    "treasury": None if treasury is None else self._treasury_dict(treasury),
                    "founder": None if founder is None else self._treasury_dict(founder),
                    "idempotent": True,
                }

            setting = conn.execute(
                "SELECT cap FROM settlement_windows WHERE day = ? AND window_id = ?",
                (day, window),
            ).fetchone()
            if setting is not None and Decimal(str(setting["cap"])) != cap:
                raise NativeNodeError("window cap is already fixed at a different value")
            fixed_cap, max_window_cap, day_cap = self._window_budget(day)
            if cap > max_window_cap:
                raise BudgetExceeded(
                    f"window cap {units.format_amount(cap)} exceeds day {day} "
                    f"per-window maximum {units.format_amount(max_window_cap)} "
                    f"(day cap / {BLOCKS_PER_DAY})"
                )
            if cap != fixed_cap:
                raise NativeNodeError(
                    f"window cap {units.format_amount(cap)} does not match the "
                    f"fixed window setting {units.format_amount(fixed_cap)}"
                )
            reserved = self._day_reserved(conn, day)
            if reserved + cap > day_cap:
                raise BudgetExceeded(
                    f"sealed windows and reserved claims for day {day} already total "
                    f"{units.format_amount(reserved)}; another "
                    f"{units.format_amount(cap)} would exceed the day cap "
                    f"{units.format_amount(day_cap)}"
                )

            if min_age_days:
                # Sealing is the moment a payout becomes committed and no longer
                # reversible, so an operator can require the day to be old enough
                # that challenges had their window.
                if int(state["current_day"]) - day < int(min_age_days):
                    raise NativeNodeError(
                        f"day {day} cannot be sealed before test day "
                        f"{day + int(min_age_days)} (current manual day "
                        f"{int(state['current_day'])})")
            pending_challenge = conn.execute(
                "SELECT 1 FROM challenges c JOIN works w ON w.work_id = c.work_id "
                "WHERE w.settlement_day = ? AND w.window_id = ? AND w.pool = ? "
                "AND c.verdict = 'pending' LIMIT 1",
                (day, window, pool)).fetchone()
            if pending_challenge is not None:
                raise NativeNodeError(
                    "cannot seal: a challenge is still pending for this window")
            rows = conn.execute(
                "SELECT w.*, t.kind AS task_kind FROM works w "
                "JOIN tasks t ON t.task_id = w.task_id "
                "WHERE w.settlement_day = ? AND w.window_id = ? AND w.pool = ? "
                    "AND w.status = 'audited' AND w.audit_mode IN ('replayed', 'replicated') "
                "ORDER BY w.accepted_height, w.work_id",
                (day, window, pool),
            ).fetchall()
            if not rows:
                raise NativeNodeError(f"cannot seal {pool} pool: no audited work in this window")
            for row in rows:
                if str(row["task_kind"]) != "training":
                    raise NativeNodeError(
                        "verification work cannot be mixed into a training settlement window"
                    )
                if not registry.exists(bytes(row["account"])):
                    raise NativeNodeError("work beneficiary is no longer registered")
                if conn.execute(
                    "SELECT 1 FROM rewards WHERE work_id = ?", (str(row["work_id"]),)
                ).fetchone() is not None:
                    raise NativeNodeError("work already has a reward; refusing double settlement")

            # The surcharge is per work, not per account: the first 20 accepted
            # works in an account's lifetime pay it, including works in this very
            # window.  Count prior works outside the window, then walk the window
            # in a deterministic order so the 21st work is not overcharged.
            surcharge_work_units = set()
            seen: dict[bytes, int] = {}
            for row in rows:
                account = bytes(row["account"])
                prior = conn.execute(
                    "SELECT COUNT(*) FROM works WHERE account = ? "
                    "AND status IN ('audited', 'confirmed', 'pending_review') "
                    "AND NOT (settlement_day = ? AND window_id = ? AND pool = ?)",
                    (account, day, window, pool),
                ).fetchone()[0]
                if int(prior) + seen.get(account, 0) < 20:
                    surcharge_work_units.add(str(row["work_id"]))
                seen[account] = seen.get(account, 0) + 1
            engine = SettlementEngine(
                chain_id=self.chain_id,
                fee_rate=issuance.PROTOCOL_FEE_RATE,
                audit_rate=issuance.AUDIT_FEE_RATE,
                founder_rate=(issuance.FOUNDER_FEE_RATE
                              if self.founder_account is not None else units.ZERO),
                surcharge_rate=issuance.NEW_ACCOUNT_SURCHARGE_RATE,
            )
            for row in rows:
                engine.add_event(
                    ContributionEvent(
                        event_id=str(row["work_id"]),
                        work_unit_id=str(row["work_id"]),
                        account=bytes(row["account"]),
                        pool=pool,
                        weight=Decimal(str(row["weight"])),
                        evidence_digest=bytes.fromhex(str(row["result_digest"])),
                        settlement_day=day,
                        accepted_height=int(row["accepted_height"]),
                    )
                )
            engine.resolve_disputes(day)
            height = int(state["height"])
            manifest = engine.freeze(
                day=day,
                pool=pool,
                shares=PoolShares.l0(),
                current_day=current_day,
                height=height,
                eligible=[bytes(row["account"]) for row in rows],
                manifest_version=manifest_version,
                cap_override=cap,
                surcharge_work_units=surcharge_work_units,
            )
            if manifest.treasury > units.ZERO:
                if self.treasury_account is None:
                    raise NativeNodeError(
                        "settlement produced treasury issuance but no treasury account is configured"
                    )
                if not registry.exists(self.treasury_account):
                    raise NativeNodeError("treasury account is not registered")
            if manifest.founder > units.ZERO:
                if self.founder_account is None:
                    raise NativeNodeError(
                        "settlement produced founder issuance but no founder account is configured"
                    )
                if not registry.exists(self.founder_account):
                    raise NativeNodeError("founder account is not registered")
            manifest_json = canonical.canonical_json(manifest.to_dict()).decode("utf-8")
            sealed_digest = _sha256(
                b"YUKI/native/v2/sealed-window",
                canonical.canonical_json(
                    {"window_id": window, "pool": pool, "manifest": manifest.to_dict()}
                ),
            )
            if setting is None:
                conn.execute(
                    "INSERT INTO settlement_windows(day, window_id, cap) VALUES(?, ?, ?)",
                    (day, window, units.format_amount(cap)),
                )
            conn.execute(
                "INSERT INTO sealed_windows(day, window_id, pool, cap, manifest_version, "
                "manifest_digest, sealed_digest, manifest_json, sealed_height, status) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, 'sealed')",
                (
                    day,
                    window,
                    pool,
                    units.format_amount(cap),
                    manifest_version,
                    manifest.digest.hex(),
                    sealed_digest,
                    manifest_json,
                    height,
                ),
            )
            if manifest.audit > units.ZERO:
                conn.execute(
                    "INSERT INTO audit_pool(day, window_id, pool, source, amount, "
                    "created_height, status) VALUES(?, ?, ?, 'base', ?, ?, 'pending')",
                    (day, window, pool, units.format_amount(manifest.audit), height),
                )
            if manifest.surcharge > units.ZERO:
                conn.execute(
                    "INSERT INTO audit_pool(day, window_id, pool, source, amount, "
                    "created_height, status) VALUES(?, ?, ?, 'surcharge', ?, ?, 'pending')",
                    (day, window, pool, units.format_amount(manifest.surcharge), height),
                )
            rewarded = []
            for entry in manifest.entries:
                if entry.allocation <= units.ZERO:
                    continue
                cursor = conn.execute(
                    "INSERT INTO rewards(work_id, account, day, window_id, pool, amount, status, "
                    "frozen_height) VALUES(?, ?, ?, ?, ?, ?, 'frozen', ?)",
                    (
                        entry.work_unit_id,
                        entry.account,
                        day,
                        window,
                        pool,
                        units.format_amount(entry.allocation),
                        height,
                    ),
                )
                rewarded.append(
                    {
                        "reward_id": int(cursor.lastrowid),
                        "work_unit_id": entry.work_unit_id,
                        "account": entry.account.hex(),
                        "amount": units.format_amount(entry.allocation),
                    }
                )
            treasury = None
            if manifest.treasury > units.ZERO:
                cursor = conn.execute(
                    "INSERT INTO treasury_payouts(day, window_id, pool, account, amount, status, "
                    "frozen_height) VALUES(?, ?, ?, ?, ?, 'frozen', ?)",
                    (
                        day,
                        window,
                        pool,
                        bytes(self.treasury_account),
                        units.format_amount(manifest.treasury),
                        height,
                    ),
                )
                treasury = conn.execute(
                    "SELECT * FROM treasury_payouts WHERE id = ?", (cursor.lastrowid,)
                ).fetchone()
            founder = None
            if manifest.founder > units.ZERO:
                cursor = conn.execute(
                    "INSERT INTO treasury_payouts(day, window_id, pool, account, amount, status, "
                    "frozen_height) VALUES(?, ?, ?, ?, ?, 'frozen', ?)",
                    (
                        day,
                        window,
                        f"founder:{pool}",
                        bytes(self.founder_account),
                        units.format_amount(manifest.founder),
                        height,
                    ),
                )
                founder = conn.execute(
                    "SELECT * FROM treasury_payouts WHERE id = ?", (cursor.lastrowid,)
                ).fetchone()
            conn.execute(
                "INSERT OR IGNORE INTO frozen_days(day, frozen_height) VALUES(?, ?)",
                (day, height),
            )
            manifest_dict = json.loads(manifest_json)
            return {
                "day": day,
                "window_id": window,
                "pool": pool,
                "cap": units.format_amount(cap),
                "manifest_version": manifest_version,
                "manifest_digest": manifest.digest.hex(),
                "sealed_digest": sealed_digest,
                "manifest": manifest_dict,
                "entries": rewarded,
                "treasury": None if treasury is None else self._treasury_dict(treasury),
                "founder": None if founder is None else self._treasury_dict(founder),
                "audit": units.format_amount(manifest.audit),
                "surcharge": units.format_amount(manifest.surcharge),
                "idempotent": False,
            }

    def bind_device(self, account: bytes, device_id: str, *,
                    max_accounts: int | None = None) -> dict:
        """Bind an account to a device fingerprint, with a per-device account cap.

        The binding is recorded, not cryptographically attested yet.  It is enough to
        make mass wallet creation visible and to cap how many accounts one reported
        device may operate; a real attestation proof is still required elsewhere.
        """
        if not isinstance(device_id, str) or not device_id.strip() or len(device_id) > 128:
            raise NativeNodeError("device id must be a non-empty string up to 128 chars")
        if max_accounts is not None and max_accounts < 1:
            raise NativeNodeError("max_accounts must be positive when set")
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            account = bytes(account)
            if not registry.exists(account):
                raise NativeNodeError("device account is not registered")
            if max_accounts is not None:
                count = conn.execute(
                    "SELECT COUNT(*) FROM devices WHERE device_id = ? AND account != ?",
                    (device_id.strip(), account)).fetchone()[0]
                if int(count) >= max_accounts:
                    raise NativeNodeError(
                        f"device already has {count} accounts; cap is {max_accounts}")
            conn.execute(
                "INSERT INTO devices(account, device_id, created_height) VALUES(?, ?, ?) "
                "ON CONFLICT(account) DO UPDATE SET device_id = excluded.device_id, "
                "created_height = excluded.created_height",
                (account, device_id.strip(), int(state["height"])))
            return {"account": account.hex(), "device_id": device_id.strip(),
                    "height": int(state["height"])}

    def device_of(self, account: bytes) -> str | None:
        with self.store.read() as conn:
            row = conn.execute(
                "SELECT device_id FROM devices WHERE account = ?", (bytes(account),)).fetchone()
            return None if row is None else str(row["device_id"])

    def ban_account(self, account: bytes, reason: str, *,
                    until_height: int | None = None) -> dict:
        """Stop an account from new work and hold its unconfirmed rewards."""
        if not isinstance(reason, str) or not reason.strip():
            raise NativeNodeError("ban reason is required")
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            account = bytes(account)
            if not registry.exists(account):
                raise NativeNodeError("ban account is not registered")
            height = int(state["height"])
            conn.execute(
                "INSERT INTO bans(account, reason, created_height, until_height) "
                "VALUES(?, ?, ?, ?) ON CONFLICT(account) DO UPDATE SET "
                "reason = excluded.reason, created_height = excluded.created_height, "
                "until_height = excluded.until_height",
                (account, reason.strip(), height, until_height))
            return {"account": account.hex(), "reason": reason.strip(),
                    "created_height": height, "until_height": until_height}

    def unban_account(self, account: bytes) -> dict:
        with self.store.transaction() as conn:
            cursor = conn.execute("DELETE FROM bans WHERE account = ?", (bytes(account),))
            if cursor.rowcount == 0:
                raise NativeNodeError("account is not banned")
            return {"account": bytes(account).hex(), "status": "unbanned"}

    def is_banned(self, account: bytes) -> bool:
        with self.store.read() as conn:
            state = conn.execute("SELECT height FROM node_state WHERE id = 1").fetchone()
            height = 0 if state is None else int(state["height"])
            row = conn.execute(
                "SELECT until_height FROM bans WHERE account = ?", (bytes(account),)).fetchone()
            if row is None:
                return False
            until = row["until_height"]
            return until is None or height < int(until)

    def issue_audit_task(self, audit_task_id: str, *, day: int, window_id: str,
                         cpu_seconds, account: bytes, senior: bytes | None = None,
                         accuracy=1, audits=50, pool: str = POOL_TRAINING,
                         cu_rate: Decimal = AUDIT_CU_RATE) -> dict:
        """Create task-level audit rewards from measured CU.

        The reward is frozen for four blocks and only spendable from the audit pool of
        the exact ``(day, window_id, pool)`` window it audits.  A junior/senior pair
        shares one task price through the same split used by the audit economy.
        """
        if not isinstance(audit_task_id, str) or not audit_task_id.strip() or len(audit_task_id) > 128:
            raise NativeNodeError("audit task id must be 1..128 characters")
        if day < 0:
            raise NativeNodeError("audit task day must not be negative")
        if not isinstance(window_id, str) or not window_id.strip():
            raise NativeNodeError("audit task window is required")
        if pool not in VALID_POOLS:
            raise NativeNodeError(f"unknown pool: {pool!r}")
        value_cu = audit_cu(cpu_seconds)
        total = units.floor8(value_cu * units.parse(cu_rate, field="cu_rate"))
        if total <= units.ZERO:
            raise NativeNodeError("audit task CU value is zero")
        if senior is not None and bytes(senior) == bytes(account):
            raise NativeNodeError("an auditor cannot be both junior and senior")
        with self.store.transaction() as conn:
            state, registry = self._load(conn)
            account = bytes(account)
            if not registry.exists(account):
                raise NativeNodeError("auditor account is not registered")
            banner = conn.execute(
                "SELECT 1 FROM bans WHERE account = ? AND "
                "(until_height IS NULL OR until_height > ?)",
                (account, int(state["height"]))).fetchone()
            if banner is not None:
                raise NativeNodeError("auditor account is banned")
            if senior is not None:
                senior = bytes(senior)
                if not registry.exists(senior):
                    raise NativeNodeError("senior auditor account is not registered")
                senior_banned = conn.execute(
                    "SELECT 1 FROM bans WHERE account = ? AND "
                    "(until_height IS NULL OR until_height > ?)",
                    (senior, int(state["height"]))).fetchone()
                if senior_banned is not None:
                    raise NativeNodeError("senior auditor account is banned")
                junior_amount, senior_amount = split_audit_payment(total, accuracy, audits)
                # A zero-amount row makes produce_block call registry.mint(0),
                # which raises AccountError and stalls the chain.  Only insert
                # rows that carry a payable amount; an all-zero split is an
                # error the caller must fix (raise the CU price or accuracy).
                rows = []
                if junior_amount > units.ZERO:
                    rows.append(("junior", account, junior_amount))
                if senior_amount > units.ZERO:
                    rows.append(("senior", senior, senior_amount))
                if not rows:
                    raise NativeNodeError(
                        "audit split produced no non-zero payment rows")
            else:
                rows = [("solo", account, total)]
            if conn.execute("SELECT 1 FROM audit_rewards WHERE audit_task_id = ?",
                            (audit_task_id,)).fetchone() is not None:
                raise NativeNodeError("audit task already has a reward")
            pool_total = units.ZERO
            for row in conn.execute(
                    "SELECT amount FROM audit_pool WHERE day = ? AND window_id = ? "
                    "AND pool = ? AND status = 'pending'",
                    (int(day), window_id, pool)).fetchall():
                pool_total += Decimal(str(row["amount"]))
            committed = units.ZERO
            for row in conn.execute(
                    "SELECT amount FROM audit_rewards WHERE day = ? AND window_id = ? "
                    "AND pool = ? AND status != 'forfeited'",
                    (int(day), window_id, pool)).fetchall():
                committed += Decimal(str(row["amount"]))
            legacy = units.ZERO
            for row in conn.execute(
                    "SELECT amount FROM audit_payouts WHERE day = ? AND window_id = ? "
                    "AND pool = ?", (int(day), window_id, pool)).fetchall():
                legacy += Decimal(str(row["amount"]))
            available = pool_total - committed - legacy
            if total > available:
                raise NativeNodeError(
                    f"audit pool for {day}/{window_id}/{pool} has "
                    f"{units.format_amount(available)} available; task needs "
                    f"{units.format_amount(total)}")
            height = int(state["height"])
            receipts = []
            for role, beneficiary, amount in rows:
                cursor = conn.execute(
                    "INSERT INTO audit_rewards(audit_task_id, role, account, day, window_id, "
                    "pool, cu, amount, status, created_height, frozen_height) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'frozen', ?, ?)",
                    (audit_task_id, role, beneficiary, int(day), window_id, pool,
                     units.format_amount(value_cu), units.format_amount(amount),
                     height, height))
                receipts.append({"reward_id": int(cursor.lastrowid), "role": role,
                                 "account": beneficiary.hex(),
                                 "amount": units.format_amount(amount)})
            return {"audit_task_id": audit_task_id, "cu": units.format_amount(value_cu),
                    "total": units.format_amount(total), "height": height,
                    "rewards": receipts}

    def forfeit_audit_task(self, audit_task_id: str) -> dict:
        """Forfeit unconfirmed audit rewards, returning the amount to the window pool."""
        with self.store.transaction() as conn:
            rows = conn.execute(
                "SELECT amount FROM audit_rewards WHERE audit_task_id = ? AND status = 'frozen'",
                (audit_task_id,)).fetchall()
            if not rows:
                raise NativeNodeError("audit task has no frozen rewards to forfeit")
            conn.execute(
                "UPDATE audit_rewards SET status = 'forfeited' "
                "WHERE audit_task_id = ? AND status = 'frozen'", (audit_task_id,))
            total = sum((Decimal(str(row["amount"])) for row in rows), units.ZERO)
            return {"audit_task_id": audit_task_id, "forfeited": units.format_amount(total)}

    @staticmethod
    def _treasury_dict(row: sqlite3.Row) -> dict:
        return {
            "id": int(row["id"]),
            "day": int(row["day"]),
            "window_id": str(row["window_id"]),
            "pool": str(row["pool"]),
            "account": bytes(row["account"]).hex(),
            "amount": str(row["amount"]),
            "status": str(row["status"]),
        }

    # -- settlement budget, disputes, freeze and confirmation --------------

    def claim_reward(self, work_id: str, amount: Decimal) -> dict:
        """Trusted internal/testing primitive: caller supplies the amount.

        It is retained for accounting fixtures and must not be exposed over
        HTTP.  The coordinator path uses :meth:`seal_training_window`, which
        derives amounts from stored weights and the existing settlement rules.
        """
        value = units.floor8(units.parse(amount, field="reward amount"))
        if value <= units.ZERO:
            raise NativeNodeError("reward amount must be positive")
        with self.store.transaction() as conn:
            _, _ = self._load(conn)
            work = conn.execute("SELECT * FROM works WHERE work_id = ?", (str(work_id),)).fetchone()
            if work is None:
                raise UnknownLedgerObject(f"unknown work {work_id}")
            if conn.execute(
                "SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ? "
                "AND pool = ? AND status = 'sealed'",
                (int(work["settlement_day"]), str(work["window_id"]),
                 str(work["pool"])),
            ).fetchone() is not None:
                raise FreezeNotAllowed(
                    "the settlement window is sealed; use its stored manifest allocation"
                )
            if conn.execute(
                "SELECT id FROM rewards WHERE work_id = ?", (str(work_id),)
            ).fetchone() is not None:
                raise DuplicateReward(f"work {work_id} already has a reward claim")
            day = int(work["settlement_day"])
            if conn.execute("SELECT day FROM frozen_days WHERE day = ?", (day,)).fetchone():
                raise FreezeNotAllowed(f"settlement day {day} is already frozen")
            fixed_cap, _, day_cap = self._window_budget(day)
            window = str(work["window_id"])
            window_row = conn.execute(
                "SELECT cap FROM settlement_windows WHERE day = ? AND window_id = ?",
                (day, window),
            ).fetchone()
            if window_row is None:
                cap = fixed_cap
                conn.execute(
                    "INSERT INTO settlement_windows(day, window_id, cap) VALUES(?, ?, ?)",
                    (day, window, units.format_amount(cap)),
                )
            else:
                cap = Decimal(str(window_row["cap"]))
            reserved = self._day_reserved(conn, day)
            window_spent = self._reward_sum(
                conn, "day = ? AND window_id = ?", (day, window)
            )
            if reserved + value > day_cap:
                raise BudgetExceeded(
                    f"day {day} cap {units.format_amount(day_cap)} would be exceeded "
                    f"(reserved {units.format_amount(reserved)})"
                )
            if window_spent + value > cap:
                raise BudgetExceeded(
                    f"day {day} window {window} cap {units.format_amount(cap)} would be exceeded"
                )
            cursor = conn.execute(
                "INSERT INTO rewards(work_id, account, day, window_id, pool, amount, status) "
                "VALUES(?, ?, ?, ?, ?, ?, 'pending')",
                (
                    str(work_id),
                    bytes(work["account"]),
                    day,
                    window,
                    str(work["pool"]),
                    units.format_amount(value),
                ),
            )
            return {
                "reward_id": int(cursor.lastrowid),
                "work_id": str(work_id),
                "account": bytes(work["account"]).hex(),
                "day": day,
                "window_id": window,
                "amount": units.format_amount(value),
                "status": "pending",
            }

    @staticmethod
    def _reward_sum(
        conn: sqlite3.Connection, predicate: str, params: tuple
    ) -> Decimal:
        rows = conn.execute(
            f"SELECT amount FROM rewards WHERE status != 'reverted' AND {predicate}",
            params,
        ).fetchall()
        total = units.ZERO
        for row in rows:
            total += Decimal(str(row["amount"]))
        return units.parse(total, field="reward total")

    @staticmethod
    def _treasury_sum(
        conn: sqlite3.Connection, predicate: str, params: tuple
    ) -> Decimal:
        rows = conn.execute(
            f"SELECT amount FROM treasury_payouts WHERE status != 'reverted' AND {predicate}",
            params,
        ).fetchall()
        total = units.ZERO
        for row in rows:
            total += Decimal(str(row["amount"]))
        return units.parse(total, field="treasury total")

    @staticmethod
    def _founder_sum(
        conn: sqlite3.Connection, predicate: str, params: tuple
    ) -> Decimal:
        rows = conn.execute(
            f"SELECT amount FROM treasury_payouts WHERE status != 'reverted' "
            f"AND pool LIKE 'founder:%' AND {predicate}",
            params,
        ).fetchall()
        total = units.ZERO
        for row in rows:
            total += Decimal(str(row["amount"]))
        return units.parse(total, field="founder total")

    def resolve_disputes(self, day: int) -> None:
        if day < 0:
            raise NativeNodeError("day must not be negative")
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            if day > int(state["current_day"]):
                raise NativeNodeError("cannot resolve disputes for a future day")
            conn.execute(
                "INSERT OR IGNORE INTO disputes(day, resolved_at_day) VALUES(?, ?)",
                (day, int(state["current_day"])),
            )

    def sync_clock_to_utc(self, now: datetime | None = None) -> dict:
        """Advance the settlement day from UTC wall time, never backwards."""
        if self.genesis_utc is None:
            raise NativeNodeError("node has no genesis_utc")
        current_time = now if now is not None else datetime.now(timezone.utc)
        if not isinstance(current_time, datetime) or current_time.tzinfo is None:
            raise NativeNodeError("now must be timezone-aware")
        elapsed = current_time.astimezone(timezone.utc) - self.genesis_utc
        day = max(0, int(elapsed.total_seconds() // 86400))
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            current = int(state["current_day"])
            if day > current:
                conn.execute(
                    "UPDATE node_state SET current_day = ? WHERE id = 1", (day,))
            return {"clock_mode": "utc-clock", "manual": False,
                    "previous_day": current, "day": max(day, current)}

    def advance_test_clock(self, day: int) -> dict:
        """Move the manual test clock; this is not proof that wall time passed."""
        if day < 0:
            raise NativeNodeError("day must not be negative")
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            current = int(state["current_day"])
            if day < current:
                raise NativeNodeError(f"test clock cannot go backwards ({day} < {current})")
            conn.execute("UPDATE node_state SET current_day = ? WHERE id = 1", (day,))
            return {
                "clock_mode": self.clock_mode,
                "manual": True,
                "previous_day": current,
                "day": day,
            }

    def freeze_day(self, day: int) -> dict:
        """Freeze a day after day+1+7 and resolved disputes; does not mint yet."""
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            existing = conn.execute(
                "SELECT frozen_height FROM frozen_days WHERE day = ?", (day,)
            ).fetchone()
            if existing is not None:
                return {
                    "day": day,
                    "frozen": True,
                    "already_frozen": True,
                    "frozen_height": int(existing["frozen_height"]),
                    "rewards": 0,
                }
            current_day = int(state["current_day"])
            earliest = day + 1 + APPEAL_WINDOW_DAYS
            if current_day < earliest:
                raise FreezeNotAllowed(
                    f"day {day} cannot be frozen before test day {earliest} "
                    f"(current manual day {current_day})"
                )
            if conn.execute("SELECT day FROM disputes WHERE day = ?", (day,)).fetchone() is None:
                raise DisputeOpen(f"day {day} still has unresolved disputes")
            height = int(state["height"])
            cursor = conn.execute(
                "UPDATE rewards SET status = 'frozen', frozen_height = ? "
                "WHERE day = ? AND status = 'pending'",
                (height, day),
            )
            conn.execute(
                "UPDATE treasury_payouts SET status = 'frozen', frozen_height = ? "
                "WHERE day = ? AND status = 'pending'",
                (height, day),
            )
            conn.execute(
                "INSERT INTO frozen_days(day, frozen_height) VALUES(?, ?)",
                (day, height),
            )
            return {
                "day": day,
                "frozen": True,
                "already_frozen": False,
                "frozen_height": height,
                "rewards": int(cursor.rowcount),
            }

    # -- blocks and rollback ----------------------------------------------

    def produce_block(self, *, commit_cert: dict | None = None,
                      _draft: bool = False,
                      pin: dict | None = None) -> dict:
        """Confirm eligible rewards and append one signed native block.

        Without ``commit_cert`` a v4 single-producer block is written.  With a
        ``commit_cert`` (a serialized commit certificate carrying precommit
        votes) a v5 multi-producer block is written: the local key must be in
        the validator set (coordinator mode) and the certificate is stored on
        the block for independent verification.

        With ``_draft=True`` every mutation is rolled back, so callers can
        compute the deterministic next-block hash without committing it.

        ``pin`` is an optional snapshot dict ``{"txids": [...], "reward_ids":
        [...]}`` returned by ``v5_proposal_hash()``.  When supplied the
        assembler must produce exactly those txids and reward_ids; if any new
        transaction or reward has arrived since the proposal was drafted the
        block is not written and ``BlockValidationError`` is raised.  This
        closes the TOCTOU window between ``v5_proposal_hash`` and
        ``produce_block(commit_cert=cert)``: validators signed a specific block
        content hash and the proposer guarantees that hash matches the final
        block.
        """
        if commit_cert is not None:
            if self.producer_key is None:
                raise NativeNodeError(
                    "commit_cert requires a local producer_key to sign as proposer")
            if not self.validators:
                raise NativeNodeError(
                    "commit_cert requires a configured validators list")
        store_ctx = (self.store.draft_transaction() if _draft
                     else self.store.transaction())
        with store_ctx as conn:
            state, registry = self._load(conn)
            height = int(state["height"]) + 1
            day = int(state["current_day"])
            registry.advance_to(height)
            banned = {bytes(row["account"]) for row in conn.execute(
                "SELECT account FROM bans WHERE until_height IS NULL OR until_height > ?",
                (height,)).fetchall()}
            due = [row for row in conn.execute(
                "SELECT id, work_id, account, amount FROM rewards WHERE status = 'frozen' "
                "AND frozen_height IS NOT NULL AND frozen_height <= ? ORDER BY id",
                (height - CONFIRMATIONS,),
            ).fetchall() if bytes(row["account"]) not in banned]
            due.sort(key=lambda row: str(row["work_id"]))
            for reward in due:
                amount = Decimal(str(reward["amount"]))
                if amount <= units.ZERO:
                    # Defense in depth: a zero-amount row would make
                    # registry.mint raise and stall block production.
                    continue
                registry.mint(
                    bytes(reward["account"]),
                    amount,
                    reason="confirmed work reward",
                )
            due_audit = [row for row in conn.execute(
                "SELECT id, account, amount FROM audit_rewards WHERE status = 'frozen' "
                "AND frozen_height IS NOT NULL AND frozen_height <= ? ORDER BY id",
                (height - CONFIRMATIONS,),
            ).fetchall() if bytes(row["account"]) not in banned]
            for reward in due_audit:
                amount = Decimal(str(reward["amount"]))
                if amount <= units.ZERO:
                    # Zero-amount audit rows (a floored junior share) must be
                    # skipped, not minted: mint(0) raises AccountError and
                    # stalls block production for every producer.
                    continue
                registry.mint(
                    bytes(reward["account"]),
                    amount,
                    reason="confirmed audit reward",
                )
            due_treasury = conn.execute(
                "SELECT id, account, amount FROM treasury_payouts WHERE status = 'frozen' "
                "AND frozen_height IS NOT NULL AND frozen_height <= ? ORDER BY id",
                (height - CONFIRMATIONS,),
            ).fetchall()
            for payout in due_treasury:
                amount = Decimal(str(payout["amount"]))
                if amount <= units.ZERO:
                    continue
                registry.mint(
                    bytes(payout["account"]),
                    amount,
                    reason="confirmed settlement treasury",
                )
            transaction_rows = conn.execute(
                "SELECT txid FROM transactions WHERE status = 'active' "
                "AND block_height IS NULL ORDER BY rowid"
            ).fetchall()
            txids = [str(row["txid"]) for row in transaction_rows]
            # Distribute accumulated transfer fees to the block proposer.
            # This must run BEFORE registry_json is exported and node_state is
            # updated below: otherwise node_state keeps the pre-distribution
            # registry (fees_collected uncleared, proposer unpaid) while the
            # block's state_json captures the post-distribution one, and the
            # two persisted states diverge at the same height.
            # Single-producer mode: proposer is self.producer_key.
            # v5 coordinator mode: proposer is always self.producer_key (the
            # coordinator).  Voters (the validator set minus the proposer)
            # share VOTER_FEE_SHARE of the block fees; the proposer keeps the
            # rest.  Shares use floor8 rounding and any amount that cannot be
            # paid (unregistered account) stays in fees_collected and rolls
            # into the next block, so balances + fees_collected stays invariant.
            fees = registry.fees_collected
            if fees > units.ZERO and self.producer_key is not None:
                proposer_pubkey = self.producer_key.public_key
                proposer_addr = address_commitment(proposer_pubkey, network=self.network)
                paid = units.ZERO
                voter_total = units.ZERO
                voters = [v for v in (self.validators or [])
                          if v != self.producer_public]
                if voters:
                    voter_total = units.floor8(fees * issuance.VOTER_FEE_SHARE)
                    per_voter = units.floor8(voter_total / Decimal(len(voters)))
                    if per_voter > units.ZERO:
                        for voter_hex in voters:
                            voter_key = HybridPublicKey.from_bytes(
                                bytes.fromhex(voter_hex))
                            voter_addr = address_commitment(
                                voter_key, network=self.network)
                            if registry.exists(voter_addr):
                                registry.distribute_fees(voter_addr, per_voter)
                                paid += per_voter
                # The proposer keeps only the non-voter share of the fees.
                # Shares for unregistered voters are neither paid nor handed
                # to the proposer: they stay in fees_collected and roll into
                # the next block, so balances + fees_collected stays invariant.
                proposer_share = fees - voter_total
                if proposer_share > units.ZERO and registry.exists(proposer_addr):
                    registry.distribute_fees(proposer_addr, proposer_share)
            registry_json = canonical.canonical_json(registry.export_state()).decode("utf-8")
            previous = conn.execute(
                "SELECT hash FROM blocks WHERE canonical = 1 ORDER BY height DESC LIMIT 1"
            ).fetchone()
            if previous is None:
                raise BlockValidationError("cannot produce a block without a genesis block")
            prev_hash = str(previous["hash"])
            conn.execute(
                "UPDATE node_state SET registry_json = ?, state_root = ?, height = ?, "
                "current_day = ? WHERE id = 1",
                (registry_json, _state_root(registry_json), height, day),
            )
            for row in transaction_rows:
                conn.execute(
                    "UPDATE transactions SET block_height = ? WHERE txid = ?",
                    (height, str(row["txid"])),
                )
            for reward in due:
                conn.execute(
                    "UPDATE rewards SET status = 'confirmed', credited_height = ?, "
                    "confirmed_height = ? WHERE id = ?",
                    (height, height, int(reward["id"])),
                )
            for reward in due_audit:
                conn.execute(
                    "UPDATE audit_rewards SET status = 'confirmed', confirmed_height = ? "
                    "WHERE id = ?", (height, int(reward["id"])),
                )
            for payout in due_treasury:
                conn.execute(
                    "UPDATE treasury_payouts SET status = 'confirmed', "
                    "confirmed_height = ? WHERE id = ?",
                    (height, int(payout["id"])),
                )
            reward_ids = [int(row["id"]) for row in due]
            # TOCTOU guard: when a proposal pin is supplied (v5 path) the
            # assembled content must be exactly what validators signed.  A new
            # transaction or a reward that became due after the proposal was
            # drafted changes the block hash; refuse to write so the round
            # retries with a fresh proposal instead of storing a block whose
            # certificate block_hash does not match its own hash.
            if pin is not None:
                pinned_txids = [str(t) for t in pin.get("txids", [])]
                pinned_reward_ids = [int(r) for r in pin.get("reward_ids", [])]
                if (txids != pinned_txids
                        or reward_ids != pinned_reward_ids):
                    raise BlockValidationError(
                        f"v5 proposal pin mismatch at height {height}: block "
                        f"content changed since the proposal was drafted "
                        f"(txids {len(txids)} vs pinned {len(pinned_txids)}, "
                        f"reward_ids {len(reward_ids)} vs pinned "
                        f"{len(pinned_reward_ids)}); refusing to produce a "
                        f"block whose certificate hash would diverge")
            reward_refs = compute_reward_refs(conn, reward_ids)
            block = self._write_block(
                conn,
                registry,
                height=height,
                previous_hash=prev_hash,
                txids=txids,
                reward_ids=reward_ids,
                reward_refs=reward_refs,
                commit_cert=commit_cert,
                _draft=_draft,
            )
            return block.to_dict()

    # v5 round manager support --------------------------------------------------

    _V5_PLACEHOLDER_CERT: dict = {
        "chain_id": 0, "height": 0, "round": 0,
        "block_hash": "0" * 64, "votes": [],
    }

    def v5_proposal_hash(self) -> tuple:
        """Return (height, block_hash, snapshot) for the next v5 block.

        Runs produce_block(_draft=True) so the full block-assembly path
        executes inside a rolled-back transaction. Returns the content hash
        validators must sign plus a snapshot dict the proposer passes back
        to produce_block(pin=snapshot) to guarantee the final block is
        bitwise-identical to what was voted on.

        snapshot includes txids and reward_ids (for the TOCTOU pin) plus
        previous_hash and state_root so validators can cross-check the
        proposer's declared hash against the assembled draft content via
        /v5/proposal/content without possessing the full state DB.
        """
        draft = self.produce_block(
            commit_cert=dict(self._V5_PLACEHOLDER_CERT), _draft=True)
        snapshot = {
            "txids": draft["txids"],
            "reward_ids": draft["reward_ids"],
            "previous_hash": draft.get("previous_hash", ""),
            "state_root": draft.get("state_root", ""),
        }
        return int(draft["height"]), str(draft["hash"]), snapshot

    def rollback_to(self, height: int) -> dict:
        """Restore a prior canonical snapshot and revert dependent activity.

        Transactions in removed blocks or accepted after the target are marked
        reverted.  Rewards confirmed above the target become frozen (or pending
        if their freeze also disappears).  They can be confirmed again after
        four new blocks, and reverted transfers can then be resubmitted.
        """
        with self.store.transaction() as conn:
            state, _ = self._load(conn)
            current = int(state["height"])
            if height < 0 or height >= current:
                raise RollbackRefused(
                    f"rollback target must be an existing height below {current}"
                )
            target = conn.execute(
                "SELECT * FROM blocks WHERE height = ? AND canonical = 1", (height,)
            ).fetchone()
            if target is None:
                raise RollbackRefused(f"no canonical block at height {height}")
            target_json = str(target["state_json"])
            if _state_root(target_json) != str(target["state_root"]):
                raise BlockValidationError("target block state root mismatch")
            snapshot_row = conn.execute(
                "SELECT ledger_root, app_hash, snapshot_json FROM app_snapshots "
                "WHERE height = ?", (height,)).fetchone()
            if snapshot_row is not None:
                try:
                    snapshot = json.loads(str(snapshot_row["snapshot_json"]))
                    native_state.restore_snapshot(conn, snapshot)
                except (ValueError, KeyError, sqlite3.Error,
                        native_state.NativeStateError) as exc:
                    raise RollbackRefused(
                        f"full app snapshot restore failed: {exc}") from exc
                restored_root = native_state.ledger_root_hex(conn)
                if restored_root != str(target["ledger_root"]):
                    raise RollbackRefused(
                        "restored app-state root does not match target block")
                conn.execute(
                    "UPDATE blocks SET canonical = 0 WHERE canonical = 1 AND height > ?",
                    (height,),
                )
                conn.execute(
                    "UPDATE transactions SET status = 'reverted', block_height = NULL "
                    "WHERE status = 'active' AND (block_height IS NULL OR block_height > ?)",
                    (height,),
                )
                conn.execute(
                    "DELETE FROM app_snapshots WHERE height > ?", (height,))
                return {
                    "height": height,
                    "state_root": _state_root(target_json),
                    "ledger_root": restored_root,
                    "app_hash": str(target["app_hash"]),
                    "full_snapshot": True,
                    "reverted_blocks_above": current - height,
                    "clock_mode": self.clock_mode,
                }
            if int(target["version"] if "version" in target.keys() else 2) >= 3:
                raise RollbackRefused(
                    "v3 target block has no full app snapshot; refusing partial rollback")
            registry = self._registry_from_json(target_json)
            for row in conn.execute("SELECT DISTINCT account FROM works").fetchall():
                if not registry.exists(bytes(row["account"])):
                    raise RollbackRefused(
                        "rollback would orphan persisted audited work; choose a "
                        "height whose snapshot contains every work beneficiary"
                    )
            for row in conn.execute("SELECT DISTINCT account FROM treasury_payouts").fetchall():
                if not registry.exists(bytes(row["account"])):
                    raise RollbackRefused(
                        "rollback would orphan persisted treasury payout; choose a "
                        "height whose snapshot contains the treasury account"
                    )
            conn.execute(
                "UPDATE blocks SET canonical = 0 WHERE canonical = 1 AND height > ?",
                (height,),
            )
            conn.execute(
                "UPDATE transactions SET status = 'reverted', block_height = NULL "
                "WHERE status = 'active' AND (block_height IS NULL OR block_height > ?)",
                (height,),
            )
            # A seal/confirm performed at state height H is not in the block H
            # snapshot; it enters H+1.  Rollback to H must therefore undo it.
            # Remove whole windows sealed at or above the target, including their
            # rewards, treasury payout, audit pool and reservations; otherwise the
            # sealed window is an orphan that can never be resealed.
            removed_windows = conn.execute(
                "SELECT day, window_id, pool FROM sealed_windows WHERE sealed_height >= ?",
                (height,)).fetchall()
            for window in removed_windows:
                day, window_id, pool = int(window["day"]), str(window["window_id"]), str(window["pool"])
                conn.execute("DELETE FROM rewards WHERE day = ? AND window_id = ? AND pool = ?",
                             (day, window_id, pool))
                conn.execute("DELETE FROM treasury_payouts WHERE day = ? AND window_id = ? AND pool = ?",
                             (day, window_id, pool))
                conn.execute("DELETE FROM treasury_payouts WHERE day = ? AND window_id = ? AND pool = ?",
                             (day, window_id, f"founder:{pool}"))
                conn.execute("DELETE FROM audit_pool WHERE day = ? AND window_id = ? AND pool = ?",
                             (day, window_id, pool))
                conn.execute("DELETE FROM audit_rewards WHERE day = ? AND window_id = ? AND pool = ?",
                             (day, window_id, pool))
                conn.execute("DELETE FROM audit_payouts WHERE day = ? AND window_id = ? AND pool = ?",
                             (day, window_id, pool))
                conn.execute("DELETE FROM sealed_windows WHERE day = ? AND window_id = ? AND pool = ?",
                             (day, window_id, pool))
                if conn.execute("SELECT 1 FROM sealed_windows WHERE day = ? AND window_id = ?",
                                (day, window_id)).fetchone() is None:
                    conn.execute("DELETE FROM settlement_windows WHERE day = ? AND window_id = ?",
                                 (day, window_id))
            conn.execute(
                "UPDATE rewards SET status = 'pending', frozen_height = NULL, "
                "credited_height = NULL, confirmed_height = NULL "
                "WHERE frozen_height IS NOT NULL AND frozen_height >= ?",
                (height,),
            )
            conn.execute(
                "UPDATE rewards SET status = 'frozen', credited_height = NULL, "
                "confirmed_height = NULL WHERE status = 'confirmed' AND confirmed_height >= ?",
                (height,),
            )
            conn.execute(
                "UPDATE treasury_payouts SET status = 'pending', frozen_height = NULL, "
                "confirmed_height = NULL "
                "WHERE frozen_height IS NOT NULL AND frozen_height >= ?",
                (height,),
            )
            conn.execute(
                "UPDATE treasury_payouts SET status = 'frozen', confirmed_height = NULL "
                "WHERE status = 'confirmed' AND confirmed_height >= ?",
                (height,),
            )
            conn.execute("DELETE FROM frozen_days WHERE frozen_height >= ?", (height,))
            # Audit rewards and their window pool follow the same rollback: a
            # reward issued above the target did not exist there, and a reward
            # confirmed above it must become frozen again because the restored
            # snapshot has no mint for it.
            conn.execute("DELETE FROM audit_rewards WHERE frozen_height >= ?", (height,))
            conn.execute(
                "UPDATE audit_rewards SET status = 'frozen', confirmed_height = NULL "
                "WHERE status = 'confirmed' AND confirmed_height >= ?", (height,))
            conn.execute("DELETE FROM audit_pool WHERE created_height >= ?", (height,))
            conn.execute("DELETE FROM audit_payouts WHERE created_height >= ?", (height,))
            conn.execute("DELETE FROM text_commitments WHERE committed_height >= ?", (height,))
            # Mints recorded at state height >= target are absent from the
            # target snapshot (they would have entered block target+1 or later).
            conn.execute("DELETE FROM faucet_mints WHERE height >= ?", (height,))
            # Bonds are local accounting but they reference work and state height, so a
            # rollback has to move them with the chain: a slash above the target is
            # undone by the restored snapshot, and a bond opened above the target has
            # lost the work it disputed.
            conn.execute(
                "UPDATE bonds SET status = 'locked', resolved_height = NULL, beneficiary = NULL "
                "WHERE status = 'slashed' AND resolved_height >= ?", (height,))
            conn.execute(
                "UPDATE bonds SET status = 'released', resolved_height = ? "
                "WHERE status = 'locked' AND created_height >= ?", (height, height))
            # A challenge recorded above the target disputes a work that the rollback
            # may remove; drop it so the work can be challenged again.
            conn.execute("DELETE FROM challenges WHERE created_height >= ?", (height,))
            conn.execute("DELETE FROM bans WHERE created_height >= ?", (height,))
            self._save_state(
                conn,
                registry,
                height=height,
                day=int(state["current_day"]),
            )
            return {
                "height": height,
                "state_root": _state_root(target_json),
                "reverted_blocks_above": current - height,
                "clock_mode": self.clock_mode,
            }

    # -- views and reconciliation -----------------------------------------

    def state_commitment(self) -> str:
        """Deterministic root over the native consensus state tables."""
        with self.store.read() as conn:
            return native_state.ledger_root_hex(conn)

    def current_proposer(self, height: int | None = None) -> str | None:
        """Expected proposer public key for the next height, or None in single-producer mode."""
        if not self.validators:
            return None
        with self.store.read() as conn:
            state = conn.execute(
                "SELECT height FROM node_state WHERE id = 1").fetchone()
            h = height if height is not None else int(state["height"]) + 1
        return self.validators[h % len(self.validators)]

    def status(self) -> dict:
        with self.store.read() as conn:
            state = conn.execute("SELECT * FROM node_state WHERE id = 1").fetchone()
            counts = {
                "blocks": conn.execute(
                    "SELECT COUNT(*) AS n FROM blocks WHERE canonical = 1"
                ).fetchone()["n"],
                "active_transactions": conn.execute(
                    "SELECT COUNT(*) AS n FROM transactions WHERE status = 'active'"
                ).fetchone()["n"],
                "works": conn.execute("SELECT COUNT(*) AS n FROM works").fetchone()["n"],
                "rewards": conn.execute("SELECT COUNT(*) AS n FROM rewards").fetchone()["n"],
            }
            return {
                "network": self.network,
                "mode": "native-testnet",
                "production": False,
                "chain_id": self.chain_id,
                "height": int(state["height"]),
                "day": int(state["current_day"]),
                "clock_mode": self.clock_mode,
                "manual_clock": self.clock_is_manual,
                "producer": self.producer_public,
                "validators": list(self.validators),
                "validator_set_hash": self.validator_set_hash,
                "current_proposer": self.current_proposer(),
                "state_commitment": self.state_commitment(),
                **counts,
            }

    def status_light(self) -> dict:
        """O(1) health view: no table counts and no state-root recomputation.

        :meth:`status` counts rows in ``blocks``/``transactions``/``works``/
        ``rewards`` and rebuilds the commitment over every consensus table, so
        its cost grows with the database.  The HTTP ``/health`` and ``/network``
        routes are reachable by remote callers and use this view instead; the
        only read is the single ``node_state`` row.  ``blocks`` is derived from
        the height (heights ``0..height`` each have exactly one canonical block)
        rather than counted.
        """
        with self.store.read() as conn:
            state = conn.execute(
                "SELECT height, current_day FROM node_state WHERE id = 1"
            ).fetchone()
            if state is None:
                raise NativeNodeError("node state is missing")
            height = int(state["height"])
            return {
                "network": self.network,
                "mode": "native-testnet",
                "production": False,
                "chain_id": self.chain_id,
                "height": height,
                "day": int(state["current_day"]),
                "clock_mode": self.clock_mode,
                "manual_clock": self.clock_is_manual,
                "producer": self.producer_public,
                "validators": list(self.validators),
                "current_proposer": self.current_proposer(),
                "blocks": height + 1,
            }

    def account(self, address: bytes):
        with self.store.read() as conn:
            _, registry = self._load(conn)
            return registry.account(bytes(address))

    def blocks(self) -> list[dict]:
        with self.store.read() as conn:
            rows = conn.execute(
                "SELECT * FROM blocks WHERE canonical = 1 ORDER BY height"
            ).fetchall()
            return [self._block_row_to_object(row).to_dict() for row in rows]

    def reconcile(self) -> dict:
        """Explicit supply buckets: pending rewards are not yet supply."""
        with self.store.read() as conn:
            _, registry = self._load(conn)
            registry.check_supply()
            pending = self._reward_sum(conn, "status = 'pending'", ())
            frozen = self._reward_sum(conn, "status = 'frozen'", ())
            confirmed = self._reward_sum(conn, "status = 'confirmed'", ())
            pending_treasury_total = self._treasury_sum(conn, "status = 'pending'", ())
            frozen_treasury_total = self._treasury_sum(conn, "status = 'frozen'", ())
            confirmed_treasury_total = self._treasury_sum(conn, "status = 'confirmed'", ())
            pending_founder = self._founder_sum(conn, "status = 'pending'", ())
            frozen_founder = self._founder_sum(conn, "status = 'frozen'", ())
            confirmed_founder = self._founder_sum(conn, "status = 'confirmed'", ())
            pending_treasury = pending_treasury_total - pending_founder
            frozen_treasury = frozen_treasury_total - frozen_founder
            confirmed_treasury = confirmed_treasury_total - confirmed_founder
            balances = units.ZERO
            for balance in registry.balances().values():
                balances += balance
            fees = registry.fees_collected
            supply = registry.minted - registry.burned
            faucet = units.ZERO
            for row in conn.execute("SELECT amount FROM faucet_mints").fetchall():
                faucet += Decimal(str(row["amount"]))
            ledger = conn.execute(
                "SELECT value FROM meta WHERE key = 'mint_source_ledger'"
            ).fetchone()
            complete = ledger is not None and str(ledger["value"]) == "complete"
            locked_bonds = units.ZERO
            for row in conn.execute("SELECT amount FROM bonds WHERE status = 'locked'").fetchall():
                locked_bonds += Decimal(str(row["amount"]))
            audit_pool_total = units.ZERO
            for row in conn.execute(
                "SELECT amount FROM audit_pool WHERE status = 'pending'").fetchall():
                audit_pool_total += Decimal(str(row["amount"]))
            audit_committed = units.ZERO
            for row in conn.execute(
                "SELECT amount FROM audit_rewards WHERE status != 'forfeited'").fetchall():
                audit_committed += Decimal(str(row["amount"]))
            audit_payout_legacy = units.ZERO
            for row in conn.execute("SELECT amount FROM audit_payouts").fetchall():
                audit_payout_legacy += Decimal(str(row["amount"]))
            audit_confirmed = units.ZERO
            for row in conn.execute(
                "SELECT amount FROM audit_rewards WHERE status = 'confirmed'").fetchall():
                audit_confirmed += Decimal(str(row["amount"]))
            audit_pending = audit_pool_total - audit_committed - audit_payout_legacy
            attributed = (faucet + confirmed + confirmed_treasury_total
                          + audit_confirmed + audit_payout_legacy)
            return {
                "network": self.network,
                "clock_mode": self.clock_mode,
                "locked_bonds": units.format_amount(locked_bonds),
                "audit_pool_pending": units.format_amount(audit_pending),
                "pending_rewards": units.format_amount(pending),
                "frozen_rewards": units.format_amount(frozen),
                "confirmed_rewards": units.format_amount(confirmed),
                "pending_treasury": units.format_amount(pending_treasury),
                "frozen_treasury": units.format_amount(frozen_treasury),
                "confirmed_treasury": units.format_amount(confirmed_treasury),
                "pending_founder": units.format_amount(pending_founder),
                "frozen_founder": units.format_amount(frozen_founder),
                "confirmed_founder": units.format_amount(confirmed_founder),
                "available_balances": units.format_amount(balances),
                "fees_collected": units.format_amount(fees),
                "minted": units.format_amount(registry.minted),
                "burned": units.format_amount(registry.burned),
                "total_supply": units.format_amount(supply),
                "pending_in_total_supply": False,
                "state_commitment": self.state_commitment(),
                "identity": "available_balances + fees_collected == total_supply",
                "reconciled": balances + fees == supply,
                "faucet_minted": units.format_amount(faucet),
                "mint_source_identity": (
                    "minted == faucet_minted + confirmed_rewards + confirmed_treasury_total + audit_payouts and burned == 0"
                ),
                # None: legacy database predates the faucet ledger, cannot attribute.
                "mint_sources_reconciled": (
                    (registry.minted == attributed and registry.burned == units.ZERO)
                    if complete else None
                ),
            }
