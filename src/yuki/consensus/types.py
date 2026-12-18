"""Versioned block, transaction and vote types for native consensus.

These are deliberately independent of ``NativeNode.NativeBlock``.  The current
testnode remains the reference implementation until a consensus migration is
accepted.  The fields here are the ones Phase 0 must freeze:

* full ``ledger_root`` and ``model_root``
* ``app_hash`` over both trees
* transaction root
* validator-set hash and finality certificate

Hex fields are strict lowercase; signatures are variable-length lowercase hex
(Ed25519 and the 2,484-byte hybrid signature both fit) rather than 32-byte
digests.  Signing preimages exclude ``signature`` to avoid signature
malleability and circular signing.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from .. import canonical, merkle

DOMAIN_BLOCK = b"YUKI/consensus/block/v1"
DOMAIN_TX = b"YUKI/consensus/tx/v1"
DOMAIN_VOTE = b"YUKI/consensus/vote/v1"
DOMAIN_EMPTY_TX_ROOT = b"YUKI/consensus/empty-tx-root/v1"
MAX_SIGNATURE_HEX = 16384

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX_SIG = re.compile(r"^[0-9a-f]*$")
EMPTY_TX_ROOT = hashlib.sha256(
    canonical.tagged(DOMAIN_EMPTY_TX_ROOT, b"empty")).digest()


class ConsensusError(ValueError):
    pass


def _digest(value: str, field: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ConsensusError(f"{field} must be exactly 64 lowercase hex characters")
    if len(bytes.fromhex(value)) != 32:
        raise ConsensusError(f"{field} must decode to 32 bytes")
    return value


def _signature(value: str, field: str) -> str:
    if not isinstance(value, str) or not _HEX_SIG.fullmatch(value):
        raise ConsensusError(f"{field} must be lowercase hex")
    if len(value) % 2 or len(value) > MAX_SIGNATURE_HEX:
        raise ConsensusError(f"{field} has an invalid signature length")
    return value


def _integer(value: int, field: str, minimum: int = 0,
             maximum: int = 2**63 - 1) -> int:
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < minimum or value > maximum):
        raise ConsensusError(f"{field} must be an integer in [{minimum}, {maximum}]")
    return value


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise ConsensusError("payload keys must be strings")
        return MappingProxyType({
            key: _freeze_value(item) for key, item in value.items()
        })
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def _thaw_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise ConsensusError("payload keys must be strings")
        return {key: _thaw_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_value(item) for item in value]
    return value


def _freeze_json(value: Mapping[str, Any]) -> tuple[Mapping[str, Any], bytes]:
    if not isinstance(value, Mapping):
        raise ConsensusError("payload must be a mapping")
    try:
        encoded = canonical.canonical_json(_thaw_value(value))
    except canonical.CanonicalError as exc:
        raise ConsensusError(f"payload is not canonical JSON: {exc}") from exc
    parsed = json.loads(encoded)
    return _freeze_value(parsed), encoded


def _field(data: Mapping[str, Any], name: str, kind: type, *,
           optional: bool = False, default: Any = None) -> Any:
    if name not in data:
        if optional:
            return default
        raise ConsensusError(f"missing field: {name}")
    value = data[name]
    if kind is int:
        _integer(value, name)
    elif kind is str:
        if not isinstance(value, str):
            raise ConsensusError(f"{name} must be a string")
    elif not isinstance(value, kind):
        raise ConsensusError(f"{name} has the wrong type")
    return value


def _reject_unknown(data: Mapping[str, Any], allowed: set[str]) -> None:
    extra = set(data) - allowed
    if extra:
        raise ConsensusError(f"unknown fields: {sorted(extra)}")


@dataclass(frozen=True)
class Transaction:
    tx_type: str
    chain_id: int
    nonce: int
    sender: str
    payload: Mapping[str, Any]
    signature: str = ""
    _payload_json: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.tx_type, str) or not self.tx_type.strip():
            raise ConsensusError("tx_type must be a non-empty string")
        _integer(self.chain_id, "chain_id")
        _integer(self.nonce, "nonce")
        _digest(self.sender, "sender")
        _signature(self.signature, "signature")
        frozen, encoded = _freeze_json(self.payload)
        object.__setattr__(self, "payload", frozen)
        object.__setattr__(self, "_payload_json", encoded)

    def body(self) -> dict:
        return {
            "domain": "yuki-consensus-tx/v1",
            "tx_type": self.tx_type,
            "chain_id": self.chain_id,
            "nonce": self.nonce,
            "sender": self.sender,
            "payload": json.loads(self._payload_json),
            "signature": self.signature,
        }

    def signing_payload(self) -> dict:
        body = self.body()
        body.pop("signature", None)
        return body

    def signing_digest(self) -> bytes:
        return hashlib.sha256(canonical.tagged(
            DOMAIN_TX, canonical.canonical_json(self.signing_payload())
        )).digest()

    def digest(self) -> bytes:
        # Transaction id excludes the signature so it is not malleable.
        return self.signing_digest()

    def digest_hex(self) -> str:
        return self.digest().hex()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Transaction":
        if not isinstance(data, Mapping):
            raise ConsensusError("transaction must be an object")
        _reject_unknown(data, {"domain", "tx_type", "chain_id", "nonce",
                               "sender", "payload", "signature"})
        if "domain" in data and data["domain"] != "yuki-consensus-tx/v1":
            raise ConsensusError("unexpected transaction domain")
        return cls(
            tx_type=_field(data, "tx_type", str),
            chain_id=_field(data, "chain_id", int),
            nonce=_field(data, "nonce", int),
            sender=_field(data, "sender", str),
            payload=_field(data, "payload", Mapping),
            signature=_field(data, "signature", str, optional=True, default=""),
        )


def block_tx_root(transactions: Iterable[Transaction]) -> bytes:
    items = list(transactions)
    if not items:
        return EMPTY_TX_ROOT
    if any(not isinstance(tx, Transaction) for tx in items):
        raise ConsensusError("transactions must contain Transaction objects")
    return merkle.root_of_data(
        [canonical.canonical_json(tx.body()) for tx in items])


@dataclass(frozen=True)
class BlockHeader:
    version: int
    chain_id: int
    height: int
    previous_hash: str
    app_hash: str
    ledger_root: str
    model_root: str
    params_hash: str
    tx_root: str
    timestamp: int
    proposer: str
    validator_set_hash: str
    signature: str = ""

    def __post_init__(self) -> None:
        _integer(self.version, "version", 1)
        _integer(self.chain_id, "chain_id")
        _integer(self.height, "height")
        _integer(self.timestamp, "timestamp")
        for name in ("previous_hash", "app_hash", "ledger_root", "model_root",
                     "params_hash", "tx_root", "proposer", "validator_set_hash"):
            _digest(getattr(self, name), name)
        _signature(self.signature, "signature")
        # Imported lazily to keep the package import graph acyclic.
        from .state import AppState
        expected = AppState(
            self.ledger_root, self.model_root, self.params_hash).digest_hex()
        if self.app_hash != expected:
            raise ConsensusError("app_hash does not match the three state roots")

    def body(self, *, include_signature: bool = True) -> dict:
        payload = {
            "domain": "yuki-consensus-block-header/v1",
            "version": self.version,
            "chain_id": self.chain_id,
            "height": self.height,
            "previous_hash": self.previous_hash,
            "app_hash": self.app_hash,
            "ledger_root": self.ledger_root,
            "model_root": self.model_root,
            "params_hash": self.params_hash,
            "tx_root": self.tx_root,
            "timestamp": self.timestamp,
            "proposer": self.proposer,
            "validator_set_hash": self.validator_set_hash,
        }
        if include_signature:
            payload["signature"] = self.signature
        return payload

    def payload(self) -> dict:
        return self.body(include_signature=True)

    def signing_payload(self) -> dict:
        return self.body(include_signature=False)

    def signing_digest(self) -> bytes:
        return self.hash()

    def hash(self) -> bytes:
        # Block id excludes its own signature; the signature signs this digest.
        return hashlib.sha256(canonical.tagged(
            DOMAIN_BLOCK, canonical.canonical_json(self.signing_payload())
        )).digest()

    def hash_hex(self) -> str:
        return self.hash().hex()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BlockHeader":
        if not isinstance(data, Mapping):
            raise ConsensusError("header must be an object")
        required = {"version", "chain_id", "height", "previous_hash", "app_hash",
                    "ledger_root", "model_root", "params_hash", "tx_root",
                    "timestamp", "proposer", "validator_set_hash"}
        _reject_unknown(data, required | {"domain", "signature"})
        if "domain" in data and data["domain"] != "yuki-consensus-block-header/v1":
            raise ConsensusError("unexpected block-header domain")
        return cls(
            version=_field(data, "version", int),
            chain_id=_field(data, "chain_id", int),
            height=_field(data, "height", int),
            previous_hash=_field(data, "previous_hash", str),
            app_hash=_field(data, "app_hash", str),
            ledger_root=_field(data, "ledger_root", str),
            model_root=_field(data, "model_root", str),
            params_hash=_field(data, "params_hash", str),
            tx_root=_field(data, "tx_root", str),
            timestamp=_field(data, "timestamp", int),
            proposer=_field(data, "proposer", str),
            validator_set_hash=_field(data, "validator_set_hash", str),
            signature=_field(data, "signature", str, optional=True, default=""),
        )


@dataclass(frozen=True)
class Block:
    header: BlockHeader
    transactions: tuple[Transaction, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.header, BlockHeader):
            raise ConsensusError("header must be a BlockHeader")
        transactions = tuple(self.transactions)
        if any(not isinstance(tx, Transaction) for tx in transactions):
            raise ConsensusError("transactions must contain Transaction objects")
        object.__setattr__(self, "transactions", transactions)
        if any(tx.chain_id != self.header.chain_id for tx in transactions):
            raise ConsensusError("transaction chain_id does not match block")
        if self.header.tx_root != block_tx_root(transactions).hex():
            raise ConsensusError("header tx_root does not match transactions")

    def to_dict(self) -> dict:
        return {
            "header": self.header.payload(),
            "transactions": [tx.body() for tx in self.transactions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Block":
        if not isinstance(data, Mapping):
            raise ConsensusError("block must be an object")
        _reject_unknown(data, {"header", "transactions"})
        if "header" not in data or "transactions" not in data:
            raise ConsensusError("block requires header and transactions")
        raw_header = data["header"]
        raw_txs = data["transactions"]
        if not isinstance(raw_header, Mapping) or not isinstance(raw_txs, list):
            raise ConsensusError("malformed block")
        return cls(
            header=BlockHeader.from_dict(raw_header),
            transactions=tuple(Transaction.from_dict(item) for item in raw_txs),
        )


@dataclass(frozen=True)
class Vote:
    chain_id: int
    validator: str
    height: int
    block_hash: str
    round: int
    phase: str
    signature: str
    valid_round: int = -1

    def __post_init__(self) -> None:
        _integer(self.chain_id, "chain_id")
        _digest(self.validator, "validator")
        _digest(self.block_hash, "block_hash")
        _integer(self.height, "height")
        _integer(self.round, "round")
        if isinstance(self.valid_round, bool) or not isinstance(self.valid_round, int):
            raise ConsensusError("valid_round must be an integer")
        if self.valid_round < -1:
            raise ConsensusError("valid_round must be -1 or non-negative")
        _signature(self.signature, "signature")
        if not self.signature:
            raise ConsensusError("vote signature must not be empty")
        if self.phase not in ("prevote", "precommit"):
            raise ConsensusError("phase must be prevote or precommit")

    def body(self) -> dict:
        return {
            "domain": "yuki-consensus-vote/v1",
            "chain_id": self.chain_id,
            "validator": self.validator,
            "height": self.height,
            "block_hash": self.block_hash,
            "round": self.round,
            "phase": self.phase,
            "valid_round": self.valid_round,
        }

    def signing_digest(self) -> bytes:
        return hashlib.sha256(canonical.tagged(
            DOMAIN_VOTE, canonical.canonical_json(self.body())
        )).digest()

    def digest(self) -> bytes:
        return self.signing_digest()

    def to_dict(self) -> dict:
        return {
            "domain": "yuki-consensus-vote/v1",
            "chain_id": self.chain_id,
            "validator": self.validator,
            "height": self.height,
            "block_hash": self.block_hash,
            "round": self.round,
            "phase": self.phase,
            "valid_round": self.valid_round,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Vote":
        if not isinstance(data, Mapping):
            raise ConsensusError("vote must be an object")
        required = {"chain_id", "validator", "height", "block_hash", "round",
                    "phase", "signature"}
        optional = {"domain", "valid_round"}
        _reject_unknown(data, required | optional)
        if "domain" in data and data["domain"] != "yuki-consensus-vote/v1":
            raise ConsensusError("unexpected vote domain")
        return cls(
            chain_id=_field(data, "chain_id", int),
            validator=_field(data, "validator", str),
            height=_field(data, "height", int),
            block_hash=_field(data, "block_hash", str),
            round=_field(data, "round", int),
            phase=_field(data, "phase", str),
            signature=_field(data, "signature", str),
            valid_round=(data.get("valid_round", -1)
                         if isinstance(data.get("valid_round", -1), int)
                         and not isinstance(data.get("valid_round", -1), bool)
                         else -1),
        )


@dataclass(frozen=True)
class PolkaCertificate:
    chain_id: int
    height: int
    round: int
    block_hash: str
    votes: tuple[Vote, ...]

    def __post_init__(self) -> None:
        _integer(self.chain_id, "chain_id")
        _integer(self.height, "height")
        _integer(self.round, "round")
        _digest(self.block_hash, "block_hash")
        votes = tuple(self.votes)
        if any(not isinstance(vote, Vote) for vote in votes):
            raise ConsensusError("polka votes must contain Vote objects")
        object.__setattr__(self, "votes", votes)

    @property
    def prevotes(self) -> tuple[Vote, ...]:
        return tuple(
            vote for vote in self.votes
            if vote.phase == "prevote" and vote.chain_id == self.chain_id
            and vote.height == self.height and vote.round == self.round
            and vote.block_hash == self.block_hash
        )

    def has_threshold(self, total_validators: int,
                      validator_set: Sequence[str] | None = None) -> bool:
        if isinstance(total_validators, bool) or total_validators <= 0:
            return False
        allowed = None
        if validator_set is not None:
            if isinstance(validator_set, (str, bytes)):
                return False
            values = list(validator_set)
            if len(values) != total_validators or len(set(values)) != len(values):
                return False
            try:
                for item in values:
                    _digest(item, "validator")
            except ConsensusError:
                return False
            allowed = set(values)
        validators = set()
        seen: dict[str, str] = {}
        for vote in self.votes:
            if not (vote.phase == "prevote" and vote.chain_id == self.chain_id
                    and vote.height == self.height and vote.round == self.round):
                continue
            if allowed is not None and vote.validator not in allowed:
                continue
            if not vote.signature:
                return False
            prior = seen.get(vote.validator)
            if prior is not None and prior != vote.block_hash:
                return False
            seen[vote.validator] = vote.block_hash
            if vote.block_hash == self.block_hash:
                validators.add(vote.validator)
        if len(seen) > total_validators:
            return False
        return len(validators) > (2 * total_validators) // 3

    def to_dict(self) -> dict:
        return {
            "chain_id": self.chain_id,
            "height": self.height,
            "round": self.round,
            "block_hash": self.block_hash,
            "votes": [vote.to_dict() for vote in self.votes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PolkaCertificate":
        if not isinstance(data, Mapping):
            raise ConsensusError("polka certificate must be an object")
        _reject_unknown(data, {"chain_id", "height", "round", "block_hash", "votes"})
        raw_votes = data.get("votes")
        if not isinstance(raw_votes, list):
            raise ConsensusError("polka votes must be a list")
        return cls(
            chain_id=_field(data, "chain_id", int),
            height=_field(data, "height", int),
            round=_field(data, "round", int),
            block_hash=_field(data, "block_hash", str),
            votes=tuple(Vote.from_dict(item) for item in raw_votes),
        )


@dataclass(frozen=True)
class CommitCertificate:
    chain_id: int
    height: int
    round: int
    block_hash: str
    votes: tuple[Vote, ...]

    def __post_init__(self) -> None:
        _integer(self.chain_id, "chain_id")
        _integer(self.height, "height")
        _integer(self.round, "round")
        _digest(self.block_hash, "block_hash")
        votes = tuple(self.votes)
        if any(not isinstance(vote, Vote) for vote in votes):
            raise ConsensusError("votes must contain Vote objects")
        object.__setattr__(self, "votes", votes)

    @property
    def precommits(self) -> tuple[Vote, ...]:
        return tuple(
            vote for vote in self.votes
            if vote.phase == "precommit"
            and vote.chain_id == self.chain_id
            and vote.height == self.height
            and vote.round == self.round
            and vote.block_hash == self.block_hash
        )

    def has_threshold(self, total_validators: int,
                      validator_set: Sequence[str] | None = None,
                      *,
                      verify_sigs: bool = False,
                      validator_public_keys: "dict[str, object] | None" = None,
                      ) -> bool:
        """Strict > 2/3 precommit threshold over unique validators.

        Duplicate votes and votes from other rounds/chains/heights do not count.

        When ``verify_sigs=True`` each precommit's cryptographic signature is
        verified using ``validator_public_keys`` (a dict mapping validator id →
        ``Validator`` from ``yuki.consensus.signing``).  Votes that fail
        signature verification are silently excluded from the count.  Pass
        ``verify_sigs=False`` (the default) to skip verification, e.g. in tests
        that use the deterministic ``test_signature`` placeholder.
        """
        if isinstance(total_validators, bool) or not isinstance(total_validators, int):
            return False
        if total_validators <= 0:
            return False
        allowed = None
        if validator_set is not None:
            if isinstance(validator_set, (str, bytes)):
                return False
            values = list(validator_set)
            if len(values) != total_validators:
                return False
            try:
                for item in values:
                    _digest(item, "validator")
            except ConsensusError:
                return False
            if len(set(values)) != len(values):
                return False
            allowed = set(values)
        # Detect equivocation across all same-round precommits, including a
        # conflicting vote that the certificate's block filter would hide.
        seen: dict[str, str] = {}
        for vote in self.votes:
            if not (vote.phase == "precommit"
                    and vote.chain_id == self.chain_id
                    and vote.height == self.height
                    and vote.round == self.round):
                continue
            if not vote.signature:
                return False
            if allowed is not None and vote.validator not in allowed:
                continue
            # Optional cryptographic signature verification.
            if verify_sigs:
                if validator_public_keys is None:
                    raise ValueError(
                        "verify_sigs=True requires validator_public_keys to be provided"
                    )
                from .signing import VOTE_CTX  # local import avoids circular dep
                v = validator_public_keys.get(vote.validator)
                if v is None or not v.verify(vote.signing_digest(), vote.signature, ctx=VOTE_CTX):
                    continue  # skip invalid-sig votes rather than failing hard
            prior = seen.get(vote.validator)
            if prior is not None and prior != vote.block_hash:
                return False
            seen[vote.validator] = vote.block_hash
        if len(seen) > total_validators:
            return False
        target = {
            validator for validator, block_hash in seen.items()
            if block_hash == self.block_hash
        }
        return len(target) > (2 * total_validators) // 3

    def to_dict(self) -> dict:
        return {
            "chain_id": self.chain_id,
            "height": self.height,
            "round": self.round,
            "block_hash": self.block_hash,
            "votes": [vote.to_dict() for vote in self.votes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CommitCertificate":
        if not isinstance(data, Mapping):
            raise ConsensusError("certificate must be an object")
        _reject_unknown(data, {"chain_id", "height", "round", "block_hash", "votes"})
        raw_votes = data.get("votes")
        if not isinstance(raw_votes, list):
            raise ConsensusError("certificate votes must be a list")
        return cls(
            chain_id=_field(data, "chain_id", int),
            height=_field(data, "height", int),
            round=_field(data, "round", int),
            block_hash=_field(data, "block_hash", str),
            votes=tuple(Vote.from_dict(item) for item in raw_votes),
        )
