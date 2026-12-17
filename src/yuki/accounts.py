"""Native accounts, signed transfers and key rotation (Section 20.6-20.10).

This is the prototype's "isolated native accounts" phase: registration with
proof of possession, a single nonce space, signed transfers, and rotation that
keeps the account identifier stable.  It is deliberately **not** a consensus
implementation — there is one ``AccountRegistry`` object in one process, and
``advance_to`` is called by whoever simulates block height.  No state proofs,
no reorg handling at the account layer (the execution simulator handles that).

Security properties this module does enforce:

* hybrid AND verification on every transaction, against the *registered* key;
* exact nonce matching (replay of a used nonce fails);
* exact chain-id matching (cross-network replay fails);
* expiry heights;
* key-version pinning (stale keys rejected after rotation activates);
* atomic application — a transaction either fully validates and applies or
  changes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import IntEnum
from typing import Mapping

from . import CHAIN_ID, NETWORK_NAME, PROTOCOL_VERSION, SIGNATURE_SUITE, canonical, units
from .crypto.address import ADDRESS_BYTES, address_commitment, format_address
from .crypto.hybrid import (
    COMBINED_PUBLIC_KEY_BYTES,
    HybridCryptoError,
    HybridPublicKey,
    HybridSignature,
    verify,
)

DOMAIN_ROTATION_POSSESSION = b"YUKI/v0.7/rotation-possession"

# Minimum transfer fee: 0.000001 YUKI (1 µYUKI).
# Prevents zero-cost spam/dust attacks while remaining negligible for
# legitimate users (1,000 transfers costs 0.001 YUKI).
MIN_TRANSFER_FEE = Decimal("0.000001")

U64_MAX = 0xFFFFFFFFFFFFFFFF


class AccountError(ValueError):
    """Base class for account-layer rejections."""


class DuplicateAccount(AccountError):
    pass


class UnknownAccount(AccountError):
    pass


class InvalidProofOfPossession(AccountError):
    pass


class InvalidSignature(AccountError):
    pass


class BadNonce(AccountError):
    pass


class ExpiredTransaction(AccountError):
    pass


class WrongChain(AccountError):
    pass


class UnsupportedVersion(AccountError):
    pass


class StaleKeyVersion(AccountError):
    pass


class RotationError(AccountError):
    pass


class InsufficientBalance(AccountError):
    pass


class FeeTooLow(AccountError):
    pass


class AccountRevoked(AccountError):
    pass


class TxType(IntEnum):
    TRANSFER = 1
    ROTATION = 2


def _tx_type(value: int) -> TxType:
    try:
        return TxType(value)
    except ValueError as exc:
        raise UnsupportedVersion(f"unknown transaction type {value}") from exc


# ---------------------------------------------------------------------------
# envelopes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransferEnvelope:
    """Fixed 107-byte unsigned transfer profile (Section 20.8).

    ``amount`` and ``fee`` are YUKI amounts with at most eight decimals; they
    are serialised as 8-byte atomic integers.
    """

    sender: bytes
    recipient: bytes
    amount: Decimal
    fee: Decimal
    nonce: int
    expiry_height: int
    key_version: int
    protocol_version: int = PROTOCOL_VERSION
    chain_id: int = CHAIN_ID
    tx_type: TxType = TxType.TRANSFER

    def __post_init__(self) -> None:
        canonical.fixed(self.sender, ADDRESS_BYTES, field="sender")
        canonical.fixed(self.recipient, ADDRESS_BYTES, field="recipient")
        units.parse(self.amount, field="amount")
        units.parse(self.fee, field="fee")
        if self.tx_type is not TxType.TRANSFER:
            raise UnsupportedVersion("TransferEnvelope requires tx_type=TRANSFER")
        for name in ("nonce", "expiry_height", "key_version", "protocol_version", "chain_id"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise AccountError(f"{name} must be a non-negative integer")

    def to_bytes(self) -> bytes:
        return b"".join(
            (
                canonical.u16(self.protocol_version),
                canonical.u32(self.chain_id),
                canonical.u8(int(self.tx_type)),
                self.sender,
                self.recipient,
                canonical.u64(units.to_atomic(self.amount)),
                canonical.u64(units.to_atomic(self.fee)),
                canonical.u64(self.nonce),
                canonical.u64(self.expiry_height),
                canonical.u32(self.key_version),
            )
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> "TransferEnvelope":
        reader = canonical.Reader(raw)
        protocol_version = reader.u16(field="protocol version")
        chain_id = reader.u32(field="chain id")
        tx_type = reader.u8(field="tx type")
        sender = reader.fixed(ADDRESS_BYTES, field="sender")
        recipient = reader.fixed(ADDRESS_BYTES, field="recipient")
        amount = units.from_atomic(reader.u64(field="amount"))
        fee = units.from_atomic(reader.u64(field="fee"))
        nonce = reader.u64(field="nonce")
        expiry_height = reader.u64(field="expiry height")
        key_version = reader.u32(field="key version")
        reader.finish()
        envelope = cls(
            sender=sender,
            recipient=recipient,
            amount=amount,
            fee=fee,
            nonce=nonce,
            expiry_height=expiry_height,
            key_version=key_version,
            protocol_version=protocol_version,
            chain_id=chain_id,
            tx_type=_tx_type(tx_type),
        )
        canonical.ensure_canonical(bytes(raw), envelope.to_bytes())
        return envelope

    def signing_message(self) -> bytes:
        return canonical.tagged(canonical.DOMAIN_TX_AUTH, self.to_bytes())

    def signing_ctx(self) -> bytes:
        return canonical.MLDSA_CTX_TX

    @property
    def total_debit(self) -> Decimal:
        return units.parse(self.amount + self.fee, field="amount+fee")


@dataclass(frozen=True)
class RotationEnvelope:
    """Key rotation. Keeps the account identifier stable (Section 20.10).

    Unlike transfers this is not a fixed-width profile: it carries a new
    combined public key, so the byte length changes with the key suite.  The
    layout is versioned and canonical, and the suite string is bound in.
    """

    sender: bytes
    new_public_key: HybridPublicKey
    old_key_version: int
    new_key_version: int
    activation_height: int
    nonce: int
    expiry_height: int
    protocol_version: int = PROTOCOL_VERSION
    chain_id: int = CHAIN_ID
    tx_type: TxType = TxType.ROTATION

    def __post_init__(self) -> None:
        canonical.fixed(self.sender, ADDRESS_BYTES, field="sender")
        if not isinstance(self.new_public_key, HybridPublicKey):
            raise RotationError("new_public_key must be a HybridPublicKey")
        if self.new_key_version != self.old_key_version + 1:
            raise RotationError("new key version must be old + 1")
        if self.activation_height < 0:
            raise RotationError("activation height must not be negative")

    def to_bytes(self) -> bytes:
        return b"".join(
            (
                canonical.u16(self.protocol_version),
                canonical.u32(self.chain_id),
                canonical.u8(int(self.tx_type)),
                self.sender,
                canonical.u32(self.old_key_version),
                canonical.u32(self.new_key_version),
                canonical.fixed(
                    self.new_public_key.to_bytes(),
                    COMBINED_PUBLIC_KEY_BYTES,
                    field="new public key",
                ),
                canonical.u64(self.activation_height),
                canonical.u64(self.nonce),
                canonical.u64(self.expiry_height),
            )
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> "RotationEnvelope":
        reader = canonical.Reader(raw)
        protocol_version = reader.u16(field="protocol version")
        chain_id = reader.u32(field="chain id")
        tx_type = reader.u8(field="tx type")
        if tx_type != TxType.ROTATION:
            raise UnsupportedVersion(f"not a rotation envelope: type {tx_type}")
        sender = reader.fixed(ADDRESS_BYTES, field="sender")
        old_key_version = reader.u32(field="old key version")
        new_key_version = reader.u32(field="new key version")
        new_public_key = HybridPublicKey.from_bytes(
            reader.fixed(COMBINED_PUBLIC_KEY_BYTES, field="new public key")
        )
        activation_height = reader.u64(field="activation height")
        nonce = reader.u64(field="nonce")
        expiry_height = reader.u64(field="expiry height")
        reader.finish()
        envelope = cls(
            sender=sender,
            new_public_key=new_public_key,
            old_key_version=old_key_version,
            new_key_version=new_key_version,
            activation_height=activation_height,
            nonce=nonce,
            expiry_height=expiry_height,
            protocol_version=protocol_version,
            chain_id=chain_id,
        )
        canonical.ensure_canonical(bytes(raw), envelope.to_bytes())
        return envelope

    def signing_message(self) -> bytes:
        return canonical.tagged(DOMAIN_ROTATION_POSSESSION, self.to_bytes())

    def signing_ctx(self) -> bytes:
        return canonical.MLDSA_CTX_ROTATION


def registration_message(
    public_key: HybridPublicKey,
    *,
    network: str,
    suite: str,
    activation_height: int,
) -> bytes:
    """Proof of possession: both keys sign the registration commitment."""
    payload = (
        canonical.blob(network.encode("utf-8"))
        + canonical.blob(suite.encode("utf-8"))
        + canonical.fixed(
            public_key.to_bytes(), COMBINED_PUBLIC_KEY_BYTES, field="public key"
        )
        + canonical.u64(activation_height)
    )
    return canonical.tagged(canonical.DOMAIN_ACCOUNT_POP, payload)


def rotation_possession_message(
    sender: bytes,
    new_public_key: HybridPublicKey,
    *,
    network: str,
    new_key_version: int,
    activation_height: int,
) -> bytes:
    """Proof of possession of the *new* keys during rotation."""
    payload = (
        canonical.fixed(sender, ADDRESS_BYTES, field="sender")
        + canonical.blob(network.encode("utf-8"))
        + canonical.fixed(
            new_public_key.to_bytes(), COMBINED_PUBLIC_KEY_BYTES, field="new public key"
        )
        + canonical.u32(new_key_version)
        + canonical.u64(activation_height)
    )
    return canonical.tagged(DOMAIN_ROTATION_POSSESSION, payload)


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyRecord:
    key_version: int
    public_key: HybridPublicKey
    suite: str
    activated_at: int
    retired_at: int | None = None


@dataclass(frozen=True)
class PendingRotation:
    new_key_version: int
    new_public_key: HybridPublicKey
    activation_height: int
    requested_at: int


@dataclass(frozen=True)
class AccountView:
    address: bytes
    network: str
    suite: str
    key_version: int
    public_key: HybridPublicKey
    next_nonce: int
    balance: Decimal
    created_at: int
    revoked: bool
    pending_rotation: PendingRotation | None
    key_history: tuple[KeyRecord, ...]

    @property
    def formatted(self) -> str:
        return format_address(self.address)


@dataclass
class _Account:
    address: bytes
    network: str
    suite: str
    key_version: int
    public_key: HybridPublicKey
    next_nonce: int
    balance: Decimal
    created_at: int
    revoked: bool = False
    pending_rotation: PendingRotation | None = None
    key_history: list[KeyRecord] = field(default_factory=list)

    def view(self) -> AccountView:
        return AccountView(
            address=self.address,
            network=self.network,
            suite=self.suite,
            key_version=self.key_version,
            public_key=self.public_key,
            next_nonce=self.next_nonce,
            balance=self.balance,
            created_at=self.created_at,
            revoked=self.revoked,
            pending_rotation=self.pending_rotation,
            key_history=tuple(self.key_history),
        )


@dataclass(frozen=True)
class Receipt:
    tx_type: TxType
    address: bytes
    nonce: int
    height: int
    amount: Decimal
    fee: Decimal
    counterparty: bytes | None = None
    detail: Mapping[str, object] | None = None


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


class AccountRegistry:
    """In-memory account state for the prototype.

    Deterministic and single-threaded by design: settlement and quota modules
    own their own concurrency control where it matters.
    """

    def __init__(
        self,
        *,
        network: str = NETWORK_NAME,
        chain_id: int = CHAIN_ID,
        suite: str = SIGNATURE_SUITE,
        height: int = 0,
    ) -> None:
        if not network:
            raise AccountError("network must not be empty")
        self.network = network
        self.chain_id = chain_id
        self.suite = suite
        self._height = height
        self._accounts: dict[bytes, _Account] = {}
        self.fees_collected: Decimal = units.ZERO
        self.minted: Decimal = units.ZERO
        self.burned: Decimal = units.ZERO
        # Locked amounts are local accounting for challenge bonds.  They are
        # deliberately not serialized: the state root commits to balances, fees and
        # supply only (see docs/bond-locked-balances-design.md for the trade-off).
        self._locked: dict[bytes, Decimal] = {}

    # -- height ------------------------------------------------------------

    @property
    def height(self) -> int:
        return self._height

    def advance_to(self, height: int) -> list[bytes]:
        """Advance simulated height, activating pending rotations. Returns addresses."""
        if height < self._height:
            raise AccountError(f"height cannot go backwards ({height} < {self._height})")
        activated: list[bytes] = []
        for account in self._accounts.values():
            rotation = account.pending_rotation
            if rotation and rotation.activation_height <= height:
                account.key_history = [
                    KeyRecord(
                        key_version=record.key_version,
                        public_key=record.public_key,
                        suite=record.suite,
                        activated_at=record.activated_at,
                        retired_at=height
                        if record.key_version == account.key_version
                        else record.retired_at,
                    )
                    for record in account.key_history
                ]
                account.key_version = rotation.new_key_version
                account.public_key = rotation.new_public_key
                account.pending_rotation = None
                account.key_history.append(
                    KeyRecord(
                        key_version=rotation.new_key_version,
                        public_key=rotation.new_public_key,
                        suite=self.suite,
                        activated_at=height,
                    )
                )
                activated.append(account.address)
        self._height = height
        return activated

    # -- registration ------------------------------------------------------

    def register(
        self,
        public_key: HybridPublicKey,
        proof: HybridSignature,
        *,
        activation_height: int | None = None,
    ) -> bytes:
        if self.suite != SIGNATURE_SUITE:
            raise UnsupportedVersion(f"unsupported suite: {self.suite}")
        height = self._height if activation_height is None else activation_height
        address = address_commitment(public_key, network=self.network, suite=self.suite)
        if address in self._accounts:
            raise DuplicateAccount(f"account already registered: {format_address(address)}")
        message = registration_message(
            public_key,
            network=self.network,
            suite=self.suite,
            activation_height=height,
        )
        try:
            verify(public_key, message, proof, ctx=canonical.MLDSA_CTX_POP)
        except HybridCryptoError as exc:
            raise InvalidProofOfPossession(str(exc)) from exc
        self._accounts[address] = _Account(
            address=address,
            network=self.network,
            suite=self.suite,
            key_version=1,
            public_key=public_key,
            next_nonce=0,
            balance=units.ZERO,
            created_at=height,
            key_history=[
                KeyRecord(
                    key_version=1,
                    public_key=public_key,
                    suite=self.suite,
                    activated_at=height,
                )
            ],
        )
        return address

    @classmethod
    def register_wallet(
        cls,
        wallet,
        *,
        network: str | None = None,
        chain_id: int = CHAIN_ID,
        height: int = 0,
    ) -> tuple["AccountRegistry", bytes]:
        """Convenience: build a registry and register ``wallet``'s first key."""
        registry = cls(
            network=network or wallet.network, chain_id=chain_id, height=height
        )
        key_pair = wallet.key_pair(1)
        public_key = key_pair.public_key
        message = registration_message(
            public_key,
            network=registry.network,
            suite=registry.suite,
            activation_height=height,
        )
        proof = key_pair.sign(message, ctx=canonical.MLDSA_CTX_POP)
        address = registry.register(public_key, proof, activation_height=height)
        if address != wallet.address(1):
            raise AccountError("wallet address does not match registration commitment")
        return registry, address

    # -- lookups -----------------------------------------------------------

    def account(self, address: bytes) -> AccountView:
        return self._require(address).view()

    def exists(self, address: bytes) -> bool:
        return bytes(address) in self._accounts

    def is_revoked(self, address: bytes) -> bool:
        """Return revocation state without raising for a revoked account."""
        account = self._accounts.get(bytes(address))
        return bool(account is not None and account.revoked)

    def addresses(self) -> tuple[bytes, ...]:
        return tuple(self._accounts)

    def balances(self) -> dict[bytes, Decimal]:
        return {address: account.balance for address, account in self._accounts.items()}

    def set_locked(self, locked: dict[bytes, Decimal]) -> None:
        """Install the locked-per-account view, typically from the bonds table."""
        cleaned: dict[bytes, Decimal] = {}
        for address, amount in locked.items():
            value = Decimal(amount)
            if value < units.ZERO:
                raise AccountError("locked amount must not be negative")
            if value:
                cleaned[bytes(address)] = value
        self._locked = cleaned

    def locked_of(self, address: bytes) -> Decimal:
        return self._locked.get(bytes(address), units.ZERO)

    def locked_total(self) -> Decimal:
        return sum(self._locked.values(), units.ZERO)

    def available_of(self, address: bytes) -> Decimal:
        """Balance a transfer may actually spend."""
        account = self._accounts.get(bytes(address))
        if account is None:
            raise LookupError("unknown account")
        return account.balance - self.locked_of(address)

    def supply(self) -> Decimal:
        """Sum of account balances; fees sit in ``fees_collected``."""
        total = units.ZERO
        for account in self._accounts.values():
            total += account.balance
        return total

    def check_supply(self) -> None:
        """``sum(balances) + fees == minted - burned`` must hold exactly.

        Locked bonds remain part of the account balance; they only reduce
        spendable funds and must not be added again here.
        """
        expected = self.minted - self.burned
        actual = self.supply() + self.fees_collected
        if actual != expected:
            raise AccountError(
                f"supply reconciliation failed: balances+fees={actual}, minted-burned={expected}"
            )

    def _require(self, address: bytes) -> _Account:
        try:
            account = self._accounts[bytes(address)]
        except (KeyError, TypeError):
            raise UnknownAccount("unknown account") from None
        if account.revoked:
            raise AccountRevoked(f"account {format_address(account.address)} is revoked")
        return account

    # -- transfers ---------------------------------------------------------

    def transfer(
        self,
        envelope: TransferEnvelope,
        signature: HybridSignature,
        *,
        height: int | None = None,
    ) -> Receipt:
        at_height = self._height if height is None else height
        self._validate_common(envelope.protocol_version, envelope.chain_id, at_height, envelope.expiry_height)

        sender = self._require(envelope.sender)
        recipient = self._require(envelope.recipient)
        if envelope.key_version != sender.key_version:
            raise StaleKeyVersion(
                f"transaction key version {envelope.key_version} != account {sender.key_version}"
            )
        if envelope.nonce != sender.next_nonce:
            raise BadNonce(f"expected nonce {sender.next_nonce}, got {envelope.nonce}")
        if envelope.sender == envelope.recipient:
            raise AccountError("self-transfer is not supported by this prototype")
        if envelope.fee < MIN_TRANSFER_FEE:
            raise FeeTooLow(
                f"transfer fee {units.format_amount(envelope.fee)} is below the "
                f"minimum {units.format_amount(MIN_TRANSFER_FEE)}"
            )
        message = envelope.signing_message()
        try:
            verify(sender.public_key, message, signature, ctx=envelope.signing_ctx())
        except HybridCryptoError as exc:
            raise InvalidSignature(str(exc)) from exc

        total = envelope.total_debit
        locked = self.locked_of(envelope.sender)
        spendable = sender.balance - locked
        if spendable < total:
            detail = f"balance {units.format_amount(sender.balance)}"
            if locked:
                detail += f" of which {units.format_amount(locked)} is bonded"
            raise InsufficientBalance(f"{detail} < {units.format_amount(total)}")

        # Apply atomically: nothing above mutated state.
        sender.balance -= total
        recipient.balance += envelope.amount
        sender.next_nonce += 1
        self.fees_collected += envelope.fee
        return Receipt(
            tx_type=TxType.TRANSFER,
            address=sender.address,
            nonce=envelope.nonce,
            height=at_height,
            amount=envelope.amount,
            fee=envelope.fee,
            counterparty=recipient.address,
        )

    # -- rotation ----------------------------------------------------------

    def rotate(
        self,
        envelope: RotationEnvelope,
        signature: HybridSignature,
        possession_proof: HybridSignature,
        *,
        height: int | None = None,
    ) -> Receipt:
        at_height = self._height if height is None else height
        self._validate_common(envelope.protocol_version, envelope.chain_id, at_height, envelope.expiry_height)
        account = self._require(envelope.sender)
        if account.pending_rotation is not None:
            raise RotationError("a rotation is already pending for this account")
        if envelope.old_key_version != account.key_version:
            raise StaleKeyVersion(
                f"rotation targets key version {envelope.old_key_version}, "
                f"account is at {account.key_version}"
            )
        if envelope.nonce != account.next_nonce:
            raise BadNonce(f"expected nonce {account.next_nonce}, got {envelope.nonce}")
        if envelope.activation_height < at_height:
            raise RotationError("activation height is in the past")

        try:
            verify(
                account.public_key,
                envelope.signing_message(),
                signature,
                ctx=envelope.signing_ctx(),
            )
        except HybridCryptoError as exc:
            raise InvalidSignature(f"rotation authorization failed: {exc}") from exc

        possession = rotation_possession_message(
            envelope.sender,
            envelope.new_public_key,
            network=self.network,
            new_key_version=envelope.new_key_version,
            activation_height=envelope.activation_height,
        )
        try:
            verify(
                envelope.new_public_key,
                possession,
                possession_proof,
                ctx=canonical.MLDSA_CTX_ROTATION,
            )
        except HybridCryptoError as exc:
            raise InvalidProofOfPossession(
                f"new key proof of possession failed: {exc}"
            ) from exc

        account.next_nonce += 1
        account.pending_rotation = PendingRotation(
            new_key_version=envelope.new_key_version,
            new_public_key=envelope.new_public_key,
            activation_height=envelope.activation_height,
            requested_at=at_height,
        )
        if envelope.activation_height <= at_height:
            self.advance_to(at_height)
        return Receipt(
            tx_type=TxType.ROTATION,
            address=account.address,
            nonce=envelope.nonce,
            height=at_height,
            amount=units.ZERO,
            fee=units.ZERO,
            detail={"new_key_version": envelope.new_key_version},
        )

    # -- issuance / burn hooks (settlement uses these) ---------------------

    def move(self, sender: bytes, recipient: bytes, amount: Decimal) -> None:
        """Move value between accounts with no envelope and no fee.

        Used only for bond settlement (a slashed bond paid to the challenger).  It
        does not touch nonces, fees or supply, and it respects nothing but the raw
        balance: the caller has already established that the amount is bonded.
        """
        value = units.parse(amount, field="move amount")
        if value <= units.ZERO:
            raise AccountError("move amount must be positive")
        source = self._accounts.get(bytes(sender))
        target = self._accounts.get(bytes(recipient))
        if source is None or target is None:
            raise LookupError("unknown account")
        if source.balance < value:
            raise InsufficientBalance(
                f"balance {units.format_amount(source.balance)} < {units.format_amount(value)}")
        source.balance -= value
        target.balance += value

    def mint(self, address: bytes, amount: Decimal, *, reason: str = "") -> None:
        value = units.parse(amount, field="mint amount")
        if value == units.ZERO:
            raise AccountError("mint amount must be positive")
        account = self._require(address)
        account.balance += value
        self.minted += value

    def distribute_fees(self, address: bytes, amount: Decimal) -> None:
        """Transfer accumulated transfer fees to a block proposer.

        Unlike mint(), this moves value from fees_collected into the proposer's
        balance without touching minted, preserving the supply invariant:
            balances + fees_collected == minted - burned
        """
        value = units.parse(amount, field="distribute_fees amount")
        if value == units.ZERO:
            return
        if value > self.fees_collected:
            raise AccountError("distribute_fees amount exceeds fees_collected")
        account = self._require(address)
        account.balance += value
        self.fees_collected -= value

    def burn(self, address: bytes, amount: Decimal, *, reason: str = "") -> None:
        value = units.parse(amount, field="burn amount")
        if value == units.ZERO:
            raise AccountError("burn amount must be positive")
        account = self._require(address)
        if account.balance < value:
            raise InsufficientBalance("burn exceeds balance")
        account.balance -= value
        self.burned += value

    def revoke(self, address: bytes, *, reason: str = "") -> None:
        """Revoke signing authority for an account (Section 20.3/20.10).

        Balances stay where they are: revocation stops authorization, it does
        not confiscate funds or reseat ownership.  Emergency recovery is
        explicitly out of scope for this prototype.
        """
        account = self._require(address)
        account.revoked = True

    # -- persistence (wallet CLI state file) -------------------------------

    def export_state(self) -> dict:
        """Serialise chain state to JSON-friendly data (amounts stay strings)."""
        return {
            "network": self.network,
            "chain_id": self.chain_id,
            "suite": self.suite,
            "height": self._height,
            "minted": units.format_amount(self.minted),
            "burned": units.format_amount(self.burned),
            "fees": units.format_amount(self.fees_collected),
            "accounts": [
                {
                    "address": account.address.hex(),
                    "key_version": account.key_version,
                    "public_key": account.public_key.to_bytes().hex(),
                    "nonce": account.next_nonce,
                    "balance": units.format_amount(account.balance),
                    "revoked": account.revoked,
                    "created_at": account.created_at,
                    "history": [
                        {
                            "key_version": record.key_version,
                            "public_key": record.public_key.to_bytes().hex(),
                            "activated_at": record.activated_at,
                            "retired_at": record.retired_at,
                        }
                        for record in account.key_history
                    ],
                }
                for account in self._accounts.values()
            ],
        }

    @classmethod
    def import_state(cls, data: dict) -> "AccountRegistry":
        registry = cls(
            network=data["network"],
            chain_id=int(data["chain_id"]),
            suite=data["suite"],
            height=int(data["height"]),
        )
        registry.minted = Decimal(data.get("minted", "0"))
        registry.burned = Decimal(data.get("burned", "0"))
        registry.fees_collected = Decimal(data.get("fees", "0"))
        for item in data.get("accounts", []):
            public_key = HybridPublicKey.from_bytes(bytes.fromhex(item["public_key"]))
            address = bytes.fromhex(item["address"])
            history_items = item.get("history") or [
                {
                    "key_version": item["key_version"],
                    "public_key": item["public_key"],
                    "activated_at": item.get("created_at", 0),
                    "retired_at": None,
                }
            ]
            history = [
                KeyRecord(
                    key_version=int(record["key_version"]),
                    public_key=HybridPublicKey.from_bytes(bytes.fromhex(record["public_key"])),
                    suite=registry.suite,
                    activated_at=int(record.get("activated_at", 0)),
                    retired_at=record.get("retired_at"),
                )
                for record in history_items
            ]
            # M1 fix: validate imported state before trusting it.
            # 1. Address commitment integrity.  The commitment is computed once
            #    from the registration key and stays stable across rotation, so
            #    recompute it from the earliest key-history record (the
            #    registration key), not from the possibly-rotated current key.
            initial_record = min(
                history,
                key=lambda record: (record.key_version, record.activated_at),
            )
            expected_address = address_commitment(
                initial_record.public_key,
                network=registry.network,
                suite=registry.suite,
            )
            if address != expected_address:
                raise AccountError(
                    f"import_state: address {format_address(address)} does not match "
                    f"address_commitment for public_key {item['public_key'][:16]}..."
                )
            active_records = [
                record for record in history
                if record.key_version == int(item["key_version"])
            ]
            if len(active_records) != 1 or active_records[0].public_key.to_bytes() != public_key.to_bytes():
                raise AccountError(
                    "import_state: current public_key must match the active "
                    "key-history record"
                )
            # 2. Balance must be a finite, non-negative decimal.
            balance = Decimal(item["balance"])
            if not balance.is_finite():
                raise AccountError(
                    f"import_state: balance must be finite, got {item['balance']!r}"
                )
            if balance < Decimal("0"):
                raise AccountError(
                    f"import_state: balance must be non-negative, got {balance}"
                )
            # 3. Nonce must be non-negative.
            next_nonce = int(item["nonce"])
            if next_nonce < 0:
                raise AccountError(
                    f"import_state: nonce must be non-negative, got {next_nonce}"
                )
            registry._accounts[address] = _Account(
                address=address,
                network=registry.network,
                suite=registry.suite,
                key_version=int(item["key_version"]),
                public_key=public_key,
                next_nonce=next_nonce,
                balance=balance,
                created_at=int(item.get("created_at", 0)),
                revoked=bool(item.get("revoked", False)),
                key_history=history,
            )
        return registry

    # -- helpers -----------------------------------------------------------

    def _validate_common(
        self,
        protocol_version: int,
        chain_id: int,
        height: int,
        expiry_height: int,
    ) -> None:
        if protocol_version != PROTOCOL_VERSION:
            raise UnsupportedVersion(
                f"unsupported protocol version {protocol_version}"
            )
        if chain_id != self.chain_id:
            raise WrongChain(
                f"transaction chain id {chain_id:#010x} != registry {self.chain_id:#010x}"
            )
        if height > expiry_height:
            raise ExpiredTransaction(
                f"transaction expired at height {expiry_height}, current {height}"
            )
