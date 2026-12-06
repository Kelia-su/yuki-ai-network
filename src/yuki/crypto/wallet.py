"""Native wallet key management (whitepaper Section 20.7).

The master seed is 32 bytes from the OS CSPRNG and never leaves the device.
Both signing keys are derived from it with HKDF-SHA-512 under distinct labels,
so a backup of the seed restores the whole wallet — and, equally, compromise of
the seed defeats every derived key.  Domain-separated derivation is *not* an
independent entropy source; the docstring says so because people routinely
mistake label separation for key separation.

Labels bind: profile version, network, account, purpose, key version and
algorithm.  Deriving the same key for two accounts is therefore impossible
without changing the label, and changing the label changes the address.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .. import NETWORK_NAME, canonical
from .address import address_commitment
from .hybrid import HybridKeyPair, HybridPublicKey

MASTER_SEED_BYTES = 32
DERIVATION_PROFILE = "yuki-hkdf-sha512-v1"

#: Purposes get distinct labels.  Asset signing must never share a label with
#: worker identities or rewards (Section 20.7).
PURPOSE_ACCOUNT = "account-signing"


class WalletError(ValueError):
    pass


@dataclass(frozen=True)
class DerivationLabel:
    profile: str
    network: str
    account: str
    purpose: str
    key_version: int
    algorithm: str

    def info(self) -> bytes:
        return canonical.canonical_json(
            {
                "profile": self.profile,
                "network": self.network,
                "account": self.account,
                "purpose": self.purpose,
                "key_version": self.key_version,
                "algorithm": self.algorithm,
            }
        )


def derive_bytes(
    master_seed: bytes,
    *,
    network: str,
    account: str,
    purpose: str,
    key_version: int,
    algorithm: str,
    length: int = 32,
) -> bytes:
    """HKDF-SHA-512 with a versioned, fully-specified label."""
    if not isinstance(master_seed, (bytes, bytearray)):
        raise WalletError("master seed must be bytes")
    seed = bytes(master_seed)
    if len(seed) < MASTER_SEED_BYTES:
        raise WalletError(f"master seed must be at least {MASTER_SEED_BYTES} bytes")
    if key_version < 1:
        raise WalletError("key_version starts at 1")
    label = DerivationLabel(
        profile=DERIVATION_PROFILE,
        network=network,
        account=account,
        purpose=purpose,
        key_version=key_version,
        algorithm=algorithm,
    )
    hkdf = HKDF(
        algorithm=hashes.SHA512(),
        length=length,
        # A constant, public salt: HKDF's security comes from the secret IKM.
        salt=b"YUKI/v0.7/wallet-derive/salt",
        info=label.info(),
    )
    return hkdf.derive(seed)


class Wallet:
    """Deterministic wallet: one master seed, many labelled key versions."""

    __slots__ = ("_seed", "_network", "_account")

    def __init__(
        self,
        master_seed: bytes,
        *,
        account: str,
        network: str = NETWORK_NAME,
    ) -> None:
        if not isinstance(master_seed, (bytes, bytearray)):
            raise WalletError("master seed must be bytes")
        seed = bytes(master_seed)
        if len(seed) != MASTER_SEED_BYTES:
            raise WalletError(
                f"master seed must be exactly {MASTER_SEED_BYTES} bytes, got {len(seed)}"
            )
        if not account:
            raise WalletError("account label must not be empty")
        if not network:
            raise WalletError("network must not be empty")
        self._seed = seed
        self._network = network
        self._account = account

    @classmethod
    def generate(cls, *, account: str, network: str = NETWORK_NAME) -> "Wallet":
        return cls(os.urandom(MASTER_SEED_BYTES), account=account, network=network)

    @property
    def network(self) -> str:
        return self._network

    @property
    def account(self) -> str:
        return self._account

    def export_master_seed(self) -> bytes:
        """Only for writing an encrypted backup.  Never log or transmit this."""
        return self._seed

    def derive_seeds(self, key_version: int = 1) -> tuple[bytes, bytes]:
        ed_seed = derive_bytes(
            self._seed,
            network=self._network,
            account=self._account,
            purpose=PURPOSE_ACCOUNT,
            key_version=key_version,
            algorithm="ed25519",
        )
        ml_seed = derive_bytes(
            self._seed,
            network=self._network,
            account=self._account,
            purpose=PURPOSE_ACCOUNT,
            key_version=key_version,
            algorithm="ml-dsa-44",
        )
        return ed_seed, ml_seed

    def key_pair(self, key_version: int = 1) -> HybridKeyPair:
        ed_seed, ml_seed = self.derive_seeds(key_version)
        return HybridKeyPair.from_seeds(ed_seed, ml_seed)

    def public_key(self, key_version: int = 1) -> HybridPublicKey:
        return self.key_pair(key_version).public_key

    def address(self, key_version: int = 1) -> bytes:
        return address_commitment(
            self.public_key(key_version), network=self._network
        )

    def discover_key_version(
        self, address: bytes, *, max_versions: int = 16
    ) -> int | None:
        """Account-discovery helper: which key version produced this address?"""
        if not 1 <= max_versions <= 1024:
            raise WalletError("max_versions must be between 1 and 1024")
        for version in range(1, max_versions + 1):
            if self.address(version) == address:
                return version
        return None
