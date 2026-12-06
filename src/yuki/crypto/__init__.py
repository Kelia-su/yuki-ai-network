"""Cryptographic components of the prototype.

Only the pieces implemented and tested here are claimed: hybrid authorization,
labelled wallet derivation, encrypted backups and address commitments.  Hybrid
transport sessions (X25519MLKEM768), consensus signatures and Merkle proofs
over *on-chain* state are outside this prototype.
"""

from .address import AddressError, address_commitment, format_address, parse_address
from .backup import (
    Argon2Params,
    BackupError,
    decrypt_backup,
    encrypt_backup,
    inspect_backup,
    read_backup,
    write_backup,
)
from .hybrid import (
    COMBINED_PUBLIC_KEY_BYTES,
    COMBINED_SIGNATURE_BYTES,
    ED25519_PUBLIC_KEY_BYTES,
    MLDSA44_PUBLIC_KEY_BYTES,
    MLDSA44_SIGNATURE_BYTES,
    SUITE_NAME,
    HybridCryptoError,
    HybridKeyPair,
    HybridPublicKey,
    HybridSignature,
    verify,
)
from .wallet import (
    DERIVATION_PROFILE,
    MASTER_SEED_BYTES,
    PURPOSE_ACCOUNT,
    Wallet,
    WalletError,
    derive_bytes,
)

__all__ = [
    "AddressError",
    "address_commitment",
    "format_address",
    "parse_address",
    "Argon2Params",
    "BackupError",
    "decrypt_backup",
    "encrypt_backup",
    "inspect_backup",
    "read_backup",
    "write_backup",
    "COMBINED_PUBLIC_KEY_BYTES",
    "COMBINED_SIGNATURE_BYTES",
    "ED25519_PUBLIC_KEY_BYTES",
    "MLDSA44_PUBLIC_KEY_BYTES",
    "MLDSA44_SIGNATURE_BYTES",
    "SUITE_NAME",
    "HybridCryptoError",
    "HybridKeyPair",
    "HybridPublicKey",
    "HybridSignature",
    "verify",
    "DERIVATION_PROFILE",
    "MASTER_SEED_BYTES",
    "PURPOSE_ACCOUNT",
    "Wallet",
    "WalletError",
    "derive_bytes",
]
