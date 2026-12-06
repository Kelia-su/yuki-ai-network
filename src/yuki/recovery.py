"""Wallet storage and recovery formats (whitepaper Section 20.7).

Section 20.7 requires the backup/mnemonic format, derivation labels, version and
account discovery to be *defined* before recovery is promised.  This module
defines the two formats the prototype uses:

**Recovery code.**  A 32-byte master seed written in Crockford base32 — an
alphabet without ``I``, ``L``, ``O`` or ``U``, so 1/I, 0/O and accidental words
cannot collide — grouped in blocks of four and finished with a four-character
checksum.  It is deliberately *not* BIP-39: BIP-39 needs the standard 2048-word
list and a 4-bit checksum, and shipping a home-grown wordlist that claims
compatibility would be worse than a format that openly says what it is.

**Keystore.**  The encrypted backup container from :mod:`yuki.crypto.backup`
(Argon2id + AES-256-GCM) plus a small authenticated header naming the account,
so a restore can check it got the right one.  One file, one password, no plaintext
seed on disk.

Neither format is a hardware wallet or a custody solution: whoever holds the
recovery code holds the funds.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .crypto.backup import Argon2Params, decrypt_backup, encrypt_backup, read_backup, write_backup
from .crypto.wallet import MASTER_SEED_BYTES, Wallet

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CHECKSUM_CHARS = 4
BLOCK = 4


class RecoveryError(ValueError):
    pass


def _b32encode(raw: bytes) -> str:
    value = int.from_bytes(raw, "big")
    length = (len(raw) * 8 + 4) // 5
    chars = []
    for _ in range(length):
        chars.append(ALPHABET[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def _b32decode(text: str, length_bytes: int) -> bytes:
    value = 0
    for char in text:
        try:
            value = (value << 5) | ALPHABET.index(char)
        except ValueError as exc:
            raise RecoveryError(f"invalid character {char!r} in recovery code") from exc
    return value.to_bytes(length_bytes, "big")


def recovery_code(seed: bytes) -> str:
    """Encode a 32-byte master seed as a printable, checksummed code."""
    if not isinstance(seed, (bytes, bytearray)):
        raise RecoveryError("seed must be bytes")
    raw = bytes(seed)
    if len(raw) != MASTER_SEED_BYTES:
        raise RecoveryError(f"seed must be {MASTER_SEED_BYTES} bytes")
    checksum = _b32encode(hashlib.sha256(raw).digest()[:3])[:CHECKSUM_CHARS]
    body = _b32encode(raw)
    blocks = [body[index : index + BLOCK] for index in range(0, len(body), BLOCK)]
    blocks.append(checksum)
    return "-".join(blocks)


def parse_recovery_code(code: str) -> bytes:
    """Decode and verify a recovery code.  Raises on any typo."""
    if not isinstance(code, str):
        raise RecoveryError("recovery code must be a string")
    cleaned = "".join(code.split()).replace("-", "").upper()
    expected_len = ((MASTER_SEED_BYTES * 8 + 4) // 5) + CHECKSUM_CHARS
    if len(cleaned) != expected_len:
        raise RecoveryError(
            f"recovery code must contain {expected_len} characters, got {len(cleaned)}"
        )
    body, checksum = cleaned[:-CHECKSUM_CHARS], cleaned[-CHECKSUM_CHARS:]
    seed = _b32decode(body, MASTER_SEED_BYTES)
    expected = _b32encode(hashlib.sha256(seed).digest()[:3])[:CHECKSUM_CHARS]
    if checksum != expected:
        raise RecoveryError("recovery code checksum mismatch (a character was mistyped)")
    return seed


def save_keystore(
    path: str | os.PathLike,
    seed: bytes,
    password: str | bytes,
    *,
    account: str,
    network: str = "yuki-testnet",
    params: Argon2Params | None = None,
) -> Wallet:
    """Encrypt the seed to ``path`` atomically and return the wallet."""
    wallet = Wallet(seed, account=account, network=network)
    blob = encrypt_backup(
        seed, password, network=network, account=account, params=params
    )
    write_backup(path, blob)
    return wallet


def open_keystore(
    path: str | os.PathLike,
    password: str | bytes,
    *,
    network: str | None = None,
) -> Wallet:
    """Decrypt a keystore file into a wallet (wrong password fails closed)."""
    blob = read_backup(path)
    seed = decrypt_backup(blob, password)
    from .crypto.backup import inspect_backup

    header = inspect_backup(blob)
    account = header.get("account") or "default"
    return Wallet(seed, account=account, network=network or header.get("network", "yuki-testnet"))


def describe_keystore(path: str | os.PathLike) -> dict:
    """Header metadata without the password (safe to print)."""
    from .crypto.backup import inspect_backup

    header = inspect_backup(read_backup(path))
    return {
        "account": header.get("account"),
        "network": header.get("network"),
        "created_at": header.get("created_at"),
        "kdf": header.get("kdf", {}).get("name"),
        "cipher": header.get("cipher", {}).get("name"),
    }


def keystore_path(directory: str | os.PathLike, account: str) -> Path:
    safe = "".join(char if char.isalnum() or char in "-_." else "_" for char in account)
    return Path(directory) / f"{safe}.yuki-keystore"
