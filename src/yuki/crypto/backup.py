"""Encrypted local wallet backups (whitepaper Section 20.7).

Design points that actually matter in practice:

* **Argon2id, not PBKDF2.**  Parameters are stored in the header *and*
  authenticated as AES-GCM additional data, so an attacker cannot weaken the
  KDF parameters of a file and have it still decrypt.
* **Authenticated before plaintext is released.**  A tampered file fails at
  the AEAD tag, not after the seed is already in memory.
* **AAD covers format and metadata**, so header downgrades (e.g. rewriting the
  format version or the network) break decryption.
* **Crash-safe writes.**  Write to a temporary file in the same directory and
  atomically replace; an interrupted backup must never destroy the previous
  good one.
* **Untrusted parameters are capped** before Argon2 allocates memory.

The initial profile is Argon2id m=65,536 KiB, t=3, p=4, 16-byte salt, 32-byte
key (Section 20.7).  ``Argon2Params.test_profile()`` exists so the test suite
does not spend 64 MiB and 300 ms per case; it is not a recommendation.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .. import NETWORK_NAME, canonical
from ..fileio import atomic_replace
from .hybrid import SUITE_NAME
from .wallet import MASTER_SEED_BYTES

MAGIC = b"YUKIBAK1"
FORMAT_VERSION = 1
GCM_NONCE_BYTES = 12
GCM_TAG_BYTES = 16
SALT_BYTES = 16
KEY_BYTES = 32

# Hard ceilings so a hostile file cannot make us allocate gigabytes.
# M4 fix: 4 GiB x 32 iterations allowed a crafted-but-authentic-looking header
# to force a multi-gigabyte, CPU-heavy derivation on open.  256 MiB x 8 is still
# generous for honest wallets (defaults below) and caps hostile-file cost.
MAX_MEMORY_KIB = 256 * 1024
MAX_ITERATIONS = 8
MAX_PARALLELISM = 64


class BackupError(ValueError):
    """Malformed backup, wrong password, tampered file or unsafe parameters."""


@dataclass(frozen=True)
class Argon2Params:
    # M4 fix: raise the default profile from m=64 MiB, t=3 to m=256 MiB, t=4.
    # The master seed encrypted here authorises the whole wallet; the previous
    # default was cheap to attack with commodity GPU cracking.  Tests use
    # ``test_profile`` so this cost stays out of the suite.
    memory_kib: int = 262_144
    iterations: int = 4
    parallelism: int = 4

    def __post_init__(self) -> None:
        if not 8 <= self.memory_kib <= MAX_MEMORY_KIB:
            raise BackupError(
                f"memory_kib must be between 8 and {MAX_MEMORY_KIB}, got {self.memory_kib}"
            )
        if not 1 <= self.iterations <= MAX_ITERATIONS:
            raise BackupError(
                f"iterations must be between 1 and {MAX_ITERATIONS}, got {self.iterations}"
            )
        if not 1 <= self.parallelism <= MAX_PARALLELISM:
            raise BackupError(
                f"parallelism must be between 1 and {MAX_PARALLELISM}, got {self.parallelism}"
            )

    @classmethod
    def test_profile(cls) -> "Argon2Params":
        """Deliberately weak profile for unit tests only."""
        return cls(memory_kib=64, iterations=1, parallelism=1)

    def to_json(self) -> dict:
        return {
            "name": "argon2id",
            "memory_kib": self.memory_kib,
            "iterations": self.iterations,
            "parallelism": self.parallelism,
        }

    @classmethod
    def from_json(cls, data: dict) -> "Argon2Params":
        if not isinstance(data, dict):
            raise BackupError("kdf parameters must be an object")
        if data.get("name") != "argon2id":
            raise BackupError(f"unsupported KDF: {data.get('name')!r}")
        try:
            return cls(
                memory_kib=int(data["memory_kib"]),
                iterations=int(data["iterations"]),
                parallelism=int(data["parallelism"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BackupError(f"invalid Argon2id parameters: {exc}") from exc


def _password_bytes(password: str | bytes) -> bytes:
    if isinstance(password, str):
        raw = password.encode("utf-8")
    elif isinstance(password, (bytes, bytearray)):
        raw = bytes(password)
    else:
        raise BackupError("password must be str or bytes")
    if not raw:
        raise BackupError("password must not be empty")
    return raw


def derive_key(password: str | bytes, salt: bytes, params: Argon2Params) -> bytes:
    if not isinstance(params, Argon2Params):
        raise BackupError("params must be Argon2Params")
    canonical.fixed(salt, SALT_BYTES, field="salt")
    # Imported lazily: argon2-cffi is a compiled dependency that only backup
    # operations need.  Keeping it out of module import means wallets, accounts
    # and the dashboard work on hosts where argon2 cannot be installed, and the
    # error appears exactly where the missing capability is used.
    try:
        from argon2.low_level import Type, hash_secret_raw
    except ImportError as exc:  # pragma: no cover - depends on host packages
        raise BackupError(
            "argon2-cffi is required for encrypted wallet backups; "
            "install it with 'pip install argon2-cffi'"
        ) from exc
    return hash_secret_raw(
        secret=_password_bytes(password),
        salt=salt,
        time_cost=params.iterations,
        memory_cost=params.memory_kib,
        parallelism=params.parallelism,
        hash_len=KEY_BYTES,
        type=Type.ID,
    )


def encrypt_backup(
    master_seed: bytes,
    password: str | bytes,
    *,
    network: str = NETWORK_NAME,
    account: str = "",
    params: Argon2Params | None = None,
) -> bytes:
    """Return the complete backup file as bytes."""
    canonical.fixed(master_seed, MASTER_SEED_BYTES, field="master seed")
    params = params or Argon2Params()
    salt = os.urandom(SALT_BYTES)
    nonce = os.urandom(GCM_NONCE_BYTES)
    key = derive_key(password, salt, params)
    header = {
        "format_version": FORMAT_VERSION,
        "suite": SUITE_NAME,
        "network": network,
        "account": account,
        "kdf": params.to_json(),
        "salt": salt.hex(),
        "cipher": {"name": "aes-256-gcm", "nonce": nonce.hex()},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    header_bytes = canonical.canonical_json(header)
    aad = canonical.tagged(canonical.DOMAIN_BACKUP_AAD, header_bytes)
    ciphertext = AESGCM(key).encrypt(nonce, bytes(master_seed), aad)
    return (
        MAGIC
        + canonical.u16(FORMAT_VERSION)
        + canonical.u32(len(header_bytes))
        + header_bytes
        + ciphertext
    )


def inspect_backup(blob: bytes) -> dict:
    """Validate framing and return the authenticated-but-unverified header."""
    header, _ct, _aad = _split(blob)
    return header


def _split(blob: bytes) -> tuple[dict, bytes, bytes]:
    if not isinstance(blob, (bytes, bytearray)):
        raise BackupError("backup must be bytes")
    raw = bytes(blob)
    if len(raw) < len(MAGIC) + 6 + 2 + GCM_TAG_BYTES:
        raise BackupError("backup file is truncated")
    if raw[: len(MAGIC)] != MAGIC:
        raise BackupError("not a YUKI wallet backup (bad magic)")
    reader = canonical.Reader(raw[len(MAGIC) :])
    version = reader.u16(field="format version")
    if version != FORMAT_VERSION:
        raise BackupError(f"unsupported backup format version: {version}")
    header_len = reader.u32(field="header length")
    if header_len > 64 * 1024:
        raise BackupError("backup header is implausibly large")
    header_bytes = reader.take(header_len, field="header")
    ciphertext = reader.take(reader.remaining, field="ciphertext")
    if len(ciphertext) < GCM_TAG_BYTES:
        raise BackupError("ciphertext is shorter than a GCM tag")
    import json

    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BackupError(f"backup header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise BackupError("backup header must be an object")
    # Reject non-canonical headers: they are authenticated, but canonical form
    # is part of the format contract and keeps diffs/versioning sane.
    if canonical.canonical_json(header) != header_bytes:
        raise BackupError("backup header is not canonically encoded")
    aad = canonical.tagged(canonical.DOMAIN_BACKUP_AAD, header_bytes)
    return header, ciphertext, aad


def decrypt_backup(blob: bytes, password: str | bytes) -> bytes:
    header, ciphertext, aad = _split(blob)
    params = Argon2Params.from_json(header.get("kdf", {}))
    cipher = header.get("cipher", {})
    if cipher.get("name") != "aes-256-gcm":
        raise BackupError(f"unsupported cipher: {cipher.get('name')!r}")
    try:
        salt = bytes.fromhex(header["salt"])
        nonce = bytes.fromhex(cipher["nonce"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BackupError(f"invalid salt/nonce in backup header: {exc}") from exc
    canonical.fixed(salt, SALT_BYTES, field="salt")
    canonical.fixed(nonce, GCM_NONCE_BYTES, field="nonce")

    key = derive_key(password, salt, params)
    try:
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, aad)
    except InvalidTag as exc:
        raise BackupError(
            "wrong password, or the backup has been modified"
        ) from exc
    if len(plaintext) != MASTER_SEED_BYTES:
        raise BackupError(
            f"decrypted seed has unexpected length {len(plaintext)}"
        )
    return plaintext


def write_backup(path: str | os.PathLike, blob: bytes) -> None:
    """Write atomically: a crash cannot leave a half-written backup."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_backup(path: str | os.PathLike) -> bytes:
    return Path(path).read_bytes()
