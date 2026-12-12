"""Hybrid cryptography, wallet derivation and encrypted backups."""

from __future__ import annotations

import os

import pytest

from yuki import canonical
from yuki.crypto import (
    COMBINED_PUBLIC_KEY_BYTES,
    COMBINED_SIGNATURE_BYTES,
    Argon2Params,
    BackupError,
    HybridCryptoError,
    HybridKeyPair,
    HybridSignature,
    Wallet,
    decrypt_backup,
    encrypt_backup,
    inspect_backup,
    verify,
)


def test_published_sizes():
    """Section 20.6: 1,344-byte public keys and 2,484-byte signatures."""
    pair = HybridKeyPair.generate()
    assert len(pair.public_key.to_bytes()) == COMBINED_PUBLIC_KEY_BYTES == 1344
    signature = pair.sign(b"payload", ctx=b"test")
    assert len(signature.to_bytes()) == COMBINED_SIGNATURE_BYTES == 2484


def test_both_signatures_are_required():
    pair = HybridKeyPair.generate()
    message = b"canonical transaction bytes"
    signature = pair.sign(message, ctx=canonical.MLDSA_CTX_TX)
    assert verify(pair.public_key, message, signature, ctx=canonical.MLDSA_CTX_TX)

    # Break Ed25519 only.
    broken_ed = HybridSignature(ed25519=b"\x01" * 64, ml_dsa=signature.ml_dsa)
    assert not verify(
        pair.public_key, message, broken_ed, ctx=canonical.MLDSA_CTX_TX, strict=False
    )
    # Break ML-DSA only.
    broken_ml = HybridSignature(ed25519=signature.ed25519, ml_dsa=b"\x02" * 2420)
    assert not verify(
        pair.public_key, message, broken_ml, ctx=canonical.MLDSA_CTX_TX, strict=False
    )
    with pytest.raises(HybridCryptoError):
        verify(pair.public_key, message, broken_ml, ctx=canonical.MLDSA_CTX_TX)


def test_message_and_context_are_bound():
    pair = HybridKeyPair.generate()
    signature = pair.sign(b"message-a", ctx=canonical.MLDSA_CTX_TX)
    assert not verify(
        pair.public_key, b"message-b", signature, ctx=canonical.MLDSA_CTX_TX, strict=False
    )
    # Same message, different purpose: must be rejected (no cross-domain replay).
    assert not verify(
        pair.public_key, b"message-a", signature, ctx=canonical.MLDSA_CTX_POP, strict=False
    )


def test_wrong_key_is_rejected():
    alice = HybridKeyPair.generate()
    bob = HybridKeyPair.generate()
    signature = alice.sign(b"m", ctx=b"ctx")
    assert not verify(bob.public_key, b"m", signature, ctx=b"ctx", strict=False)


def test_seeded_keypair_is_deterministic():
    first = HybridKeyPair.from_seeds(b"\x01" * 32, b"\x02" * 32)
    second = HybridKeyPair.from_seeds(b"\x01" * 32, b"\x02" * 32)
    assert first.public_key == second.public_key
    assert first.export_seeds() == (b"\x01" * 32, b"\x02" * 32)


def test_random_keypair_has_no_exportable_seeds():
    with pytest.raises(HybridCryptoError):
        HybridKeyPair.generate().export_seeds()


def test_wallet_derivation_is_deterministic_and_label_separated():
    wallet = Wallet.generate(account="alice")
    restored = Wallet(wallet.export_master_seed(), account="alice")
    assert wallet.address(1) == restored.address(1)
    # Different key versions, different addresses.
    assert len({wallet.address(1), wallet.address(2), wallet.address(3)}) == 3
    # Different account labels derive different keys from the same seed.
    other = Wallet(wallet.export_master_seed(), account="bob")
    assert other.address(1) != wallet.address(1)
    assert other.key_pair(1).public_key != wallet.key_pair(1).public_key


def test_account_discovery_finds_the_right_version():
    wallet = Wallet.generate(account="alice")
    target = wallet.address(3)
    assert wallet.discover_key_version(target, max_versions=8) == 3


def test_wallet_rejects_wrong_seed_length():
    with pytest.raises(Exception):
        Wallet(b"\x00" * 31, account="alice")


# --- backups ---------------------------------------------------------------


@pytest.fixture()
def fast_params() -> Argon2Params:
    return Argon2Params.test_profile()


def test_backup_roundtrip(fast_params):
    seed = os.urandom(32)
    blob = encrypt_backup(seed, "passphrase", params=fast_params, account="alice")
    assert decrypt_backup(blob, "passphrase") == seed


def test_backup_rejects_wrong_password(fast_params):
    blob = encrypt_backup(os.urandom(32), "correct", params=fast_params)
    with pytest.raises(BackupError):
        decrypt_backup(blob, "incorrect")


@pytest.mark.parametrize("offset", [0, -1, 20, 60])
def test_backup_rejects_tampering(fast_params, offset):
    blob = bytearray(encrypt_backup(os.urandom(32), "passphrase", params=fast_params))
    blob[offset] ^= 0x01
    with pytest.raises(BackupError):
        decrypt_backup(bytes(blob), "passphrase")


def test_backup_rejects_weakened_kdf_parameters(fast_params):
    """Header is authenticated: flipping Argon2 params must not decrypt."""
    seed = os.urandom(32)
    blob = encrypt_backup(seed, "passphrase", params=fast_params)
    header_json = blob[10 : 10 + int.from_bytes(blob[8:12], "big")]
    assert b'"memory_kib":64' in header_json
    weakened = blob.replace(b'"memory_kib":64', b'"memory_kib":08')
    with pytest.raises(BackupError):
        decrypt_backup(weakened, "passphrase")


def test_backup_header_is_canonical_and_inspectable(fast_params):
    blob = encrypt_backup(os.urandom(32), "passphrase", params=fast_params, account="alice")
    header = inspect_backup(blob)
    assert header["kdf"]["name"] == "argon2id"
    assert header["cipher"]["name"] == "aes-256-gcm"
    assert header["account"] == "alice"


def test_backup_rejects_absurd_parameters():
    with pytest.raises(BackupError):
        Argon2Params(memory_kib=10**9)
    with pytest.raises(BackupError):
        Argon2Params(iterations=10_000)


def test_backup_rejects_garbage():
    with pytest.raises(BackupError):
        decrypt_backup(b"not a backup at all", "passphrase")


def test_mldsa_keygen_internal_seed_stability():
    """Regression guard: ML_DSA_44._keygen_internal must map a fixed seed to a
    stable public key.  If dilithium_py ever changes this behaviour, the wallet
    restore path silently breaks — this test catches that.  (M3 fix)"""
    from yuki.crypto.hybrid import HybridKeyPair
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    # Fixed test seeds — never used for real keys.
    ed_seed = b"\xab" * 32
    ml_seed = b"\xcd" * 32

    pair1 = HybridKeyPair.from_seeds(ed_seed, ml_seed)
    pair2 = HybridKeyPair.from_seeds(ed_seed, ml_seed)

    # Same seeds must always produce identical public keys in the same process.
    assert pair1.public_key.to_bytes() == pair2.public_key.to_bytes(), \
        "from_seeds is not deterministic within the same process"

    pk_bytes = pair1.public_key.to_bytes()
    ed_pub = pk_bytes[:32]
    ml_pub_prefix = pk_bytes[32:48]

    # Ed25519: verify deterministic derivation from seed.
    expected_ed = Ed25519PrivateKey.from_private_bytes(ed_seed).public_key().public_bytes(
        Encoding.Raw, PublicFormat.Raw)
    assert ed_pub == expected_ed, \
        f"Ed25519 public key derivation changed. Got: {ed_pub.hex()}"

    # ML-DSA: hard-code the first 16 bytes of the public key produced by the
    # current dilithium_py build.  If _keygen_internal changes its seed→sk
    # mapping in a future version, this assertion fires, alerting maintainers to
    # review the wallet recovery path before merging the upgrade.
    KNOWN_ML_PUB_PREFIX = bytes.fromhex("b0c358c713b566537a173fc4eb22234a")
    assert ml_pub_prefix == KNOWN_ML_PUB_PREFIX, (
        f"ML-DSA public key prefix changed after a dilithium_py upgrade!\n"
        f"  Expected : {KNOWN_ML_PUB_PREFIX.hex()}\n"
        f"  Got      : {ml_pub_prefix.hex()}\n"
        "Review hybrid.py::from_seeds and the wallet recovery path before merging."
    )
