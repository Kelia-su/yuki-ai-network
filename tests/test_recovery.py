"""Wallet recovery codes and keystore files (Section 20.7)."""

from __future__ import annotations

import os

import pytest

from yuki.crypto import Argon2Params, BackupError, Wallet
from yuki.recovery import (
    RecoveryError,
    describe_keystore,
    keystore_path,
    open_keystore,
    parse_recovery_code,
    recovery_code,
    save_keystore,
)

PARAMS = Argon2Params.test_profile()


def test_recovery_code_roundtrip():
    seed = os.urandom(32)
    code = recovery_code(seed)
    assert parse_recovery_code(code) == seed
    # Formatting differences must not matter for a human retyping the code.
    assert parse_recovery_code(code.lower().replace("-", " ")) == seed


def test_recovery_code_is_grouped_and_readable():
    code = recovery_code(b"\x00" * 32)
    blocks = code.split("-")
    assert blocks[-1].__len__() == 4  # checksum block
    assert all(len(block) == 4 for block in blocks[:-1])
    assert not set(code.upper()) & set("ILOU")


def test_recovery_code_detects_a_typo():
    code = recovery_code(os.urandom(32))
    chars = list(code)
    index = 0
    replacement = "0" if chars[index] != "0" else "1"
    chars[index] = replacement
    with pytest.raises(RecoveryError):
        parse_recovery_code("".join(chars))


def test_recovery_code_rejects_wrong_length_and_charset():
    with pytest.raises(RecoveryError):
        parse_recovery_code("ABC")
    with pytest.raises(RecoveryError):
        parse_recovery_code("I" * 56)


def test_recovery_code_requires_32_byte_seed():
    with pytest.raises(RecoveryError):
        recovery_code(b"\x00" * 31)


def test_keystore_save_and_open(tmp_path):
    seed = os.urandom(32)
    path = tmp_path / "alice.yuki-keystore"
    wallet = save_keystore(path, seed, "correct horse", account="alice", params=PARAMS)
    assert wallet.address(1) == Wallet(seed, account="alice").address(1)

    restored = open_keystore(path, "correct horse")
    assert restored.address(1) == wallet.address(1)
    assert restored.account == "alice"


def test_keystore_rejects_wrong_password(tmp_path):
    path = tmp_path / "bob.yuki-keystore"
    save_keystore(path, os.urandom(32), "right", account="bob", params=PARAMS)
    with pytest.raises(BackupError):
        open_keystore(path, "wrong")


def test_keystore_metadata_is_readable_without_password(tmp_path):
    path = tmp_path / "carol.yuki-keystore"
    save_keystore(path, os.urandom(32), "pw", account="carol", params=PARAMS)
    info = describe_keystore(path)
    assert info["account"] == "carol"
    assert info["kdf"] == "argon2id"
    assert info["cipher"] == "aes-256-gcm"


def test_keystore_path_sanitises_account_names():
    assert keystore_path("/tmp", "alice/../bob").name == "alice_.._bob.yuki-keystore"


def test_seed_recovers_the_same_addresses_after_restore(tmp_path):
    seed = os.urandom(32)
    original = Wallet(seed, account="dave")
    path = tmp_path / "dave.yuki-keystore"
    save_keystore(path, seed, "pw", account="dave", params=PARAMS)
    recovered = open_keystore(path, "pw")
    assert [recovered.address(v) for v in (1, 2, 3)] == [original.address(v) for v in (1, 2, 3)]
