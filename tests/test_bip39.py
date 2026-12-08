"""BIP-39 mnemonic for the wallet master seed."""
from __future__ import annotations

import pytest

from yuki.crypto.bip39 import (
    MnemonicError,
    entropy_to_phrase,
    phrase_to_entropy,
    phrase_to_seed,
    seed_to_phrase,
)

ZERO_256 = (
    "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon "
    "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon "
    "abandon abandon abandon art"
)


def test_official_256_bit_vector():
    assert entropy_to_phrase(bytes(32)) == ZERO_256
    assert phrase_to_entropy(ZERO_256) == bytes(32)


def test_official_128_bit_vector():
    phrase = entropy_to_phrase(bytes(16))
    assert phrase == "abandon " * 11 + "about"
    assert phrase_to_entropy(phrase) == bytes(16)


def test_round_trip_for_arbitrary_seeds():
    for seed in (bytes(range(32)), b"\xff" * 32, bytes(31) + b"\x07"):
        assert phrase_to_seed(seed_to_phrase(seed)) == seed


def test_checksum_mismatch_is_rejected():
    words = ZERO_256.split()
    words[-1] = "abandon"          # still a valid word, wrong checksum
    with pytest.raises(MnemonicError, match="checksum"):
        phrase_to_entropy(" ".join(words))


def test_unknown_word_is_rejected():
    words = ZERO_256.split()
    words[3] = "notaword"
    with pytest.raises(MnemonicError, match="unknown word"):
        phrase_to_entropy(" ".join(words))


def test_wrong_word_count_is_rejected():
    with pytest.raises(MnemonicError, match="12/15/18/21/24"):
        phrase_to_entropy("abandon " * 13)


def test_non_32_byte_mnemonic_is_refused_for_the_wallet():
    with pytest.raises(MnemonicError, match="not a 32-byte master seed"):
        phrase_to_seed(entropy_to_phrase(bytes(16)))


def test_cli_export_and_restore_round_trip(tmp_path):
    from yuki.crypto.backup import Argon2Params
    from yuki.recovery import open_keystore, save_keystore
    from yuki.cli import main

    seed = bytes(range(32))
    keystore = tmp_path / "wallet.bin"
    save_keystore(keystore, seed, "pw-one", account="default",
                  params=Argon2Params.test_profile())
    assert main(["wallet", "export-mnemonic", "--keystore", str(keystore),
                 "--password", "pw-one", "--fast-kdf"]) == 0
    # the command printed the phrase; regenerate it here for the restore file
    phrase_file = tmp_path / "phrase.txt"
    phrase_file.write_text(seed_to_phrase(seed), encoding="utf-8")
    restored = tmp_path / "restored.bin"
    assert main(["wallet", "restore-mnemonic", "--keystore", str(restored),
                 "--mnemonic-file", str(phrase_file), "--password", "pw-two",
                 "--fast-kdf", "--name", "default"]) == 0
    wallet = open_keystore(restored, "pw-two")
    assert wallet.export_master_seed() == seed


def test_restore_accepts_a_utf16_phrase_file(tmp_path):
    """Editors on Windows save UTF-16; the restore command must read it."""
    from yuki.crypto.backup import Argon2Params
    from yuki.recovery import open_keystore, save_keystore
    from yuki.cli import main

    seed = bytes(range(32))
    keystore = tmp_path / "wallet.bin"
    save_keystore(keystore, seed, "pw", account="default",
                  params=Argon2Params.test_profile())
    phrase_file = tmp_path / "phrase-utf16.txt"
    phrase_file.write_text(seed_to_phrase(seed), encoding="utf-16")
    restored = tmp_path / "restored.bin"
    assert main(["wallet", "restore-mnemonic", "--keystore", str(restored),
                 "--mnemonic-file", str(phrase_file), "--password", "pw2",
                 "--fast-kdf"]) == 0
    assert open_keystore(restored, "pw2").export_master_seed() == seed
