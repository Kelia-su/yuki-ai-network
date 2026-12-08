"""BIP-39 mnemonic for the 32-byte master seed (Section 20.7 usability gap).

The wallet already has a checksummed Crockford recovery code; it is compact but hard to
read aloud.  A mnemonic is the transcription format most people expect.  This module
encodes the *master seed itself* as BIP-39 entropy and decodes it back:

    seed (32 bytes) -> 264 bits (256 + 8 checksum) -> 24 words
    words -> entropy -> checksum verified -> seed

It deliberately does **not** implement the BIP-39 PBKDF2 seed derivation: Yuki derives
its keys from this master seed directly (Section 20.6), and adding an extra passphrase
derivation would create a second, incompatible wallet format.

The wordlist is the official English list, vendored with its source SHA-256 in
``bip39_words``; no home-grown list is accepted.
"""
from __future__ import annotations

import hashlib
import unicodedata

from .bip39_words import WORDS

_WORD_TO_INDEX = {word: index for index, word in enumerate(WORDS)}
VALID_ENTROPY_BYTES = (16, 20, 24, 28, 32)


class MnemonicError(ValueError):
    """The phrase is not a valid BIP-39 mnemonic."""


def entropy_to_phrase(entropy: bytes) -> str:
    """Encode entropy (16/20/24/28/32 bytes) as a BIP-39 English mnemonic."""
    if not isinstance(entropy, (bytes, bytearray)):
        raise MnemonicError("entropy must be bytes")
    raw = bytes(entropy)
    if len(raw) not in VALID_ENTROPY_BYTES:
        raise MnemonicError(
            f"entropy must be one of {VALID_ENTROPY_BYTES} bytes, got {len(raw)}")
    checksum_bits = len(raw) * 8 // 32
    checksum = hashlib.sha256(raw).digest()[0] >> (8 - checksum_bits)
    value = (int.from_bytes(raw, "big") << checksum_bits) | checksum
    total_bits = len(raw) * 8 + checksum_bits
    words = []
    for index in range(total_bits // 11 - 1, -1, -1):
        words.append(WORDS[(value >> (index * 11)) & 0x7FF])
    return " ".join(words)


def phrase_to_entropy(phrase: str) -> bytes:
    """Decode a BIP-39 English mnemonic, verifying length and checksum."""
    if not isinstance(phrase, str):
        raise MnemonicError("phrase must be a string")
    normalized = unicodedata.normalize("NFKD", phrase)
    words = normalized.split()
    if len(words) not in (12, 15, 18, 21, 24):
        raise MnemonicError(f"phrase must have 12/15/18/21/24 words, got {len(words)}")
    value = 0
    for word in words:
        index = _WORD_TO_INDEX.get(word)
        if index is None:
            raise MnemonicError(f"unknown word in phrase: {word!r}")
        value = (value << 11) | index
    total_bits = len(words) * 11
    entropy_bits = total_bits * 32 // 33
    checksum_bits = total_bits - entropy_bits
    checksum = value & ((1 << checksum_bits) - 1)
    entropy_int = value >> checksum_bits
    entropy = entropy_int.to_bytes(entropy_bits // 8, "big")
    expected = hashlib.sha256(entropy).digest()[0] >> (8 - checksum_bits)
    if checksum != expected:
        raise MnemonicError("mnemonic checksum does not match; check the words and order")
    return entropy


def seed_to_phrase(seed: bytes) -> str:
    """Encode a wallet master seed (32 bytes) as 24 words."""
    if len(seed) != 32:
        raise MnemonicError(f"master seed must be 32 bytes, got {len(seed)}")
    return entropy_to_phrase(seed)


def phrase_to_seed(phrase: str) -> bytes:
    """Decode a 24-word mnemonic back into a wallet master seed."""
    entropy = phrase_to_entropy(phrase)
    if len(entropy) != 32:
        raise MnemonicError(
            f"this mnemonic encodes {len(entropy)} bytes, not a 32-byte master seed")
    return entropy
