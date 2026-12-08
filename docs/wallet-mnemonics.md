# Wallet recovery: code and mnemonic

A Yuki wallet is a 32-byte master seed. The seed is never stored in plaintext; the
keystore encrypts it with Argon2id and AES-256-GCM, and a password is required to open
it. Two printable formats encode that same seed for backup:

| Format | Looks like | Length | Where |
| --- | --- | --- | --- |
| Recovery code | `XXXXX-XXXXX-…-CHECK` (Crockford base32) | 56 characters | `yuki.recovery` |
| BIP-39 mnemonic | 24 English words | 24 words | `yuki.crypto.bip39` |

Both describe the identical 32 bytes. Losing both means losing the account; knowing
either plus the password restores it. **Neither format is a password**: the keystore
password is still needed to open the restored file, and a new one can be chosen during
restore.

## Why two formats

The recovery code is compact and unambiguous (no `I`, `L`, `O`, `U`), which suits typed
input and scripts. A mnemonic is what most people expect to write on paper and read
aloud. The earlier note in `recovery.py` rejected BIP-39 because a home-grown wordlist
would be a liability; that objection is answered by vendoring the **official English
wordlist** with its source SHA-256 recorded in `crypto/bip39_words.py`
(`2f5eed53a4727b4bf8880d8f3f199efc90e58503646d9ff8eff3a2ed3b24dbda`), not by writing
words ourselves.

## Commands

```
# creation prints both formats once
python -m yuki.cli wallet create --keystore wallet.bin --name alice

# re-print the mnemonic for an existing keystore (password required)
python -m yuki.cli wallet export-mnemonic --keystore wallet.bin

# restore from a file of 24 words (avoid pasting the phrase into a shell)
python -m yuki.cli wallet restore-mnemonic --keystore new.bin --mnemonic-file words.txt

# restore from the compact recovery code
python -m yuki.cli wallet restore --keystore new.bin --code XXXXX-…
```

## What BIP-39 means here, and what it does not

* The master seed **is** the BIP-39 entropy: 256 bits + 8 checksum bits = 24 words.
  Decoding verifies the checksum, so a swapped or mistyped word is rejected.
* This module does **not** apply the BIP-39 PBKDF2 passphrase derivation. Yuki derives
  its Ed25519 and ML-DSA keys from the master seed directly; adding a second derivation
  path would create two incompatible wallet formats.
* A 12/15/18/21-word phrase is a valid BIP-39 mnemonic but not a Yuki wallet seed, and
  is refused explicitly.

## Security notes

* Anyone holding the phrase or code can spend the account. Write it offline, never into
  a chat, issue tracker or shell history.
* The CLI prints the mnemonic to stdout and the warning to stderr, so redirecting stdout
  to a file keeps the phrase out of scrollback but not out of the file — protect it.
* The keystore password is still the encryption key. A weak password defeats both
  formats' protection even though Argon2id is memory-hard.
