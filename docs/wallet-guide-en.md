# Yuki Wallet Guide (English)

> Applies to: testnet · unit tYUKI (no value)  
> [中文版 / Chinese edition](wallet-guide-zh.md)

---

## Concepts at a glance

| Artefact | Purpose |
|---|---|
| `*.yukibak` | encrypted keystore holding the master seed |
| `wallet-state.json` | local account-state cache (balance / nonce / key version) |
| recovery code | Crockford-Base32 encoding of the plaintext master seed; losing it means losing the wallet |

**Whoever holds the recovery code holds the funds.** Write it on paper. Do not screenshot it or store it in a cloud note.

Address format: `yki1` + 64 lowercase hex characters (68 characters total).

---

## Install

```bash
git clone https://github.com/Kelia-su/yuki-ai-network.git
cd yuki-ai-network
pip install -e .
```

---

## Quick start

### 1. Create a wallet

```bash
python -m yuki wallet create \
  --keystore my-wallet.yukibak \
  --name alice
```

After the password prompt, sample output:

```
account      alice
address      dac726200ae94b5ca4...
keystore     my-wallet.yukibak
state        wallet-state.json
recovery code (write it down; it is not stored in plaintext anywhere):
  ABCD-EFGH-1234-5678-...
```

**Write the recovery code down immediately.** It is shown once; the keystore file contains no plaintext copy.

---

### 2. Show address and balance

```bash
python -m yuki wallet info \
  --keystore my-wallet.yukibak
```

Output:

```
account      alice
address      yki1dac726200ae94b5ca4...
key version  1
nonce        0
balance      9.400000000000 tYUKI
```

---

### 3. Send a transfer

```bash
python -m yuki wallet send \
  --keystore my-wallet.yukibak \
  --to yki1f741e90670b5ba14032e0ed97... \
  --amount 1
```

- `--fee` defaults to `0.000001` (the on-chain minimum); normally leave it alone.
- `--to` accepts either a `yki1...` prefixed address or bare 64-hex.
- `send` applies the transfer against the local state file; broadcasting to the chain uses the offline flow below.

---

### 4. Restore from the recovery code

```bash
python -m yuki wallet restore \
  --keystore recovered.yukibak \
  --name alice
```

The recovery code is read via a hidden `getpass` prompt — it never appears in shell history.

---

## Offline signing + broadcast (cold-wallet flow)

For keeping keys on an air-gapped machine:

**Step 1: sign offline**

```bash
python -m yuki wallet sign \
  --keystore my-wallet.yukibak \
  --to yki1f741e90670b5ba14... \
  --amount 1 \
  --out tx.json
```

`tx.json` carries the fully signed transaction and no private-key material.

**Step 2: broadcast from an online machine**

```bash
python -m yuki wallet submit --tx tx.json
```

---

## Key rotation

Rotate to a new key pair while the account address stays stable:

```bash
python -m yuki wallet rotate \
  --keystore my-wallet.yukibak
```

After rotation, signatures from the old key version are rejected. To delay activation (e.g. 1000 blocks ahead):

```bash
python -m yuki wallet rotate \
  --keystore my-wallet.yukibak \
  --activation-delay 1000
```

---

## Transaction history

```bash
# last 20 records
python -m yuki wallet history --limit 20

# verify the hash chain is intact
python -m yuki wallet history --verify
```

---

## Broadcasting via the node RPC

`wallet send` updates the local state file only. To push a transaction onto the chain, sign offline and submit through the node API:

```bash
# 1. produce a signed transaction file
python -m yuki wallet sign \
  --keystore my-wallet.yukibak \
  --to yki1<recipient> \
  --amount 1 \
  --out tx.json

# 2. submit through the node (needs node URL and LAN token)
curl -X POST https://yukiainetwork.com/yuki-api/transfer \
  -H "Content-Type: application/json" \
  -H "X-Yuki-Lan-Token: <token>" \
  -d @tx.json
```

The public testnet RPC exposes read-only endpoints (`/health`, `/block`, `/account`); write endpoints require a LAN token issued by the operator.

---

## FAQ

**Q: Forgot the keystore password?**  
Restore a fresh keystore from the recovery code with a new password. The password only protects the local file; on-chain assets are unaffected.

**Q: Keystore file corrupted or deleted?**  
Rebuild it with `wallet restore` as long as you still have the recovery code. Without the code there is no recovery path.

**Q: Local state out of sync with the chain?**  
Delete `wallet-state.json`, fetch the current on-chain state via `/account/<address>`, and rebuild the local file from that.

**Q: Does testnet tYUKI have value?**  
No. Testnet assets will not map to mainnet; they exist for protocol testing only.
