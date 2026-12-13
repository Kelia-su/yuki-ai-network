# Yuki tYuki Testnet — Miner Package v0.8

Distributed AI training miner for the Yuki testnet. Workers train fixed
text segments and submit cryptographically signed results to a coordinator.

---

## Quick Start

**Step 1 — Install dependencies**
```
pip install -r requirements.txt
```
For GPU training (optional):
```
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**Step 2 — Create wallet**
```
# Windows
set YUKI_WALLET_PASSWORD=your_strong_password
python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD

# Linux / macOS
export YUKI_WALLET_PASSWORD=your_strong_password
python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
```
Save the printed address — you'll need it to register.

**Step 3 — Set password env var** (each session)
```
# Windows
set YUKI_WALLET_PASSWORD=your_strong_password

# Linux / macOS
export YUKI_WALLET_PASSWORD=your_strong_password
```

**Step 4 — Register wallet with coordinator**

The coordinator operator will give you a registration URL and a `lan_token.txt`
file. Send them your wallet address printed in Step 2.

**Step 5 — Start mining**
```
python scripts/start_miner.py \
  --url http://COORDINATOR_IP:PORT \
  --wallet wallet.yukibak \
  --password-env YUKI_WALLET_PASSWORD \
  --workdir ./work \
  --allow-lan \
  --lan-token-file lan_token.txt
```

---

## Key Flags

| Flag | Description |
|---|---|
| `--url` | Coordinator HTTP URL (loopback or RFC1918 IP) |
| `--wallet` | Path to your `.yukibak` encrypted wallet file |
| `--password-env` | Name of env var holding the wallet password |
| `--workdir` | Directory for durable job state and receipts |
| `--threads` | CPU threads for training (default 1) |
| `--allow-lan` | Required when coordinator is on a LAN IP |
| `--lan-token-file` | Path to LAN token file from coordinator operator |
| `--cafile` | Trust a self-signed certificate for HTTPS coordinator |
| `--max-jobs` | Stop after N accepted jobs (useful for testing) |
| `--dry-run` | Validate config and wallet without connecting |

For the full option list:
```
python scripts/start_miner.py --help
```

---

## Hardware Requirements

**Minimum (CPU-only):**
- Any modern CPU with 2+ cores
- 2 GB RAM
- Python 3.11+

**GPU (recommended):**
- CUDA-capable NVIDIA GPU, 4 GB+ VRAM
- 8 GB+ VRAM for 511M-parameter model assignments
- CUDA 12.1+ drivers

**Network:**
- Stable connection to coordinator
- ~10 MB upload per submitted segment

---

## Low-VRAM Tip (8 GB GPU Cards)

For 8 GB GPUs, the coordinator may assign configurations using gradient
checkpointing (GC) and automatic mixed precision (AMP) to stay within VRAM
limits. These are set in the assignment config — you don't need to configure
them manually. See `docs/low_vram_pouw.md` for the feasibility report
confirming 511M parameters (d1536/L18/h24) fits in 7.9 GB with GC+AMP.

---

## Security Notes

- **Wallet backup is Argon2id-encrypted.** Keep `wallet.yukibak` and your
  password safe. There is no account recovery mechanism.
- **Never share your wallet file or password** with the coordinator operator
  or anyone else.
- **Coordinator address must be RFC1918 or loopback** (e.g. `192.168.x.x`
  or `127.0.0.1`). Public IPs are rejected unless you explicitly configure
  TLS with `--cafile`.
- **LAN token** is required when `--allow-lan` is set. The coordinator
  operator provides this token file.

---

## Testnet Disclaimer

**tYuki tokens have no monetary value.** This is an experimental testnet.
Balances may reset without notice. No production asset issuance is active.
See `docs/launch-kit-zh.md` for the full scope and status.

---

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `BackendMismatch` error | Your GPU/CPU backend differs from coordinator's; wait for `pending_review` promotion |
| `DispatchConflict: reveal window` | Submit too fast after committing; wait 2+ blocks |
| `argon2-cffi` missing | Run `pip install argon2-cffi` |
| Zero jobs returned | No assignments available; miner polls and retries automatically |

---

## Directory Layout

```
yuki-miner-v0.8/
  README.md              — this file
  requirements.txt       — Python dependencies
  src/yuki/              — package source
  scripts/
    start_miner.py       — miner launcher
    init_wallet.py       — wallet creation helper
  docs/
    operator-runbook.md  — coordinator operation guide
    launch-kit-zh.md     — project overview (Chinese)
    low_vram_pouw.md     — 8GB GPU feasibility report
```
