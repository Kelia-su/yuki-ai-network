# Yuki AI Network

Centralized research testnet for distributed AI training. Workers contribute
GPU/CPU compute to train language model segments; signed results are audited by
independent replay and settled on a chain-structured testnet ledger. Blocks are
proposed by the coordinator and co-signed by a 3-of-3 validator set; there is
no public P2P consensus network. Rewards are paid in test YUKI (tYUKI), which
exists only for testnet accounting and carries no value.

**Testnet live** · [yukiainetwork.com](https://yukiainetwork.com) ·
[Explorer](https://yukiainetwork.com/explorer.html) ·
[Whitepaper v0.9](docs/whitepaper-v0.9-en.md) ·
[FAQ](docs/faq-en.md)

---

## Quick Start (Worker / Miner)

**1. Install**
```bash
pip install -r requirements.txt
# Optional: GPU training (CUDA 12.1+)
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**2. Create wallet**
```bash
# Windows
set YUKI_WALLET_PASSWORD=your_strong_password
python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD

# Linux / macOS
export YUKI_WALLET_PASSWORD=your_strong_password
python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
```
Save the printed address — you need it to register with the coordinator.

See [docs/wallet-guide-en.md](docs/wallet-guide-en.md) for the full wallet
reference (send / sign / rotate / cold-wallet flow).

**3. Start mining**
```bash
python scripts/start_miner.py \
  --url http://COORDINATOR_IP:PORT \
  --wallet wallet.yukibak \
  --password-env YUKI_WALLET_PASSWORD \
  --workdir ./work \
  --allow-lan \
  --lan-token-file lan_token.txt
```

| Flag | Description |
|---|---|
| `--url` | Coordinator HTTP URL (loopback or RFC1918 IP) |
| `--wallet` | Path to `.yukibak` encrypted wallet file |
| `--password-env` | Env var holding the wallet password |
| `--workdir` | Durable job state and receipts directory |
| `--allow-lan` | Required when coordinator is on a LAN IP |
| `--lan-token-file` | LAN token file provided by the coordinator operator |
| `--threads` | CPU threads for training (default 1) |
| `--max-jobs` | Stop after N accepted jobs |
| `--dry-run` | Validate config and wallet without connecting |

```bash
python scripts/start_miner.py --help   # full option list
```

---

## Hardware Requirements

| | Minimum | Recommended |
|---|---|---|
| CPU | 2+ cores | 4+ cores |
| RAM | 4 GB | 8 GB |
| GPU | — | NVIDIA CUDA 12.1+, 8 GB+ VRAM |
| Python | 3.11+ | 3.13 |

For 8 GB GPUs the coordinator assigns gradient-checkpointing + AMP configs
automatically — no manual tuning needed. See
[docs/low_vram_pouw.md](docs/low_vram_pouw.md) for the feasibility report.

---

## Security Notes

- Wallet files are **Argon2id-encrypted**. Keep `wallet.yukibak` and your
  password safe — there is no account recovery.
- Never share your wallet file or password with anyone.
- Coordinator URLs must be RFC1918 or loopback. Public IPs require TLS
  (`--cafile`).

---

## Node Operator Guide

### Initialise a node

```bash
export YUKI_NODE_PASSWORD=your_node_password

python -m yuki.node_cli --data-dir /srv/yuki-node init \
  --network yuki-testnet \
  --genesis-utc 2026-01-01T00:00:00+00:00 \
  --auto-block-interval 10 \
  --password-env YUKI_NODE_PASSWORD
```

`--genesis-utc` activates wall-clock mode — settlement days advance with real
time. Omit it for manual test-clock mode.

### Serve the node

```bash
python -m yuki.node_cli --data-dir /srv/yuki-node serve \
  --text-dispatch \
  --allow-lan \
  --lan-token-file lan_token.txt \
  --password-env YUKI_NODE_PASSWORD
```

### Admin operations

```bash
python scripts/testnet_admin.py status
python scripts/testnet_admin.py produce-blocks --count 1
python scripts/testnet_admin.py seal-window --day 3 --window-id tyuki-window-4
python scripts/testnet_admin.py resolve-disputes --day 3
```

See [docs/operator-runbook.md](docs/operator-runbook.md) for the full
runbook.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `BackendMismatch` | GPU/CPU backend differs from coordinator; wait for `pending_review` promotion |
| `DispatchConflict: reveal window` | Submitted too fast after commit; wait 2+ blocks |
| `FeeTooLow` | Use `--fee 0.000001` on `wallet_cli.py send` |
| `argon2-cffi` missing | `pip install argon2-cffi` |
| Zero jobs returned | No assignments available; miner polls and retries automatically |

---

## Repository Layout

```
src/yuki/           — package source
scripts/            — operational scripts (miner, wallet, deploy, monitor)
tests/              — pytest suite
docs/               — technical documentation and whitepapers
site/               — yukiainetwork.com static site
```

---

## Testnet Disclaimer

**tYuki tokens carry no monetary value.** This is an experimental testnet.
Balances may reset without notice. No production asset issuance is active.

---

## 中文快速上手

**安装**
```bash
pip install -r requirements.txt
# GPU 训练（可选）
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**创建钱包**
```bash
# Windows
set YUKI_WALLET_PASSWORD=你的钱包密码
python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD

# Linux / macOS
export YUKI_WALLET_PASSWORD=你的钱包密码
python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
```

**启动挖矿**
```bash
python scripts/start_miner.py \
  --url http://COORDINATOR_IP:PORT \
  --wallet wallet.yukibak \
  --password-env YUKI_WALLET_PASSWORD \
  --workdir ./work \
  --allow-lan \
  --lan-token-file lan_token.txt
```

钱包完整指南：[docs/wallet-guide-zh.md](docs/wallet-guide-zh.md)
常见问题：[docs/faq-zh.md](docs/faq-zh.md)
