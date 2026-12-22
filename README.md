# Yuki AI Network

[![CI](https://github.com/Kelia-su/yuki-ai-network/actions/workflows/tests.yml/badge.svg)](https://github.com/Kelia-su/yuki-ai-network/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/Kelia-su/yuki-ai-network)](https://github.com/Kelia-su/yuki-ai-network/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Centralized research testnet for distributed AI training. Workers contribute
CUDA GPU compute to train language model segments; signed results are audited by
independent replay and settled on a chain-structured testnet ledger. Blocks are
proposed by the coordinator and co-signed by a 3-of-3 validator set; there is
no public P2P consensus network. Rewards are paid in test YUKI (tYUKI), which
exists only for testnet accounting and carries no value.

**Testnet live** · [yukiainetwork.com](https://yukiainetwork.com) ·
[Explorer](https://yukiainetwork.com/explorer.html) ·
[Whitepaper v0.9](docs/whitepaper-v0.9-en.md) ·
[FAQ](docs/faq-en.md)

---

## Testnet Access

| What | How |
|---|---|
| **Dashboard / Explorer** | [yukiainetwork.com](https://yukiainetwork.com) — public, no account needed |
| **Read-only API** | `https://yukiainetwork.com/yuki-api/health` (GET, open) |
| **Mining access** | Open a public GitHub Issue titled **"Testnet access request"** with your GPU model and a contact handle you are comfortable publishing. Confirm your public wallet address in private. The operator must send the coordinator URL and LAN token only through a verified private channel, never in an Issue or comment. |
| **Questions / bugs** | [GitHub Issues](https://github.com/Kelia-su/yuki-ai-network/issues) |

> Mining write endpoints require an operator-issued LAN token.
> Never post tokens, passwords, private keys or wallet backups in issues or comments.
> Public open onboarding is planned for the next testnet phase (see [FAQ §15](docs/faq-en.md)).

---

## Quick Start (Worker / Miner)

**1. Install**
```bash
pip install https://github.com/Kelia-su/yuki-ai-network/releases/download/v0.2.0/yuki_prototype-0.2.0-py3-none-any.whl
```

**Training requires PyTorch 2.2 or later.** Install one [PyTorch build](https://pytorch.org/get-started/locally/)
compatible with your Python version, GPU and driver. Settlement requires CUDA by default.
CPU builds are for local tests and authorized drills only. Example for CUDA 12.8:

```bash
pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cu128
```

**2. Create wallet**
```bash
# Windows (cmd.exe)
set YUKI_WALLET_PASSWORD=your_strong_password
yuki-wallet --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD

# Linux / macOS
export YUKI_WALLET_PASSWORD=your_strong_password
yuki-wallet --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
```
Save the printed address — you will need it when you request testnet access via a GitHub Issue (see [Testnet Access](#testnet-access) above).

See [docs/wallet-guide-en.md](docs/wallet-guide-en.md) for the full wallet
reference (send / sign / rotate / cold-wallet flow).

**3. Start mining**
Use a local absolute path. In PowerShell, set `$env:YUKI_WALLET_PASSWORD` privately and run the command on one line without the Bash continuation characters.

```bash
yuki-miner \
  --url http://COORDINATOR_IP:PORT \
  --wallet wallet.yukibak \
  --password-env YUKI_WALLET_PASSWORD \
  --workdir "$PWD/work" \
  --allow-lan \
  --lan-token-file lan_token.txt
```

| Flag | Description |
|---|---|
| `--url` | Coordinator HTTP URL (loopback or RFC1918 IP) |
| `--wallet` | Path to `.yukibak` encrypted wallet file |
| `--password-env` | Env var holding the wallet password |
| `--workdir` | Absolute local directory for durable job state and receipts |
| `--allow-lan` | Required when coordinator is on a LAN IP |
| `--lan-token-file` | LAN token file provided by the coordinator operator |
| `--threads` | CPU threads for training (default 1) |
| `--max-jobs` | Stop after N accepted jobs |
| `--dry-run` | Validate config and wallet without connecting |

```bash
yuki-miner --help   # full option list
```

---

## Hardware Requirements

| | Minimum | Recommended |
|---|---|---|
| CPU | 2+ cores | 4+ cores |
| RAM | 4 GB | 8 GB |
| GPU | NVIDIA CUDA for settlement | NVIDIA CUDA 12.1+, 8 GB+ VRAM |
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
| `argon2-cffi` missing | `pip install argon2-cffi` (included automatically in 0.2.0+) |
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
pip install https://github.com/Kelia-su/yuki-ai-network/releases/download/v0.2.0/yuki_prototype-0.2.0-py3-none-any.whl

# 训练必需：以下是 CUDA 12.8 示例，按环境只安装一种 PyTorch 构建。
pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cu128
```

wheel 自动安装钱包与基础命令行依赖。训练另需[安装匹配 Python、显卡和驱动的 PyTorch](https://pytorch.org/get-started/locally/)。默认只有 CUDA 训练任务可参与结算，CPU 仅用于本地测试和授权演练。

**创建钱包**
```bash
# Windows (cmd.exe)
set YUKI_WALLET_PASSWORD=你的钱包密码
yuki-wallet --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD

# Linux / macOS
export YUKI_WALLET_PASSWORD=你的钱包密码
yuki-wallet --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
```

**申请接入**：在 GitHub 创建标题为 `Testnet access request` 的公开 Issue，仅提供显卡型号和愿意公开的联系账号。钱包公开地址请私下核对。运营方只能通过已核实的私密渠道发送协调器地址和 LAN Token。严禁在 Issue 或评论中发布令牌、密码、私钥或钱包备份。

**启动挖矿**：工作目录必须是本地绝对路径。PowerShell 请私下设置 `$env:YUKI_WALLET_PASSWORD`，去掉 Bash 的续行反斜杠并以单行运行。
```bash
yuki-miner \
  --url http://COORDINATOR_IP:PORT \
  --wallet wallet.yukibak \
  --password-env YUKI_WALLET_PASSWORD \
  --workdir "$PWD/work" \
  --allow-lan \
  --lan-token-file lan_token.txt
```

钱包完整指南：[docs/wallet-guide-zh.md](docs/wallet-guide-zh.md)
常见问题：[docs/faq-zh.md](docs/faq-zh.md)
