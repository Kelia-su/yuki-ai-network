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

---

## Node Operator Guide

This section is for coordinators running a full native node.

### Initialize a node

```bash
export YUKI_NODE_PASSWORD=your_strong_node_password

python -m yuki.node_cli --data-dir /srv/yuki-node init \
  --network yuki-testnet \
  --genesis-utc 2026-01-01T00:00:00+00:00 \
  --auto-block-interval 10 \
  --password-env YUKI_NODE_PASSWORD
```

`--genesis-utc` enables wall-clock mode — settlement days advance automatically from real time. Omit it for manual test-clock mode.

### Serve the node

```bash
python -m yuki.node_cli --data-dir /srv/yuki-node serve \
  --text-dispatch \
  --allow-lan \
  --lan-token-file lan_token.txt \
  --password-env YUKI_NODE_PASSWORD
```

### Admin operations

Use `scripts/testnet_admin.py` for day-to-day node management:

```bash
python scripts/testnet_admin.py status
python scripts/testnet_admin.py produce-blocks --count 1
python scripts/testnet_admin.py seal-window --day 3 --window-id tyuki-window-4
python scripts/testnet_admin.py resolve-disputes --day 3
```

Credentials and node paths are read from environment variables — see `scripts/README.md` for the full reference.

### Block Explorer

Live block and account data: **[https://yuki.topofcloud.top/explorer.html](https://yuki.topofcloud.top/explorer.html)**

Dashboard: **[https://yuki.topofcloud.top/](https://yuki.topofcloud.top/)**

---

## 节点运营指南（中文）

本节适用于运营完整 native 节点的协调者。

### 初始化节点

```bash
export YUKI_NODE_PASSWORD=你的节点密码

python -m yuki.node_cli --data-dir /srv/yuki-node init \
  --network yuki-testnet \
  --genesis-utc 2026-01-01T00:00:00+00:00 \
  --auto-block-interval 10 \
  --password-env YUKI_NODE_PASSWORD
```

`--genesis-utc` 启用真实时钟模式，结算日随系统时间自动推进。省略则使用手动测试时钟。

### 启动节点服务

```bash
python -m yuki.node_cli --data-dir /srv/yuki-node serve \
  --text-dispatch \
  --allow-lan \
  --lan-token-file lan_token.txt \
  --password-env YUKI_NODE_PASSWORD
```

### 日常管理

使用 `scripts/testnet_admin.py` 进行节点日常操作：

```bash
python scripts/testnet_admin.py status
python scripts/testnet_admin.py produce-blocks --count 1
python scripts/testnet_admin.py seal-window --day 3 --window-id tyuki-window-4
python scripts/testnet_admin.py resolve-disputes --day 3
```

凭据和节点路径均通过环境变量读取，详见 `scripts/README.md`。

### 区块浏览器

实时区块与账户查询：**[https://yuki.topofcloud.top/explorer.html](https://yuki.topofcloud.top/explorer.html)**

监控台：**[https://yuki.topofcloud.top/](https://yuki.topofcloud.top/)**

---

## 矿工快速上手（中文）

**第一步 — 安装依赖**
```bash
pip install -r requirements.txt
# GPU 训练（可选）
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**第二步 — 创建钱包**
```bash
# Windows
set YUKI_WALLET_PASSWORD=你的钱包密码
python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD

# Linux / macOS
export YUKI_WALLET_PASSWORD=你的钱包密码
python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
```
保存打印的地址，注册时需要用到。

**第三步 — 启动挖矿**
```bash
python scripts/start_miner.py \
  --url http://COORDINATOR_IP:PORT \
  --wallet wallet.yukibak \
  --password-env YUKI_WALLET_PASSWORD \
  --workdir ./work \
  --allow-lan \
  --lan-token-file lan_token.txt
```

更多参数说明请运行 `python scripts/start_miner.py --help`。

钱包文件和密码请妥善保管，丢失后无法找回。
