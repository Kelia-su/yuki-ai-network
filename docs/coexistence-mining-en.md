# Running a Yuki validator alongside PoW miners: measured results

Audience: GPU miners already running bzminer, xmrig, or similar software
who are considering joining the Yuki testnet validator set.

Date of measurement: 2026-12-18 (testnet commit `777159c`, soak test day 0).

## Setup

Two validator nodes in the three-validator testnet quorum run on machines
that mine at full load at the same time:

| Machine | OS | Mining load | Yuki role |
| --- | --- | --- | --- |
| 154 | Debian 13, 72 cores, RTX 5060 8 GB | bzminer (PRL) at 100% GPU + xmrig (XMR) pinned CPU | validator |
| 101 | Windows, 32 cores, RTX 5060 8 GB | bzminer (PRL) at 100% GPU + xmrig (XMR) | validator |

The third validator runs on the coordinator VPS (no local mining).

## Measured resource usage

Captured with `ps`, `nvidia-smi` and Task Manager while both miners were
running at full load:

| Process | GPU util | VRAM | CPU | RAM |
| --- | --- | --- | --- | --- |
| bzminer (PRL) | 100% | 2.3–2.7 GB / 8 GB | <1% | ~640 MB |
| xmrig (XMR) | — | — | ~100% of allocated cores | ~3 GB |
| Yuki validator | **0%** | **0 MB** | **1.5–2%** | 56–68 MB |

The validator process (`yuki.node_cli serve`) does not initialize CUDA and
never allocates GPU memory. Its steady-state work is one hybrid signature
(Ed25519 + ML-DSA-44) plus one SQLite row write every 30 seconds, and one
HTTP poll per second to the coordinator.

## Observed over several hours

- No measurable hashrate drop on either miner.
- No port conflicts: miners use stratum TCP outbound; the validator polls
  the coordinator on TCP 38080 and listens locally on 38026.
- Validator survived process restarts and machine reboots via systemd
  (Linux) and Task Scheduler (Windows), with the quorum recovering to
  votes=3 within one round.
- Network traffic: a few KB per 30 s round; negligible.

## Why the two roles do not interfere

Yuki separates consensus from compute. A validator signs block proposals
(CPU-only, seconds of work per round). A miner optionally runs AI training
segments on the GPU when the owner offers idle time. The validator role
shares no resource with PoW mining beyond a small amount of CPU and RAM.

## What a prospective validator needs

- Python 3.10–3.13 and the repo's requirements (CPU-only dependencies).
- About 100 MB of disk for the node database.
- Outbound TCP to the coordinator port (38080 on the testnet).
- One minute for `node_cli init`; the node then runs as a background service
  that auto-restarts.

The optional GPU miner role is a separate profile and is not covered here.

## Reproducing the measurement

1. Start your miner as usual and confirm full GPU load with `nvidia-smi`.
2. Deploy the validator per `docs/genesis-config.md` and join the validator
   set.
3. While mining, sample `ps -o pcpu,pmem,rss -p $(pgrep -f node_cli)` (or
   Task Manager on Windows) and compare GPU process lists before/after.

The soak test data behind this document is logged on the coordinator; see
`docs/STATUS.md` for the current baseline.
