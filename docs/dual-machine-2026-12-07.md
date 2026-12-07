# Dual-machine run, 2026-12-07

Two physical hosts over a LAN: 154 runs the coordinator, this machine runs the
miner. Plaintext HTTP with a shared token (X-Yuki-Lan-Token), CPU float64,
manual test clock. This is **not** a public network and not a GPU test.

## Result

| Item | Value |
| --- | --- |
| Verdict | passed |
| Rounds | 44 |
| Mining elapsed | 45.9 minutes |
| Steps per task | 1024 |
| Total weight | 23068672 |
| Coordinator downtime, total | 653 s |
| Downtime, worst round | 21.6 s |
| Worker balance | 392.494162681086 |
| Treasury balance | 3.964587501820 |

Every round was audited and accepted. The coordinator was stopped and restarted
between rounds so the miner had to reconnect; it retried and continued without
operator intervention.

## Shape of a round

1. coordinator stopped, new task registered against the previous checkpoint
2. coordinator started on 192.168.1.154:18472, miner reconnects
3. miner trains 1024 steps, uploads result
4. coordinator replays the segment and audits it
5. window sealed, four blocks produced, reward confirmed
6. next round uses the accepted checkpoint as the new baseline

First round: 54.49 s end to end, pickup lag 16.0 s.
Last round: 45.39 s end to end.

## What this proves and does not prove

Proves: two hosts can run the register -> claim -> train -> submit -> audit ->
settle loop over a LAN with restarts between every round, and the miner
reconnects on its own.

Does not prove: GPU training stability, more than one miner, public network
exposure, or anything about the deployment/inference pool. Those remain open.

## Reproducing

The driver lives outside the repository at
D:\YukiRuntime\dual-2026-12-07\driver\run45.py; it drives 154 over SSH and the
local miner, and writes un45c/summary.json. 154 holds /home/administrator/dual45c
which is listed for removal. The coordinator needs --allow-lan plus a token
file; the miner needs llow_lan: true and the same token.