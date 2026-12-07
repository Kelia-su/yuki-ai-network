# Local real-training acceptance (single host, loopback)

This page records a reproducible **local-only** acceptance run of the normal
command-line path, including one continuous train -> independent audit ->
settlement link. It is not the two-hour soak and it is not a two-machine LAN
test. It uses one host, IPv4 loopback, fresh `D:` data, ephemeral test-only
wallets/passwords and the bundled public-domain corpus
`tests/fixtures/alice_local_acceptance.txt` (Alice in Wonderland, 1865).

## Command

From the repository root, with the project virtual environment:

```powershell
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B scripts\local_training_acceptance.py
```

The harness prints the fresh run directory and writes `acceptance.json` only
after all checks pass. A failure writes `failure.json` and exits non-zero.
`--run-dir D:\...` selects an explicit fresh directory; `--baseline-steps` and
`--assignment-steps` control the tiny model workload.

## What it actually runs

All actions are subprocesses through the normal module CLIs:

1. `python -m yuki.text_lm train` creates a baseline checkpoint and a report
   with train/validation/test loss.
2. `python -m yuki.text_dispatch init-wallet` creates encrypted test worker and
   treasury wallets.
3. `python -m yuki.node_cli init` creates a fresh `yuki-testnet` SQLite node with
   the test treasury account and a window cap of 10.
4. `python -m yuki.node_cli serve` accepts both signed wallet registrations over
   loopback.
5. `python -m yuki.text_dispatch make-task` fixes a descriptor at the baseline
   step; `python -m yuki.node_cli register-text-task` registers it while the
   server is stopped.
6. `python -m yuki.node_cli serve --text-dispatch` serves the task.
7. `python -m yuki.miner` downloads the inputs, trains the fixed segment, submits
   the checkpoint/evidence, the coordinator independently replays it, and the
   miner retains the audited receipt.
8. `python -m yuki.text_lm eval` reports held-out validation/test loss and
   targets from the coordinator-accepted checkpoint.
9. With the server stopped, the harness advances the manual test clock to day 8,
   resolves day 0, seals `local-window` with cap 10, and produces four blocks.
10. A restarted loopback server is queried for the worker/treasury balances. The
    same saved result is replayed through `python -m yuki.text_dispatch` after
    sealing; the returned receipt must be equal as a JSON object and the
    committed work count must stay at one.
11. The node is stopped and restarted again; a second miner run must remain idle,
    and the work count and receipt count must not increase.

The tiny architecture used by the harness is fixed in the script: context 16,
1 layer, 2 heads, width 16, feed-forward 32, batch 8, CPU, one thread.

## Observed run

Evidence directory:
`D:\YukiRuntime\local-training-acceptance\settlement-20261207-093201`

| Item | Observed |
| --- | --- |
| Result | `status: passed`, scope `local-loopback-single-host` |
| Elapsed | 141.606 s |
| Python / PyTorch / NumPy | 3.13.3 / 2.15.0+cpu / 2.5.5 |
| Corpus | 3,347 bytes, SHA256 `100dfd3f...ba89` |
| Baseline | 6 steps, 768 effective tokens |
| Baseline loss | train 5.370166, validation 5.347790, test 5.349307 |
| Assignment | steps 6 -> 10, 512 targets, digest `c062e3af...eeabb0` |
| Audit receipt | `status: audited_pass`, weight `512`, work `wu-3a6ffc...3801` |
| Accepted checkpoint | step 10, SHA256 `6d31f24c...1727e` |
| Final held-out loss | validation 5.163480, test 5.168978 |
| Held-out targets | 320 validation, 320 test |
| Sealed window | `local-window`, cap `10.000000000000` |
| Manifest / sealed digest | `80e7151c...77b3c` / `f9426bca...5b85a` |
| Block confirmations | heights 1, 2, 3, 4; block 4 `reward_ids: [1]` |
| Worker balance | `9.900000000000` |
| Treasury balance | `0.100000000000` |
| Repeated result after seal | same receipt (`receipt_equal: true`), works still 1 |
| Repeated result reuse | no new `training-*` directory; saved result reused |
| Work before / after restart | 1 / 1 |
| Miner receipts | 1 before and after the second miner run |
| Duplicate work | `false`; `accepted_unique: 1`; `idle_polls: 5` |

The accepted checkpoint's `recent_losses` were
`[5.405041, 5.363060, 5.361377, 5.118185]`. The final validation/test losses are
lower than the baseline report on this small corpus, but the acceptance does not
claim convergence or model quality. The treasury payout recorded at sealing was
`0.100000000000` initially `frozen` and became available after block 4.

## Limits

- Single physical host, one process for the node and one for the miner, both on
  `127.0.0.1`. No LAN bind, SSH tunnel, remote host or Internet access.
- This is not a 7,200-second soak, not a two-machine test, and not a consensus or
  production deployment.
- The manual test clock is not wall time. Day 8 is a simulated appeal-window
  advance; it is not evidence that seven real days passed.
- The worker, treasury and producer keys are fresh valueless test assets; the
  passwords are generated per run in memory and are not retained as secrets.
- The settlement covers one fixed window and four confirmations. It does not
  claim a fork/rollback history, exchange integration, faucet economics or a
  production token distribution.
