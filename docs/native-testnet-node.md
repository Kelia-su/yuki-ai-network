# Native testnet node — Stage 3 note

This document describes the trusted single-producer coordinator added in Stage 3.
It is **not** a mainnet, consensus, production-issuance, or proof-of-useful-work
specification.

## Trusted primitives (not HTTP surfaces)

`NativeNode.submit_audited_work(...)` and `NativeNode.claim_reward(...)` are
retained for accounting fixtures and tests. They accept caller-supplied evidence
or reward amounts and are marked trusted internal/testing primitives. Do not wire
them directly to HTTP/RPC.

The production-intent path is:

1. `text_work.TextWorkAssignment` fixes the model config, corpus hash, full
   baseline checkpoint file hash (including AdamW state), baseline model-state
   digest, exact `[start_step, end_step)` and derived
   `steps * batch * context` targets.
2. `text_work.run_worker_segment(...)` trains that segment in a worker-owned
   directory and exports a checkpoint plus deterministic tensor-delta evidence.
3. `text_work.build_signed_share(...)` signs a Share v2 binding account,
   assignment task id, fixed spec digest, work-unit id, target count and evidence
   digest.
4. `NativeNode.submit_text_work_result(...)` independently replays the same
   segment from the trusted baseline/corpus in a separate auditor directory,
   compares float64 deltas element-wise, and persists work only on a pass.
5. `NativeNode.seal_training_window(...)` seals a window from stored audited
   weights using the existing `SettlementEngine.freeze` path and
   `issuance.PoolShares.l0()`: 99% user allocation, 1% treasury, floor12 rules,
   original day cap and persisted window cap. The manifest, user rewards and
   treasury payout are written atomically.

## Audit-all mode

Phase 3 runs **audit-all CPU test mode** (`audit_all_cpu_test`). Every submission
is replayed; there is no sampling estimate and no claim that unselected work is
verified. Audit cost therefore scales with every submitted segment. That is
acceptable for a test node and unsuitable for production volume without a
separate sampling/verification design.

The replay uses `torch.load(..., weights_only=True)` through `yuki.text_lm`.
Tensor keys, shapes and finiteness are checked before numeric comparison. The
auditor, not the caller, decides the verdict.

Same-CPU/torch environment is the only determinism claim. Cross-GPU, driver,
cuBLAS or attention-backend bitwise equality is not guaranteed and is not
claimed.

## Sealed windows and budgets

- A work item is bound to one `(settlement_day, window_id)`.
- Once a window is sealed, late submissions for that window are rejected, so the
  denominator cannot change.
- Retrying a seal with the same cap and manifest version returns the stored
  digest/receipt. Different cap or version is rejected.
- Window caps are persisted; sums across sealed windows for a day cannot exceed
  the original `issuance.cap_for_day(day)`.
- User rewards and treasury are frozen at seal height and minted after four
  subsequent native blocks, matching `credits.CONFIRMATIONS`. Pending/frozen
  amounts are not in total supply until minted.
- `reconcile()` reports user reward buckets, treasury buckets and
  `available_balances + fees_collected == total_supply`.

## Native block commitment is narrow

The native v2/v3 block commits to its canonical transaction ids, user reward ids,
transaction root and **the full account-registry state snapshot root**, previous
block hash and producer signature.

It does **not** yet commit independently to the complete task/work/window/reward
evidence state. Those rows are atomically persisted and checked by the node, but
an independent node cannot currently replay consensus from the block root alone.
The narrow commitment is deliberate for this phase; do not describe it as
independently replayable consensus.

Sealed manifests and audit digests are durable coordinator evidence. A future
version should add a protocol-level commitment for the full task/window state
rather than silently reinterpreting the v2 header.

## Local launcher (`python -m yuki.node_cli`)

The launcher is a local testnet/devnet convenience wrapper around `NativeNode`
and `native_rpc.make_server`. It is not a production service and does not add a
new ledger or a second block format.

- Only `yuki-testnet` and `yuki-devnet` are accepted, and the HTTP server binds
  an IPv4 loopback address.
- The database, backup and runtime files must be local absolute paths; UNC
  paths are rejected. The default runtime directory is `D:\YukiRuntime`.
- `init` creates a fresh producer `Wallet`, writes only an Argon2id + AES-GCM
  encrypted backup, creates the SQLite database, and records the network,
  database, wallet account label, backup path/digest/metadata, treasury public
  account, window-cap setting and RPC address in `node-config.json`. It refuses
  to overwrite an existing config, database or backup.
- The password is read with `getpass`, or from the environment variable named
  by `--password-env` (default `YUKI_NODE_PASSPHRASE`). It is never accepted as
  a command-line value and is never printed.
- `serve` recovers the same producer from the same encrypted backup, verifies
  the backup/config/database metadata, and only starts if the recovered public
  key matches the configured and persisted producer. A second `serve` or a
  management command is refused while the OS file lock is held.
- Automatic block production is off by default (`--auto-block-interval 0`).
  With it off, `GET /health` and the other read-only RPC endpoints still work.
- `serve --text-dispatch` keeps the native RPC default, but constructs a
  `TextCoordinator` at `<data-dir>/text-dispatch` and serves the text endpoints
  on the same IPv4 loopback port. The coordinator reopens its persisted tasks
  and content-addressed input objects from the same database/runtime directory
  after a restart. The manual test clock is unchanged.
- `register-text-task` is a local management command under the same OS lock and
  password flow as the other commands. It accepts a trusted local absolute
  assignment descriptor (`TextWorkAssignment.to_dict`) plus the local absolute
  baseline/corpus files, validates the descriptor with
  `text_dispatch.assignment_from_dict`, and persists the inputs
  content-addressed. HTTP clients cannot create tasks or choose
  tolerance/window-budget settings.
- `SIGINT`, `SIGTERM` and (on Windows) `CTRL_BREAK` request a graceful stop:
  the HTTP loop ends, the auto-block thread is stopped, the SQLite connection is
  closed and the runtime file is removed.
- `status` is read-only. It uses `GET /health` when the node is running and
  otherwise opens SQLite with `mode=ro`; it never derives or creates a key and
  does not require the password. When the backup is present it also checks the
  configured backup digest/header, without decrypting the seed.
- `advance-test-clock` changes the manual test clock only. It is not evidence
  that wall time passed, and the seven-day dispute window is still enforced by
  `NativeNode` against that manual day. `resolve-disputes` and `seal-window`
  operate on the same manual day.

Typical local commands (put `--data-dir` before the subcommand to use a
different local directory):

```
python -m yuki.node_cli init --network yuki-testnet --wallet-account native-producer
python -m yuki.node_cli serve
python -m yuki.node_cli serve --text-dispatch
python -m yuki.node_cli status
python -m yuki.node_cli produce-block
python -m yuki.node_cli register-text-task --assignment D:\work\assignment.json --baseline D:\work\baseline.pt --corpus D:\work\corpus.txt --day 0 --window-id window-0
python -m yuki.node_cli advance-test-clock --day 8
python -m yuki.node_cli resolve-disputes --day 0
python -m yuki.node_cli seal-window --day 0 --window-id window-0
```

`tests/test_node_cli.py` exercises this launcher with real subprocesses:
`init`, health over HTTP, graceful stop, restart with the same producer/head,
management commands while stopped, lock refusal while serving, and rejection of
bad passwords/networks/config conflicts without changing node state.

## Independent text worker over loopback HTTP

`python -m yuki.text_dispatch` runs an independent worker process. The coordinator
never receives the worker's private seed or wallet password. Create an encrypted
worker identity, then register its public key with the running native RPC:

```powershell
python -m yuki.text_dispatch init-wallet --wallet D:\work\worker.yukibak --account text-worker
python -m yuki.text_dispatch register-wallet --wallet D:\work\worker.yukibak --url http://127.0.0.1:PORT
```

For settlement, initialize the node with `--treasury HEX_ADDRESS` and register
that treasury identity too. Public addresses are printed by `init-wallet`.
Use your own password at the prompt. `--password-env VARIABLE_NAME` is available
for automation; the value is never a command-line argument or printed output.

The trusted local operator prepares and registers a fixed descriptor while the
service is stopped (management commands and `serve` hold the same process lock):

```powershell
python -m yuki.text_dispatch make-task --baseline D:\work\baseline.pt --corpus D:\work\corpus.txt --account WORKER_HEX --steps 2 --task-id text-segment-1 --out D:\work\assignment.json
python -m yuki.node_cli register-text-task --assignment D:\work\assignment.json --baseline D:\work\baseline.pt --corpus D:\work\corpus.txt --day 0 --window-id window-0
python -m yuki.node_cli serve --text-dispatch
```

Use the `assignment_digest` printed by `make-task` and the port printed by the
running node. In a second terminal:

```powershell
python -m yuki.text_dispatch --url http://127.0.0.1:PORT --assignment ASSIGNMENT_DIGEST --wallet D:\work\worker.yukibak --out D:\work\worker-result
```

Task/input downloads require signed headers bound to the URL, assignment and
short-lived timestamp. The server uses the account's current active key, so a
revoked old key cannot fetch inputs or submit new results. A wallet using its
next derived account key can pass `--key-version 2` after an authorized rotation.
Downloaded objects are restricted to the assigned task and verified by SHA256;
the API accepts no local paths, free-form task definitions, budgets or tolerances.

The worker retains the result request before sending it. A retry or restart
reuses the same model/evidence bytes and reauthorizes them with its requested key
version. The server reconstructs an identical receipt from committed work,
including after sealing, without replaying or crediting that work again.
New attempts use independent directories; CPU replays are serialized to avoid
process-global RNG interference. Failed/successful replay scratch directories
are removed; accepted checkpoints/evidence are archived by content hash under
`<data-dir>/text-dispatch/accepted/`.

Input objects are immutable once registered. Exact coordinates and overlapping
ranges from the same baseline cannot be assigned twice, and registration checks
the existing native ledger for conflicts before dispatching. These guarantees
are local coordinator rules; they are not a distributed consensus protocol.

### Training miner front-end

`python -m yuki.miner` is a foreground CPU training miner (not a hash miner).
It repeatedly signs `GET /mining/job` with the wallet account and key version,
then lets `text_dispatch.worker_once` download, train, submit and audit one
fixed assignment. It does not hold a node private key and does not invent a
hashrate; displayed targets/second are work units per end-to-end job wall
second, including download, audit and retry time (training-only timing is not
exposed by `worker_once` in this phase).

```powershell
python -m yuki.miner -o http://127.0.0.1:PORT --wallet D:\work\worker.yukibak --password-env YUKI_MINER_PASSWORD -t 1 --max-seconds 7200
```

Use `--dry-run` to check the strict JSON config/command line and the wallet's
public backup header without decrypting the seed, prompting for a password or
contacting the network. `--config FILE` accepts only `url`, `wallet`,
`password_env`, `user`, `threads`, `key_version`, `allow_lan`, `max_seconds`,
`max_jobs`, `status_interval`, `retry_pause` and `workdir`; command-line values
override it, and passwords/seeds must never appear in the file. The default work
directory is `D:\YukiRuntime\miner`; a second miner is refused while the OS lock
is held. `--allow-lan` permits an explicitly validated RFC1918 IPv4 endpoint.
Downloads and results stay under `<workdir>/<assignment_digest>`, so a reconnect
retries the same job and a completed receipt is not executed again. Ctrl+C stops
cleanly, and disconnects use bounded exponential backoff.

On Windows, `yuki-miner.cmd -c D:\work\miner.json` starts the same miner with
the repository's virtual environment (or PATH Python). Copy
`configs/miner.example.json` and set the endpoint and encrypted wallet paths.
The familiar short options are `-o` endpoint, `-u` expected account, `-t` CPU
threads and `-c` JSON config. There is no command-line wallet password option.
The launcher is a small front-end, not a standalone native executable or a
replacement for the required Python/PyTorch runtime.
Set `YUKI_PYTHON` to an absolute interpreter path if you use a separate training
environment. Match the coordinator's tested PyTorch/CPU environment; the launcher
does not prove compatibility between arbitrary PyTorch releases or devices.

`miner-state.json` persists operational counts. Accepted totals are rebuilt
from validated receipt files, never a larger asserted state counter. Network
errors, unique audit rejections, idle polls and idempotent retries are distinct.
On restart, saved requests without a receipt are resubmitted before requesting
new tasks; this covers a lost HTTP response after the coordinator committed work.
`--max-seconds` is cooperative: network waits are clipped to the remaining time,
and no new task starts at expiry, but an in-process CPU training call can finish
after the deadline. Acceptance reports must record actual monotonic duration.

For a reproducible single-host, loopback-only real-training run, see
[`docs/local-training-acceptance.md`](local-training-acceptance.md). It uses the
normal `text_lm`, `node_cli`, `text_dispatch` and `miner` command lines with a
bundled public-domain corpus; it is not a substitute for the two-hour soak.

For a directly reachable private LAN endpoint, opt in explicitly on both sides:
`node_cli serve --text-dispatch --allow-lan --host 192.168.1.107 --port 8001`
and miner `--allow-lan`. Wildcard, public and non-HTTP endpoints remain refused.
An SSH reverse forward is another supported test transport; it allows two
physical machines to exchange tasks without changing whole-machine firewall or
network settings. The application then uses the forwarded loopback URL.

This first version requires PyTorch on CPU and applies `--threads` to PyTorch and
the BLAS/OpenMP environment. It does not provide a standalone EXE, a GPU path or
heterogeneous-device audit claims. Run `--dry-run` first, then use a test-only
wallet backup for the two-hour acceptance run.

All work is audited in this phase. Use the existing local management commands
to simulate day 8, resolve disputes and seal the window, then produce four
subsequent blocks to confirm issuance. The default `auto` window cap is derived
from the existing daily cap divided into 100 windows; operators do not need to
enter an arbitrary amount. This remains a manual-clock test procedure.

## Current research limits

- Single producer, no peer fork choice or independent block validation network.
- No proof that the worker performed no extra off-protocol computation; replay
  only shows the fixed segment is reproducible.
- No heterogeneous hardware determinism claim.
- No verification reward pool. Verification tasks, if used, must be separate
  fixed tasks and are not mixed into the training window.
- The trusted coordinator primitives (`submit_audited_work`, `claim_reward`) have
  no HTTP/RPC surface; `python -m yuki.node_cli` is a local testnet operator
  wrapper, not a remote or production API. Text dispatch exposes only its
  documented loopback task/result endpoints.
- SQLite uses rollback journaling, not WAL; UNC/SMB database paths are rejected
  and mapped network drives must be avoided by operational policy.
