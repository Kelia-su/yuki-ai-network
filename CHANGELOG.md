# Changelog

All notable changes to `yuki-prototype` are documented here.
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [0.2.0] — 2026-12-21

### How to upgrade

```bash
pip install https://github.com/Kelia-su/yuki-ai-network/releases/download/v0.2.0/yuki_prototype-0.2.0-py3-none-any.whl
# Required for training: choose one compatible PyTorch build (CUDA 12.8 example):
pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cu128
```

Miners no longer need a local clone or `requirements.txt`.  Installing the
wheel with `pip` resolves base CLI dependencies; training also requires PyTorch.
Settlement requires CUDA by default. CPU training is for tests and drills. Four
console commands are now available after installation:

| Command | Purpose |
|---|---|
| `yuki-miner` | Start a worker / miner process |
| `yuki-node` | Node CLI (init, serve, admin) |
| `yuki-wallet` | Create an encrypted miner wallet (.yukibak) |
| `yuki` | Accounting CLI (schedule, verify, train demo) |

### Security fixes (four audit rounds)

#### Peer-audit integrity

- **P1 — pending\_review burn** (`text_dispatch.py`): `audit_job` previously
  offered `pending_review` works as audit targets.  A `pending_review` row has
  no settled audit outcome, so `credit_audit_verdict` would score an honest
  peer auditor as `matches=False` and permanently burn their `(work, auditor)`
  verdict slot and read grant.  `audit_job` now selects only `status = 'audited'`
  rows.  `credit_audit_verdict` gains a guard that raises `DispatchError`
  before touching any rows when the work is still pending, so the grant and
  verdict slot remain intact for a later retry.

- **P0 — audit verdict body missing `assignment_digest`** (`miner.py`): the
  POST body sent to `/text-audit-verdict` did not include `assignment_digest`,
  breaking the coordinator-side signature binding over body and digest.

#### Consensus (v5 BFT)

- **P1 — /v5/vote TOCTOU**: the phase gate (`vote.phase != "precommit"`)
  was missing; the pre-check of `pending_height`/`hash`/`chain_id` was
  performed outside the lock, and the write-path re-check inside the lock
  was absent, allowing a vote for a stale height to be written into the
  current round's pool.

- **P1 — BFT `valid_round` polka guard** (`consensus/bft.py`): `valid_round`
  could advance without a polka certificate, violating the Tendermint safety
  invariant.

#### Settlement / rewards

- **P1 — zero-amount reward stall**: `registry.mint()` rejects `amount <= 0`
  with `AccountError`; the three `produce_block` mint loops now skip rows
  with `amount <= ZERO` to prevent a zero-reward row from halting the chain.

- **P1 — `issue_audit_task` zero-amount payment** (`native_node.py`): junior
  and senior payment rows are only inserted when `amount > ZERO`; an empty
  `rows` list raises `NativeNodeError` early.

#### Replica groups

- **P1 — settlement deadlock on unrevealed slots** (`native_node.py`):
  `apply_referee_attestations` treated slots with `status == 'missed'` as
  undecided, so a group where some validators never revealed could stall
  arbitration indefinitely.  `missed` slots now map to `decided=False`.

#### Miner recovery

- **P1 — rollback recovery loses completed jobs** (`miner.py`): after a
  rollback the miner skipped re-submitting jobs whose `result-request.json`
  was still present (they were listed in `self.completed`).  The recovery
  path now unlinks the receipt, removes the digest from `completed`, and
  re-submits.

#### Networking / crypto

- **P0 — X-Forwarded-For leftmost IP** (`text_dispatch.py`): the real client
  IP was read from the leftmost XFF entry (attacker-controlled) instead of
  the rightmost non-trusted entry.  Rewritten with `ipaddress` validation and
  trusted-proxy stripping.

- **P0 — `submit()` double parse + verify-after-parse**: evidence was parsed
  twice, and `signed.verify()` was called after `parse_evidence()`, allowing a
  timing window to swap the buffer between verify and parse.  Both are fixed.

#### Compression / codec

- **P0 — `delta_codec` OOM** (`delta_codec.py`): missing per-tensor and
  cumulative element-count guards before `np.zeros` allocation; a crafted
  payload could allocate tens of GB.  Guards added: `_MAX_TENSORS=4096`,
  `_MAX_TENSOR_ELEMENTS=128M`, `_MAX_TOTAL_ELEMENTS=512M`.

#### Determinism

- **P1 — CPU thread count affects audit replay** (`text_work.py`):
  `_execute_fixed_segment` now pins `torch.set_num_threads(1)` around
  `text_lm.run_steps` for both worker and auditor paths, so BLAS reduction
  order is deterministic regardless of system thread count.

#### Arithmetic

- **P1 — `units.parse` / `require_non_negative` NaN** (`units.py`):
  `is_finite()` check is now performed before the `d < ZERO` comparison,
  preventing `decimal.InvalidOperation` in strict context on NaN input.

#### Backup rotation

- **P1 — backup family filter cross-network deletion** (`backup_node.py`):
  a date-suffixed archive name (`yuki-2026-12-21.db`) stripped its date to
  `yuki`, making the rotation glob `yuki-*` match archives from completely
  different network families (`yuki-testnet-*`, `yuki-mainnet-*`).  A
  `_family_key()` helper applies the same two-step normalisation used to
  compute `family_prefix`; `p.with_suffix("").stem` extracts the true bare
  stem from double-suffixed `.db.gz` files.

#### Other

- `aggregate_trimmed_mean`: `k_drop` is raised to 1 when `trim > 0` but
  rounding would drop zero values, preventing silent passthrough of
  unfiltered deltas.
- CUDA kernels (`det_ops.cu`, `det_gemm.cu`): corrected signed-zero / ±Inf
  handling for `dev_ldexpf`, `recip`, `sqrt`, and `adamw` vhat; tensor-empty
  early returns; `OptionalCUDAGuard` and `C10_CUDA_KERNEL_LAUNCH_CHECK` added.
- `v5_monitor.py`: None-hash guard in cross-node consistency check; bool
  height coercion from `status` responses.
- `DiLoCo OuterSGD.step()`: velocity buffer updated via local variable then
  atomic swap, eliminating partial-update visibility across threads.

### New console entry points

`pyproject.toml` declares four commands under `[project.scripts]`: `yuki`,
`yuki-miner`, `yuki-node` and `yuki-wallet`. Installing the wheel makes all
four available without manual path setup.

---

## [0.1.0] — 2026-10-15

Initial testnet prototype release.

- Exact eight-decimal YUKI arithmetic (`units`)
- Ed25519 + ML-DSA-44 hybrid authorization
- Commit-reveal delta submission with BFT v5 block production
- Text-segment proof-of-useful-work (PoUW) with deterministic replay audits
- Settlement: frozen daily manifests, pool shares, floor8 rewards, Merkle commitments
- DiLoCo outer-SGD coordinator
- Native RPC node with SQLite persistence
