# Cross-Backend Heterogeneous GPU Audit Protocol Design

**Status:** Proposed design (not yet wired into `NativeNode` / `TextCoordinator`)  
**Target codebase:** `yuki` native text-work pipeline (`src/yuki/text_work.py`, `src/yuki/text_dispatch.py`, `src/yuki/native_node.py`, `src/yuki/node_store.py`, `src/yuki/replication.py`, `src/yuki/replica_protocol.py`)  
**Baseline:** Schema v15 (`works.audit_mode IN ('replayed', 'trusted', 'pending')`), where P0 records `YUKI_TRUST_CROSS_BACKEND` / `YUKI_TRUST_UNSAMPLED` work as `audit_mode = 'trusted'` and excludes it from `seal_training_window`.

---

## 1. Problem Statement & Epistemic Boundaries

### 1.1 Empirical Constraints from Measured Yuki Hardware

Measurements on the Yuki testnet (`docs/gpu-training-backend.md`, `docs/replicated-segments.md`, `docs/three-gpu-block-test.md`, `src/yuki/replication.py`) establish five non-negotiable physical facts:

| Measurement (`d_model=256, batch=32, fp32` unless noted) | Observed worst `max_abs` | Implication |
| --- | ---: | --- |
| RTX 3070 (Win) vs RTX 3070 (Win), 32 steps (`d_model=128`) | `0.0` | Same GPU + OS + wheel reproduces bitwise. |
| RTX 5060 (Linux) vs RTX 5060 (Linux), 32 steps (`d_model=128`) | `0.0` | Same fingerprint can use strict `rtol=1e-7, atol=1e-9`. |
| RTX 3070 (Win) vs RTX 5060 (Win), 32 steps (`d_model=128`) | `6.427e-05` | Different GPU architectures fail strict replay tolerance. |
| RTX 3070 (Win) vs RTX 5060 (Win/Linux), 32 steps (`d_model=256`) | `1.23e-05 – 1.36e-05` | ~47× below a 1-step skip (`6.44e-04`). |
| RTX 5060 (Win) vs RTX 5060 (Linux), 32 steps (`d_model=256`) | `1.12e-05` (+ `exp_avg` ULPs) | Same GPU on different OS/wheels diverges in AdamW state. |
| Cross-GPU spread vs 1-step skip at 128 steps (`d_model=256`) | `2.57e-04` vs `2.55e-03` | Margin shrinks to ~10×. |
| Cross-GPU spread vs 1-step skip at 512 steps (`d_model=256`) | `8.43e-03` vs `9.18e-03` | **Not separable.** Any tolerance accepting honest cards accepts theft. |
| CPU fp32 vs RTX 3070 fp32, 64 steps (`d_model=256`) | `1.287e-04` | CPU fp32 can arbitrate short segments, not long ones. |
| Consumer GPU fp64 vs CPU fp32 (1024 steps, `d_model=256`) | 937 s vs 500 s | GPU fp64 is slower than CPU fp32 and is forbidden by `TextWorkAssignment`. |

Because `text_lm.backend_fingerprint()` includes `device`, `platform` (`sys.platform`), `device_name`, `capability`, `torch`, `cuda`, and `cudnn`, the strict same-backend audit market fragments by **(GPU model × OS × wheel build)**. In early mainnet—where a fleet may contain one RTX 3070 (Windows), one RTX 5060 (Windows), and one RTX 5060 (Linux)—strict same-backend-only auditing leaves heterogeneous cards stuck in `pending_review` indefinitely. Conversely, P0 correctly closed the security hole where `YUKI_TRUST_CROSS_BACKEND=1` allowed unverified `trusted-sample` work to settle.

### 1.2 Honest Distinction: Replay vs. Replication vs. Trust

This design does **not** claim that cross-backend replication proves exact training. Every settlement-relevant row in Yuki must be explicitly classified into one of four epistemically distinct categories:

| `works.audit_mode` | Mechanism | What It Proves | What It Does **Not** Prove | Settleable? |
| --- | --- | --- | --- | --- |
| `replayed` | Independent exact replay on identical `backend_fingerprint` (`audit_worker_result`, `rtol=1e-7, atol=1e-9`) | Reproducibility of model `Delta W` and AdamW state from fixed inputs on the same hardware/OS/torch stack. | No off-protocol computation; data legality; model usefulness. | **Yes** |
| `replicated` | Unanimous `k = n` cross-backend agreement after salted commit-reveal + post-reveal random referee spot-check (`q`) + public challenge window | **Corroboration + bounded economic deterrence:** `n` registered accounts independently committed before seeing peer outputs, produced mutually consistent `Delta W` / AdamW / loss traces within a calibrated short-segment envelope (`<= 64` steps), survived a post-commit random referee draw `q`, and survived the public challenge window. | Exact bitwise execution; independence if all `n` accounts belong to a single colluding Sybil operator and the segment was neither spot-checked nor challenged. | **Yes** (only after finality) |
| `pending` | Stored in `pending_review` or `pending_replication` | Valid signature and structural pre-check only. | No replay and no quorum agreement. | **No** |
| `trusted` | Diagnostic bypass (`YUKI_TRUST_CROSS_BACKEND` / `YUKI_TRUST_UNSAMPLED` behind `YUKI_ALLOW_INSECURE_TRUST=1`) | Commitment + signature + shape check only. | **Nothing about training execution.** | **Never** |

> **Core design principle:** Short segments (`<= 64` steps) create a ~47× numerical gap between honest cross-backend drift and a 1-step cheat. Cross-backend replication uses that gap for **corroboration**, unanimous `k = n` agreement prevents 2-of-3 collusion from outvoting an honest node, and **random post-reveal canonical CPU referee replay + slashable collateral** bounds all-`n` collusion economically.

---

## 2. Cross-Backend Replication & Agreement Protocol

### 2.1 Execution Regimes (`n`, `k`, and Segment Length)

Yuki supports four concrete operational regimes so heterogeneous fleets—and even single rare cards—can participate without weakening settlement invariants:

| Regime | Fleet Condition | `(n, k)` | Max Steps | Spot-Check Rate `q` | Resulting `audit_mode` |
| --- | --- | :---: | :---: | :---: | --- |
| **R0: Same-Backend Replay** | Auditor exists with identical `backend_fingerprint` | `(1, 1)` | `256` (`MAX_RECOVERY_STEPS`) | `1.0` (exact replay) | `replayed` |
| **R1: Standard Heterogeneous Replication** | `>= 3` eligible distinct operators across `>= 2` distinct backends | `(3, 3)` unanimous | `64` | `q_prod = 0.05` (5%) | `replicated` (or `replayed` if spot-checked) |
| **R2: Early-Mainnet Bootstrap Replication** | Exactly `2` eligible distinct operators across `2` distinct backends | `(2, 2)` unanimous | `32` (or `<= 64` calibrated) | `q_boot = 0.25` (25%) | `replicated` (or `replayed` if spot-checked) |
| **R3: Solo / Rare GPU Fallback** | Only `1` eligible GPU operator (no same-backend auditor and no cross-backend peer) | `(1, 1)` + CPU referee | `32` | `1.0` (100% CPU fp32 referee) | `replayed` (via calibrated CPU referee) |

**Why `k = n` (unanimous) and never 2-of-3 majority for settlement:**
1. As shown in `src/yuki/replica_protocol.py` and `docs/replica-protocol-results.md`, a 2-of-3 majority rule lets two colluding accounts accept fabricated deltas and slash the 1 honest worker.
2. Near floating-point boundaries, two identical-model GPUs could agree closely while an honest third architecture differs slightly more; majority voting would wrongly punish the minority architecture.
3. Under `k = n`, **any** disagreement (`< n` agreeing) escalates to neutral canonical referee arbitration (`dispute`), never majority settlement.

**How a single GPU model participates without waiting for an identical twin:**
- **With >= 1 other GPU model in the network (R1 or R2):** A lone RTX 5060 (Linux) joins a replica group alongside an RTX 3070 (Windows) and/or RTX 5060 (Windows) on the same `<= 64`-step segment. None of the three cards needs a same-fingerprint peer.
- **With literally 1 GPU in the entire network (R3):** Self-replication (pairing two wallets on the same GPU) is forbidden. Instead, the single GPU may only settle via **R3**—100% canonical CPU fp32 referee verification on short `<= 32`-step segments (where CPU fp32 vs GPU fp32 drift stays well below a 1-step skip, and CPU replay of 32 steps costs ~15–30 s rather than 500 s), or wait in `pending_review` until a second independent GPU joins. It never settles under `audit_mode = 'trusted'`.

### 2.2 End-to-End Lifecycle

```mermaid
sequenceDiagram
    participant C as "Coordinator (TextCoordinator / NativeNode)"
    participant W0 as "Replica 0 (e.g. RTX 3070 Win)"
    participant W1 as "Replica 1 (e.g. RTX 5060 Win)"
    participant W2 as "Replica 2 (e.g. RTX 5060 Linux)"
    participant R as "Canonical Referee (CPU fp32)"

    Note over C: Block H0: Create replica_group (coordinate_digest)<br/>Derive assignment_seed from block_hash(H0)
    C->>W0: GET /mining/job -> slot 0 (assignment_digest_0)
    C->>W1: GET /mining/job -> slot 1 (assignment_digest_1)
    C->>W2: GET /mining/job -> slot 2 (assignment_digest_2)

    Note over W0,W2: Phase 1: Independent Training & Salted Commit (by H0 + 1)
    W0->>C: POST /text-commit (commitment_hash_0)
    W1->>C: POST /text-commit (commitment_hash_1)
    W2->>C: POST /text-commit (commitment_hash_2)
    Note over C: All n committed -> group status = revealing<br/>(Conflicting commit -> immediate equivocation slash)

    Note over W0,W2: Phase 2: Batch Reveal (by H_commit + 1)
    W0->>C: POST /text-result (evidence_0, ckpt_0, nonce_0, sig_0)
    W1->>C: POST /text-result (evidence_1, ckpt_1, nonce_1, sig_1)
    W2->>C: POST /text-result (evidence_2, ckpt_2, nonce_2, sig_2)

    Note over C: Phase 3: Layer 0 Precheck + Layer 1 Pairwise Compare
    alt Unanimous Agreement (k = n)
        Note over C: Derive spot_check_seed from block_hash(H_rev) + sorted commits
        alt Selected for Spot-Check (prob q) OR New Account
            C->>R: Canonical CPU fp32 replay
            R-->>C: Referee verdict (match -> replayed / mismatch -> slash all n)
        else Not Selected (prob 1 - q)
            Note over C: works.status = audited, audit_mode = replicated<br/>Challenge window open [H_acc, H_acc + 2]
        end
    else Disagreement / Ambiguity / Missing Reveal
        C->>R: Canonical CPU fp32 Arbitration
        R-->>C: Honest slots -> audited (replayed); Bad/missing slots -> slashed + banned
    end

    Note over C: Finality: height > H_acc + CHALLENGE_WINDOW_BLOCKS<br/>seal_training_window -> rewards frozen -> 4 blocks -> confirmed
```

### 2.3 Assignment Binding & Unpredictability

Today, `TextWorkAssignment.coordinate_digest` uniquely identifies `(config, corpus_sha256, baseline_file_sha256, baseline_weights_digest, start_step, end_step, optimizer, precision, device, code_version)`, while `text_dispatch_tasks` enforces `coordinate TEXT UNIQUE` and `NativeNode` derives `work_id = "wu-" + _assignment_key(..., shard=0, base_digest=coordinate_digest)`. Two replicas of the same segment therefore collide.

To support `n` independent replicas of one segment without weakening single-coordinate double-pay protection:

1. **Group Identity (`coordinate_digest`):** Unchanged from `TextWorkAssignment.coordinate_digest`. The segment-overlap check in `TextCoordinator.register_task` (`text_dispatch.py:514-519`) moves to the **group** level: two distinct `replica_groups` cannot overlap in `[start_step, end_step)` from the same `(baseline_file_sha256, corpus_sha256, config.digest())`.
2. **Slot Identity (`replica_slot` in `0 .. n-1`):**
   - Each slot gets its own `task_id` (e.g., `f"{base_task_id}:r{slot_index}"`), assigned `account`, and `TextWorkAssignment` carrying `replica_slot` (slot `0` preserves v1 descriptor compatibility for non-replicated work; replicated slots use descriptor version `2` with `replica_slot` and `replica_group_id = coordinate_digest` bound inside `assignment.digest`).
   - Native ledger key uses a versioned assignment key `DOMAIN_NATIVE_ASSIGNMENT_V3 = b"YUKI/native/v3/assignment"` when `replica_slot > 0` (including `"replica_slot": slot_index`), while keeping `replica_slot == 0` bit-identical to `DOMAIN_NATIVE_ASSIGNMENT` v2. Each slot therefore receives a unique `work_id = "wu-" + assignment_key` in `tasks` and `works`, while `replica_slots` enforces `PRIMARY KEY (coordinate_digest, slot_index)` and `UNIQUE (coordinate_digest, account)`.
3. **Unpredictable Deterministic Selection:**
   - Eligible pool `W_elig`: registered, non-revoked, non-banned accounts with an active backend heartbeat (`worker_backends.updated_height >= H - HEARTBEAT_TTL`), sufficient standing bond (for mature replication), and below per-account in-flight concurrency cap.
   - Assignment seed is derived from the canonical block hash at assignment height `H_assign` (after workers have registered availability, never chosen freely by a worker):
     ```
     assignment_seed = SHA256(b"YUKI/v1/replica-assign" || block_hash(H_assign) || coordinate_digest)
     ```
   - `replica_protocol.assign_replicas()` ranks `W_elig` by `SHA256(assignment_seed || b"|" || coordinate_digest || b"|" || account_hex)` and greedily selects `n` workers enforcing:
     - **Hard:** `n` distinct `account` addresses;
     - **Hard:** `n` distinct non-null `device_id` values (from `devices` table, if bound);
     - **Hard (R1/R2):** at least `min_distinct_backends = 2` distinct `backend_hash` values across the selected `n` slots (if the pool cannot satisfy this, do not silently assign a single-backend fake-replicated group—either route to R0 same-backend replay or R3 CPU referee);
     - **Soft/Operational:** distinct IP `/24` / operator cluster when available.

### 2.4 Replica Identity & Self-Reporting Honesty

Each replica slot binds:
- `account` (32-byte hybrid address) and pinned `HybridPublicKey` (stored in `text_dispatch_tasks.public_key` at registration so post-assignment key rotation cannot evade disputes, matching `text_dispatch.py:1110`);
- `device_id` (optional record from `devices` table);
- `declared_backend_hash = SHA256(canonical_json(backend_fingerprint))` (from `POST /worker/backend`) and `observed_backend_hash` (from `header["backend"]` inside the revealed evidence).

> **Honest limit:** `backend_fingerprint` and `device_id` are **unattested self-reports** until hardware attestation exists in P2. They prevent accidental homogeneous pairing among honest operators, but an adversary can forge any JSON fingerprint string. Protocol security therefore rests on **random selection across bonded accounts + post-reveal CPU spot-checks**, never on trusting `backend_fingerprint` claims.

### 2.5 Commit-Reveal, Duplicates, Equivocation & Withholding

A two-phase salted commit-reveal prevents late workers from copying an honest worker's output or selectively aborting after inspecting peer deltas:

1. **Phase 1 — Salted Commitment (`POST /text-commit`, deadline `commit_deadline_height = H_assign + 1`):**
   - Worker computes locally:
     ```
     commitment_hash = SHA256(
         SHA256(b"YUKI/v2/replica-commit")
         || account_hex || "|" || coordinate_digest || "|" || str(slot_index)
         || "|" || evidence_sha256 || "|" || checkpoint_sha256
         || "|" || delta_digest || "|" || reveal_nonce_hex
     )
     ```
     where `reveal_nonce` is a fresh 32-byte CSPRNG secret (`secrets.token_bytes(32)`).
   - Worker signs `(assignment_digest, commitment_hash, timestamp)` under `COMMIT_CONTEXT` and posts to `POST /text-commit`. Raw `evidence_sha256`, `checkpoint_sha256`, and `delta_digest` are **not** disclosed in Phase 1 (preventing rainbow-table / hash-equality snooping by a co-replica).
   - **Idempotent duplicate:** Resubmitting the identical `commitment_hash` for `(coordinate_digest, slot_index)` returns `{idempotent: true}`.
   - **Equivocation:** Submitting a *different* `commitment_hash` for the same `(coordinate_digest, slot_index)` (signed by the assigned worker key) is **cryptographically provable equivocation**. Coordinator immediately marks `replica_slots.status = 'equivocated'`, records the conflicting signed message, slashes the slot's bond / forfeits unvested rewards into `audit_pool`, and bans the account.
   - **Missed commit (`height > commit_deadline_height`):** No reveal has occurred yet. Coordinator marks the missing slot `missed_commit`, applies a liveness strike (ban after repeated misses), and either **reassigns** the missing slot using the next ranked eligible worker from `block_hash(commit_deadline_height)` (resetting `commit_deadline_height` once) or—if `>= 1` honest slots already committed and no replacement exists—transitions to reveal + mandatory CPU referee arbitration so honest workers are not starved.
2. **Phase 2 — Batch Reveal (`POST /text-result`, opens only when all `n` slots have committed; deadline `reveal_deadline_height = commit_complete_height + 1`):**
   - Workers poll `GET /replica-group/<coordinate_digest>` to see `status == 'revealing'`.
   - Each worker uploads `{assignment_digest, evidence, checkpoint, signature, reveal_nonce}` via `POST /text-result`.
   - Coordinator verifies:
     - `SignedShare` v2 signature + pre-auth `BODY_SHA256_HEADER` + `first_use`;
     - Recomputed `commitment_hash` equals `replica_slots.commitment_hash` (a mismatch is a **commitment-reveal breach**, treated as provable misbehavior -> immediate slash + escalation to referee);
     - Layer 0 structural & checkpoint checks (Section 3.1).
   - **Duplicate reveal:** Identical `(evidence_sha256, checkpoint_sha256, reveal_nonce)` returns the idempotent receipt. Conflicting reveal bytes after a valid reveal are rejected with `409 DispatchConflict` (and logged as equivocation if signed).
   - **Withheld reveal (`height > reveal_deadline_height` with `< n` reveals):** A replica that committed and refused to reveal is marked `missed_reveal` and **penalized identically to losing a dispute** (bond slash / unvested forfeit + strike/ban). The remaining revealed replicas are **never silently rejected or silently accepted**—they escalate to canonical CPU referee arbitration so honest replicas still settle.

---

## 3. Replica Comparison & Verification Design

### 3.1 Hybrid 4-Layer Verification Pipeline

Exact digest equality across different GPUs or operating systems is impossible (`6.4e-5` between 3070 and 5060; ULP drift in AdamW `exp_avg` between Windows and Linux 5060). Conversely, unconstrained per-pair backend tolerance tables explode as $O(M^2)$ and invite governance capture. Yuki therefore uses a **4-layer hybrid comparison**: exact where determinism holds, segment-length-bounded where cross-backend float32 drift occurs, and canonical CPU referee replay whenever any layer flags a doubt.

#### Layer 0 — Exact Cryptographic & Self-Consistency Checks (Per Replica, Before Pairwise Comparison)
Run synchronously on every reveal before persisting:
1. **Binding & Auth:** `SignedShare` v2 verification (`signed.verify(public)`), commitment preimage match (`commitment_hash`), `header["result_checkpoint_sha256"] == sha256(checkpoint)`, `_check_header_assignment(header, assignment)`.
2. **Cheap Plausibility (`precheck_evidence` + `replica_protocol.plausibility_check`):** Exact model tensor keys, shapes, `<f8` dtype, all finite, non-zero L2 norm (`> 1e-12`), `len(losses) == assignment.steps`, finite loss trace, `loaded_worker.step == assignment.end_step`.
3. **Checkpoint-to-Evidence Exact Match:** Compute `worker_delta = text_work._worker_model_delta(loaded_worker.payload["model_state"], baseline_model_state)`. Compare `submitted_delta` vs `worker_delta` using **strict same-process tolerance** (`rtol=1e-7, atol=1e-9`, `max_relative_l2=1e-5`, `min_cosine=0.9999`). Because the worker produced both files from the same tensors, any discrepancy proves tampering.
4. **AdamW Structural Sanity:** Exact parameter group keys and scalar hyperparameters (`lr`, `betas`, `eps`, `weight_decay`), exact integer/scalar `step == assignment.end_step` for every parameter state, exact shapes/dtypes (`float32`), all finite, non-zero `exp_avg` and `exp_avg_sq`.

#### Layer 1 — Pairwise Cross-Backend Agreement (`replication.compare_replicas` v2)
Once all `n` replicas pass Layer 0, compare every pair `(i, j)` (`0 <= i < j < n`):

1. **Element-Wise Model Delta Envelope (Segment-Length Policy):**
   - Look up policy via `replication.tolerance_for_steps(steps)` (refuses `steps > 64` for replicated settlement in P1; hard refuses `steps > 128` forever):
     $$|\Delta W^{(i)}_m - \Delta W^{(j)}_m| \le \text{atol}_{\text{steps}} + \text{rtol}_{\text{steps}} \cdot \max(|\Delta W^{(i)}_m|, |\Delta W^{(j)}_m|)$$
   - Calibrated P1 starting bounds (`d_model=256, batch=32, fp32`, deterministic, TF32 disabled):
     - `1 <= steps <= 32`: `atol = 1e-4`, `rtol = 1e-5` (measured cross-GPU max `1.36e-5`, 1-step skip `6.44e-4` -> 7.3× headroom below bound, 6.4× gap above bound).
     - `33 <= steps <= 64`: `atol = 1e-4`, `rtol = 1e-5` (measured 3070 vs 5060 `1.85e-5` -> 5.4× headroom).
     - `steps > 64`: **Rejected (`ReplicationPolicyError`)** for replicated mode; must be split into `<= 64`-step segments or routed to R0 same-backend replay.
2. **Global Delta-W Guard (Mandatory Addition to `replication.compare_replicas`):**
   - Compute pairwise `relative_l2` and `cosine` (reusing `audit.compare()` math) on the full concatenated `Delta W` vector:
     - `relative_l2(i, j) <= max_relative_l2_steps` (provisional `5e-3` for `<= 64` steps; **must be calibrated** from live 3070/5060/CPU measurements in P0.5 before production activation);
     - `cosine(i, j) >= min_cosine_steps` (provisional `0.9999` for `<= 64` steps).
   - *Why:* Defeats a uniform multiplicative scaling attack or low-amplitude directional drift that remains under per-element `atol = 1e-4`.
3. **Per-Step Loss Trace Agreement:**
   - For every step $t \in [0, \text{steps})$, require $|\text{loss}_i[t] - \text{loss}_j[t]| \le \text{loss\_atol}$ (provisional `1e-3`, calibrated in P0.5). Catches fake loss logs or mid-segment step substitution.
4. **Cross-Backend AdamW Optimizer State Comparison:**
   - Exact match on all keys, shapes, dtypes, hyperparameters, and scalar `step` tensors.
   - Bounded cross-backend comparison on `exp_avg` (`atol = 1e-4, rtol = 1e-3`) and `exp_avg_sq` (`atol = 1e-6, rtol = 1e-3`, since second moments are squared gradients and much smaller in magnitude).
   - *Why:* Without checking AdamW state, a worker could submit a valid `Delta W` paired with corrupted momentum buffers that poison the next segment's baseline checkpoint! Conversely, enforcing `1e-9` on `exp_avg` falsely rejects honest Windows-vs-Linux 5060 pairs (as observed in `docs/gpu-training-backend.md:164-187`).
5. **Same-Fingerprint Tightening & Zero-Diff Spoofing Detector:**
   - **Rule S1 (Same reported fingerprint):** If `observed_backend_hash[i] == observed_backend_hash[j]`, that specific pair MUST satisfy strict same-backend tolerances (`rtol=1e-7, atol=1e-9`, `relative_l2 <= 1e-5`, `cosine >= 0.9999`, strict `_compare_optimizer_state`). Prevents two identical cards from abusing cross-backend headroom to inject perturbation noise.
   - **Rule S2 (Bitwise-identical anomaly across claimed distinct architectures):** If `observed_backend_hash[i] != observed_backend_hash[j]` (specifically different GPU architecture/compute capability or different OS) yet `max_abs(delta_i, delta_j) == 0.0` bitwise across all tensors, do **not** immediately slash (a trivial gradient step could theoretically round identically), but set `force_spot_check = True` and log a Sybil-copying anomaly! Genuine 3070 vs 5060 runs never produce `0.0` over 32–64 steps; `0.0` strongly indicates one operator computed once and copied the result under a spoofed backend header.

#### Layer 2 — Deterministic Canonical Checkpoint Selection (Chain Continuity)
When `n` heterogeneous GPUs agree within `1e-4`, they produce `n` distinct `result.pt` SHA-256 hashes. To advance training cleanly to segment `[end_step, end_step + S)` without branching model history:
- If canonical referee arbitration or spot-check ran, `canonical_checkpoint_sha256` is the **referee's** checkpoint (or the honest replica closest to the referee).
- Otherwise (pure unanimous agreement), select the **medoid replica**—the slot minimizing $\sum_{j \ne i} \|\Delta W^{(i)} - \Delta W^{(j)}\|_2$, tie-broken deterministically by lowest `evidence_sha256`.
- Persist `replica_groups.canonical_checkpoint_sha256` in consensus state so the next segment's `baseline_file_sha256` is uniquely determined.

#### Layer 3 — Canonical Referee Replay (Disputes, Spot-Checks & Challenges)
Triggered on:
- **100%** of disputes (`worst_ratio > 1.0`, global guard failure, optimizer/loss mismatch, `missed_reveal`, commitment mismatch);
- **100%** of groups containing any new account (`< 20` accepted works) or any `force_spot_check` anomaly (Rule S2);
- **Random fraction `q`** of unanimous mature groups using a **post-reveal seed**:
  ```
  spot_check_seed = SHA256(
      b"YUKI/v1/replica-spot"
      || block_hash(H_reveal_close)
      || coordinate_digest
      || sorted(commitment_hashes)
  )
  ```
  evaluated via `replica_protocol.spot_check_selected(coordinate_digest, q, spot_check_seed)`;
- **100%** of valid `POST /challenge` requests filed before `accepted_height + CHALLENGE_WINDOW_BLOCKS`.

**How the referee judges each replica:**
- The referee executes the exact segment on **deterministic CPU `float32`** (explicitly via `device_override="cpu"`, TF32 irrelevant on CPU, deterministic PyTorch settings via `text_lm.configure_determinism(assignment.config.seed)`).
- The earlier CPU hardcode in `text_work._load_fixed_context` is fixed in `2e8bf41`: worker/replay use `assignment.device`; the canonical CPU referee must pass `device_override="cpu"`. Strict deterministic algorithms are enabled.
- Each replica is compared against the referee's `recomputed_delta` and `optimizer_state` using the calibrated **CPU-vs-GPU referee envelope** (for `<= 32` steps: `atol = 2e-4`, `rtol = 1e-4`; for `<= 64` steps: `atol = 3e-4`, `rtol = 1e-4` — calibrated against the measured `1.287e-4` CPU-vs-3070 64-step drift while remaining well below the `6.44e-4` 1-step skip at 32 steps and `~1.3e-3` at 64 steps).
- Every replica matching the referee is marked `honest_arbitrated` and promoted to `works(status='audited', audit_mode='replayed')` with the real referee `audit_digest`. Every replica failing the referee is marked `slashed`, its `works` row is set to `status = 'reverted'`, its bond/unvested reward is forfeited to `audit_pool`, and its account is banned.

---

## 4. Economic Security

### 4.1 Collateral Model: Handling Zero-Premine Honestly

Yuki has **zero premine** (`issuance.GENESIS_ALLOCATION = Decimal("0")`), so a brand-new miner has 0 YUKI and cannot post an upfront coin bond. Rather than either waiving all collateral (which makes all-`n` collusion free) or locking out new hardware permanently, Yuki uses a **two-tier collateral model** backed by the existing `bonds` table (`node_store.py:185`, `native_node.py:1000-1186`):

1. **New Accounts (`< 20` accepted works):**
   - **No upfront bond required.**
   - Restricted to `1` in-flight work (`text_dispatch.py:500`), pay the existing **4% new-account surcharge** into `audit_pool` (`native_node.py:2087`), and trigger **100% referee verification (`q = 1.0`)** on any replica group they join.
   - Cannot enter low-`q` (`q < 1.0`) replication until they reach 20 accepted works and lock a standing worker bond from earned balance.
2. **Mature Accounts in Heterogeneous Replication (`>= 20` accepted works, `q < 1.0`):**
   - Must hold a **standing worker bond** `B_worker` locked via `NativeNode.lock_bond(account, "replica-bond:" + account.hex(), B_worker)` (Option B local spend-restriction in single-coordinator P1, upgraded to Option A consensus-state `locked` field in `AccountRegistry` in P2 per `docs/bond-locked-balances-design.md`).
   - Additionally, rewards remain unspendable until after finality (`seal_training_window` + `CONFIRMATIONS = 4` blocks), creating an unvested escrow `U_unvested` that is also forfeitable before sealing/ban.
   - **Bond release delay (unbonding cooldown):** A worker requesting bond release must wait until all its assigned `replica_groups` are finalized AND `BOND_UNBOND_BLOCKS = 10` blocks have elapsed with no open disputes or challenges.

### 4.2 Quantitative Deterrence Sizing (`EV < 0`)

Consider an adversary controlling fraction $p$ of eligible mature GPU slots who attempts to skip training and submit fabricated agreeing deltas (worth expected reward $R$ per replica slot, with honest GPU compute cost $c_{\text{train}} \le R$):

- **Partial capture (`1` to `n-1` slots):** Probability $1 - (1-p)^n - p^n$. Because `k = n` is unanimous, the honest replica(s) disagree -> detection probability is **1.0** -> referee replays -> adversary loses $B_{\text{slash}} + U_{\text{forfeit}}$ per captured slot and gains $0$. Strictly negative EV for any $B_{\text{slash}} > 0$.
- **Total capture (all `n` slots):** Probability $p^n$. Undetected unless caught by post-reveal spot-check (`q`) or external challenge ($q_{\text{ch}} \ge 0$). Taking $q_{\text{ch}} = 0$ conservatively, cheating has negative expected value iff:
  $$(1 - q) \cdot n R - q \cdot n (B_{\text{slash}} + U_{\text{forfeit}}) < n (R - c_{\text{train}})$$
  To deter even **zero-work fabrication** (requiring negative absolute EV relative to not cheating at all, $(1-q) R < q (B_{\text{slash}} + U_{\text{forfeit}})$):
  $$B_{\text{slash}} + U_{\text{forfeit}} > \frac{1 - q}{q} \cdot R$$

| Regime | `(n, k)` | Spot-Check `q` | Min Total Slashable Collateral (`B + U`) | Residual Undetected Fraud Rate per Segment (`p^n (1-q)`) at `p = 10%` | Residual Rate at `p = 20%` |
| --- | :---: | :---: | :---: | ---: | ---: |
| **R2 Bootstrap** | `(2, 2)` | `0.25` | `>= 4 R` (e.g., 4× expected segment reward) | `0.75%` | `3.00%` |
| **R2 Strict Bootstrap** | `(2, 2)` | `0.50` | `>= 2 R` | `0.50%` | `2.00%` |
| **R1 Standard** | `(3, 3)` | `0.05` | `>= 20 R` (standing bond + unvested escrow) | `0.095%` (`9.5e-4`) | `0.76%` |
| **R1 High-Security** | `(3, 3)` | `0.10` | `>= 10 R` | `0.090%` (`9.0e-4`) | `0.72%` |

**Correlated Slashing & No Bounty Farming:**
- If a spot-check or external challenge catches a fabricated unanimous consensus, **all `n` accounts** in the group are slashed simultaneously (destroying `n * B_slash` + all unvested rewards + `n` mature identities + banning their bound `device_id`s).
- **Slashed funds flow to `audit_pool` (via `slash_bond` to the protocol audit-reserve/treasury sink, never minted).** Co-replicas never receive a `> 1×` bounty from slashing another replica, eliminating self-dispute bounty farming.
- An external challenger who files `POST /challenge` and exposes a fake `replicated` work is compensated solely through the bounded `audit_pool` / `issue_audit_task` rate (never exceeding the slashed bond), keeping self-challenging strictly negative-EV.

### 4.3 Weight Accounting Under Fixed Window Caps

In Yuki (`SettlementEngine`, `NativeNode.seal_training_window`), each `(day, window_id, pool)` has a fixed gross budget `window_cap <= D(m) / 100`. Total coin issuance never expands when replication is enabled.
- **Weight rule:** Each agreeing replica in a finalized `replica_group` receives `weight = Decimal(assignment.work_units)` (exact targets trained by that GPU), optionally scaled by a governance efficiency factor `gamma_rep` (default `Decimal("1.0")` during early mainnet so heterogeneous GPUs earn equal reward per GPU-second as same-backend GPUs; optionally reducible to e.g. `Decimal("0.85")` once mature same-backend pools exist to incentivize standardizing environments).
- **Conservation:** Because `SettlementEngine.freeze()` divides the fixed `window_cap` pro rata across all eligible `weight` entries in the window, replicating a segment shares the fixed pool budget across real compute performed without inflating supply.

### 4.4 Challenge Window & Reward Only After Finality

Respecting Yuki's irreversibility rule (`docs/sampling-audit-plan.md`: sealing a window commits the manifest and is irreversible; monetary recovery happens *before* sealing):

1. **Before `finalized_height` (never sealable):**
   - `assigned` / `committing` / `revealing` / `comparing` / `spot_check` / `arbitrating`: works stay `status = 'pending_replication'` or `'disputed'`, `audit_mode = 'pending'`. Excluded from `seal_training_window`.
2. **Challenge Window (`[accepted_height, accepted_height + CHALLENGE_WINDOW_BLOCKS]`):**
   - Upon unanimous agreement (when not spot-checked), the group enters `status = 'agreed'`, each replica's work transitions to `status = 'audited'`, `audit_mode = 'replicated'`, `accepted_height = H_acc`, and `finalized_height = H_acc + CHALLENGE_WINDOW_BLOCKS + 1`.
   - During blocks `[H_acc, H_acc + CHALLENGE_WINDOW_BLOCKS]` (`CHALLENGE_WINDOW_BLOCKS = 2`), any registered non-banned account may call `POST /challenge` on any slot's `work_id`, triggering canonical CPU referee replay.
   - **Hard settlement gate:** `seal_training_window` **refuses** to include any `audit_mode = 'replicated'` work while `current_height < group.finalized_height`, and refuses to seal any window that has an active `spot_check`, `arbitrating`, or `pending` challenge!
3. **Finality & Minting:**
   - Once `current_height >= finalized_height` and disputes for `day` are resolved (`disputes` table, `current_day >= day + 1 + APPEAL_WINDOW_DAYS`), `seal_training_window` freezes rewards (`rewards.status = 'frozen'`).
   - `produce_block()` mints spendable coins only after `CONFIRMATIONS = 4` additional blocks (`rewards.status = 'confirmed'`), skipping any account banned in `bans` (`native_node.py:2670-2677`).

---

## 5. Storage, State Model, APIs & Coordinator Flow

### 5.1 Consensus-State Constraint (`native_state.py`)

`src/yuki/native_state.py:79-82` enforces a strict invariant on every table in `STATE_TABLES`:
> `REAL values are not allowed in consensus state; use a deterministic integer or keep the table local.`

Therefore, **no new consensus table may contain SQLite `REAL` columns**. All tolerances and measured stats stored in consensus tables are encoded as canonical decimal `TEXT` (via `canonical.decimal_text`) or deterministic `INTEGER` basis points (`spot_check_rate_bps` in `0..10000`).

### 5.2 SQLite Schema Changes (`SCHEMA_VERSION = 16` in `src/yuki/node_store.py`)

#### 5.2.1 Updated `works` Table (Rebuilt via `NodeStore._rebuild_works`)
```sql
CREATE TABLE works (
    work_id TEXT PRIMARY KEY,
    assignment_key TEXT NOT NULL UNIQUE,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    account BLOB NOT NULL,
    weight TEXT NOT NULL,
    result_digest TEXT NOT NULL,
    audit_digest TEXT NOT NULL,
    settlement_day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    accepted_height INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('audited', 'reverted', 'pending_review', 'pending_replication', 'disputed')
    ),
    audit_mode TEXT NOT NULL DEFAULT 'replayed' CHECK (
        audit_mode IN ('replayed', 'replicated', 'trusted', 'pending')
    ),
    pool TEXT NOT NULL DEFAULT 'training' CHECK (pool IN ('training', 'deployment')),
    replica_group_id TEXT,
    replica_slot INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_works_task ON works(task_id);
CREATE INDEX IF NOT EXISTS ix_works_group ON works(replica_group_id);
```

#### 5.2.2 Updated `tasks` and `text_dispatch_tasks` Tables
- `tasks`: add `replica_slot INTEGER NOT NULL DEFAULT 0` and `replica_group_id TEXT`. Existing rows backfill `replica_slot = 0, replica_group_id = NULL`.
- `text_dispatch_tasks` (created in `TextCoordinator.__init__`): replace `coordinate TEXT UNIQUE NOT NULL` with:
  ```sql
  replica_slot INTEGER NOT NULL DEFAULT 0,
  replica_group_id TEXT,
  UNIQUE (coordinate, replica_slot)
  ```
  so `n` replica slots can share one `coordinate` while still forbidding duplicate slot registrations.

#### 5.2.3 New Consensus State Tables (Added to `native_state.STATE_TABLES` & `SNAPSHOT_TABLES`)
```sql
CREATE TABLE IF NOT EXISTS replica_groups (
    coordinate_digest TEXT PRIMARY KEY,
    config_digest TEXT NOT NULL,
    corpus_sha256 TEXT NOT NULL,
    baseline_file_sha256 TEXT NOT NULL,
    start_step INTEGER NOT NULL,
    end_step INTEGER NOT NULL,
    settlement_day INTEGER NOT NULL,
    window_id TEXT NOT NULL,
    pool TEXT NOT NULL DEFAULT 'training' CHECK (pool IN ('training', 'deployment')),
    n_replicas INTEGER NOT NULL CHECK (n_replicas >= 2),
    k_required INTEGER NOT NULL CHECK (k_required = n_replicas),
    policy_atol TEXT NOT NULL,
    policy_rtol TEXT NOT NULL,
    policy_max_rel_l2 TEXT NOT NULL,
    policy_min_cosine TEXT NOT NULL,
    assignment_height INTEGER NOT NULL,
    assignment_seed TEXT NOT NULL,
    commit_deadline_height INTEGER NOT NULL,
    reveal_deadline_height INTEGER NOT NULL,
    spot_check_rate_bps INTEGER NOT NULL CHECK (spot_check_rate_bps BETWEEN 0 AND 10000),
    spot_check_seed TEXT,
    spot_check_selected INTEGER CHECK (spot_check_selected IN (0, 1)),
    status TEXT NOT NULL CHECK (status IN (
        'assigned', 'committing', 'revealing', 'comparing',
        'spot_check', 'arbitrating', 'agreed', 'arbitrated', 'failed', 'expired'
    )),
    comparison_digest TEXT,
    canonical_checkpoint_sha256 TEXT,
    finalized_height INTEGER
);

CREATE TABLE IF NOT EXISTS replica_slots (
    coordinate_digest TEXT NOT NULL REFERENCES replica_groups(coordinate_digest),
    slot_index INTEGER NOT NULL CHECK (slot_index >= 0),
    task_id TEXT NOT NULL UNIQUE,
    assignment_digest TEXT NOT NULL UNIQUE,
    work_id TEXT UNIQUE,
    account BLOB NOT NULL,
    device_id TEXT,
    declared_backend_hash TEXT NOT NULL,
    observed_backend_hash TEXT,
    commitment_hash TEXT,
    committed_height INTEGER,
    reveal_nonce_hex TEXT,
    evidence_sha256 TEXT,
    checkpoint_sha256 TEXT,
    delta_digest TEXT,
    revealed_height INTEGER,
    status TEXT NOT NULL CHECK (status IN (
        'assigned', 'committed', 'revealed', 'agreed',
        'honest_arbitrated', 'slashed', 'equivocated',
        'missed_commit', 'missed_reveal', 'reassigned'
    )),
    PRIMARY KEY (coordinate_digest, slot_index),
    UNIQUE (coordinate_digest, account)
);

CREATE INDEX IF NOT EXISTS ix_replica_slots_account ON replica_slots(account, status);
CREATE INDEX IF NOT EXISTS ix_replica_groups_window ON replica_groups(settlement_day, window_id, pool, status);
```

#### 5.2.4 Local Coordinator Table (Excluded from `native_state.STATE_TABLES`)
```sql
CREATE TABLE IF NOT EXISTS worker_backends (
    account BLOB PRIMARY KEY,
    backend_hash TEXT NOT NULL,
    backend_json TEXT NOT NULL,
    updated_height INTEGER NOT NULL
);
```
`worker_backends` is liveness/routing telemetry (like `audit_usage`) and is kept out of the consensus `ledger_root`.

### 5.3 State Transitions

```mermaid
stateDiagram-v2
    [*] --> assigned: "create_replica_group(n, seed)"
    assigned --> committing: "First slot commits"
    committing --> revealing: "All n slots committed"
    committing --> arbitrating: "commit_deadline exceeded & >=1 committed (after max 1 reassign)"
    committing --> expired: "0 commits past deadline"
    revealing --> comparing: "All n slots revealed"
    revealing --> arbitrating: "reveal_deadline exceeded & >=1 revealed (withholders slashed)"
    revealing --> failed: "0 valid reveals or equivocation/breach"
    comparing --> spot_check: "Unanimous agree & (spot_check_selected=1 OR new_account OR zero_diff_anomaly)"
    comparing --> agreed: "Unanimous agree & spot_check_selected=0"
    comparing --> arbitrating: "Disagreement / ambiguity / optimizer or loss mismatch"
    spot_check --> arbitrated: "CPU referee confirms honest replicas"
    spot_check --> failed: "CPU referee rejects all n (all slashed + banned)"
    arbitrating --> arbitrated: "CPU referee identifies honest subset"
    arbitrating --> failed: "CPU referee rejects all revealed replicas"
    agreed --> arbitrated: "POST /challenge upheld (promoted to replayed)"
    agreed --> failed: "POST /challenge mismatch (all n reverted + slashed)"
```

### 5.4 HTTP API Surface (`src/yuki/text_dispatch.py`)

| Route | Auth | Purpose |
| --- | --- | --- |
| `POST /worker/backend` | Signed (`BACKEND_CONTEXT`), registered non-banned account | Worker advertises `text_lm.backend_fingerprint(device)` + optional `device_id` so coordinator can form diverse replica groups. |
| `GET /mining/job` | Existing (`MINING_CONTEXT`) | Returns next unclaimed slot for `account`, adding `replica_slot`, `replica_group_id`, `n_replicas`, `commit_deadline_height`, `reveal_deadline_height`. |
| `POST /text-commit` | Existing (`COMMIT_CONTEXT`) extended for v2 salted `commitment_hash` | For replicated slots: records salted `commitment_hash` in `replica_slots`; conflicting commit triggers immediate `equivocated` slash. When the `n`-th slot commits, atomically advances group to `revealing`. |
| `GET /replica-group/<coordinate_digest>` | Signed (`READ_CONTEXT`) or LAN token | Returns group phase (`assigned`/`committing`/`revealing`/`agreed`/`arbitrated`/`failed`), `committed_count`, `n_replicas`, deadlines. **Never returns peer deltas/digests before reveal closes.** |
| `POST /text-result` | Existing (`RESULT_CONTEXT` + `BODY_SHA256_HEADER` + `SignedShare` v2) | For replicated slots: requires `group.status == 'revealing'` and `reveal_nonce`; verifies `commitment_hash` preimage; runs Layer 0 checks; inserts `works(status='pending_replication', audit_mode='pending')`; archives blobs; when `n`-th reveal arrives, runs `evaluate_replica_group()`. |
| `POST /replica-group/<coordinate_digest>/resolve` | Signed registered account + LAN token (mirrors `/promote-pending`) | Sweeps deadline expirations (`missed_commit` / `missed_reveal`) and executes queued `spot_check` / `arbitrating` CPU referee replays. |
| `POST /challenge` | Existing (`CHALLENGE_CONTEXT`) | Extended to allow challenging `works` with `audit_mode = 'replicated'` while `height <= accepted_height + CHALLENGE_WINDOW_BLOCKS` and window is unsealed. Runs canonical CPU referee replay; mismatch reverts **all** agreeing slots in the group and slashes them. |
| `GET /runtime` | Existing (LAN token) | Adds `replication: {enabled, n, max_steps, spot_check_rate_bps, active_backends}`. |

### 5.5 Settlement Filtering (`NativeNode.seal_training_window`)

`seal_training_window` (`src/yuki/native_node.py:1919-2267`) enforces four invariants:

1. **Block sealing if any work/group in the window is unresolved:**
   ```sql
   SELECT 1 FROM replica_groups
   WHERE settlement_day = ? AND window_id = ? AND pool = ?
     AND status IN ('comparing', 'spot_check', 'arbitrating')
   LIMIT 1
   ```
   If present (or if `challenges.verdict = 'pending'` exists), raise `NativeNodeError("cannot seal: replica arbitration or spot-check still pending")`.
2. **Select only verified, finalized works (excluding `trusted` and `pending` unconditionally):**
   ```sql
   SELECT w.*, t.kind AS task_kind
   FROM works w
   JOIN tasks t ON t.task_id = w.task_id
   LEFT JOIN replica_groups g ON g.coordinate_digest = w.replica_group_id
   WHERE w.settlement_day = ? AND w.window_id = ? AND w.pool = ?
     AND w.status = 'audited'
     AND (
         w.audit_mode = 'replayed'
         OR (
             w.audit_mode = 'replicated'
             AND g.status IN ('agreed', 'arbitrated')
             AND g.finalized_height IS NOT NULL
             AND g.finalized_height <= ?  -- current block height (challenge window closed)
         )
     )
   ORDER BY w.accepted_height, w.work_id
   ```
3. **Fix idempotent retry denominator check (`native_node.py:1986`):** Use the exact same `status = 'audited'` + `audit_mode` + `finalized_height` predicate when verifying `stored_works == current_works` on seal retry. (Today line 1986 omits `status = 'audited'` and only checks `audit_mode = 'replayed'`.)
4. **Hard trust exclusion:** `audit_mode = 'trusted'` and `audit_mode = 'pending'` are never admitted under any configuration flag. Startup of `TextCoordinator` refuses to enable replication simultaneously with `YUKI_ALLOW_INSECURE_TRUST=1`.

---

## 6. Attack Analysis

| # | Attack Vector | Mechanism | Protocol Defense | Residual Risk & Honest Bound |
| :---: | --- | --- | --- | --- |
| **1** | **Tampered Evidence** | Worker submits valid checkpoint with altered delta, all-zero/NaN delta, forged loss trace, or altered header. | Layer 0 rejects before pairwise comparison: `precheck_evidence`, `plausibility_check`, exact `1e-7/1e-9` check of `submitted_delta` vs `_worker_model_delta(worker_ckpt, baseline)`, AdamW step/shape/finiteness check, `SignedShare` + `commitment_hash` preimage check. | None for structural/self-consistency tampering. |
| **2** | **Fine-Tune / Alternate Trajectory** | Worker skips steps, trains on different corpus slice/order, uses BF16/TF32 shortcut, or changes LR/optimizer. | Short segment (`<= 64` steps) keeps honest cross-GPU drift (`~1.85e-5`) ~35–47× below 1-step skip (`6.44e-4`). Layer 1 checks pairwise element-wise `atol`, global `relative_l2` + `cosine`, per-step `losses`, and AdamW `exp_avg`/`exp_avg_sq`. Any honest peer triggers `dispute` -> CPU referee slashes cheater. | Subtle adversarial perturbation `< 1e-4` on a single weight *after* doing honest compute gains zero compute savings (attacker already paid full GPU cost to find the honest trajectory). |
| **3** | **Wrong Backend / Backend Spoofing** | (a) Worker runs TF32/BF16 claiming FP32; (b) Two identical 3070s spoof different `backend_fingerprint` strings to claim cross-backend diversity or copy one run. | (a) TF32/BF16 diverges `1e-3..1e-2` -> fails Layer 1 -> referee slashes. (b) Rule S1 enforces strict `1e-7/1e-9` whenever reported fingerprints match; Rule S2 forces CPU spot-check when distinct claimed architectures yield bitwise `0.0` difference. Primary defense against fingerprint spoofing is random assignment + bond + spot-check `q`, not trusting self-reported headers. | Without P2 hardware attestation, a colluder with 3 wallets on 1 card could add tiny synthetic noise (`~1e-5`) to evade Rule S2; bounded solely by `p^n (1 - q)` and correlated slashing. |
| **4** | **Colluding Replicas** | One operator controls 2 of 3 (or all `n`) slots to submit agreeing fabricated deltas, or copies an honest worker's reveal. | (a) Reveal copying blocked by Phase 1 salted `commitment_hash` (reveals closed until all `n` commit). (b) `2-of-3` never settles (`k = n` unanimous) -> 1 honest peer forces CPU referee -> both colluders slashed + banned. (c) All-`n` collusion defeated economically by unpredictable `block_hash` assignment (`p^n`), post-reveal spot-check `q`, public `/challenge`, and correlated slashing (`B + U > ((1-q)/q) R`). | Residual undetected fake rate per segment is `p^n (1 - q)` if no external challenger checks. Mitigated by Sybil resistance and keeping `B + U` above the negative-EV threshold. |
| **5** | **Replay Attack** | Re-submitting an earlier segment's evidence/checkpoint, replaying another slot's signed share, or replaying HTTP upload headers. | `coordinate_digest` pins `(baseline_file_sha256, baseline_weights_digest, start_step, end_step, corpus_sha256, config_digest)`. `assignment.digest` and `SignedShare` v2 pin `(account, task_id, replica_slot)`. `commitment_hash` pins `(account, coordinate_digest, slot_index, nonce)`. `RequestLimits.first_use` + `MAX_CLOCK_SKEW` block HTTP header replay. | None within SHA-256 and ML-DSA+Ed25519 hybrid signature assumptions. |
| **6** | **Mixed `trusted` / `replicated` Window Poisoning** | Attempting to settle `trusted` work alongside `replicated` work, use a `trusted` checkpoint as next baseline, or bypass replication via `YUKI_TRUST_CROSS_BACKEND`. | `seal_training_window` SQL strictly filters `audit_mode IN ('replayed', 'replicated')` and `finalized_height <= current_height`. `TextCoordinator` refuses enabling replication with `YUKI_ALLOW_INSECURE_TRUST=1`. Next-segment baselines may only reference `replayed` or finalized `replica_groups.canonical_checkpoint_sha256`. | None in ledger accounting; operator misconfiguration is fail-closed at startup. |
| **7** | **One Honest Replica (vs `n-1` Attackers)** | `n-1` colluders submit identical fake deltas (trying to outvote the 1 honest replica) OR `n-1` colluders withhold reveals to grief the honest replica. | (a) Fake majority: `compare_replicas` detects `worst_ratio > 1.0` -> `dispute` -> CPU referee validates the 1 honest replica (`honest_arbitrated` -> `audited` + paid) and slashes + bans all `n-1` colluders. (b) Withholding: after `reveal_deadline_height`, withholders are marked `missed_reveal` (slashed + struck/banned) and the 1 revealed honest replica is validated by CPU referee and paid. | **Arbiter CPU DoS:** An attacker can force CPU replays by intentionally disagreeing, at the cost of losing their bond + account per dispute (`audit_budget_seconds` + instant ban on referee failure). |

**Single-Coordinator Trust Boundary (Explicit P1 Limitation):** In P1 (single-producer `NativeNode` + single `TextCoordinator`), a malicious *coordinator* could censor `POST /challenge`, bias assignments if it also controls the block producer, or withhold peer commits. P1 achieves verifiable, economically bounded security against **untrusted heterogeneous workers**; removing coordinator trust requires P2 BFT consensus.

---

## 7. Concrete Implementation Plan (P0 / P1 / P2)

### Phase P0 — Landed Baseline & Prerequisite Fixes (Before Wiring Replication)

**Already landed:** Schema v15 (`works.audit_mode` with `replayed`/`trusted`/`pending`), `YUKI_ALLOW_INSECURE_TRUST=1` gate, `seal_training_window` exclusion of `trusted` work.

**P0.5 Prerequisite Code Fixes & Calibration:**
1. **`src/yuki/text_work.py` (`_load_fixed_context`, lines 578–612):**
   - (Done in `2e8bf41`) `_load_fixed_context`/`_execute_fixed_segment` now use `assignment.device`; referee passes `device_override="cpu"`.
   - Add `device_override: str | None = None` to `_load_fixed_context` and `_execute_fixed_segment`: worker training and same-backend replay resolve `assignment.device`; canonical CPU referee replay explicitly passes `device_override="cpu"`.
2. **`src/yuki/text_lm.py` (`configure_determinism`):**
   - Explicitly set `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False` when CUDA is available so Ampere/Ada/Blackwell GPUs (3070/40xx/5060) never silently widen FP32 matmul drift into the `1e-3` TF32 regime.
3. **`src/yuki/native_node.py` (`seal_training_window`, line 1986):**
   - Add `AND status = 'audited'` to the idempotent retry `current_works` query so it matches line 2065.
4. **Calibration Measurement (`scripts/calibrate_cross_backend.py`):**
   - Measure `max_abs`, `relative_l2`, `cosine`, `loss_max_abs`, and AdamW `exp_avg`/`exp_avg_sq` `max_abs`/`max_rel` across `{RTX 3070 Win, RTX 5060 Win, RTX 5060 Linux, CPU fp32}` at `steps in (16, 32, 64)` for `d_model=256, batch=32, fp32`, plus 1-step-skip adversarial baselines. Lock the resulting calibrated numbers into `replication.py` before enabling P1 on testnet.
5. **P0.5 Tests:**
   - `tests/test_gpu_backend.py`: assert `_load_fixed_context` passes `assignment.device` unless `device_override="cpu"` is supplied; assert TF32 flags are disabled by `configure_determinism`.
   - `tests/test_native_node.py`: assert idempotent `seal_training_window` retry succeeds even when a `reverted` work row exists in the same window.

### Phase P1 — Core Cross-Backend Replication Protocol (Single Coordinator, Option B Local Bonds)

| File | Concrete Changes |
| --- | --- |
| `src/yuki/node_store.py` | Bump `SCHEMA_VERSION = 16`. Implement `_migrate_to_16`: rebuild `works` (add `audit_mode='replicated'`, `status` values `'pending_replication'`/`'disputed'`, columns `replica_group_id`, `replica_slot`, index `ix_works_group`); add `replica_slot`, `replica_group_id` to `tasks`; create `replica_groups`, `replica_slots`, `worker_backends`. |
| `src/yuki/native_state.py` | Add `"replica_groups"` and `"replica_slots"` to `STATE_TABLES` (and `SNAPSHOT_TABLES`). Enforce zero `REAL` columns (all tolerances as canonical decimal `TEXT`, spot-check rate as `INTEGER` bps). |
| `src/yuki/replication.py` | Upgrade `tolerance_for_steps(steps)` to refuse `steps > 64` for replicated settlement and return `{steps, atol, rtol, max_relative_l2, min_cosine, loss_atol, opt_exp_avg_atol, opt_exp_avg_sq_atol}`. Upgrade `compare_replicas()` to accept optional checkpoints/optimizer states, enforce global `relative_l2`/`cosine`, loss trace check, AdamW cross-backend check, Rule S1 (strict `1e-7/1e-9` for identical reported `backend_fingerprint`), Rule S2 (`force_spot_check` on `0.0` diff across distinct architectures), and deterministic medoid `canonical_checkpoint_index`. |
| `src/yuki/replica_protocol.py` | Add `COMMIT_DOMAIN_V2 = b"YUKI/v2/replica-commit"` binding `(account, coordinate_digest, slot_index, evidence_sha256, checkpoint_sha256, delta_digest, nonce)`. Extend `assign_replicas()` with `device_by_worker`, `backend_by_worker`, and `min_distinct_backends` diversity constraints. Add `derive_spot_check_seed(block_hash, coordinate_digest, sorted_commitments)`. |
| `src/yuki/text_work.py` | Add `replica_slot: int = 0` and `replica_group_id: str | None = None` support to `TextWorkAssignment` (v2 descriptor when replicated, v1 preserved for `replica_slot == 0`). Add `_compare_optimizer_state_cross_backend(...)` and `audit_replica_referee(...)` (runs `_execute_fixed_segment(..., device_override="cpu")` and compares against calibrated CPU-vs-GPU referee envelope). |
| `src/yuki/native_node.py` | Add `DOMAIN_NATIVE_ASSIGNMENT_V3` for `replica_slot > 0`. Add `register_worker_backend`, `create_replica_group`, `record_replica_commitment` (with equivocation detection + slash + ban), `submit_replica_work`, `evaluate_replica_group`, `arbitrate_replica_group`, `revert_replica_group`. Update `seal_training_window` (and retry query) to admit `audit_mode IN ('replayed', 'replicated')` with `finalized_height <= current_height` and block sealing while any group is `comparing`/`spot_check`/`arbitrating`. Wire standing worker bond checks via `lock_bond`/`slash_bond` (routing slashed collateral to `audit_pool` / protocol sink). Update `rollback_to` legacy path (pre-v3) alongside automatic `app_snapshots` restore for v3/v4. |
| `src/yuki/text_dispatch.py` | Update `text_dispatch_tasks` (`replica_slot`, `replica_group_id`, `UNIQUE(coordinate, replica_slot)`). Add `register_replica_group()`, `POST /worker/backend`, `GET /replica-group/<coordinate_digest>`, `POST /replica-group/<coordinate_digest>/resolve`. Extend `POST /text-commit` (v2 salted commitment), `POST /text-result` (reveal phase + `reveal_nonce` + trigger evaluation), `POST /challenge` (referee replay for `replicated` works), `GET /mining/job`, `GET /runtime`, and `worker_once()` (two-phase commit -> poll group -> reveal). Fail closed at `TextCoordinator.__init__` if replication is enabled with `YUKI_ALLOW_INSECURE_TRUST=1`. |
| `src/yuki/miner.py` | Send `POST /worker/backend` on startup/heartbeat; accept `pending_replication` receipt status without treating it as a permanent rejection; support GPU worker execution mode cleanly. |

**P1 Test Suite:**
- `tests/test_migrations.py`: v15 -> v16 migration integrity, `PRAGMA foreign_key_check`, `native_state.ledger_root_hex` + `export_snapshot`/`restore_snapshot` round-trip with populated `replica_groups` and `replica_slots`.
- `tests/test_replication.py`: global `relative_l2`/`cosine` rejection, AdamW cross-backend tolerance vs poisoned momentum rejection, Rule S1 same-fingerprint strictness, Rule S2 zero-diff-distinct-architecture spot-check flag, medoid selection determinism, `steps > 64` refusal.
- `tests/test_replica_protocol.py`: diversity-constrained `assign_replicas` (distinct account/device/backend), `COMMIT_DOMAIN_V2` round-trip and tamper rejection, `derive_spot_check_seed` sensitivity to commitment set and block hash.
- `tests/test_cross_backend_audit.py` (new): end-to-end tests covering:
  1. `R1 (n=3, k=3)` unanimous agreement -> not spot-checked -> seal blocked during `[H_acc, H_acc + 2]` -> seal succeeds at `H_acc + 3` (`audit_mode='replicated'`) -> 4 confirmations -> mint.
  2. `R2 (n=2, k=2)` early-mainnet bootstrap + elevated spot-check rate `q_boot`.
  3. `R3` solo GPU fallback -> 100% CPU referee -> `audit_mode='replayed'` -> settles.
  4. 1 honest vs 2 colluders -> `dispute` -> CPU referee -> honest paid, 2 colluders reverted + slashed + banned.
  5. All 3 colluders caught by post-reveal spot-check -> all 3 reverted + slashed + banned.
  6. All 3 colluders caught by external `POST /challenge` before seal -> all 3 reverted + slashed.
  7. Commit equivocation (two conflicting `/text-commit` hashes for one slot) -> immediate `equivocated` + slash + ban.
  8. Reveal withholding (1 of 3 misses `reveal_deadline_height`) -> withholder slashed, remaining 2 arbitrated on CPU and paid.
  9. Mixed settlement window (`replayed` + finalized `replicated` + unfinalized `replicated` + `trusted` + `pending_review`) -> only `replayed` and finalized `replicated` enter manifest.
  10. Reorg rollback (`rollback_to(H)`) restores `replica_groups` and `replica_slots` with matching `ledger_root`.

### Phase P2 — Multi-Validator Consensus, Option A Locked Balances & Decentralized Referees

| Area | Target Files | Concrete Changes |
| --- | --- | --- |
| **Option A Locked Balances** | `src/yuki/accounts.py`, `src/yuki/native_node.py` | Move per-account `locked` collateral into `AccountRegistry` canonical serialization (versioned at activation height per `docs/bond-locked-balances-design.md`) so independent validators verify bond locks in `state_root` and cannot diverge on spend admission. |
| **Consensus-Anchored Seeds & Censorship-Resistant Challenges** | `src/yuki/consensus/`, `src/yuki/native_node.py` | Anchor `assignment_seed` and `spot_check_seed` to BFT-finalized block headers (removing single-producer seed bias) and include `/text-commit`, equivocation proofs, and `/challenge` transactions on-chain so a coordinator cannot silently drop challenges. |
| **Decentralized Referee Market** | `src/yuki/audit_economy.py`, `src/yuki/native_node.py` | Route `spot_check` and `arbitrating` tasks to registered independent CPU/GPU auditors via `audit_economy.assign_pair` (junior/senior pairing + `issue_audit_task`), funded from `audit_pool` + slashed collateral. |
| **Sybil & Attestation Hardening** | `src/yuki/native_rpc.py`, `src/yuki/accounts.py` | Replace admin-only `bind_device` with registration-time Sybil friction (GPU/TPM attestation or PoW challenge) and automatic per-device account caps at `POST /register`. |
| **Calibration Governance** | `docs/cross-backend-calibration.md`, CI workflow | Publish reproducible cross-architecture calibration vectors (NVIDIA Ada/Ampere/Blackwell, AMD ROCm if added later) as versioned protocol parameters rather than ad-hoc environment variables. |
