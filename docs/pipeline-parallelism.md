# Pipeline Parallelism for Yuki AI Network

> **Status: planned, not implemented.**
> The coordinator currently serves all payloads centrally.
> Phases 1–2 (external object store redirect + delta zlib compression) are
> implemented and deployed.  This document describes the Phase 3–4 roadmap.

---

## 1. Current Architecture

```
Coordinator (VPS)
│  ├─ /text-input/{sha}  → serves baseline .pt (100 MB – 4 GB)
│  ├─ /text-input/{sha}  → serves corpus (10 – 200 MB)
│  └─ /text-result        ← accepts evidence (delta npz, zlib-compressed)
│
├── Miner A  downloads full baseline → trains K steps → uploads delta
├── Miner B  downloads full baseline → trains K steps → uploads delta
└── Miner N  downloads full baseline → trains K steps → uploads delta
```

**Bandwidth profile per miner per assignment:**

| Direction | Payload | Typical size |
|-----------|---------|-------------|
| Download | Baseline checkpoint (.pt) | 100 MB – 4 GB |
| Download | Corpus (text tokens) | 10 – 200 MB |
| Upload | Delta evidence (top-k + int8 + zlib) | 5 – 50 MB |

The coordinator is a single-point bottleneck: N miners each download the
full baseline independently.  With Phase 1 (object store redirect) this
bottleneck moves to the object store, which can be a CDN or distributed
bucket.  Phase 2 (zlib) reduces evidence upload by 3–5×.  But baseline
download still scales linearly with miner count.

---

## 2. IOTA Reference

Macrocosmos SN9 published **IOTA** (Incentivized Orchestrated Training
Architecture) in July 2025 (arXiv:2507.17766).  The key idea:

> Instead of every miner holding the full model, the model is split into
> P pipeline stages.  Each miner holds only one stage (a contiguous shard
> of transformer layers).  During a forward pass, activations flow from
> stage 0 → 1 → … → P−1 peer-to-peer; during the backward pass,
> gradients flow in reverse.  Each miner computes and submits a delta
> for its own shard only.

Bandwidth reduction for a 1 B-parameter model split across 8 workers:

| Item | Without pipeline | With pipeline (8 stages) |
|------|-----------------|--------------------------|
| Baseline download per worker | 4 GB | 500 MB |
| Activation traffic per forward pass | 0 | batch × seq × d_model × 2 B |
| Delta upload per worker | ~50 MB | ~6 MB |

IOTA additionally uses activation compression (quantized fp8) to reduce
inter-stage activation traffic.

Reference: Macrocosmos (2025). *IOTA: Incentivized Orchestrated Training
Architecture*. arXiv:2507.17766.
GitHub: https://github.com/macrocosm-os/IOTA

---

## 3. Yuki Pipeline Parallelism Design

### 3.1 Shard assignment

Add two columns to `text_dispatch_tasks`:

```sql
ALTER TABLE text_dispatch_tasks ADD COLUMN stage_index INTEGER NOT NULL DEFAULT 0;
ALTER TABLE text_dispatch_tasks ADD COLUMN total_stages INTEGER NOT NULL DEFAULT 1;
```

The coordinator assigns each registered worker a `(stage_index, total_stages)`
pair.  Workers with the same `task_id` but different `stage_index` form one
pipeline group.  The assignment descriptor (`TextAssignment`) gains matching
fields; `coordinate_digest` already makes each (account, step_range, stage)
unique.

### 3.2 Activation passing

Forward pass:
```
Stage 0  →  activations (fp16/fp8)  →  Stage 1  →  ...  →  Stage P-1
```

Activations are passed **peer-to-peer**, not through the coordinator.
This requires direct miner connectivity — the p2p layer already built in
`src/yuki/consensus/p2p.py` provides the TCP socket infrastructure.

Activation tensor size per forward pass:
```
bytes = batch_size × seq_len × hidden_dim × dtype_bytes
      ≈ 32 × 2048 × 1024 × 2  (fp16, typical)
      = 134 MB per micro-batch
```

With activation compression (fp8 quantization):
```
bytes ≈ 32 × 2048 × 1024 × 1 = 67 MB per micro-batch
```

Backward pass: gradients flow in reverse (Stage P-1 → … → Stage 0).

### 3.3 Delta aggregation

Each stage worker submits a delta for its own layer shard only.
The coordinator receives P partial deltas and aggregates them into a
single full model delta using the existing DiLoCo outer-loop:

```python
# Pseudo-code — coordinator aggregates shards
full_delta = {}
for stage_i in range(total_stages):
    shard_delta = receive_delta(stage_i)
    full_delta.update(shard_delta)   # non-overlapping layer keys
apply_outer_sgd(model, full_delta)
```

### 3.4 Verification

An audit samples one **complete pipeline run** end-to-end:

1. The auditor requests all P stage workers to re-run their shard with a
   fixed random seed.
2. Each stage's output activations are collected and passed to the next.
3. The final loss and delta digest are compared to the submitted values.

This is more expensive than the current single-worker audit but can be
parallelized across auditor nodes.

### 3.5 Prerequisites

- Workers must reach each other directly over TCP (p2p).  `consensus/p2p.py`
  provides this; it needs to be exposed to the miner process.
- The miner (`src/yuki/miner.py`) needs a `--stage-index` and
  `--peer-endpoints` flag for activation handoff.
- The coordinator needs to orchestrate stage start synchronization
  (all P stages must begin the forward pass simultaneously).
- Challenge/audit protocol must be extended to cover multi-stage replays.

---

## 4. Implementation Roadmap

| Phase | Description | Complexity | Depends on |
|-------|-------------|-----------|------------|
| **1** (done) | External object store redirect (`--object-store-url`) | S | — |
| **2** (done) | zlib outer compression on delta evidence | S | — |
| **3** | Stage-aware task registration + per-shard delta submission | L | Schema migration, assignment descriptor extension |
| **4** | P2P activation passing between miners + multi-stage audit | XL | Phase 3, p2p layer, miner protocol extension |

Phase 3 estimated effort: 2–3 weeks (1 engineer).
Phase 4 estimated effort: 6–10 weeks (2 engineers); requires production p2p
network between miners (currently only coordinator-to-miner communication
is supported).

---

## 5. Bandwidth Reduction Summary

| Optimization | Reduces | Factor | Phase |
|---|---|---|---|
| Object store redirect | Baseline download bottleneck on coordinator | ∞ (offloaded) | 1 |
| zlib on delta evidence | Evidence upload size | 3–5× | 2 |
| Pipeline sharding (P=8) | Baseline download per miner | 8× | 3–4 |
| Activation compression (fp8) | Inter-stage activation traffic | 2× | 4 |
