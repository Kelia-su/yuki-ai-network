# Job bundle / data range / GPU probe

This is a controlled testnet probe, not a mainnet result. It checks the
VPS-only design:

```text
VPS sends only a small job descriptor
worker fetches a public dataset slice by HTTPS Range
worker verifies the slice SHA256 and caches it locally
worker runs the fixed TextWork segment on GPU/CPU
worker returns evidence/delta/checkpoint digests
VPS compares same-slice results across cards
```

## Components

```text
scripts/job_bundle_probe.py
  local protocol probe: local HTTP Range, least-squares toy fit, tamper/replay tests

scripts/job_bundle_train_probe.py
  real public HTTPS dataset + datafetch + text_work.run_worker_segment

src/yuki/datafetch.py
  HTTPS-only, host allowlist, IP policy, Range fetch, SHA256 cache, retries

scripts/gpu_worker_pool.py
  multiprocess worker pool, prefetch, result files, optional nvidia-smi sampling
```

## Real public data + real TextWork

Dataset: Tiny Shakespeare (public, public-domain text):

```text
https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

On 154 (Linux, RTX 5060), a 131072-byte slice was fetched by HTTPS Range,
verified, cached, and trained by two independent workers. Both evidence files
were byte-for-byte compatible at the evidence comparison level:

```text
job bundle bytes            1024
result bytes (2 replicas)   10222881
evidence b64 bytes          10227616
worker fetch bytes          262144
cache hits                  0 (first run)
comparison                  consensus, max_abs=0.0
```

The same probe with a public slice ran successfully on CUDA. The local machine
cannot resolve this URL directly because its transparent proxy returns
`198.18.x` fake IPs; `datafetch` correctly rejects those non-global addresses.
This is an environment limitation, not a bypass.

## Signed descriptor

`src/yuki/job_bundle.py` defines a canonical `yuki-job-bundle/v1` envelope.
The VPS signs the canonical descriptor with a hybrid key; a worker verifies it
against a pinned VPS public key before parsing jobs or fetching data.

Local signed probe (2 replicas, cached slice):

```text
bundle_bytes   8837
comparison     consensus, max_abs=0.0
```

154 public signed probe (2 replicas, fresh worker cache):

```text
bundle_bytes       8789
worker fetch       131072
cache_hits         0
comparison         consensus, max_abs=0.0
```

The signature adds about 8 KiB because it carries the hybrid public key and
signature. In production the worker pins the signer key out of band; a bundle
signed by another key is rejected before any URL is opened.

## Cross-card measurements

Shared baseline, shared 131072-byte public slice, same assignment/config:

### Production-shaped config

```text
d_model=128, n_layer=2, n_head=4, d_ff=512
context=128, batch=16, lr=3e-4
baseline_steps=4
```

4-step segment, 3070 vs 154 5060:

```text
max_abs       9.215343e-07
worst_ratio   0.0092
status        consensus
```

32-step segment, 3070 vs 154 5060:

```text
max_abs       1.1696656e-05
worst_ratio   0.1170
status        consensus
```

This is consistent with the historical 32-step fp32 cross-device value
(`1.365e-5`) and passes the current 64-step `atol=1e-4` policy.

### Toy config caveat

A smaller probe (`d_model=64, lr=1e-2, 2 steps`) showed:

```text
max_abs       2.192429e-04
status        ambiguous
```

under the same 1e-4 envelope. This means the tolerance is **configuration
dependent**; it cannot be inferred from one model/lr/dtype. Production-shaped
32-step data is the relevant reference here, but a broader matrix is still
needed.

## GPU utilization

154 RTX 5060, one worker, production config, 64-step segment, sampled with
`nvidia-smi` every 0.2s:

```text
utilization_gpu   100% for the sampled training window
memory_used       ~2310 MiB at start, ~2665 MiB during training
```

So one real 64-step fixed segment can already fill this 5060 during compute.
The remaining utilization gap is between jobs: data fetch, evidence upload,
baseline load and process startup. That is what a multi-worker pool/prefetch
addresses.

Clean offline-bundle run on 154 (PRL stopped, no parent network, warm baseline):

| workers | wall | util avg | util max | mem max |
|---|---:|---:|---:|---:|
| 1 | 18.8s | 0.9% | 8% | 360 MiB |
| 2 | 19.3s | 6.7% | 76% | 715 MiB |
| 3 | 20.6s | 9.0% | 94% | 1070 MiB |

Aggregate throughput scales from ~0.053 to ~0.146 segments/s at 3 workers
(~2.75x). The average utilization is dominated by evidence base64 serialization
and Python/IO around short 64-step bursts, not GPU kernel time.

## Anti-cheat

Real evidence, 3 replicas, one worker adds `+0.01` to one delta tensor:

```text
status     dispute
outlier    2
max_abs    0.01
```

2-replica case:

```text
status     ambiguous
```

That matches the rule: with two replicas there is no way to tell which one is
wrong; a third replica identifies the outlier.

## Worker pool real backend

`scripts/gpu_worker_pool.py` now runs the real backend by default: each worker
fetches its job's byte range through `yuki.datafetch`, runs the fixed
`text_work.run_worker_segment` segment in `<out>/work/<job_id>/<attempt-uuid>`,
and returns digest-only result metadata plus on-demand evidence artifacts:

```text
out/results/<job_id>.json             result + digest chain
out/artifacts/<job_id>/<attempt>.bin  transferred evidence bytes
out/work/<job_id>/<attempt>/result.pt worker checkpoint
```

Example:

```bash
python scripts/gpu_worker_pool.py run \
    --real-backend --allow-hosts raw.githubusercontent.com \
    --workers 2 --device cuda --bundle bundle.json \
    --cache-dir /srv/slice-cache --out /srv/pool-out
```

The real bundle keeps `job_id`/`slice_sha256` and adds `source_url`,
`byte_start`, `byte_length`, `baseline_path`, `baseline_file_sha256`,
`baseline_weights_digest`, and the fixed `assignment` (task/account/config,
corpus and baseline digests, start/end step, device, optimizer). Legacy dry-run
fields are optional in real mode and are derived from the assignment.

Evidence is digest + path by default; `--include-evidence` embeds base64 for
tests/small jobs, and `load_evidence(result, out_dir=...)` re-reads and verifies
the artifact on demand. The parent re-reads every artifact it verifies.

## NativeNode signed bundle

`NATIVE_JOB_BUNDLE` is now a consensus transaction. The ledger verifies the
canonical `yuki-job-bundle/v1` signature, binds the sender account to the
signer key, rejects duplicate/tampered bundles, and `NATIVE_REPLICA_GROUP` can
reference a `bundle_digest`; the group signature binds that digest and the
assignment id must be one of the registered jobs. The signed bundle must carry
`chain_id == tx.chain_id`, and a chain configured with `native_network` also
requires the signed network to match. Optional `native_bundle_signer` and
`native_network` are included in `params_hash` only when non-empty. Legacy
groups without a bundle digest are unchanged.

## VPS submission into consensus

`src/yuki/job_bundle_submit.py` builds and signs the `NATIVE_JOB_BUNDLE`
transaction and submits it through a real `ConsensusNode.submit_transaction`
mempool (or applies it through `Chain.produce_block`). It pre-flights signer
registration/key/nonce/allowlist, rejects a bundle whose signed `chain_id` (or
configured `native_network`) does not match before touching the mempool, guards
against driving blocks on a live/persistent node, drives one block, verifies
ledger state (bundle digest, signer, job ids, changed root), and removes the tx
from the mempool if block production fails.

```bash
PYTHONPATH=src python scripts/job_bundle_consensus_probe.py
PYTHONPATH=src python scripts/job_bundle_consensus_probe.py --submit-node
```

Both paths report `ok: true`, duplicate replay rejection, and unchanged state
after the rejected replay. This is a **single-node local ledger transition**:
no BFT precommit certificate and no P2P gossip are claimed.

## DNS rebinding hardening

The default `datafetch` path now pins one validated address per URL:
resolve once, check every answer, connect to the pinned IP, keep TLS SNI and
certificate hostname verification on the original hostname, and re-resolve and
re-pin every redirect hop. `--` legacy injected-opener paths remain for tests.
Residual: system CA trust, no certificate pinning, single pin/no failover.

## Work/worker count

`job_bundle_train_probe.py` accepts `--workers N` as an explicit alias for
`--replicas N`; `gpu_worker_pool.py` already exposes `--workers N`. Both are
validated and deterministic.

## Limits

```text
probe scripts drive a single-node local ledger, not BFT/P2P finality
TLS uses system CA store; no certificate pinning
pinned transport keeps one address and has no failover
datafetch enforces a total wall-clock deadline, cache budgets, and Content-Range
promotion no longer accepts arbitrary registered accounts
job_bundle_train_probe still returns full evidence for cross-card comparison;
  gpu_worker_pool uses digest-only + on-demand artifacts
probe still carries a local baseline path (not a remote baseline locator)
mixed dtype policy is not yet calibrated
```

## Next

1. Wire `load_evidence`/evidence-path results into the VPS dispute path.
2. Run the mixed-dtype matrix; 128-step fp32 production policy is enabled from
   the measured 3070/5060 `2.65e-5` result.
3. Add BFT/P2P finality coverage for the bundle transaction (currently only
   local ledger transitions are proven).
4. Add certificate pinning / multi-address failover if required.
