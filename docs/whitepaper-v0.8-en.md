PROJECT WHITEPAPER — Concept, Issuance and Technical Feasibility

# Yuki AI Network

A Community-Driven Distributed AI Network

Whitepaper v0.8, December 2026 — Implementation Revision 1

This edition uses YUKI as its sole asset. Contribution statistics are not assets; free quotas are rate limits. Security Revision 1 (v0.7) added a proposed native self-custody wallet, post-quantum hybrid authorization and lightweight settlement. There is no custody, issuance or settlement partner. These additions are engineering designs, not implemented features. Sections 4–6, 14, 16 and 20–25 define their boundaries; Appendix B records outstanding validation.

Revision 2 (proposal, carried from v0.7): the settlement day is a 100-block epoch; gross issuance splits
1% protocol and 1% audit, leaving 98% for work; only redemption burns reduce supply;
monetary recovery is four blocks; the solo
deployment pool is replaced by one work pool with a dynamic training/inference split and
the audit-duty economy of Section 16A. The settlement split, audit-pool payouts,
256-step limit, challenge deadline, bans and device binding are implemented in the
testnet code; coordinator pairing and full timing automation remain proposed.

> **Zero-premine amendment:** The 306,300 Genesis allocation in this v0.7
> document is superseded. Current policy sets the Genesis allocation to **0
> YUKI**. The 306,300 table and references below are retained as v0.7 history
> under "v0.7 Genesis Allocation (Historical)" in the Version Notes,
> not as the active allocation. No retroactive claim, conversion or
> testnet-to-mainnet mapping exists.

> **v0.8 Implementation Revision 1 — December 2026.** This revision records
> mechanisms implemented in the testnet code since v0.7 was published. No new
> design proposal is introduced; every item below describes code that exists and
> has passing tests. Changes:
>
> - **Section 5**: coordinate-wise median / trimmed-mean delta aggregation
>   (`src/yuki/aggregate.py`) added as the default multi-node merge strategy;
>   top-k delta sparsification and int8 quantisation (`src/yuki/delta_codec.py`)
>   added as an opt-in bandwidth reduction.
> - **Section 6**: per-step Merkle certificates and O(log K) bisection auditing
>   (`src/yuki/step_cert.py`, `GET /text-bisect-step`) added; attack-injection
>   results updated (8 attack types, all blocked).
> - **Section 16A.5**: delta commit-reveal extension (schema v39) added;
>   `YUKI_COMMIT_REVEAL=1` enables mandatory delta-digest binding at commit time.
> - **Section 18.4**: testnet token symbol `tYuki` clarified.
> - **Section 16.3**: genesis allocation table moved to Version Notes.

| Document Status |
| --- |
| This document describes design intentions, parameter hypotheses and launch boundaries. It is not an offer, investment advice or a return promise. Only explicitly identified external sources were checked; project code, funds, identities, partnerships and performance were not independently tested. Freeze numerical proposals and pass acceptance before production issuance or services. |

## Abstract

Yuki AI Network aims to organize distributed GPUs into a community computing network that performs real AI work. Community nodes submit accepted training results and receive YUKI, the sole network reward asset, under published issuance rules. Accepted steps, processed tokens and verification records support contribution measurement and reward calculation; they are not balances, redemption vouchers or promises of future services. Users without GPUs may eventually receive free chat quotas subject to capacity and budget.

The initial system is a centralized experimental network with an accountable operator maintaining scheduling, verification and records. Founder-owned hardware may support research, benchmarking and verification but receives no production contribution rewards. Production training and public inference capacity come from community nodes; operator verification hardware is excluded from community inference capacity. Closed tests and the public testnet use separate environments and valueless test YUKI, creating no rights to production assets.

The initial phase covers training and evaluation, with no public chat. Chat opens only when model stability, sustained inference capacity, privacy and security acceptance, and an actual operating budget all pass their gates. Capacity is measured under end-to-end service workloads, rather than registered GPU counts or single-card peaks. New requests stop when capacity is insufficient.

The operating location, legal entity and applicable jurisdictions remain unverified. The architecture has no custody, issuance or settlement partner: users are intended to control their own asset keys. Small-model collaboration and isolated testnet validation come first. Self-custody does not establish regulatory exemption. Production issuance, transfers and YUKI service redemption require separate legal, funding and engineering launch gates; test progress does not trigger them automatically.

## 1. Vision

Enable individuals, former miners and small computing providers to contribute idle hardware to model development, while allowing people without GPUs to use the results. The project intends to release weights, inference code, training methods and evaluations for its models, subject to model and data permissions.

The long-term aim is a sustainable collaboration network built around distributed training, open research and online inference. Progress is measured by verifiable computation, reproducible results and actual user demand.

Contributors should be able to inspect accepted work and reward shares. YUKI rewards vary with issuance and total eligible contributions; there is no guarantee of cost recovery, market price or fixed income. Non-asset contribution statistics do not automatically create service entitlements. Ordinary users' free quotas are independent of contribution records.

## 2. Core Objectives

- Test heterogeneous node collaboration, disconnection recovery and model aggregation over the Internet.

- Maintain inspectable contribution statistics, acceptance decisions and appeal records.

- Validate single-asset YUKI issuance and proportional distribution, keeping contribution statistics, reward settlement and free rate-limit quotas distinct.

- Prioritize training: initially validate training and evaluation without opening public inference when capacity is insufficient.

- Open services against measured capacity and safety conditions: upgrade only after sustained compliance, and downgrade when capacity or safety fails.

- Publish models, training records and technical reports for independent reproduction and comparison.

- Decide whether to launch production issuance and restricted transfers only after the entity, jurisdiction, legal assessment and execution capability are established.

## 3. Design Principles

GPU nodes follow the same admission rules. Compatibility is determined by memory, numerical precision, network performance and benchmarks. Settlement rules and effective dates are announced in advance. Versioned tasks, checkpoints and reassignable work provide resilience, with verification, retry and communication overhead recorded. Public metrics are aggregated to avoid exposing node addresses, precise locations or user content.

This edition specifies five principles:

- Separate roles: the operator is responsible for research and verification and may recompute work on its own hardware, without receiving production issuance shares. Community nodes supply production training and public inference. Operator hardware must not masquerade as independent nodes, and verification resources must not be counted as chat capacity.

- Training first: the initial network is for training. Public chat remains closed until inference capacity qualifies. Control-plane CPUs do not substitute for inference merely to provide an interface, and the project does not turn an open model into an API rental business.

- One asset: YUKI is the sole proposed reward asset. Accepted work is correctable statistical information, and free quotas are periodic rate limits. Neither may be traded, transferred, withdrawn, accumulated for redemption or mapped to YUKI.

- Rules before work: task configurations, measurement rules, acceptance and appeal windows, issuance caps, pool allocations and fee versions are published and frozen before tasks begin. Changes apply only to future work; price changes do not retroactively alter settled rewards.

- Isolate testing: closed tests, the public testnet and production use different identifiers, keys, databases and wallets. Test balances are reset, never migrated or redeemed, and do not determine airdrops, allowlist priority or production rewards.

## 4. System Architecture

| Module | Initial Responsibility |
| --- | --- |
| Scheduling and queue | Admission, lease fencing, dispatch, retries and round freezing |
| Community workers | Training/evaluation; separately approved future inference |
| Controlled verification and aggregation | Recompute, aggregate and evaluate on owned/controlled hardware; separate budget, no production rewards |
| Contribution events | Non-asset statistics, acceptance, appeals, append-only corrections and frozen snapshots |
| YUKI execution | Native self-custody and protocol execution proposed; simulation first, consensus and independent authorization await acceptance |
| Model/data repository | Permissions, weights, checkpoints, evidence and versions |
| Website and gateway | Training/capacity/issuance status; free rate-limit quotas, chat only after gates pass |

Table 1. Modules and Initial Responsibilities

The initial VPS runs the control plane: scheduling, accounts, verification orchestration, contribution records and the website. It runs neither training models nor public inference models. Models and artifacts use separate object storage. Model-based recomputation, evaluation and parameter aggregation run on separately budgeted operator verification hardware or controlled executors. GPU work must not be hidden inside a small VPS budget.

The proposed direction is a native YUKI account and execution protocol with user-controlled wallets, without an EVM-wallet dependency or partner custody. Consensus, validator admission, finality and execution rules are not yet specified or implemented. The operator prepares frozen settlement manifests but must not hold user asset keys. Issuance authority and treasury permissions are distinct protocol roles requiring the reviews in Section 23. Initial research remains centralized testing; training acceptance is not chain consensus, and recording a result on-chain does not prove training occurred.

### 4.1 Computation, Authorization and Settlement Boundaries

Keep GPU training, aggregation, evaluation and artifact distribution off-chain. The proposed chain stores account/key state, asset transfers, authorized issuance, final settlement commitments and necessary audit digests. Wallet authorization, chain consensus, task scheduling, computation verification and data availability are separate security responsibilities. Post-quantum transaction signatures protect authorization only; they do not establish useful-work correctness, consensus safety or a fully post-quantum network.

## 5. Distributed Training

After capability testing, nodes claim leased work units. Each task manifest fixes initial model and optimizer state, data version and shard, effective-token definition, code and container digests, seed, local steps, precision, microbatch size, accumulation, deadlines and acceptance-rule version. The work-unit ID hashes these semantic fields. Each lease also has an increasing generation; an old lease cannot overwrite a newer result.

The initial experiment uses synchronous local training on one small model with identical parameter shapes. Nodes start from the same base revision and specified optimizer state and run the same number of local steps. A round plans N independent work units and requires K=max(2, ceil(0.6N)) accepted submissions. No multi-node round starts with N<2. The selected set freezes when all results arrive or the deadline is reached. Aggregation requires at least K accepted results; otherwise abort or reassign the round. One node cannot stand in for multi-party collaboration.

Aggregation is weighted by preassigned, accepted effective training tokens n_i, excluding padding: θ_new=Σ(n_i θ_i)/Σn_i. Multiple local steps make this a parameter-averaging experiment, not synchronous gradient descent or DiLoCo. Optimizer states are reset under task rules rather than blindly averaged. A candidate enters staging and is released only after frozen-set evaluation and safety checks; failure preserves the previous revision with reasons recorded. Late or stale-base updates never roll into the next round. Accepted, timely independent work may settle under Sections 14 and 16; infrastructure aggregation failure alone does not invalidate valid labor. DiLoCo remains a future experiment [1].

**Byzantine-fault-tolerant aggregation.** The reference implementation uses coordinate-wise median aggregation (`aggregate_median` in `src/yuki/aggregate.py`) as the default multi-node merge strategy, selectable via `YUKI_AGGREGATION_METHOD=median`. Trimmed-mean is available as an alternative (`YUKI_AGGREGATION_METHOD=trimmed_mean`, `YUKI_AGGREGATION_TRIM=0.2`). Under coordinate-wise median, one adversarial node cannot displace the aggregate by more than its per-coordinate rank allows: for N nodes, a single adversary controls at most rank-1 of the sorted values per coordinate. This bound holds regardless of the adversary's magnitude. Neither method is yet wired end-to-end in a live multi-node round; both are testnet-ready implementations awaiting the external-node gate of Section 7 and the aggregation-convergence evidence of Appendix B02.

**Delta compression.** The evidence wire format supports optional top-k sparsification with int8 quantisation, implemented in `src/yuki/delta_codec.py`. When `delta_codec="topk"` is set in `encode_evidence`, only the fraction of coordinates with the largest absolute magnitude (default 5%, controlled by `delta_topk_fraction`) are transmitted; retained values are optionally quantised to int8 with a per-tensor symmetric scale (`delta_quantise=True`). The codec embeds an analytic relative-L2 error bound in the evidence header; `audit_worker_result` enforces that this bound is within the backend tolerance envelope (`max_relative_l2` from `delta_tolerance_for_backend`) and rejects evidence where the declared bound exceeds tolerance or is inconsistent with the encoding. Compression reduces delta upload size to approximately 5–10% of uncompressed size at negligible accuracy cost on typical parameter tensors. The codec is opt-in and off by default; existing evidence without the codec field parses identically to v0.7.

A task result binds the work-unit ID, lease generation, model/data/code digests and artifact digest to its authenticated submission. Short-lived worker credentials may submit work but cannot transfer assets. Validated contributions enter the existing appeal and freeze workflow before any batch commitment. Timeout reassignment, checkpoint recovery and duplicate handling retain the rules above; adding signatures does not turn claimed steps into verified computation.

## 6. Verification of Useful Computation

Verification combines inexpensive checks on every submission with budgeted computational review. The first checks ownership, leases, digests, size, shape, finite values, revisions and duplicates. The second reruns selected steps on controlled executors, evaluates independently and investigates abnormal updates. Manifests and loss curves are node claims. Hashes establish content consistency, not the number of steps actually executed.

Sampling provides limited confidence, not trustless proof of useful computation. Risk-based review is stricter for new nodes and unusual submissions. Dispatch pauses if the complete verification budget is unavailable. Hidden evaluation sets are not assumed immune to leakage. The following controls work together:

- Independent review: duplicate executions are dedicated verification work with distinct execution IDs, paid from the operating budget and excluded from training rewards. Initial sampling may test 10%–20%; new nodes and high-risk submissions initially receive full review. Publish actual rates, sampling methods and confidence intervals.

- Safety response: initially there is no YUKI bond or automatic slashing. Suspected fraud is quarantined, new assignments paused, evidence retained and appeals allowed. Only fraud confirmed by review invalidates contributions that have not reached final settlement. A reviewer's disagreement with a node is not itself proof of cheating.

- Acceptance limits: an individual node's loss need not decrease, and local updates need not exactly match a reference direction. Calibrate numerical tolerances against honest cross-device baselines; anomalies trigger review. Model-release quality and acceptance of labor are separate decisions. Increase task value only after attack-injection, false-rejection and missed-detection experiments pass.

Before freezing, append correction events to update statistics and shares. Problems found after freezing retain the original manifest and require a discrepancy and incident report. YUKI already confirmed or transferred on-chain cannot be assumed retractable. Recovery, freezing or compensation requires legal authority and actual execution capability. Editing database balances must not conceal on-chain discrepancies.

Random challenges should bind a submission to its assigned work, round and fresh challenge rather than merely request another signed loss curve. Freeze challenge timing and sampling rules before experiments, and test copying, replay, selective submission, poisoning and collusion. Gradient shape, finite-value and distribution checks are screening tools. Numerical tolerances and detection rates require honest-device baselines and adversarial experiments; general-purpose zero-knowledge training proofs and fully trustless verification remain research topics.

**Step certificate and bisection auditing.** Every training step produces one step certificate: a 72-byte commitment with the layout `step_index (8B, big-endian uint64) | batch_seed (32B, SHA-256 of sample-start indices) | weights_hash (32B, SHA-256 of fp32 model weights after the optimizer step)`. After K steps the worker builds a Merkle tree (RFC 6962-style with domain separation: `SHA-256(0x00 || DOMAIN_LEAF || data)` for leaves, `SHA-256(0x01 || DOMAIN_NODE || left || right)` for internal nodes) over the K leaf hashes and embeds the 32-byte root in the evidence header as `step_merkle_root`. Source: `src/yuki/step_cert.py`.

An auditor reruns the same segment deterministically and computes its own root. If the roots match, every intermediate weight state and input batch agreed — the segment is verified without comparing weight tensors. If the roots differ, the arbiter issues O(log K) sub-root queries via `GET /text-bisect-step?work_id=X&lo=L&hi=H` to locate the first diverging step, then verifies only that one step in detail. For K=32 steps, the worst-case bisection costs 5 sub-root queries plus 1 step replay instead of a full 32-step replay. The coordinator stores auditor leaf data as a flat blob (4-byte count + K × 72 bytes) keyed by its SHA-256 in the `accepted/` blob store; the `works` table carries a `step_leaf_digest` column (schema v38) pointing to this blob. Source: `src/yuki/text_dispatch.py`.

Security argument: a worker cannot forge a root matching the auditor's root unless every leaf is identical, requiring a SHA-256 collision (probability ≤ 2^-256 per attempt). Attack-injection results as of December 2026: 8 attack types tested in `tests/test_audit_cheat_attacks.py` — fp16 rounding, fp16-scale noise, scaled delta ×0.9999, zero delta, wrong steps, optimizer skip, stale evidence, and fp16-vs-referee — all blocked; honest delta regression passes. The fp16-quantisation guard (`_reject_fp16_quantised` in `parse_evidence`) intercepts fp16-disguised deltas at parse time before the replay runs.

## 7. Bootstrapping and Fair Participation

Closed validation may use founder GPUs, CPU simulation and volunteer external GPUs. Disclose research and verification roles and their separate costs. Test statistics and test YUKI never enter production. If independent external GPUs are insufficient, extend testing or narrow the experiment; do not claim an open network has been validated.

Publish admission, queuing, measurement, simulated rewards, start/stop and appeal rules before public testing. Production reward accounts start at zero, with no retroactive credit for test work. Team genesis allocations in Section 16 must be disclosed separately from node rewards. Zero starting reward balances do not cancel disclosed team genesis allocations.

At least two mutually independent external GPU nodes must complete the same training round and recovery tests before public training tests begin. Operator hardware may validate single-machine workflows first, but cannot replace independent-node experiments or inflate independent participant counts.

Founder hardware supports research, benchmarking, controlled evaluation and verification, outside the production reward pools. Future team participation as rewarded nodes requires prospective rule changes, disclosure of affiliation and independent verification. A common controller must not be hidden behind a claimed independent third party.

## 8. AI Models

Yuki Genesis is the initial experimental model name. Start with a controllable small model, limited public data or permitted fine-tuning of a licensed base model. Reports distinguish original training, third-party base models and fine-tuning. Later model sizes depend on available compute, data permissions, evaluations and inference costs. The website uses only stable models that have passed evaluation and deployment tests.

The model repository is intended to publish model cards, weights or adapters, instructions, licenses and main experiment configurations, retaining representative past revisions for comparison.

Release weights, inference code, training configurations and evaluations where licenses permit, so users can self-host. Website chat is a future network service, separate from local experiments and offline evaluation. L0 has no public demo, paid API or commercial hosting entry point.

## 9. Community Platform

The website is intended to show training, capacity, contribution statistics, simulated or production issuance status and model downloads. Chat is added only after Section 10's conditions pass. Contributors can inspect submissions, reviews, frozen snapshots, YUKI settlements and transaction states. Non-asset statistics must not appear as redeemable balances. External tasks require data permissions and verification funding first.

The issuance dashboard separates theoretical caps, frozen denominators, protocol fees, training/inference pools, unissued amounts, confirmed minting, pending transactions and burns. Test environments prominently say that test assets have no value. Shares pending review must not be shown as received assets.

## 10. Distributed Inference and Opening Gates

Training and inference are voluntarily supplied by the same community hardware pool, but GPU time, memory and network resources must be reserved separately. A node counts only for periods with reserved inference resources and successful probes. A GPU cannot count at full capacity for both training and inference simultaneously. Operator verification devices are excluded.

### 10.1 Training First

Public inference is initially disabled. Upgrades through L1–L3 require capacity, privacy/security, model-quality and funding gates to pass for 14 complete consecutive UTC days. After three complete consecutive days below capacity requirements, downgrade to the highest still-qualified level. Probe failure, no available nodes, leakage risk or exhausted budget immediately stops new requests, without waiting three days. In-flight requests finish only when safe and funded; otherwise terminate them and release unused reservations.

### 10.2 Defining Capacity

Use versioned end-to-end benchmarks specifying the target model, quantization, context length, input/output length distributions, batching and latency targets. Sample every ten minutes; missing samples mean unavailable capacity. Count only qualifying nodes online for at least 20 hours that day. First sum deliverable decode throughput on reserved inference resources for each synchronized interval. Take the P10 of those daily interval totals and multiply by a 0.7 safety factor to obtain C_d, in output tokens/s. Do not add node peaks or medians measured at different times.

Decode measures output generation; prefill measures input processing. Report both separately. Besides C_d, measure time to first token, inter-token latency, error rate, queue wait and peak KV-cache usage. Concurrency limits come from joint load tests. The table contains planning thresholds, not measured single-card facts. Throughput for a 0.47B model cannot establish GPU requirements for other models.

| Level | Planned Capacity C_d | Access | Additional Limits |
| --- | --- | --- | --- |
| L0 Training | L1 conditions not all met | No public chat | Isolated synthetic capacity tests allowed |
| L1 Invitation | ≥5,000 output tokens/s | Limited free invitation quotas | Load-test concurrency, context and tail latency; no preset concurrency 50 |
| L2 Registered | ≥50,000 output tokens/s | Periodic free registered-user quotas | All four gates remain valid; no paid plans |
| L3 Expanded | ≥200,000 output tokens/s | Expand free service within budget | YUKI redemption requires separate acceptance |

Table 2. Inference Levels (Planning Thresholds; Calibrate Before Deployment)

### 10.3 Training and Inference Allocation

The 8:2 training-to-inference ratio is adjustable resource-time planning, not a reward split; reward pools are defined in Section 14. Nodes may opt into training only. Reserved inference resources must appear in capacity and budgets. Publish prospective configurations weekly; inference rewards are not guaranteed to exceed training rewards.

Models, precisions, training steps and service tokens are not directly comparable. Concurrency must satisfy N×r≤C_d, first-token latency targets and memory/cache limits, where r is the target output rate per active sequence. C_d/r is only a throughput upper bound, not proven concurrency. Mixed short- and long-context workloads require measurement.

### 10.4 Prerequisites for Chat

Before L1, model quality, sustained capacity and available funds must qualify, and the following must also be completed:

- Node review: route only to approved controlled inference nodes. Specify the data processor, location, authorized personnel, subcontracting limits and revocation process, and sign applicable data-processing agreements.

- Privacy notice: ordinary GPU inference may expose plaintext inputs, outputs and caches to node operators. TLS, disk encryption and contracts do not prevent runtime access. Clearly disclose this and obtain appropriate consent. Sensitive or highly confidential data is prohibited in the pilot. Do not claim end-to-end confidentiality or that nodes cannot see conversations.

- Abuse and failure drills: test account/global limits, quota reservations, cancellation, node loss, missing capacity samples, deletion and breach response, using non-sensitive synthetic requests.

These conditions jointly determine opening. Screening does not replace technical confidentiality, and sufficient throughput does not replace privacy, model safety or funding. Remain at L0 when conditions fail. Offline research and synthetic-data tests do not constitute public chat access.

## 11. Service Levels and Availability

There are currently no fiat charges, paid plans or public API rentals. Future free quotas depend on actual capacity and budgets; previous compute contributions do not create perpetual service obligations. YUKI redemption is a later feature requiring separate acceptance, not a service available during testing.

| Service | Description | Opening Conditions and Boundaries |
| --- | --- | --- |
| Free chat | Limited current-period, non-transferable quota | L1 invitations, L2 registration; await reset when exhausted, independent of contributions |
| YUKI redemption (planned) | Receive a finite service authorization after burn confirmation | Separate legal, native-protocol, capacity and compensation acceptance |
| Open models and materials | Permitted access to weights, code and evaluations | Self-hosting does not imply project hosting |
| Research collaboration | Approved batch training/evaluation | Data permissions, delivery criteria and verification funding first; no return promise |

Table 3. Services and Opening Conditions

Removing points eliminates accumulated service-redemption liabilities linked to training volume. Contribution records do not confer free-service priority. Free quotas reset each period and cannot be purchased, transferred or rolled over. Free or non-commercial labels do not establish regulatory exemption.

Ordinary users need not contribute compute. Once free quotas run out, users wait for reset. Users may voluntarily redeem YUKI for time-limited service only after lawful activation of the redemption module and capacity reservation. Show the model, quantity, validity, risks and failure handling first. Never deduct by default or record burns as operating cash income.

## 12. Network Expansion

Proceed from a local prototype to independent external-node closed tests and a valueless public testnet, then assess production issuance and inference separately. Multi-center scheduling, independent verification and permissionless admission are later research topics. The initial phase offers no trustless decentralization guarantee.

The testnet exercises simulated issuance, distribution, burning, resets and recovery. Passing tests is not permission to issue assets. Production additionally requires an entity and legal assessment, external security review, reproducible settlement and funding. Inference and redemption have separate launch gates; asset issuance cannot automatically enable chat.

## 13. Compute Resource Management

Joining devices report available memory, supported precision, network behavior and drivers, and run published benchmarks. Prioritize data processing, model evaluation, parameter-efficient fine-tuning and small-model local training. Controlled nodes with stable networks may test online inference. Dispatch against in-flight work and available capacity. Devices may remain idle when useful tasks are unavailable; do not generate pointless work to maintain activity counts.

### 13.1 Heterogeneous Device Classes

Devices may accept tasks matching their memory and operator support. Admit 4–6 GB devices only after the target model, optimizer, precision and microbatch configuration pass actual trials. Not every old GPU can train, and failure to qualify for training does not automatically qualify a device for inference.

Within one training family, microbatching and gradient accumulation maintain nominal local effective batch size: B_eff=micro_batch×grad_accum. Multiply by data-parallel replicas only when synchronous parallelism is separately adopted. Numerical precision is not a batch-size multiplier.

| Trial Class | Admission | Microbatch × Accumulation | Precision and Limits | Nominal B_eff |
| --- | --- | --- | --- | --- |
| A | Target model completes reliably | 8×1 | Task-frozen, supported FP32/FP16/BF16 | 8 |
| B | Passes with smaller microbatches | 2×4 | Normalize loss by effective tokens | 8 |
| C | Lower memory; individual trials | 1×8 | No guarantee for 4–6 GB GPUs; FP32 normally needs no loss scaling | 8 |

Table 4. Example Classes at Effective Batch 8 (Sequence Length 1024)

Equal effective batch sizes do not guarantee identical updates. Data order, stochastic layers, loss normalization, padding, precision and nondeterministic kernels affect results. Normalize effective tokens correctly for accumulation and calibrate error using honest-device experiments. Rewards are not weighted by GPU model; compare verified work only within the same task family.

### 13.2 Admission and Automatic Probing

Admission depends on task-level trials, not universal 6 GB or 0.5-step/s thresholds. Check peak memory, operators, numerical stability, deadlines and transfer capability. Publish speed requirements per model and configuration. FP32 normally requires no loss scaling; do not prescribe it merely because FP16 is unavailable.

The client probes devices on connection rather than requiring manual forms:

(1) Identify the GPU model, compute capability, memory, driver, and PCIe generation and link width.

(2) Select FP32, FP16 or BF16 according to actual hardware and operator support, then test forward/backward passes and optimizer updates. BF16 is not assumed to be a universal fallback after FP16 fails.

(3) Under the frozen configuration, reduce microbatch size and increase accumulation as needed. Measure peak memory, effective tokens, numerical error and end-to-end time, rather than matrix multiplication alone.

(4) Admit devices only to tasks they can complete within deadlines and safety limits. Evaluate evaluation and inference roles separately.

Client-reported configurations are scheduling hints. The server cross-checks signed benchmarks, random retests, artifacts and elapsed time. Device fingerprints do not prove unique identities. Reduce load or review anomalies; speed variation alone does not prove fraud.

## 14. Contribution Statistics and Single-Asset YUKI Settlement

The system records work, acceptance evidence and YUKI rewards. Contribution statistics cannot be spent, transferred or redeemed. They are traceable inputs to reward shares, not another asset. Only finally settled YUKI with confirmed issuance is recorded as an asset.

| Item | Contribution Statistics | YUKI | Free Quota |
| --- | --- | --- | --- |
| Nature | Non-asset events and measurements | Sole proposed reward asset | Non-asset service rate limit |
| Source | Task acceptance and corrections | Frozen manifest, eligibility and confirmed issuance | Account/current-budget allocation |
| Use | Audit and reward shares | Rewards; future restricted services/advisory governance | Specified current-period service |
| Limits | No spendable balance or retroactive airdrop | No price guarantee, fixed return or perpetual service right | No sale, transfer, rollover or conversion to tokens |

Table 5. Contribution Statistics, YUKI and Free Quotas

### 14.1 Measurement and Acceptance

Initially, each settlement epoch has one comparable rewarded training family with the same model, sequence length, effective batch, local steps and configuration. Accepted effective training tokens determine shares; steps are supplementary statistics. Padding, verification reruns and retries receive no rewards. Evaluation, data processing, research and verification remain non-asset statistics funded by operating budgets, outside the training denominator.

A work unit contains complete optimizer steps. Partial progress counts only if predefined as an independently acceptable subunit. Record work-unit ID, task configuration, lease generation, submission ID and settlement-manifest version separately. Verification copies have separate execution IDs; changing IDs cannot create duplicate training rewards.

Submissions move through pending verification, quarantine or acceptance, appeal, freeze, pending execution, and confirmation or non-issuance. Acceptance recognizes labor, not immediate minting. Participants may appeal within seven epochs of the initial decision. Freeze only after at least seven epochs have elapsed from epoch-end and all disputes for that epoch are resolved. Unresolved disputes delay the whole epoch's settlement under its original cap; delayed execution creates no new issuance allowance.

### 14.2 Reward Pools and Shares

At L0, all contribution issuance goes to training. Once a separately accepted inference-reward module takes effect prospectively, split contribution issuance dynamically between training and inference within one work pool, starting at a 5%-20% inference band and frozen per epoch; Section 16A.1 defines the split. This is a reward split, distinct from Section 10's resource-time allocation. Gross issuance includes a 1% protocol fee and a 1% audit pool; the remaining 98% is distributed by eligible weight within the work pool.

Training uses effective tokens within one task family. Future inference rewards count only gateway-metered effective output tokens actually delivered for real requests. Exclude input tokens, undelivered output after cancellation, self-generated reward traffic and capacity probes. Initially there is no standby reward. Heterogeneous models require published buckets and budgets before their work may be combined.

After inference pools activate, a pool with zero effective work issues nothing, charges no fee and does not automatically transfer its budget to the other pool. L0's all-training configuration must be fixed before that epoch's tasks begin, never changed retrospectively to favor a pool. Unissued allowances expire without carryover or catch-up.

Shares use the frozen denominator for the same epoch and pool. Rewards vary with total network contributions; the per-epoch issuance cap is not a fixed unit price. Node counts, registered accounts and uptime do not directly earn rewards.

### 14.3 Statistics, Settlement and Execution

Contribution events are append-only; corrections reference the original events. A frozen snapshot includes evidence digests, recipients, pool, denominator, cap, fee version and rounding rules. Each work_unit_id has one final beneficiary. Each execution instruction for an (epoch, pool, account, manifest version) has a unique idempotency key and is reconciled with on-chain transactions.

Check eligibility before task claiming. Shares for expired eligibility, restricted jurisdictions or accounts still ineligible at freeze are not redistributed. Retain the denominator and mark that account's share unissued, without indefinite token debt. Temporary execution failures retry the same frozen instruction without cross-epoch additional issuance. Reorganizations, uncertain minting or reconciliation discrepancies pause affected execution while historical statistics remain available.

### 14.4 Off-Chain Records and Batch Commitments

Proposed: retain accepted contribution events and evidence off-chain and commit only frozen settlement batches on-chain. A canonical leaf binds the domain and ChainID, assigned epoch, pool, account, work/evidence digest, manifest version, allocation and unique claim identifier. Specify leaf/internal-node domain separation, byte encoding, tree ordering and proof rules before implementation. Commit the root together with the gross budget, fee totals, manifest digest and authorization-policy version. Independent signatures by the required authorities must be verified individually; no ML-DSA signature aggregation is assumed.

A Merkle proof establishes inclusion relative to an accepted root, not truthful training, fair allocation or available evidence. Publish authorized recipients’ records, proofs and an accessible audit manifest before final execution, with retention and replication sufficient for disputes. Root authorization cannot bypass issuance caps or Section 14’s frozen denominator. Do not publish private training data, identity documents or secrets in leaves. Privacy of public rewards and linkable account records needs separate assessment.

Choose and test either protocol batch crediting or user claims before launch. Batch crediting must make each allocation idempotent and enforce the total. Claims additionally require proof validation, account authorization where required, spent-claim state and atomic duplicate prevention. Root replacement, reorganization, expiry and uncertain execution must never create a second issuance entitlement. The seven-epoch appeal/freeze period remains unchanged; transport batches do not create hourly reward caps.

Illustrative upper-bound comparison only: 100 workers submitting every 10 seconds create 864,000 records/day; one signed hourly summary per worker creates 2,400. At 2,484 signature bytes each, those hypothetical on-chain signature payloads are 2.146176 GB versus 5.9616 MB/day, a 99.72% reduction (decimal units). This compares two assumed recording policies, not measured network traffic or protocol signature aggregation. Actual costs include authority signatures, proofs, claims, root transactions, availability, retries and off-chain authenticated traffic. Production issuance remains per epoch under Section 16.

## 15. Free Quotas and Service Budgets

### 15.1 Non-Asset Status

Free quotas limit service resources and are tied to an account, model and period. They cannot be transferred, purchased, withdrawn, exchanged for YUKI or accumulated across periods. Contributions or holdings do not automatically increase them. Quotas do not guarantee fixed deliverable capacity; live queues and safety gates still apply.

### 15.2 No Accumulated Service Rights Before Opening

L0 issues no accumulating quotas for future service. Pages may show test limits or historical usage, clearly marked as testing. After points are removed, earlier service-redemption mechanisms are no longer features of this design. No evidence establishes actual production entitlements; this document cannot automatically extinguish existing legal rights.

If entitlements or contractual commitments actually exist, first review records and terms, then separately propose lawful fulfillment, refunds or negotiated resolution. Do not unilaterally erase them, convert them to YUKI or treat this revision as their resolution. Test records remain isolated under Section 18.

L1 invitations and L2 registered access both use limited current-period free quotas. The default period is a UTC calendar month, with local reset times shown. Publish quantities against measured service budgets. Future periods may change; quantities are not guaranteed permanently.

### 15.3 Usage Reservations and Display

Atomically reserve estimated input usage plus maximum output usage before each request. Settle against trusted tokenization counts and release the difference afterward. Show models, input/output definitions, concurrency and validity before requests. Node-reported usage is not the sole measurement authority. Streaming reconnections reuse the same request ID without implicitly rerunning inference.

### 15.4 Capacity and Cash Constraints

Free services are constrained by both deliverable resources and available operating funds. Burning YUKI creates no cash for servers, electricity or verification. Publish the following before opening:

- Capacity: free usage, committed redemption services and in-flight reservations must not double-book resources. Enforce global hard caps on inference concurrency, context, queues and daily output.

- Funding: forecast service and verification costs plus reserves must not exceed funded budgets. Stop new redemptions and expansion first when funding tightens. Handle existing commitments under published terms.

Estimate costs by service tier: expected service cost=Σ(committed unused quantity×measured unit cost)+in-flight costs+safety reserve. Measure input processing, output generation, memory occupancy and network traffic separately before budgeting. Do not convert training steps directly into service liabilities.

Reservations have leases and execution fencing. On timeout, confirm execution has ended or prevent further generation before releasing quotas, so still-running work cannot spend released capacity twice. Free requests failing because of server faults consume no quota. Cancellation consumes only actual delivered usage and releases the remainder. Service commitments associated with already-burned YUKI follow Section 17's separate compensation rules.

## 16. YUKI Issuance

The following is a reproducible parameter proposal, not evidence of issuance or legal eligibility. Publish a frozen version, implementation and review results before mainnet. Later changes apply only prospectively through notice, legal assessment and governance; confirmed assets are not retroactively changed.

### 16.1 Issuance Parameters

| Parameter | Proposal | Explanation |
| --- | --- | --- |
| Epoch / protocol month | 100 blocks; 30 epochs (3,000 blocks)/month | Activation starts at d=0; m=floor(d/30)+1, where d counts epochs |
| Initial epoch gross cap | 1,000 YUKI | Includes the 1% audit pool and 1% treasury; not net user rewards |
| Monthly decay / tail cap | 2% / 50 YUKI per epoch | First reaches 50 in protocol month 150; not calendar-month extrapolation |
| 181 protocol months | 543,000 blocks (181 x 30 x 100) | About 14.88 years at the 864-second target interval; a slow producer lengthens the calendar |
| Contribution upper bound | 1,474,077.51850486 | Full pools, all eligible, before rounding |
| Genesis allocation | 306,300.00 | Separate from contribution schedule; pending review |
| Total supply upper bound | 1,780,377.51850486 | No redemption burns; actual issuance may be lower |
| Maximum supply | None | Tail: ≤18,250 per 365 epochs (nominal year); 18,300 over 366 epochs |
| Protocol fee and audit fee | 1% protocol + 1% audit within actual gross contribution issuance | Work rewards 98%, audit 1%, treasury 1%; audit budget per block in 16A.2; rounding in 16.5 |

The epoch index is one-based on block height: `epoch = floor((height - 1) / 100)` for
heights 1..; heights 1-100 are epoch 0, 101-200 epoch 1.  Height 0 is pre-genesis and
belongs to epoch 0.  A settlement day is an **epoch of exactly 100 blocks**; the target block
interval is 864 seconds and the producer may adjust it inside the published bounds. A
protocol month is 30 epochs (3,000 blocks). Timestamps record real time but do not define
the epoch, so a stalled producer lengthens an epoch instead of changing its block count.
Operational, legal and funding periods explicitly stated in wall-clock days (gates,
notice periods, real-world funding) remain calendar days and are not epochs.

Table 6. Proposed Parameters (Simulation; Freeze Before Mainnet)

### 16.2 Issuance Schedule

Use 100-block epochs. Every 30 epochs from production activation form one protocol issuance month: m=1+floor(d/30), where d counts epochs and starts at zero. D(m)=max(1000×0.98^(m−1),50) is the epoch gross cap across contribution pools, including the 1% protocol fee and 1% audit pool. It declines monthly and stays fixed within each month, rather than being continuously smooth. The testnet has a separate starting point.

![Epoch gross YUKI issuance cap](assets/issuance-schedule-v0.7.png)

Figure 1. Epoch Gross Cap over 181 Protocol Months (30 Epochs per Month)

| Protocol Month | Epoch Gross Cap (YUKI) | Monthly Cap (30 epochs, YUKI) | Cumulative Contribution Cap (YUKI) |
| --- | --- | --- | --- |
| 1 | 1,000.00000000 | 30,000.00000000 | 30,000.00000000 |
| 3 | 960.40000000 | 28,812.00000000 | 88,212.00000000 |
| 6 | 903.92079680 | 27,117.62390400 | 171,236.42870400 |
| 12 | 800.73135075 | 24,021.94052249 | 322,924.91439780 |
| 24 | 628.34728215 | 18,850.41846456 | 576,329.49523638 |
| 36 | 493.07462062 | 14,792.23861854 | 775,180.30769142 |
| 60 | 303.62565581 | 9,108.76967425 | 1,053,670.28596182 |
| 120 | 90.34476809 | 2,710.34304263 | 1,367,193.19091106 |
| 150 | 50.00000000 | 1,500.00000000 | 1,427,577.51850486 |
| 181 | 50.00000000 | 1,500.00000000 | 1,474,077.51850486 |

Table 7. Schedule Milestones (Theoretical Full Issuance, Including Fees)

### 16.3 Allocation

Genesis allocations total 306,300 YUKI and are accounted for separately from contribution caps. Activation still requires legal and funding checks. The theoretical contribution maximum over 181 protocol months, including the 1% audit pool and the treasury's 1%, is 1,474,077.51850486 YUKI; neither pool is added again as a separate budget. Lack of accepted work or eligible recipients reduces actual issuance. Perpetual tail issuance means there is no maximum supply.

The genesis allocation figures are retained in the Version Notes section below under "v0.7 Genesis Allocation (Historical)".

### 16.4 Epoch Settlement

(1) Aggregate accepted weights by each work unit's assigned epoch. Allow seven epochs for appeals after the initial decision; the appeal is a hearing window and does not extend the four-block monetary recovery of Section 16A.5. Freeze the whole epoch's manifest only after at least seven epochs from that epoch's end and resolution of every dispute. Assign cross-epoch tasks to an epoch at creation; recipients cannot select a more favorable cap afterward.

(2) Read the original epoch's D(m), side share and eligibility status. A side without effective weight issues zero. An empty training side must not cause eligible inference work to be skipped.

(3) A side with effective work has gross budget D(m) x side share. Split it into a 1% protocol fee, a 1% audit pool and a 98% work pool. The audit budget of each block is D(m) x 1% / 100 plus carry, split by audit CU assigned to that block (Section 16A.2). Ineligible shares remain unissued, never redistributed. The audit fee is included only in proportion to actual issuance.

(4) Round down to units of 10^-12 YUKI. Twelve places are required because tail issuance is 50 YUKI per epoch shared by 100 blocks and by every miner in a block: at eight places a share of 1e-9 floors to zero and the work is paid nothing. Remainders are unissued and never carried over. Check eligibility and previously executed instructions for every account and hash the frozen manifest.

(5) Execute minting or transfer and mark it pending. Confirm only after four blocks under Section 16A.5. On timeout, inspect the original transaction and retry idempotently; local failure must not cause duplicate minting.

(6) Record assigned epoch, execution height, side, manifest version, cap, denominator, work rewards, audit rewards, treasury, unissued amount and transaction hash. Several delayed epochs may execute together, but each original epoch's cap remains independent.

(7) Reconcile per epoch: D(m) = work rewards + audit rewards + treasury + unissued. Total supply = actual genesis minting + cumulative contribution minting - confirmed burns. Audit carry is a protocol reserve, not supply. Pending, unissued and burned amounts are separate. Pending execution is not a received balance.

### 16.5 Settlement Examples

The examples assume L0, all recipients eligible, a 1% protocol fee, a 1% audit pool and one training family. Effective training tokens determine shares. Weights such as 100/1000 illustrate a consistent unit, not universal comparability across models.

| Scenario | Protocol Month | My / Network Weight | Gross Issuance | Treasury | Audit | My Net Reward |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | 1 | 100 / 1000 | 1000 | 10 | 10 | 98 |
| D2 | 1 | 100 / 5000 | 1000 | 10 | 10 | 19.6 |
| D3 | 1 | 0 / 0 | 0 | 0 | 0 | 0 |
| D4 | 1 | 0 / 1000 | 1000 | 10 | 10 | 0 |
| D5 | 2 | 100 / 1000 | 980 | 9.8 | 9.8 | 96.04 |
| D6 | 150 | 100 / 1000 | 50 | 0.5 | 0.5 | 4.9 |

Table 9. Six Settlement Scenarios

Let G be gross issuance. `Treasury=floor12(0.01 x G)`, `Audit=floor12(0.01 x G)`, and the work pool is the remainder. An eligible account receives `R_i=floor12((G-Treasury-Audit) x s_i)`; an ineligible account receives zero but remains in the denominator. Unissued allowance is the work pool minus the sum of rewards. With all accounts eligible and no rounding, work rewards are 98%, the audit pool 1% and the treasury 1%. D1 pays the example user 98, not 100, YUKI. The audit pool is spent per block under Section 16A.2; this table shows the epoch total only.

### 16.6 Recognizing Effective Work

Recognize complete work units, not the claimed length of loss curves. Complete optimizer steps must match frozen configurations, effective tokens and checkpoints and pass required review. Unsubmitted, expired, duplicate, unauthorized or unverifiable computation does not count. Statistical recognition, settlement and model release are distinct states.

| Check | Acceptance and Measurement | Exception Handling |
| --- | --- | --- |
| Task identity | Full configuration hash, signature, assigned epoch and valid lease generation | Reject unauthorized/expired submissions; preserve evidence |
| Numbers and format | Safe tensors, bounded size/shape, finite values and revision match | Quarantine or reject; never run untrusted code |
| Execution evidence | Checkpoints and controlled step recomputation; claimed curves alone are insufficient | Risk-based review with numerical tolerances |
| Work | Effective training tokens within one family; complete units | Exclude padding, partial or unverifiable work |
| Retries/reassignment | At most one final beneficiary per training unit | Resolve ownership and appeals before freeze |
| Verification copies | Separate execution IDs; operating budget pays | Exclude from both reward denominators |
| Round/revision | Late and stale-base updates stay out of new rounds | Timely valid labor may settle; assess release separately |
| Final eligibility | Check before claiming; recheck at freeze | Ineligible shares unissued, not redistributed or owed indefinitely |
| Execution reconciliation | Frozen unique instruction matches confirmed chain transaction | Pause on discrepancies; no automatic duplicate minting |

Table 10. Effective-Work Rules

Retries and reassignments of a work_unit_id settle at most once. Valid leases and acceptance determine the final beneficiary; uploading first is insufficient. Verification copies have distinct execution IDs but do not earn a second training reward. Verification spending must not enter the denominator as new training. Resolve ownership disputes over reassigned work before freezing, rather than paying both claimants.

### 16.7 Tail Issuance and Network Capacity

Token price alone cannot determine network size. Participation depends on electricity, whole-system power, depreciation, utilization, connectivity and preferences. For sensitivity analysis only, assume 145 W at the wall, USDT 0.07857143/kWh, USDT 200 capital cost, three-year straight-line depreciation and zero residual value. Daily cost is approximately USDT 0.4561, excluding connectivity, maintenance and downtime. The earlier 145 W GPU / USDT 0.5571 daily claim lacked whole-system and capital assumptions and is not treated as a measurement.

All monetary cost and hypothetical-price examples are stated in USDT. They are planning assumptions, not verified supplier quotations or earnings forecasts. USDT is a reporting denomination, while YUKI remains the sole proposed network reward asset.

| Assumed Price (USDT/YUKI) | Initial Net Rewards: 990 YUKI/epoch | Tail Net Rewards: 49.5 YUKI/epoch |
| --- | --- | --- |
| 0.00714286 | approx. 15.5 devices | approx. 0.8 devices |
| 0.07142857 | approx. 155.0 devices | approx. 7.8 devices |
| 0.71428571 | approx. 1550.5 devices | approx. 77.5 devices |

Table 11. Cost Sensitivity (Neither a Price Forecast nor Hardware Advice)

The theoretical equivalent-device upper bound is net contributor rewards×assumed price/daily device cost, where the reward side is per nominal epoch (about 24 hours at the 864-second target). This predicts neither actual online nodes nor reward liquidity. Table 11 uses 990 net YUKI/epoch in month one and approximately USDT 0.4561/device/day. Device-equivalent figures use unrounded cost and price assumptions. Tail rewards are only 49.5 net YUKI/epoch. Long-term availability depends on voluntary supply and funded operations; perpetual capacity is not promised.

### 16.8 Supply and Inflation

With full issuance and no redemption burns, the supply upper bound is genesis allocation plus per-epoch caps. The end of protocol month 181 is epoch 5,430 (block 543,000), approximately 14.88 nominal years at the 864-second target, not exactly year 15. Thereafter, at most 18,250 YUKI is issued per 365 epochs (nominal year), or 18,300 over a 366-epoch leap year at the 864-second target. Actual issuance depends on effective contributions and eligibility.

| Time | Total Supply Upper Bound (YUKI) | Next 365-Epoch Gross Issuance / Opening Supply |
| --- | --- | --- |
| End of protocol month 181 | 1,780,377.51850486 | 1.03% |
| 5 further 365-epoch nominal years | 1,871,627.52 | 0.98% |
| 15 further 365-epoch nominal years | 2,054,127.52 | 0.89% |
| 35 further 365-epoch nominal years | 2,419,127.52 | 0.75% |
| 85 further 365-epoch nominal years | 3,331,627.52 | 0.55% |

Table 12. Tail-Issuance Supply Upper Bounds (365-Epoch Nominal Years, No Redemption Burns)

Total supply change=actual minting−confirmed burns. Circulating supply also depends on locks and transferability and is not synonymous with total supply. Net supply growth uses opening total supply as its denominator. Unissued allowances are not burns; locks and lost private keys do not automatically reduce total supply.

Tail issuance does not guarantee coverage of maintenance, node electricity or depreciation. Cash shortfalls for free inference, verification and compliance require funded resources under Section 26. A no-fee design cannot silently assume future service revenue will cover them.

### 16.9 Protocol Fee, Audit Fee and Treasury

Gross contribution issuance splits into a 1% protocol fee, a 1% audit pool and a 98% work
pool, without additional issuance. The audit pool is spent per block under Section 16A.2;
unused budget is carried as a protocol reserve and distributed pro rata to that epoch's
work rewards at epoch end, never re-minted. Only redemption burns under Section 17.3
reduce total supply. Eligibility gaps and rounding follow Section 16.5.

Four treasury rules apply:

- Restricted use: audits, servers, bandwidth and verification only, excluding team compensation and marketing.

- Quarterly disclosure: itemize receipts, spending and balances alongside issuance reports.

- No voting: treasury YUKI does not vote, preventing issuance fees from buying operator control.

- No discretionary market sales: sales require an approved budget and at least 30 days' advance notice.

At full issuance, the treasury cap is 10 YUKI per epoch in month one and 0.5 per epoch in
the tail. Without a price and lawful realization route, these are not certain cash income.
Initially budget against funded team resources or grants without promised returns. Do not
count treasury and ecosystem allocations twice as spendable funds.

### 16.10 Issuance Authority Without Custody

No partner is delegated minting, settlement or asset custody. The proposed protocol must check frozen-manifest authorization, original-epoch and pool caps, fee/rounding rules, unique execution identifiers and finality before recognizing issuance. A valid operator signature alone cannot authorize arbitrary supply. Define independent approval roles, validator enforcement and treasury spending policies before production; two algorithms controlled by one signer do not provide two-person approval. If these roles cannot be safely staffed and reviewed, remain in valueless testing. Protocol authorities must have no general ability to sign transfers from user wallets.

## 16A. Work Pool, Audit Pool and Recovery

**Status: partially implemented; the coordinator pairing and timing automation are still proposed.** At L0 all contribution issuance goes to training;
the inference side activates only through a separately accepted module. This section
replaces the earlier solo deployment pool and fixes the settlement rules that the rest of
the document refers to.

### 16A.1 One work pool, dynamic split

There is one work pool, not a solo pool. Its training/inference split is frozen at the
start of each 100-block epoch from the previous seven epochs:

```
inference_share = clamp(base + k1 * training_queue_pressure
                             + k2 * inference_latency_pressure,
                        min_share, max_share)
training_share  = 1 - inference_share
```

* the starting band is 5%-20% inference; bounds and coefficients are governance values;
* metrics come from coordinator observation, never from miner self-reports;
* the split is frozen before the epoch and never changed retroactively;
* a single inference request is still served by one node. "No solo" means there is no
  separate solo pool or solo allocation, not that one request is split across nodes;
* a side with no effective work issues nothing and does not transfer its budget.

### 16A.2 Per-block audit budget, carry and distribution

Gross issuance splits into a 1% protocol fee, a 1% audit pool and a 98% work pool.

```
A_block = D(epoch) x 1% / 100 + carry_in
P_unit(block) = A_block / audit_CU_assigned_to_that_block
```

* an audit task is attached to the block in which it is **assigned**, so its price is
  known before the replay; an auditor cannot delay completion into a quieter block;
* unspent budget is carried into later blocks as a protocol reserve and distributed pro
  rata to that epoch's work rewards at epoch end. It is never re-minted;
* demand above the budget is paid pro rata at a lower `P_unit`; nothing is minted to
  cover the shortfall;
* surplus reserve is distributed pro rata to that epoch's work rewards at epoch end;
  only redemption burns reduce total supply, so the reserve cannot become an unbounded
  discretionary fund.

An epoch is exactly 100 blocks (Section 16.1), so `D(epoch)/100` is exact and does not
over- or under-allocate on long and short epochs.  A proven fraud forfeits the undisbursed
reward into the audit pool; it is neither burned nor paid to a challenger as a separate
bounty.

### 16A.3 Audit units and duty

One compute unit (CU) is one reference GPU-second of canonical training. Audit work is
measured in the same unit:

```
audit CU = audit CPU seconds / audit_divisor
```

The divisor is 63 for specification version 1 (141 CPU-seconds to replay a 32-step
segment against 2.24 GPU-seconds to train it). A faster reference implementation changes
the divisor and therefore the specification version; it is never retuned silently.

```
D_audit = q x W_mature + 1.0 x W_new + dispute_replays
```

Duty by phase:

| Phase | Own results | Audit duty |
| --- | --- | --- |
| New (first 20 accepted works) | q = 1 | 3 tasks per epoch, concurrency 1 |
| Growing (20-100 works) | q = 10% | max(1, work_cu / 10) tasks per epoch |
| Mature | q = 1% | proportional share of D_audit, minimum 3 tasks per epoch |

New-account demand is carried by mature accounts through `D_audit`, which is why a new
account pays a 5% audit fee on its first 20 works instead of 1%. The 5% is the **base 1%
plus a 4% surcharge**, not a second charge on top of it. For an accepted work with gross
share `g`:

| Recipient | New account | Mature account |
| --- | --- | --- |
| Protocol fee | 0.01 g | 0.01 g |
| Base audit pool | 0.01 g | 0.01 g |
| New-account audit surcharge | 0.04 g | 0 |
| Work reward | 0.94 g | 0.98 g |

The surcharge is transferred **out of the work pool**; it is not extra issuance. The epoch
identity therefore remains `D = work rewards + audit rewards + treasury + unissued`, with
`audit rewards = 0.01 D + surcharges`.

The 4% surcharge is per **work**, not per account-window: an account pays it on its
first 20 accepted works over its lifetime.  If it completes 25 works in one window, the
first 20 pay 5% and the last 5 pay the mature 1%.

Audit rewards are task-level vouchers.  Each task has one `audit_task_id`; its CU is
measured from the replay, its price is `CU x rate`, and a junior/senior pair splits that
price by `alpha`.  The voucher is frozen for four blocks, can only draw from the audit
pool of the exact `(day, window, pool)` it audits, and an unconfirmed voucher can be
forfeited back to that window.

```
audit_debt += accepted_work_cu x q_effective
audit_debt -= audited_work_cu
```

Debt carries across epochs, has a cap, and blocks new training assignments when the cap
is exceeded. The three-task minimum is a floor, not a ceiling: a miner producing 38,500
work units per epoch owes about 385 audit units, which costs only 0.63 CPU-cores.

### 16A.4 Pairing model A: junior primary, mature reviewer

Every audit assigned to a new or growing account pairs it with a mature reviewer:

```
junior performs the replay
senior reviews at least 20% of the junior's tasks and attests
junior receives alpha x P
senior receives (1 - alpha) x P
```

`P` is the task price in YUKI; a mature auditor working alone receives `P`. The junior
share rises with demonstrated accuracy:

```
alpha = clamp(0.2 + 0.6 x accuracy x min(1, audits / 50), 0.2, 0.8)
```

* `accuracy` is the fraction of correct verdicts in the last 50 reviewed audits;
* a junior error resets `alpha` to 0.2; a second error bans the account;
* a senior that misses its 20% review forfeits the task share; three misses suspend it;
* a junior error the senior attested costs the senior its share, doubles its `q`, and
  forfeits the senior's unvested rewards if the collusion was deliberate;
* pairing is random: no self-pairing, no same device or IP;
* a senior that accepts a junior it cannot review is liable for that junior; the review
  record is retained and spot-checked by the coordinator.

Multiple wallets are not multiple miners. The identity rules are part of the security
model, not an implementation detail:

* registration binds a device attestation (GPU UUID or TPM) or a short proof-of-work
  challenge; there is **no monetary deposit**. An account that cannot attest is limited to
  a small daily quota until its history is established;
* the coordinator may cap accounts per device, IP and payout address, and applies a velocity
  limit to new accounts;
* assignment seeds come from a future block hash, so a miner cannot grind addresses until
  a task lands on its own cluster;
* replica count alone is never treated as proof of independence: every new-account task
  needs a mature reviewer, and a senior's liability is what prices collusion.

Example: with a 1 YUKI pool and two tasks at P = 0.5, a junior at alpha = 0.4 receives
0.2 and the senior receives 0.3 for the review plus 0.5 for a solo task, 0.8 in total.

### 16A.5 Four-block recovery

Rewards are credited pending and become spendable after four blocks:

```
block B     result submitted, reward credited as pending
block B+1   audit assignment and challenge window open
block B+2   challenge deadline
block B+3   audit and canonical replay deadline, verdict recorded
block B+4   reward unlocks; a proven fraud is slashed before unlocking
```

* the maximum segment for four-block recovery is **256 optimizer steps**. A 256-step
  replay costs about 18.8 CPU-minutes, while B+1 to B+3 is 22.1 minutes at 130 blocks per
  day and 28.8 at 100. A 512-step task is split into two 256-step units, each audited and
  unlocked on its own timeline; a 512-step replay would need 37.5 minutes and does not fit;
* the audit deadline is `max(B+3, assignment time + 25 minutes)` and the unlock is
  `max(B+4, verdict time)`. Four blocks is the target, but a fast producer must not
  truncate the replay: at 300 blocks per day three blocks are only 17.3 minutes;
* a result that waits in `pending_review` gets its challenge clock reset when a matching
  auditor promotes it: the B+2 deadline starts at promotion, not at the original upload,
  so a 5060 card does not lose its challenge window while waiting for a 5060 auditor;
* a window cannot be sealed while any challenge for it is still pending; the pending
  reservation and the seal serialize, so a late verdict cannot meet a frozen reward;
* fraud discovered after the unlock cannot claw the money back. The account is still
  banned and its unvested rewards are forfeited. This is the deliberate cost of the short
  window and must be stated to users;
* the seven-epoch appeal is a **hearing** window. It may punish an account but cannot
  reverse a released payout.
* before uploading, the worker signs a commitment to the checkpoint and evidence digests;
  the coordinator rejects a result that does not match its commitment, and promoting
  pending work requires a signature from a registered account.

**Delta commit-reveal (schema v39).** The commitment additionally stores a `delta_commitment`: the SHA-256 of the delta arrays computed via `audit.delta_digest` over the parsed evidence. When `YUKI_COMMIT_REVEAL=1`, the coordinator requires `delta_commitment` in the `POST /text-commit` payload and rejects commits without it. At reveal (`POST /text-result`), the coordinator enforces two additional checks before the replay runs: (1) `current_height − committed_height ≥ YUKI_REVEAL_DELAY_BLOCKS` (env var, default 2); if the delay has not elapsed, the submission is rejected with a conflict error. (2) The delta digest parsed from the evidence must equal the stored `delta_commitment`; a mismatch is rejected. This prevents a worker from copying a competitor's result after observing their reveal within the same block window. Legacy commitments that pre-date this change carry a NULL `delta_commitment` column and settle under the original path without the reveal check. Source: `src/yuki/text_dispatch.py`, `src/yuki/node_store.py` migration 39.

### 16A.6 Conservation

Per epoch:

```
D(m) = work rewards + audit rewards + treasury + unissued
```

Audit carry is a protocol reserve, not supply and not a refundable balance. Audit fees
are transfers inside gross issuance, never additional minting. Sealing, freezing and
appeals act per `(epoch, window_id, pool)`; confirmation and prefix reverts act per block
height, across pools; balances and total supply are not partitioned by pool.

### 16A.7 Known limits

* one operator holding several wallets can fill all replicas of a task; identity cost and
  random pairing reduce but do not remove this;
* a junior and its senior can collude; coordinator spot-checks and bans bound the damage;
* dynamic split metrics can be gamed by generating demand; smoothing, bounds and
  coordinator-only observation limit it;
* a single producer can stall an epoch; there is no backfilling;
* fraud found after four blocks is unrecoverable by design.

## 17. YUKI Uses and Transfers

### 17.1 Future Service Redemption

YUKI is intended for network rewards and potentially limited services through a separately accepted module. L0 has neither chat nor redemption. Free L1–L3 access does not automatically activate redemption. Legal assessment, native execution, protocol-module safety, metering, capacity reservations and failure compensation must first be established. No fixed price, quantity or perpetual redemption window is promised.

Publish model-specific quotes, input/output caps, quantities, validity and maximum permitted slippage. This edition does not depend on nonexistent exchange TWAPs or a two-venue median. Close new redemptions when liquidity, quoting or budgets are insufficient. A service authorization is a non-transferable fulfillment record, not a second tradable asset.

### 17.2 Governance

Holders may participate in future advisory proposals. Accountable maintainers execute decisions initially; on-chain governance is not claimed as implemented. Model and evaluation choices require technical and safety review. Ecosystem grants are financial matters. Disclose treasury, team and affiliate voting boundaries first. Voting cannot waive laws or data-subject rights.

### 17.3 Burning

Use a recoverable process: reserve capacity → confirm the user's quote → submit a burn → await finality → issue the service authorization idempotently. On-chain burning and database writes cannot be rolled back together. Pause uncertain states and inspect the chain; deduplicate by transaction hash and event index. The selected network must demonstrate an actual reduction in total supply. Sending tokens to a purported burn address alone is not proof of reduced supply.

If a burn is confirmed but the authorization write fails, restore that same authorization. If service is temporarily unavailable, retain the commitment, extend validity or provide an agreed alternative. Lawful, funded refunds or compensation for inability to fulfill must be specified before launch. Do not pretend to reverse burns or remint refunds without authority. Holding YUKI alone conveys no claim on future capacity, profits or project assets.

### 17.4 Liquidity and Buybacks

There are no custody, issuance, settlement, market-making or buyback partners in this architecture. The liquidity allocation remains a disclosed genesis proposal pending a separate decision, not a venue commitment or price-support mechanism. No buyback is currently planned. Any future liquidity proposal requires separate legal review, funding and disclosure; it cannot silently introduce custody or an execution intermediary.

### 17.5 Transfer Restrictions

If laws or issuance terms require allowlists, locks, jurisdictional or transfer restrictions, the native execution protocol must demonstrate enforcement across every supported transfer path. Restricted issuance cannot launch without that capability. Proposed restrictions are not implemented restrictions. Asset self-custody does not permit bypassing applicable restrictions, and no bridge or custody integration is included in the current architecture.

### 17.6 Explicit Exclusions

- No promised returns, dividends or buyback prices. YUKI represents no equity, debt or profit-distribution right.

- No conversion of historical contribution statistics or free quotas into YUKI, substitute points, points redemption or dual-asset ledger.

- No issuance to ineligible jurisdictions or persons, and no assistance in circumventing transfer restrictions.

- No bonds, reserves or other guarantees backing secondary-market prices.

## 18. Compliance and Disclosure

The operating entity, actual location, participants and node locations remain unverified. Applicable rules depend on actual issuance, transfers, custody, services and data flows. Free access, open source, burns or a utility label do not exclude regulation. This section defines prelaunch checks, not a finding of compliance.

### 18.1 Issuance and Transfers

Where US or California entities or residents are involved, qualified advisers must assess securities, commodities, money transmission, custody, sanctions, DFAL and other applicable rules against actual arrangements. The SEC issued relevant interpretive guidance in 2026 [4]; California DFPI describes licensing or other statutory conditions for covered DFAL activities [6]. Neither source determines YUKI's classification. EU or other jurisdictions require separate MiCA, data-protection and local review [5]. There is no partner license or custody arrangement on which the project relies.

### 18.2 Identity and Anti-Money Laundering

Entity- and activity-specific legal advice determines identity checks, sanctions screening and other controls. Explain production reward eligibility before task claiming; do not induce ineligible contributors to work for uncertain later payment. Retain only necessary eligibility results, validity and supporting basis. If third parties process identity documents, disclose responsibilities and retention separately. Unpaid research participation must be an explicit voluntary choice.

### 18.3 Disclosure

Before production, disclose the entity, control, self-custody responsibilities, execution protocol, asset rights, allocations, locks, treasury and risks. Issuance and burns must be verifiable per epoch; funds and related-party transactions are disclosed at least quarterly. Material security, funding or legal events require timely disclosure rather than waiting for quarter-end. Every claim of completion needs evidence.

### 18.4 Testnet and Mainnet Separation

The testnet is experimental and may reset, pause or clear balances. It offers no external redemption, official trading or economic-value promise. Transfer-restriction tests may transfer only between isolated test accounts. There is no mainnet mapping, promised airdrop, return or production reward eligibility. Mainnet user reward balances begin at zero. Genesis allocations remain separately disclosed under Section 16; do not claim zero initial total supply while ignoring genesis.

The testnet uses `tYuki` as its token symbol (`TOKEN_SYMBOL = "tYuki"` in `src/yuki/units.py`). This is the same asset design under a different display symbol for the testnet environment. No mapping, exchange rate or redemption exists between testnet tYuki and any future mainnet YUKI.

### 18.5 Disclaimer

This document is not an offer, solicitation or investment advice. YUKI's price, liquidity and redeemability are not guaranteed. Participants must assess risks and bear losses. Numerical parameters are simulations and may change before production issuance. Binding terms are governed by final issuance documents.

## 19. Energy and Cost Metrics

Record effective training tokens, training/inference output per unit of electricity, task success, transferred data, duplicate-verification overhead and unit service cost. Publish sample scope, power-measurement method and missing data. Use single-node controls with the same model, data and evaluation criteria to assess distributed overhead and scaling value.

Costs must include wall power, research/verification/aggregation devices, storage, bandwidth, retries and labor. Cost per YUKI is an accounting allocation over actual issuance, marked not applicable when issuance is zero. It establishes neither market value nor an automatic change to the issuance schedule. Pause new tasks or services when funding is inadequate and disclose the effects.

PQC benchmarks must report library/build versions, CPU model, signing and verification p50/p95/p99 latency, throughput under bounded concurrency, memory, malformed-message costs, handshake sizes and database growth. Run these alongside scheduling and recovery loads. A 2-core, 1.25 GB control-plane VPS is a test target, not a supported-capacity claim; keep GPU review and models outside it. Use bounded queues, verification workers, per-peer quotas and early size/version checks. Cache keys must bind the full signed message, key version and policy; invalid inputs cannot grow caches without limit.

## 20. Service Security and Abuse Prevention

### 20.1 Free Quotas and Resale

Free chat uses authenticated website sessions, with server-side account, capacity and quota checks for every request. Reselling accounts, credentials or free quotas and unauthorized forwarding are prohibited. Clients hold no node secrets. Paid application integrations are excluded initially. Future scope changes require separate acceptance and disclosure.

### 20.2 Limits, Metering and Circuit Breakers

Limit account/global request rates, concurrency, context, input/output, queues and daily budgets. Reserve and settle quotas atomically by server request ID. Reconnection does not redispatch work. Passing rate limits does not guarantee capacity. Node failures and security incidents may immediately stop new requests. OWASP resource-consumption and automated business-flow risks inform the design [2][3]; Sections 15 and 17 specify failure handling.

### 20.3 Keys and Anomaly Handling

Issue project-scoped keys for external research tasks and quota interfaces, supporting scopes, limits, rotation, revocation and optional origin restrictions. Combine account behavior, timing, concurrency and network signals to identify mass registration, credential sharing and sustained forwarding. Shared IPs and normal network changes are only supporting signals. Apply verification, throttling, application suspension or key revocation proportionately, with review channels. Audit necessary request IDs, times, usage, limits and reasons without retaining raw secrets or unnecessary conversations.

### 20.4 Node and Scheduling Security

Run tasks in sandboxes with least privilege. Disable untrusted pickle loading and arbitrary remote code. Verify model, data and container signatures/digests, and bound tensor sizes and shapes. Protect upload URLs against SSRF and isolate tenants with short-lived authorization. Aggregate model candidates into staging before evaluation and release. Credential revocation, lease fencing, signed manifests and recovery drills work together; a large node count alone does not establish security.

### 20.5 YUKI-Specific Controls

YUKI creates three abuse incentives requiring explicit controls:

- Sybil and affiliated nodes: allocate by accepted work, with no per-person or per-node minimum reward. Splitting accounts cannot create weight. Registration, wallet and device signals are auxiliary to independent review and affiliation disclosure. Shared or hashed IPs and device fingerprints guarantee neither anonymity nor unique identity.

- Self-generated traffic and collusion: accept only preapproved, funded tasks with research or service purposes. Inference probes, node-generated reward traffic and verification copies must not earn duplicate training or inference rewards. Multi-node collusion, hidden-set leakage and selective submission remain residual risks.

- Front-running and insider activity: issuance and allocation changes are material information. Restrict insider actions before publication and apply a cooling-off period afterward.

### 20.6 Proposed Hybrid Transaction Authorization

The default proposed suite is Ed25519 + ML-DSA-44, with distinct, domain-separated algorithm keys signing the same canonical unsigned transaction envelope. Accept only Verify_Ed25519 AND Verify_ML-DSA-44, with both keys matching registered account state. Bind the network, protocol/suite and key versions, transaction type, recipient, amount, fee, nonce and expiry. Specify exact signing bytes and ML-DSA context; do not invent an unreviewed prehash variant. Reject missing signatures, noncanonical encodings, unknown versions, replays and suite downgrades. A shared seed or signer compromise can still compromise both keys.

Ed25519 has a 32-byte public key and 64-byte signature [8]. ML-DSA-44 has a 1,312-byte public key, 2,420-byte signature and 2,560-byte expanded secret key; its NIST security category is 2 [7]. Thus the default combined public keys are 1,344 bytes and signatures 2,484 bytes. Optional ML-DSA-65/87 suites would total 1,984/2,624 public-key bytes and 3,373/4,691 signature bytes; they are deferred, not enabled account tiers. NIST categories must not be represented as an unconditional number of quantum security bits. Ed25519 itself is not post-quantum secure; hybrid authorization depends on sound composition, implementation and remaining secure algorithms.

### 20.7 Native Wallets and Key Management

Proposed wallets generate a 256-bit master seed locally using the operating system CSPRNG; no seed or asset private key is uploaded to the operator. Use a versioned HKDF-SHA-512 derivation profile [9], with separate labels for each algorithm, network, account, key version and purpose. ML-DSA seed expansion must follow the selected standard-compatible implementation and published recovery vectors. Domain-separated derived keys are not independent entropy sources: master-seed compromise defeats all descendants. Worker/validator identities, asset signing and recovery roles need separate credentials; workers receive no asset master seed.

Encrypt wallet backups using Argon2id-derived keys and AES-256-GCM authenticated encryption [10][13]. An initial memory-constrained test profile is Argon2id m=65,536 KiB, t=3, p=4, a 16-byte random salt and 32-byte output [10]. Calibrate device performance, publish a minimum profile and cap untrusted parameters before allocation; a weak password remains vulnerable. Use 12-byte GCM nonces unique per encryption key, a full 16-byte tag and authenticated format/KDF metadata. Reject tampered files before releasing plaintext; define crash-safe writes, locking and memory clearing.

Prioritize an offline-capable desktop/CLI prototype; Windows, Linux and later web support require separate acceptance. Define the backup/mnemonic format, derivation labels, version and account discovery before promising recovery or compatibility. Test restore with fixed vectors and interrupted backups; a backup must cover later key rotations. Web signing needs reviewed local code, isolated secrets and controlled updates; browser XSS or a malicious client can defeat cryptography. Self-custody means losing all keys and valid backups can permanently lose access. The operator cannot recover arbitrary wallets or reset asset ownership through an account-password reset.

### 20.8 Public-Key Registry and Transaction Size

Proposed registration stores the account identifier, both public keys, suite, KeyVersion, next transaction nonce and activation/revocation state. Bind the initial 256-bit address commitment to a domain-separated canonical encoding of network, suite and both keys, and require proof of possession of both keys. Later transactions resolve the account and key version from authenticated chain state rather than carrying the public keys repeatedly. Historical validation requires the applicable key history or verified state proofs; a mutable server lookup is insufficient. Hash-hidden addresses reduce pre-registration exposure only and are not a substitute for post-quantum signatures.

For one proposed fixed-width transfer profile: ProtocolVersion 2 B, ChainID 4 B, type 1 B, sender 32 B, recipient 32 B, amount 8 B, fee 8 B, nonce 8 B, expiry height 8 B and KeyVersion 4 B total 107 unsigned bytes. The protocol version and registered account state determine SignatureSuite; no extra suite field is counted in this example. Adding both signatures gives 2,591 B; carrying both full public keys would give 3,935 B, so removing repeated keys saves approximately 34.16%. These are serialization estimates, excluding registration, framing, proofs and extensions. Adding any field changes the budget. Nonces, expiry and key versions require atomic checks against consensus state, including after reorganization.

### 20.9 Node Communication and Session Authentication

Evaluate TLS hybrid key establishment using X25519MLKEM768, combining X25519 with ML-KEM-768 under the published TLS profile [11][12], with an approved AEAD such as AES-256-GCM. Pin compatible library versions and test negotiation, all required validity checks, downgrade rejection and interoperability. Hybrid key exchange does not itself provide post-quantum peer authentication. Establish node identity separately through a reviewed hybrid signature profile binding both registered identity keys, a fresh challenge, peer roles, protocol versions and the TLS channel. Its composition and channel-binding implementation require review; ordinary classical certificates alone do not justify a full post-quantum authentication claim.

After authenticated session establishment, use AEAD-protected records and short-lived scoped task credentials; do not attach long-term ML-DSA signatures to every packet. Transactions, identity/permission changes, critical task commitments and settlement authorizations retain durable signatures for independent verification. Session sequence/replay controls, credential revocation and bounded handshake rates remain necessary. ML-KEM is key establishment, not a signature or wallet-recovery mechanism; transport encryption does not stop a participating GPU operator reading runtime plaintext.

### 20.10 Key Rotation, Migration and Emergency Response

A normal rotation requires the current complete hybrid policy, proof of both new keys and a transaction binding the new suite, KeyVersion and activation height. Keep the account identifier stable through an authenticated rotation chain; the initial address commitment must not be incorrectly rechecked against replacement keys. Define revocation heights, in-flight transaction handling, replay protection and key-history retention. Persist the new backup before activation and verify recovery afterward.

Algorithm upgrades require a reviewed proposal, activation height, old-suite cutoff, migration window and published compatibility tests. Recovery through pre-registered independent keys or delayed policies is a future option requiring explicit account opt-in and threat analysis. No recovery or emergency path may accept an already-broken algorithm as its sole authority, waive the active hybrid policy or give the operator a universal asset-transfer key. Where no safe recovery exists, pause affected execution and disclose the limitation rather than promise recovery. Quantum readiness does not repair past weak randomness, stolen seeds or compromised endpoints.

## 21. Model and Data Governance

Register data sources, licenses, versions and permitted uses. Obtain appropriate authorization for troubleshooting, service improvement and training separately, with an independent training-consent option. Review performance, safety, privacy and permissions before release; publish model cards and limits. Preserve required third-party notices and follow derivative/distribution terms. Choose client, training-framework and weights licenses separately.

Initial training uses only clearly authorized public or synthetic data; never distribute personal or confidential data to untrusted nodes. Conversation bodies are not persisted by default. Troubleshooting samples require separate consent and a maximum 30-day retention; training requires separate explicit authorization. Deletion covers caches, swap, crash dumps and backups. Retain eligibility and audit metadata only for necessary periods and legal duties. Before launch, publish retention schedules, cross-border paths and access/deletion channels. Ordinary nodes cannot technically guarantee non-retention; user consent does not eliminate leakage risk.

### 21.1 Storage and Historical Verification

Proposed lightweight nodes use canonical binary encoding, account/key indexes, bounded caches and verified state snapshots; archival nodes retain the history needed to audit issuance and key changes. Snapshot trust, finality, state proofs and synchronization rules depend on the still-unspecified consensus protocol. Pruning is not permission to delete key history, spent-claim state or evidence needed for live disputes. Models, checkpoints and task evidence remain in separately budgeted, content-verified storage with retention and retrieval tests.

At 2,591 raw bytes per transfer, 1,000 transfers/day add approximately 2.591 MB/day or 0.945715 GB per 365 days; 100,000/day add 259.1 MB/day or 94.5715 GB/year (decimal units). These are arithmetic illustrations, excluding block headers, consensus signatures, account/key state, registration/rotation, indexes, settlement proofs, replication and backups. Cryptographic signatures are not assumed compressible; capacity acceptance must use measured total database and bandwidth growth.

## 22. Website Design

Initially the website has no chat. It displays training, capacity and issuance status. Level-specific chat opens only after Section 10's model-quality, sustained-capacity, privacy/security and funding gates all pass.

| Page | Display and Boundaries |
| --- | --- |
| Capacity progress | Benchmark version, C_d, qualifying days and gates; no predicted opening date |
| Training monitor | Base revisions, complete units, candidates and evaluation; local loss is not network progress |
| Model repository | Model cards, licenses, weights/adapters and reproduction configurations |
| Contribution dashboard | Non-asset work, acceptance/appeals, frozen rewards and confirmed transactions |
| Issuance dashboard | Caps, denominators, user/treasury amounts, unissued/pending/burns and genesis |
| Yuki Chat | Closed at L0; afterward show current free quota, limits and node plaintext risk |

Table 13. Website Pages and Initial Functions

Compute progress uses Section 10.2's synchronized intervals and P10 measure. Show benchmark version, reserved effective capacity, missing samples, consecutive qualified days and gate states, without guaranteed opening dates. Publish pseudonymous node IDs and aggregate metrics. Handle identities, addresses, precise locations and affiliations only under authorization and legal duties.

Add model comparisons, research reports and community proposals when supporting data exists. Contributor profiles are public only by choice. Every issuance-dashboard number must link to its settlement records as a minimum standard for inspectability.

## 23. Governance

The founder maintains the current prototype, rules and operations, openly disclosing centralized authority and single points of failure. Significant changes state reasons, effective dates and rollback plans. Publish contribution statistics, YUKI issuance and operating funds separately. The public repository provides README, CONTRIBUTING, SECURITY, license inventories, reproducible experiments and Issues. Code review and security reporting use separate channels. Code contributions do not automatically earn assets.

Future changes to issuance, pool shares and asset permissions require legal review, public proposals and advance notice without changing confirmed assets retroactively. If a solo operator cannot independently review critical execution, remain in test mode. Production minting, treasury spending and permission changes need independent review, separated authority and traceable signatures. Two-person approval cannot mean one person controlling every identity.

## 24. Minimum Viable Product and Acceptance

| Stage | Resources and Scope | Acceptance |
| --- | --- | --- |
| Local prototype | CPU simulation, owned GPUs, isolated testing | Lease fencing, unique settlement, event replay, ledger/quota concurrency and recovery |
| External GPU tests | ≥2 independent external nodes plus verification resources | Same-round/base training; single-node quality comparison, communication costs, recovery and attack/honest-error tests |
| Public testnet | Valueless test YUKI; non-sensitive public/synthetic data | Pools, 1% + 1% fees, rounding, appeal freezes, eligibility expiry, repeated execution, post-burn recovery, reorganizations/failures and resets |
| Production issuance assessment | Entity/legal, execution layer, security and 90-day funds | Reproducible settlement, separated authority, no test migration; otherwise remain testing |
| L1 chat | Four gates; C_d≥5,000 for 14 complete days | Evidence of load/privacy/agreements/budgets/missing-sample handling/immediate circuit breaking; redemption not automatic |
| YUKI redemption pilot | Separate legal, native-protocol and fulfillment budget | Reserve capacity first; authorize idempotently after finality; executable compensation, no assumed burn rollback |
| External research | Authorized data, qualifying tasks and funded budget | Inspectable delivery, failures and licenses; no default commercial API |

Table 14. Stages and Acceptance Criteria

Candidate technologies include PyTorch/PEFT, FastAPI, SQLite for prototypes or PostgreSQL, external object storage and compatible inference engines. Freeze versions and compatibility in experiment manifests. Database migration is not promised to require only a connection-string change; retest concurrency, time handling, types, constraints and backup recovery on the target database. YUKI remains simulated testing. The native wallet, hybrid protocol, consensus and batch settlement lack project implementation evidence and require the additional acceptance below.

### 24.1 Additional Security Acceptance

Require known-answer and cross-implementation Ed25519/ML-DSA tests; reject either missing/invalid signature, every signed-field mutation, cross-network replay and downgrade. Verify seed/backup recovery, wallet tamper rejection, registered-key binding, rotation cutoffs, stale-key rejection and crash recovery. Exercise duplicate claims, root replacement, unavailable evidence, delayed issuance, reorganizations and supply reconciliation. Test hybrid channel authentication, challenge replay and credential revocation. Report attack detection and honest-device errors separately. Publish workload-specific latency, memory, throughput and storage results, plus independent review before production; successful arithmetic is not implementation acceptance.

## 25. Solo Development Roadmap

Use owned hardware for CPU/GPU prototypes, leases, review, aggregation and event replay; then invite at least two independent external nodes to closed testing, followed by a valueless testnet. Production issuance, chat and YUKI redemption each require separate acceptance, not calendar-triggered launches. Experiments may shrink, but one node cannot replace two independent nodes or weaken independent-collaboration criteria.

Before publishing on GitHub, remove secrets, personal information and sensitive history. List reproducible results, unfinished modules and contributor tasks. Continue local research without external nodes and label the experimental status. Do not claim a completed distributed-training or public-inference network.

### 25.1 Security Implementation Sequence

Phase 1 — Cryptographic prototype: freeze signing/derivation formats, implement dual signing and encrypted local backups, and publish recovery and rejection tests. Phase 2 — Isolated native accounts: prototype registration, indexed keys, transfers, nonces and rotation under explicit test execution rules; do not describe this as production consensus. Phase 3 — Training integration: retain the two-independent-node gate, scoped worker identities, controlled verification and checkpoints. Phase 4 — Batch settlement: exercise frozen manifests, Merkle proofs, budgets, idempotency, availability and supply reconciliation using valueless YUKI. Phase 5 — Network hardening: review consensus and independent authority, deploy tested hybrid communication and migration, run load/failure drills and obtain external security review. Phases are proposed and may overlap experimentally; no production launch or completed milestone is asserted. Inference and redemption keep their separate gates.

## 26. Initial Budget and Funding Uses

The earlier infrastructure range is approximately USDT 0–38.57/month; the technical design's earlier estimate is approximately USDT 11.43–27.14/month. Both are unverified control-plane examples, not full operating commitments. Existing equipment still incurs electricity, depreciation and opportunity costs. Include VPS, database backups, object storage/egress, GPU verification and aggregation, retries, community-node costs, audits, labor, legal and privacy work. Verify prices and capabilities before procurement and launch.

Only funded, spendable and lawful resources enter the budget. Token prices, future liquidity and locked allocations are not cash:

| Source | When Budgetable | Purpose | Limits |
| --- | --- | --- | --- |
| Team funds | Actually received, spendable fiat | Initial infrastructure, compute and review | Disclose duration; no unlimited support promise |
| Donations/research grants without return promises | Lawful terms; received funds | Specified research and operations | No promised YUKI returns or price support |
| Ecosystem genesis allocation | Unlocked, approved, lawfully realized cash | Approved ecosystem purposes | Token book value is not cash |
| Protocol-fee treasury | Verifiable minting; lawful realization before cash budgeting | Audits, infrastructure and verification only | Quarterly disclosure; no double counting contribution issuance |

Table 15. Funding Sources

Sustainability is not automatically established by 20 nodes or costs 50% below public prices. Meet at least these prelaunch conditions and publish evidence monthly:

- Available funded resources cover the next 90 days of planned spending and a specified contingency reserve. Otherwise stop expansion and reduce new tasks. Ninety days is a proposed gate, not an achieved funding status.

- Verification, aggregation and data-processing capacity cover accepted work, with measured latency, quality and recovery meeting requirements. Node counts and assumed prices cannot substitute for these metrics.

- Free quotas, committed services and in-flight requests are backed by capacity and budgets. YUKI burns and unrealized service revenue do not count as funding.

Account for four spending categories and disclose them quarterly:

(1) Infrastructure and computation: control plane, model distribution, backups, research, independent verification and aggregation, including owned hardware and controlled external executors.

(2) Independent-node experiments: use funded fiat grants for any subsidies; disclose budgets, recipients and affiliations in advance. Do not issue extra YUKI outside the contribution schedule or restore points through equivalent service credits.

(3) Security and privacy: milestone funding for client, ledger and native-protocol reviews, attack experiments, incident response and deletion mechanisms.

(4) Legal and governance: entity formation, permissions, data rights, identity services and recurring disclosure. Actual quotations remain to be obtained.

Liquidity is not essential initial operating spending. Do not divert service or verification budgets to support prices. Disclose contraction plans and suspension conditions when funding falls short. Do not assume treasury sales can cover gaps or promise unlimited founder financing.

## 27. Research Questions

Compare honest heterogeneous-device error, local-training convergence, parameter-averaging bias, communication/aggregation overhead, recovery and verification coverage. Publish attack-injection results and confidence intervals. Without adversarial experiments, do not claim cheap fraud resistance.

Economic experiments test consistent execution of shares, fees, rounding, freeze delays and eligibility gates. Cost recovery and voluntary participation under tail rewards remain unproven. Assumed token prices do not prove sustainability, and valueless test behavior is not equivalent to real economic incentives.

A more basic question is what a network an order of magnitude slower than commercial AI could usefully do. Real-time chat may be unsuitable; batch evaluation, synthetic-data generation, dataset processing and small-model fine-tuning may be more viable. These prioritize reproducibility, auditability and contribution records over first-token latency. Work with early users and external nodes to identify useful slow-but-verifiable workloads before fixing a service catalog.

The 5,000/50,000/200,000 output-token/s tiers are inherited planning thresholds, not verified service capacity. Earlier RTX 5060, 0.47B, batch-16, 2,463-token/s and 3.82-training-step/s claims lacked complete scripts, hardware/software configurations and raw logs. This edition treats them as neither verified measurements nor a basis for GPU counts. Publish end-to-end benchmarks, tail latencies and reservations before deciding whether thresholds fit.

PQC research must test protocol composition, key derivation and recovery, native-consensus assumptions, hostile verification workloads, session authentication, migration and total storage. No benchmark currently establishes that the smallest VPS can run all control-plane roles. Explore higher signature suites, independent recovery policies and cryptographic training proofs only after the default profile is validated; none is an enabled production feature.

## 28. Risks and Suspension

| Risk | Suspension or Adjustment |
| --- | --- |
| Too few independent nodes | Stop rounds below K; do not relabel single-node work as multi-node validation |
| Verification/aggregation failure | Stop new tasks and review backlogs, budget overruns, missed attacks or model regression |
| Insufficient service capacity/funds | Stop new redemptions and requests; fulfill existing commitments under Section 17 |
| Security/data leakage | Immediately revoke nodes/credentials/routing, isolate data and give required notices |
| Unclear data/model rights | Isolate shards/revisions and stop distribution/release |
| Reward/execution mismatch | Freeze affected execution; reconcile manifests and transactions, no duplicate minting or hidden database correction |
| Price/supply volatility | Adjust future scope/budgets, not automatic curve changes or price support |
| Missing legal/entity conditions | Stop affected issuance/transfers/redemptions; retain lawful non-asset research, no indefinite debt |

Table 16. Risks and Suspension Conditions

After recovery, disclose impacts, corrected decisions, data handling and reconciliation. Training, inference and issuance may pause independently. Stopping new work does not erase lawful frozen execution obligations, nor justify indefinite debt for prohibited issuance. Security incidents first stop affected paths. Rule changes apply only to future periods.

For suspected key or algorithm compromise, suspend the affected signing/settlement path, retain evidence and publish the applicable cutoff and recovery constraints. A valid signature cannot cure a malicious or unavailable settlement manifest. If trusted state, authority separation, evidence retrieval or duplicate prevention fails, halt affected issuance. Keep asset ownership, operator service credentials and emergency administration separate; outages cannot justify custody takeover.

## 29. Long-Term Vision

The community supplies verifiable computation; the network trains and shares usable, reproducible models. Contributors receive YUKI under public rules, while ordinary users try services freely when resources permit. Contribution statistics stay transparent and non-asset. Trust comes from actual model quality, effective collaboration and affordable operations as distributed training is tested incrementally.

## References

[[1] Douillard et al. DiLoCo: Distributed Low-Communication Training of Language Models. arXiv:2311.08105v3, 2024. Research reference, not a claimed project reproduction.](https://arxiv.org/abs/2311.08105v3)

[[2] OWASP API Security Top 10. API4:2023 Unrestricted Resource Consumption.](https://owasp.org/API-Security/editions/2023/en/0xa4-unrestricted-resource-consumption/)

[[3] OWASP API Security Top 10. API6:2023 Unrestricted Access to Sensitive Business Flows.](https://owasp.org/API-Security/editions/2023/en/0xa6-unrestricted-access-to-sensitive-business-flows/)

[[4] U.S. SEC. Application of the Federal Securities Laws to Certain Types of Crypto Assets and Certain Transactions Involving Crypto Assets. Release 33-11412, March 17, 2026; effective March 23, 2026.](https://www.sec.gov/rules-regulations/2026/03/s7-2026-09)

[[5] Regulation (EU) 2023/1114 (MiCA), 2023.](https://eur-lex.europa.eu/eli/reg/2023/1114/oj)

[[6] California DFPI. Digital Financial Assets Law Frequently Asked Questions. Accessed December 6, 2026. Applicability reference, not proof of a project license.](https://dfpi.ca.gov/regulated-industries/digital-financial-assets/digital-financial-assets-law-frequently-asked-questions/)

[7] NIST. FIPS 204, Module-Lattice-Based Digital Signature Standard, 2024, Table 2 and Sections 3–5; consult published errata before implementation. https://csrc.nist.gov/pubs/fips/204/final

[8] RFC 8032. Edwards-Curve Digital Signature Algorithm (EdDSA), 2017, Section 5.1. https://www.rfc-editor.org/rfc/rfc8032

[9] RFC 5869. HMAC-based Extract-and-Expand Key Derivation Function, 2010. https://www.rfc-editor.org/rfc/rfc5869

[10] RFC 9106. Argon2 Memory-Hard Function, 2021, Section 4. https://www.rfc-editor.org/rfc/rfc9106

[11] NIST. FIPS 203, Module-Lattice-Based Key-Encapsulation Mechanism Standard, 2024; consult published errata. https://csrc.nist.gov/pubs/fips/203/final

[12] RFC 10024. Post-Quantum Traditional (PQ/T) Hybrid Key Agreement Mechanisms for TLS 1.3, Section 4. https://www.rfc-editor.org/rfc/rfc10024.html

[13] NIST SP 800-38D. Galois/Counter Mode (GCM) and GMAC, 2007. https://csrc.nist.gov/pubs/sp/800/38/d/final

## Version Notes

Version 0.7 retains community GPU collaboration, open self-developed models, YUKI rewards and capacity-gated chat, while removing points and dual assets. It corrects verification, settlement, aggregation, capacity, privacy, funding and compliance boundaries. Tables 17–21 replace earlier historical change tables so retired rules are not presented as current design.

December 6, 2026 denomination update: costs, operating-budget examples and Table 11 price assumptions are expressed in USDT. Device-equivalent examples, YUKI issuance and reward rules are unchanged.

December 6, 2026 Security Revision 1: no partner custody, issuance or settlement dependency; user-controlled native keys; Ed25519 + ML-DSA-44; indexed public keys; off-chain training and frozen batch commitments; proposed hybrid sessions, storage and migration. Sections 4–6, 14, 16–21 and 24–28 are extended, and Appendix B15–B20 records open gates. The 29-section structure, YUKI-only design, issuance arithmetic, USDT cost denomination and earlier v0.7 review history are retained. No new feature is represented as implemented.

| Original Location | Finding | v0.7 Revision |
| --- | --- | --- |
| Abstract, 1–3, 14–15 | Points/dual assets duplicated rights and redemption liabilities | Non-asset statistics, YUKI and free rate-limit quotas only |
| 4, 7 | Zero operator compute conflicted with GPU review | Owned research/verification allowed without production rewards |
| 5, 13 | Equal batches called equivalent updates; stale results rolled forward | Frozen family/optimizer; weighted averaging; no stale cross-round updates |
| 6, 16 | Manifests treated as proof; verification duplicated rewards | Limited verification claims, controlled review, separate budgets/execution IDs |
| 10, 22 | Peak extrapolation and inconsistent daily capacity | Synchronized P10×0.7, missing means unavailable, four gates and immediate circuit breakers |
| 14, 16 | Immediate settlement, corrections and eligibility debt conflicted | Seven-epoch appeals, per-epoch freeze, original-epoch caps, idempotency, ineligible shares unissued |

Table 17. v0.7 Mechanism and Technical Changes

The following lists economic and operating changes against original locations. Appendix A details findings and evidence limits.

| Original Location | Finding | v0.7 Revision |
| --- | --- | --- |
| 16, Tables 6–12, Figure 1 | 30.4-day illustration mixed horizons/supply; fees omitted | 30-epoch protocol months; recalculate schedule, allocation, supply and net 98% rewards |
| 17; technical-design 9.2 | Burning described as reversible | Capacity reservation, finality, idempotent recovery and separate compensation |
| 10, 18, 21 | Screening/encryption implied runtime secrecy | State plaintext access, sensitive-data limits and separate training authorization |
| 18 | Location/licensing and partner architecture unresolved in earlier text | No custody/issuance/settlement partners; entity/legal gates retained; native self-custody proposed |
| 11, 26–29 | Non-commercial scope conflicted with paid tiers and revenue | Remove paid tiers/revenue fallback; separate cash and tokens |
| Throughout/version tables | Stale terminology, mappings, versions and tables | Retain 29 sections; update Tables 1–21, Figure 1 and version notes |

Table 18. v0.7 Economic, Privacy and Operating Changes

Technical Design v0.3 was used for comparison only and remains unchanged. The differences below are inputs to its next revision, not implemented corrections.

| Technical Design v0.3 | Pending Issue | Whitepaper v0.7 |
| --- | --- | --- |
| Cover, 1.2, information table, Appendix C | Cover says v0.3, table v0.2; repeated v0.5 references | Current boundaries in this edition; technical file unchanged |
| 2, 5, 8–9, 11, Appendix A | Points/ledger fields, redemption APIs, paid source in DDL | Remove points; separate work events, asset execution and limits; 14–17 |
| 4.4, Table 8 | Excludes blockchain/tokens while designing YUKI minting | Simulate first; production execution pending; 4, 16, 24 |
| 6.5, AC-19 | Precision multiplies batch; late updates roll forward | B_eff excludes precision; freeze same-base rounds; 5, 13 |
| 7.1–7.3, Q5 | Conflicting new-node sampling tiers, unclear verifier ownership | High risk reviewed fully; separate controlled review budget; 6, 26 |
| 9.2, 10.6 | Whole burn rollback and automatic five-minute reservation release | Irreversible recovery; fence execution before release; 15, 17 |
| 10.3 capacity SQL, Q8 | AVG labeled median; stale state on missing samples; alternative 2k gate | Synchronized P10, missing unavailable, consistent planned 5k; 10 |
| 13, 14, 15–16 | Hashed-IP privacy, GPU rental versus zero compute, one node replaces independent collaboration | Residual-risk notice, separate verification role, ≥2 external nodes; 7, 18, 24 |

Table 19. Pending Changes to Technical Design v0.3

The original broad vision remains. Where older sections conflict, v0.7 defines the current design. Launch gates still require implementation and acceptance; writing them here does not complete them.

| Term | Current Definition |
| --- | --- |
| Effective-work statistics | Correctable work events/measurements, not balances or service claims |
| Free quota | Non-asset service rate limit; no balance, rollover or claim on assets |
| YUKI | Sole proposed reward asset; test identifiers confer no production rights |
| Protocol issuance month | 30 consecutive 100-block epochs from activation |
| Accepted / frozen / confirmed | Labor accepted / dispute-resolved manifest fixed / execution finality reached |
| Gross issuance / net reward | Gross includes treasury; user rewards are after fees |
| Total / circulating supply | Minted minus confirmed burns / additionally depends on locks and non-circulating states |
| Model release | Aggregated candidate passes quality/safety evaluation; separate from labor acceptance |

Table 20. Terms and Boundaries

| Whitepaper | Technical Design v0.3 | Unified Scope |
| --- | --- | --- |
| 4–7, 13 | 2–7, 14–16 | Roles, tasks, verification, aggregation, hardware and independent collaboration |
| 10–11, 15, 20, 22 | 3.4, 9–13 | Free limits, capacity gates, privacy, metering and reservations |
| 14, 16–18 | 5, 8–9, 11, Appendices A/C | Single asset, frozen settlement, irreversible execution and legal gates |
| 19, 26–28 | 7.4, 14–18 | Measured costs, funded resources, risks and unverified conditions |
| 21, 23–25, 29 | 13, 15–18 | Permissions, open collaboration, governance, staged acceptance and vision |

Table 21. Section Cross-Reference (Whitepaper Sections 1–29 Retained)

This is an early research design. Appendix B lists unverified legal arrangements, performance, funding and implementation status. Production issuance or service commitments require their acceptance, disclosure and legal gates; this whitepaper alone cannot launch them.

### v0.8 Implementation Changes (December 2026)

| Section | Change | v0.8 Revision |
| --- | --- | --- |
| 5 | Aggregation method not specified in code | Coordinate-wise median (`aggregate_median`) is the testnet default; trimmed-mean available; adversary cannot displace more than its rank |
| 5 | No delta bandwidth reduction | Top-k sparsification + int8 quantisation (`delta_codec.py`); analytic error bound enforced by auditor; reduces upload ~90–95% |
| 6 | Challenge bound only evidence digest | Per-step Merkle certificates (72B leaf: step_index + batch_seed + weights_hash); O(log K) bisection via `/text-bisect-step`; 8 attack types injected and all blocked |
| 16A.5 | Commitment bound checkpoint + evidence digest only | Delta-digest commit-reveal (`delta_commitment` column, schema v39); reveal delay `YUKI_REVEAL_DELAY_BLOCKS`; prevents copy-after-reveal |
| 18.4 | Testnet token symbol not documented | `tYuki` testnet symbol (`TOKEN_SYMBOL = "tYuki"`) clarified; no mainnet mapping |
| 16.3 | Table 8 in body text | Moved to Version Notes as "v0.7 Genesis Allocation (Historical)"; body now has prose cross-reference |

Table 22. v0.8 Implementation Changes

### v0.7 Genesis Allocation (Historical)

The following table was Table 8 of Whitepaper v0.7. It is retained as a historical record. Current policy sets the Genesis allocation to 0 YUKI per the zero-premine amendment above. No retroactive claim, conversion or testnet-to-mainnet mapping exists.

| Category | Theoretical Quantity (YUKI) | Reference Share | Release / Purpose |
| --- | --- | --- | --- |
| Contribution issuance incl. audit and treasury | 1,474,077.51850486 | 82.80% | Upper bound over 181 protocol months; work rewards 98%, audit 1%, treasury 1% |
| Team and advisers | 120,000.00 | 6.74% | Lock for 12×30 epochs from genesis, then linear release over 48×30 epochs |
| Ecosystem/community | 120,000.00 | 6.74% | Approved grants with disclosure; not funded cash |
| Proposed liquidity | 40,000.00 | 2.25% | Locked until arrangements are established; no listing promise |
| Compliance/emergency reserve | 26,300.00 | 1.48% | Audits, legal and emergencies; no retroactive test rewards |
| 181-month reference total | 1,780,377.51850486 | 100% (rounded components) | Theoretical upper bound, not maximum supply |

Table 23. v0.7 YUKI Allocation (Historical Reference Only — Not the Active Allocation)

## Appendix A. Review Scope, Findings and Revision Rationale

The review covered all 283 body paragraphs, 22 tables and one figure in Whitepaper v0.6, and all 335 body paragraphs, 53 tables (including code/SQL blocks) and three architecture/state diagrams in Technical Design v0.3. Headers, footers, versions and section mappings were checked. Referenced schema.sql, verify_schema.py, repositories, raw benchmarks and legal documents were not provided and are not verified.

### A.1 Mechanisms and Technology

A01. The earlier abstract and Section 14.1 excluded evaluation/inference from YUKI, while 14.2 introduced an inference pool. Section 16.4 stopped when training was empty, omitting valid inference. The revision uses training only at L0, future explicit 85/15 pools, and per-pool issuance decisions.

A02. Indefinitely pending minting in former Section 14.3 contradicted per-epoch caps without carryover. Retries now execute the original frozen epoch's manifest, while ineligible shares remain unissued. Delays create no additional assigned-day allowance.

A03. Whitepaper Section 6 and technical-design Section 7 treated curves, digests or hidden-set performance as proof of computation. The revision separates claims from evidence. Honest local updates need not each reduce independent-set loss; direction thresholds do not replace execution review.

A04. Duplicate verification in former Section 6 conflicted with paying only one result per shard in 16.6, leaving review costs uncovered. Dedicated verification copies now use operating funds and do not enter reward denominators.

A05. Whitepaper Section 13 and technical-design 6.5 incorrectly treated equal nominal batches as necessarily equal gradients; the latter multiplied by precision. The revision addresses data, normalization, optimizer and numerical differences and limits comparisons to one task family.

A06. Technical-design 6.5/AC-19 rolled late updates into later rounds despite base-revision checks. Stale updates now stay out of later rounds; insufficient K aborts the round. Staging, evaluation and rollback are explicit, with valid labor assessed separately from model release.

A07. The operator's zero-compute rule conflicted with GPU verification/aggregation outside the control plane. Disclosed research/verification devices are now allowed without production rewards or community inference credit. Production training still comes from the community.

A08. Whitepaper Sections 10/22 and capacity SQL mixed seven-day/fourteen-day and median/AVG rules. Adding single-card peaks ignored simultaneous availability. Synchronized sampling, daily P10 and a 0.7 safety factor now apply. Missing samples never qualify; current faults trigger immediate circuit breaking.

A09. Earlier 5k throughput was equated with concurrency 50, and 0.47B GPU counts were extrapolated to opening capacity. Only planning thresholds remain, alongside prefill, first/inter-token latency, KV cache and mixed-load testing. GPU counts and concurrency are not promised.

A10. Technical-design 9.2 claimed chain burns and local writes could roll back together; 10.6 automatically released still-running reservations after five minutes. The revision uses irreversible-transaction recovery and compensation, with termination confirmation or fencing before quota release to prevent double spending.

### A.2 Economics, Operations and Compliance

A11. Former Sections 1/14–15 promised fixed service rewards, preserved historic points and locked redemption rates without funded inference capacity. Those mechanisms and interfaces are removed. Non-asset work statistics create no service liability. Any real existing entitlements require separate review rather than unilateral cancellation.

A12. Former Table 6 described both roughly 1.49 million and 1.8 million contribution issuance over 181 months, mixing genesis and contributions. Examples also omitted fees. Tables 6–12 and Figure 1 now use 30-day protocol months. Genesis is separately 306,300; treasury issuance is inside the curve; the example 100 becomes 99 net YUKI.

A13. Tail issuance after 181 months conflicted with entering the tail in month 150. The cap now first reaches 50 per epoch in protocol month 150; month 181 is only a reporting horizon. Perpetual issuance guarantees neither a perpetual network nor fixed inflation.

A14. One universal training-step unit could reward tasks with very different costs. Initially only one comparable rewarded task family is allowed, using effective tokens. Heterogeneous pooling and multi-model inference buckets require separate validation.

A15. Non-commercial positioning conflicted with paid quotas in Table 2, paid integration in Section 20 and service revenue in 26–27. Paid plans and assumed future revenue support are removed. Funded 90-day budgets constrain scope; token book values and cash are separate.

A16. Extra launch YUKI subsidies without changing the curve had no stated source, while ecosystem reserves and fees could be double-counted. Additional experimental support now uses funded fiat. Token uses and realized income are disclosed separately; treasury fees create no extra issuance.

A17. Zero starting rewards and no operator share could imply no team preallocation. Team/ecosystem genesis proposals remain explicit and separate from node rewards. Supply upper bounds include genesis.

A18. Screening and transport/disk encryption cannot protect runtime plaintext; hashing IPs does not establish anonymity. The revision states that operators may read inputs, outputs and caches. Content is not retained by default, sensitive data is excluded, training needs separate authorization, and deletion/incident response are required.

A19. Earlier California operations, licensed partners and liquidity claims lacked evidence. Current architecture expressly excludes custody, issuance and settlement partners. Operating-entity and jurisdiction checks remain unresolved. Official sources are review inputs, not proof of a license, exemption or asset classification.

A20. Governance called ecosystem funds non-financial, while a solo system required two-person approval. Advisory governance and actual responsibility are now distinct. Production funds and minting require independent review; otherwise remain in test mode.

### A.3 Unchanged Technical Design: Pending Implementation Corrections

A21. Component counts varied between six, seven and eight. Invariants were called seven in one place and nine in test notes. Milestones, acceptance counts, versions and appendix mappings retained stale content. The technical design is not renumbered here; its next edition should reconcile against Tables 19 and 21.

A22. The SQLite single-writer-process description actually named API and scheduler processes. SQLite/PostgreSQL differ in types, locks, constraints, return semantics, time and migration. Standard SQL alone does not establish low-risk migration. Executable scripts and concurrent recovery tests on both databases are needed.

A23. The duplicate index used status=verified, while workflows mainly used accepted/verifying. Submission JSON claimed 200 steps with five loss values, inconsistent with requiring one value per step. Work hashes lacked data/code/hyperparameter fields. Version these definitions explicitly.

A24. Unique artifact hashes may reject honestly identical results; first-arrival rewards may favor copied artifacts. Combine lease generations, content, execution ownership and review rather than treating a fingerprint as proof of labor.

A25. Deployment baselines and memory settings varied among 2C8G/4C8G/6C4G, and Section 14.4 was duplicated. Hourly SQLite incremental backups, object-store RPO=0 and executable migrations lacked evidence. Measure consistent configurations, recovery targets and complete backup workflows in the next edition.

A26. AC-02 promised 100% completion after arbitrary failures despite finite retries. AC-06 required results no worse than a single machine without seeds or tolerances. Specify fault scope, resource-restoration assumptions, error bounds and statistical tests rather than unlimited guarantees.

## Appendix B. Unverified Assumptions and Required Evidence

All items below are hypotheses, not established capabilities or external commitments. Parameters may change during tests; freeze the applicable version before production tasks begin.

### B01. Training Feasibility

Hypothesis: at least two independent external GPUs can complete one local-training round over the Internet.

Evidence needed: real configurations, seeds, data, single-node controls, training curves, recovery and communication logs, before public training tests.

### B02. Aggregation and Optimizers

Hypothesis: effective-token-weighted parameter averaging and local optimizer resets do not destabilize the target small model.

Evidence needed: multi-round convergence, non-IID/disconnection/late-result controls and release rollback experiments. The DiLoCo paper is not a substitute.

### B03. Verification Strength

Hypothesis: 10%–20% sampling has acceptable cost and residual attack risk.

Evidence needed: honest cross-device tolerances; poisoning, collusion, copying, fabrication and evaluation-leakage injection; false-rejection/missed-detection rates and confidence intervals. Otherwise retain low-value testing.

### B04. Economic Parameters

Hypothesis: the 1,000-per-epoch cap, 2% decay, 50-per-epoch tail and 1% + 1% fees attract long-term voluntary supply.

Only arithmetic consistency has been checked, not price, liquidity, supply or profit. Production proposals need cost and participant research, without promised cost recovery.

### B05. Future Pool Split

Hypothesis: 85/15 reward pools and 8:2 resource planning suit actual workloads.

Their purposes differ. Real-request metering, self-traffic prevention and capacity-reservation experiments are required. Until acceptance, enable training only.

### B06. Issuance Execution

Hypothesis: the native execution protocol can enforce authorized caps, restricted transfers where required, finality, eight-decimal precision, reorganization/duplicate-execution handling, hybrid authorization and real supply reduction.

Consensus, validators and production execution are not specified or implemented. Require prototypes, independent review, separated permissions and transaction/supply reconciliation. There is no partner execution fallback; centralized training acceptance is not chain consensus.

### B07. Settlement Delay

Hypothesis: operations can support a seven-epoch appeal window and whole-epoch dispute freezes.

Test multi-epoch backlogs, restricted eligibility, denominator corrections, ownership conflicts and replay. Publish expected delays; do not force settlement through unresolved disputes.

### B08. Capacity Thresholds

Hypothesis: 5k/50k/200k thresholds, P10×0.7 and 20-hour qualification fit the target service.

No end-to-end measurement exists. Require target-model mixed-length loads, first/inter-token latency, concurrency, KV-cache, missing-sample and failure reports. L1 concurrency 50 is not guaranteed.

### B09. Privacy and Security

Hypothesis: controlled nodes, agreements and minimization make non-sensitive pilot risks acceptable.

TEE, end-to-end confidentiality and prevention of runtime reading are unverified. Require data flows, node locations, lawful permissions, log/cache deletion, access audits and incident-response drills.

### B10. Legal Entity and Eligibility

Hypothesis: the operating entity, jurisdictions and production YUKI activities can satisfy applicable legal requirements under self-custody without partner issuance or settlement.

Require registrations, contracts, license applicability, activity/participant scope, data-protection and tax advice. None was provided; default to research/testing only.

### B11. Operating Funds

Hypothesis: team resources or grants can fund the 90-day plan and reserve.

No balances or grant evidence were provided. Require spendable funds, quotations, compute/bandwidth measurements and monthly cash plans. Token book values are not substitutes.

### B12. Historic Rights and Permissions

Hypothesis: no production redemption rights were actually issued, and data/model licenses permit intended uses.

Check historic ledgers, contracts, notices and each data/model license. Resolve any accrued rights lawfully and separately; this revision cannot erase them.

### B13. Redemption Fulfillment

Hypothesis: post-burn authorization recovery, validity extensions and non-fulfillment compensation are funded and executable.

Require fault injection, capacity reservations and acceptable user terms. Do not enable redemption without lawful, affordable compensation arrangements.

### B14. Operational Implementation

Hypothesis: the technical design's SQL, recovery targets, resource budgets and security controls exist in the actual system.

No code, schema.sql or execution reports were provided. Test concurrency, migration, backup recovery and security on the target database, hardware and storage.

### B15. Hybrid Authorization and Native Protocol

Proposed, unimplemented: Ed25519 + ML-DSA-44 with AND verification. Freeze signing contexts, canonical encoding, registry and consensus rules; publish vectors, interoperability, downgrade/replay rejection, malformed-input costs and independent review. Optional stronger suites remain deferred.

### B16. Wallet Recovery and Rotation

Unverified: the native wallet, derivation/mnemonic format, encrypted backups and migration. Test platform entropy, Argon2id calibration, AEAD nonce uniqueness, cross-version recovery, crash-safe rotation and independent recovery options. No operator recovery service or custody exists.

### B17. Batch Settlement and Availability

Unverified: leaf encoding, authority policy, batch-credit versus claim mode, availability, proof retrieval, spent-claim state and root/reorganization handling. Demonstrate original-epoch caps and exactly-once economic effects. A Merkle root alone is not training verification.

### B18. Hybrid Node Sessions

Unverified: selected TLS library support, hybrid negotiation and post-quantum identity binding. Review the challenge/channel-binding profile, authentication composition, revocation, replay/downgrade tests and denial-of-service limits. A standardized key-exchange profile does not certify the application.

### B19. Resource and Storage Envelope

Unverified: latency, throughput, database growth and the 2-core/1.25 GB control-plane target. Transfer-size and signature-volume figures are arithmetic examples. Measure registration, proofs, consensus, archives, replication and fault workloads before setting support limits.

### B20. Independent Authority and Migration

Unresolved: validator admission/finality, issuance approvals, treasury permissions, upgrade activation/cutoffs and safe opt-in recovery. No custody or settlement partner will supply these roles. Independent review and authority separation remain production gates; a solo prototype stays in testing until they are achievable.
