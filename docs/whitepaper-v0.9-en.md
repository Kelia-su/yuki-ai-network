PROJECT WHITEPAPER — Concept, Issuance and Technical Feasibility

# Yuki AI Network

A Community-Driven Distributed AI Network

Whitepaper v0.9, Revision 1 — December 2026 — English Edition

This edition supersedes v0.8 Revision 1 for the sections listed in the version notes.  It promotes five mechanisms implemented and verified in the testnet since v0.8 to documented status: the DiLoCo distributed training protocol with outer SGD-Nesterov aggregation, transfer fee anti-spam, multi-producer v5 blocks with round-robin proposer and BFT commit certificates, zlib delta compression, and intensity-gear task scheduling.  It also closes the issuance-audit discrepancy on the contribution upper bound and documents the testnet-only environment flags.  All sections not listed in the v0.9 version notes are carried forward verbatim from v0.8 Revision 1.

> **Zero-premine amendment (unchanged from v0.7):** The 306,300 Genesis allocation in the original v0.7 document is superseded. Current policy sets the Genesis allocation to **0 YUKI**. The 306,300 table and references below are retained as v0.7 history, not as the active allocation. No retroactive claim, conversion or testnet-to-mainnet mapping exists.

> **Testnet token symbol:** Test YUKI issued on the testnet uses the symbol **tYuki** to distinguish it from production YUKI. Test balances have no value and are reset independently of mainnet. References to "YUKI" in sections describing production issuance, governance, and service redemption do not apply to tYuki.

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

The proposed direction is a native YUKI account and execution protocol with user-controlled wallets, without an EVM-wallet dependency or partner custody. Consensus, validator admission, finality and execution rules are not yet fully specified or implemented; block production rules for the single-producer and multi-producer modes are documented in Section 4.2. The operator prepares frozen settlement manifests but must not hold user asset keys. Issuance authority and treasury permissions are distinct protocol roles requiring the reviews in Section 23. Initial research remains centralized testing; training acceptance is not chain consensus, and recording a result on-chain does not prove training occurred.

### 4.1 Computation, Authorization and Settlement Boundaries

Keep GPU training, aggregation, evaluation and artifact distribution off-chain. The proposed chain stores account/key state, asset transfers, authorized issuance, final settlement commitments and necessary audit digests. Wallet authorization, chain consensus, task scheduling, computation verification and data availability are separate security responsibilities. Post-quantum transaction signatures protect authorization only; they do not establish useful-work correctness, consensus safety or a fully post-quantum network.

### 4.2 Native Block Protocol

**Status: implemented and verified in testnet (schema version 40).**

The native chain produces one block per settlement epoch. Two block modes are supported:

**Single-producer mode (v4):** One node holds the producer key, signs each block, and distributes accumulated transfer fees to its own address at block time.

**Multi-producer mode (v5):** A configured validator set rotates the proposer by round-robin (`proposer = validators[height mod n]`). Each block carries a `CommitCertificate` with ≥ ⌊2n/3⌋ + 1 precommit votes signed by validator keys (Ed25519 + ML-DSA-44). The certificate is stored on-chain for independent verification but is excluded from the content hash that validators vote on (preventing a circular hash dependency). The proposer signs the block with the domain `YUKI/native/v5/block-sign`.

**Transfer fee anti-spam:** Every transfer must pay a minimum fee of `0.000001 YUKI`. Fees collected during the epoch are distributed to the block proposer at block-production time, before the state root is finalized. This prevents zero-fee transaction spam while routing fees to block producers rather than burning them.

## 5. Distributed Training

After capability testing, nodes claim leased work units. Each task manifest fixes initial model and optimizer state, data version and shard, effective-token definition, code and container digests, seed, local steps, precision, microbatch size, accumulation, deadlines and acceptance-rule version. The work-unit ID hashes these semantic fields. Each lease also has an increasing generation; an old lease cannot overwrite a newer result.

The initial experiment uses synchronous local training on one small model with identical parameter shapes. Nodes start from the same base revision and specified optimizer state and run the same number of local steps. A round plans N independent work units and requires K=max(2, ceil(0.6N)) accepted submissions. No multi-node round starts with N<2. The selected set freezes when all results arrive or the deadline is reached. Aggregation requires at least K accepted results; otherwise abort or reassign the round. One node cannot stand in for multi-party collaboration.

### 5.1 Byzantine-Fault-Tolerant Delta Aggregation

**Status: implemented and verified in testnet.** The coordinator applies coordinate-wise median aggregation over the K accepted parameter deltas before computing the new model revision. The aggregation method is selected by `YUKI_AGGREGATION_METHOD` (default: `median`; also supports `trimmed_mean` via `YUKI_AGGREGATION_TRIM`).

Median aggregation bounds the influence of one adversarial delta: a single Byzantine node contributing an arbitrarily large delta at coordinate i cannot move the aggregate value at that coordinate by more than the gap between adjacent order statistics, regardless of the attack magnitude. This replaces the weighted mean used in earlier experiments, which had no such bound.

For a single accepted delta, median reduces to the identity, so single-miner results are unaffected. The module `src/yuki/aggregate.py` implements `aggregate_median`, `aggregate_trimmed_mean` and a dispatcher `aggregate(deltas, method, trim)`.

A task result binds the work-unit ID, lease generation, model/data/code digests and artifact digest to its authenticated submission. Short-lived worker credentials may submit work but cannot transfer assets. Validated contributions enter the existing appeal and freeze workflow before any batch commitment. Timeout reassignment, checkpoint recovery and duplicate handling retain the rules above; adding signatures does not turn claimed steps into verified computation. DiLoCo is implemented and described in Section 5.2.

### 5.2 DiLoCo Distributed Training Protocol

**Status: implemented and verified in testnet.** Each accepted work segment is K local training steps from a shared baseline checkpoint; the worker exports a parameter delta Δθ and evidence binding the assignment, checkpoint and optimizer state. The coordinator aggregates accepted deltas coordinate-wise (Section 5.1 median) and applies an outer optimiser step to produce the next baseline.

Outer optimiser parameters (following DiLoCo §5.1 [1]):

| Parameter | Value | Implementation |
| --- | --- | --- |
| Outer learning rate | 0.7 | `OuterSGD(lr=0.7)` in `src/yuki/diloco.py` |
| Nesterov momentum | 0.9 | `OuterSGD(momentum=0.9)` |
| Aggregation | coordinate-wise median (default) | `src/yuki/aggregate.py`, `YUKI_AGGREGATION_METHOD` |
| Local steps K | 16 / 32 / 64 / 128 by miner intensity gear (1=eco, 2=normal, 3=heavy, 4=max) | `INTENSITY_STEPS` in `src/yuki/text_dispatch.py` |

Delta transport uses the top-k + int8 codec of Section 27.1, wrapped in a zlib outer layer (magic `0x1f9c`, 256 MiB decompression cap against zip bombs) with backward compatibility for uncompressed blobs.

The intensity gear is advisory metadata declared by miners on job polls (`X-Yuki-Intensity`); task registration uses it to size assigned segments. This keeps per-worker work proportional to declared capacity without inventing a hashrate measure.

## 6. Verification of Useful Computation

Verification combines inexpensive checks on every submission with budgeted computational review. The first checks ownership, leases, digests, size, shape, finite values, revisions and duplicates. The second reruns selected steps on controlled executors, evaluates independently and investigates abnormal updates. Manifests and loss curves are node claims. Hashes establish content consistency, not the number of steps actually executed.

Sampling provides limited confidence, not trustless proof of useful computation. Risk-based review is stricter for new nodes and unusual submissions. Dispatch pauses if the complete verification budget is unavailable. Hidden evaluation sets are not assumed immune to leakage. The following controls work together:

- Independent review: duplicate executions are dedicated verification work with distinct execution IDs, paid from the operating budget and excluded from training rewards. Initial sampling may test 10%–20%; new nodes and high-risk submissions initially receive full review. Publish actual rates, sampling methods and confidence intervals.

- Safety response: initially there is no YUKI bond or automatic slashing. Suspected fraud is quarantined, new assignments paused, evidence retained and appeals allowed. Only fraud confirmed by review invalidates contributions that have not reached final settlement. A reviewer's disagreement with a node is not itself proof of cheating.

- Acceptance limits: an individual node's loss need not decrease, and local updates need not exactly match a reference direction. Calibrate numerical tolerances against honest cross-device baselines; anomalies trigger review. Model-release quality and acceptance of labor are separate decisions. Increase task value only after attack-injection, false-rejection and missed-detection experiments pass.

Before freezing, append correction events to update statistics and shares. Problems found after freezing retain the original manifest and require a discrepancy and incident report. YUKI already confirmed or transferred on-chain cannot be assumed retractable. Recovery, freezing or compensation requires legal authority and actual execution capability. Editing database balances must not conceal on-chain discrepancies.

### 6.1 Per-Step Merkle Certificates and Bisection Auditing

**Status: implemented and verified in testnet.** Every training step produces a 72-byte step certificate committing to `step_index ‖ batch_seed ‖ weights_hash` (SHA-256 of fp32 weights after the optimizer step). After K steps the worker builds a Merkle tree over the K leaf hashes and embeds the root in the evidence header as `step_merkle_root`.

An independent auditor (or challenger) can:

1. Compare Merkle roots — if equal the whole segment is verified without examining individual steps.
2. If the roots differ, run a bisection game over `GET /text-bisect-step?work_id=X&lo=L&hi=H` to locate the first diverging step in O(log K) round trips, then replay only that one step.

Security argument: a worker cannot forge a Merkle root matching the auditor's root unless every intermediate weight state and batch seed were identical, since any difference propagates through the SHA-256 chain and changes the root with overwhelming probability. The bisection fast-path in `challenge()` checks the stored auditor root against the worker's claimed root; matching roots return a verdict without re-running the full replay.

Random challenges bind a submission to its assigned work, round and fresh challenge rather than merely requesting another signed loss curve. Freeze challenge timing and sampling rules before experiments, and test copying, replay, selective submission, poisoning and collusion. Gradient shape, finite-value and distribution checks are screening tools. Numerical tolerances and detection rates require honest-device baselines and adversarial experiments; general-purpose zero-knowledge training proofs and fully trustless verification remain research topics.

### 6.2 Commit-Reveal Protocol for Delta Submissions

**Status: implemented and verified in testnet.** Workers POST `/text-commit` before uploading their result. When `YUKI_COMMIT_REVEAL=1`, the commit payload must include `delta_commitment`: the SHA-256 of the canonical delta arrays (`audit.delta_digest`). The coordinator stores this commitment.

At result submission (`POST /text-result`), if the stored commitment carries a `delta_commitment`, the coordinator enforces two gates before the expensive replay:

- **Reveal delay**: `current_height − committed_height ≥ YUKI_REVEAL_DELAY_BLOCKS` (default 2). A worker that has not waited the minimum delay cannot submit. This prevents seeing a competitor's reveal and reacting before their own commit window closes.
- **Delta binding**: `audit.delta_digest(parsed_evidence_delta) == stored delta_commitment`. A worker cannot swap the delta after committing.

Legacy commits without `delta_commitment` (made before this feature was enabled) pass without these checks for backward compatibility.

Before uploading, the worker signs a commitment to the checkpoint and evidence digests; the coordinator rejects a result that does not match its commitment, and promoting pending work requires a signature from a registered account. Freeze challenge timing and sampling rules before experiments.

### 6.3 Anti-Cheat Verification Record

The following attacks are injected and confirmed blocked in `tests/test_audit_cheat_attacks.py`:

| Attack | Mechanism | Detection |
| --- | --- | --- |
| A1 fp16 rounding | Delta quantised to fp16 and back | `_reject_fp16_quantised` guard: >98% elements fp16-exact |
| A2 fp16-scale noise | Honest delta + fp16-magnitude additive noise | Per-element atol=1e-9 |
| A3 scaled delta ×0.9999 | Honest delta multiplied by a constant near 1 | Relative-L2 guard |
| A4 zero delta | Skip training, submit all-zero delta | All-zero delta guard |
| A5 wrong steps | Train only half the assigned steps | Replay step-count mismatch |
| A6 optimizer skip | Correct model delta, zeroed AdamW state | Optimizer state comparison |
| A7 stale evidence | Resubmit evidence from a previous segment | `assignment_digest` header binding |
| BONUS fp16 vs referee | fp16 delta against the loose CPU-referee path | Intercepted at `parse_evidence` before replay |

False-rejection rate: zero false positives on honest same-backend replays in the current test suite.

## 7–15. (Unchanged from v0.7)

Sections 7 through 15 — Bootstrapping and Fair Participation, AI Models, Community Platform, Distributed Inference and Opening Gates, Service Levels and Availability, Network Expansion, Compute Resource Management, Contribution Statistics and Single-Asset YUKI Settlement, and Free Quotas and Service Budgets — are carried forward unchanged from Whitepaper v0.7 Security Revision 1.

## 16. YUKI Issuance

(Unchanged from v0.7.)

The following is a reproducible parameter proposal, not evidence of issuance or legal eligibility. Publish a frozen version, implementation and review results before mainnet. Later changes apply only prospectively through notice, legal assessment and governance; confirmed assets are not retroactively changed.

### 16.1 Issuance Parameters

| Parameter | Proposal | Explanation |
| --- | --- | --- |
| Epoch / protocol month | 100 blocks; 30 epochs (3,000 blocks)/month | Activation starts at d=0; m=floor(d/30)+1, where d counts epochs |
| Initial epoch gross cap | 1,000 YUKI | Includes the 1% audit pool and 1% treasury; not net user rewards |
| Monthly decay / tail cap | 2% / 50 YUKI per epoch | First reaches 50 in protocol month 150; not calendar-month extrapolation |
| 181 protocol months | 543,000 blocks (181 x 30 x 100) | About 14.88 years at the 864-second target interval |
| Contribution upper bound | 1,474,077.51850486 | Full pools, all eligible, before rounding |
| Genesis allocation | 0 YUKI (see zero-premine amendment) | Supersedes the 306,300 figure in v0.7 history |
| Total supply upper bound | 1,474,077.51850486 | No redemption burns; actual issuance may be lower |
| Maximum supply | None | Tail: ≤18,250 per 365 epochs (nominal year) |
| Protocol fee and audit fee | 1% protocol + 1% audit within actual gross contribution issuance | Work rewards 98%, audit 1%, protocol fee 1% (see note) |

Table 6. Proposed Parameters (Simulation; Freeze Before Mainnet)

> **Protocol fee split:** The 1% protocol fee is split 0.9% treasury + 0.1% founder (`TREASURY_FEE_RATE = 0.009`, `FOUNDER_FEE_RATE = 0.001` in `src/yuki/issuance.py`). When no founder account is configured, the full 1% accumulates in the treasury. The founder address and initial validator set are recorded in the genesis configuration at mainnet activation; they are not embedded in the whitepaper to avoid a stale reference.

> **Contribution upper bound (corrected):** The exact 181-month cumulative cap is `1,474,077.5185048655992…` YUKI. The constant `CONTRIBUTION_UPPER_BOUND` in code is `1,474,077.51850487` (8-decimal-place ceiling, the tightest valid upper bound at this precision). The figure `1,474,077.51850486` in Table 6 above is the 8-decimal-place floor of the exact sum, which remains accurate as a reference value.

Sections 16.2 through 16.10 and 16A are carried forward unchanged from v0.7.

## 17–25. (Unchanged from v0.7)

Sections 17 through 25 — YUKI Uses and Transfers, Compliance and Disclosure, Energy and Cost Metrics, Service Security and Abuse Prevention, Model and Data Governance, Website Design, Governance, Minimum Viable Product and Acceptance, and Solo Development Roadmap — are carried forward unchanged from Whitepaper v0.7 Security Revision 1.

## 26. Initial Budget and Funding Uses

(Unchanged from v0.7.)

## 27. Research Questions

Compare honest heterogeneous-device error, local-training convergence, parameter-averaging bias, communication/aggregation overhead, recovery and verification coverage. Publish attack-injection results and confidence intervals. Without adversarial experiments, do not claim cheap fraud resistance.

Economic experiments test consistent execution of shares, fees, rounding, freeze delays and eligibility gates. Cost recovery and voluntary participation under tail rewards remain unproven. Assumed token prices do not prove sustainability, and valueless test behavior is not equivalent to real economic incentives.

### 27.1 Bandwidth and Communication Overhead

**Active experiment.** Top-k sparsification + int8 quantisation is implemented in `src/yuki/delta_codec.py` and wired into evidence encoding via `encode_evidence(delta_codec="topk", delta_topk_fraction=0.05, delta_quantise=True)`. Workers retaining 5% of elements (default) reduce delta upload size by roughly 95%; the analytic relative-L2 error bound is computed at encoding time and enforced by the coordinator at audit time.

The codec is opt-in and backward-compatible: evidence encoded without `delta_codec` parses byte-identically to the original format. Workers enabling the codec must ensure `codec_error_bound ≤ delta_tolerance.max_relative_l2` for their backend, or the audit fails.

Measurement goals: compare convergence, aggregate quality and audit false-positive rate between full-delta and top-k workers on the same training task. Publish measured compression ratios, actual relative-L2 errors and toleration rates before enabling the codec by default.

A more basic question is what a network an order of magnitude slower than commercial AI could usefully do. Real-time chat may be unsuitable; batch evaluation, synthetic-data generation, dataset processing and small-model fine-tuning may be more viable. These prioritize reproducibility, auditability and contribution records over first-token latency. Work with early users and external nodes to identify useful slow-but-verifiable workloads before fixing a service catalog.

The 5,000/50,000/200,000 output-token/s tiers are inherited planning thresholds, not verified service capacity. Publish end-to-end benchmarks, tail latencies and reservations before deciding whether thresholds fit.

PQC research must test protocol composition, key derivation and recovery, native-consensus assumptions, hostile verification workloads, session authentication, migration and total storage. Explore higher signature suites, independent recovery policies and cryptographic training proofs only after the default profile is validated.

## 28. Risks and Suspension

(Unchanged from v0.7.)

## 29. Long-Term Vision

The community supplies verifiable computation; the network trains and shares usable, reproducible models. Contributors receive YUKI under public rules, while ordinary users try services freely when resources permit. Contribution statistics stay transparent and non-asset. Trust comes from actual model quality, effective collaboration and affordable operations as distributed training is tested incrementally.

## References

[[1] Douillard et al. DiLoCo: Distributed Low-Communication Training of Language Models. arXiv:2311.08105v3, 2024. Research reference, not a claimed project reproduction.](https://arxiv.org/abs/2311.08105v3)

[[2] OWASP API Security Top 10. API4:2023 Unrestricted Resource Consumption.](https://owasp.org/API-Security/editions/2023/en/0xa4-unrestricted-resource-consumption/)

[[3] OWASP API Security Top 10. API6:2023 Unrestricted Access to Sensitive Business Flows.](https://owasp.org/API-Security/editions/2023/en/0xa6-unrestricted-access-to-sensitive-business-flows/)

[[4] U.S. SEC. Application of the Federal Securities Laws to Certain Types of Crypto Assets and Certain Transactions Involving Crypto Assets. Release 33-11412, March 17, 2026.](https://www.sec.gov/rules-regulations/2026/03/s7-2026-09)

[[5] Regulation (EU) 2023/1114 (MiCA), 2023.](https://eur-lex.europa.eu/eli/reg/2023/1114/oj)

[[6] California DFPI. Digital Financial Assets Law Frequently Asked Questions. Accessed December 6, 2026.](https://dfpi.ca.gov/regulated-industries/digital-financial-assets/digital-financial-assets-law-frequently-asked-questions/)

[7] NIST. FIPS 204, Module-Lattice-Based Digital Signature Standard, 2024. https://csrc.nist.gov/pubs/fips/204/final

[8] RFC 8032. Edwards-Curve Digital Signature Algorithm (EdDSA), 2017. https://www.rfc-editor.org/rfc/rfc8032

[9] RFC 5869. HMAC-based Extract-and-Expand Key Derivation Function, 2010. https://www.rfc-editor.org/rfc/rfc5869

[10] RFC 9106. Argon2 Memory-Hard Function, 2021. https://www.rfc-editor.org/rfc/rfc9106

[11] NIST. FIPS 203, Module-Lattice-Based Key-Encapsulation Mechanism Standard, 2024. https://csrc.nist.gov/pubs/fips/203/final

[12] RFC 10024. Post-Quantum Traditional (PQ/T) Hybrid Key Agreement Mechanisms for TLS 1.3. https://www.rfc-editor.org/rfc/rfc10024.html

[13] NIST SP 800-38D. Galois/Counter Mode (GCM) and GMAC, 2007. https://csrc.nist.gov/pubs/sp/800/38/d/final

## Version Notes

### v0.9 Revision 1 (December 2026)

Six changes promoted from implementation to documented status since v0.8:

| Section | Change |
| --- | --- |
| 4.2 (new) | Native block protocol: v4 single-producer and v5 multi-producer round-robin blocks with BFT CommitCertificate; transfer fee anti-spam (minimum fee 0.000001 YUKI distributed to the block proposer) |
| 5.2 (new) | DiLoCo distributed training protocol: outer SGD-Nesterov (lr=0.7, momentum=0.9), coordinate-wise median aggregation, intensity-gear local steps (16/32/64/128), zlib delta transport |
| 5.1 | Cross-reference updated: DiLoCo no longer listed as a future experiment |
| 16.1 | Protocol-fee footnote added: 1% split 0.9% treasury / 0.1% founder, founder share reverts to treasury when unconfigured; contribution upper bound correction documented (8-dp ceiling vs floor) |
| 16A / Appendix | Testnet-only environment flags documented (see Testnet Flag Reference) |
| 27.1 | Delta transport gains the zlib outer layer (magic `0x1f9c`, 256 MiB decompression cap) |

Schema version: 40 (migration adds `blocks.commit_cert_json` for v5 blocks).
Testnet flag reference:

| Flag | Purpose | Mainnet policy |
| --- | --- | --- |
| `YUKI_TRUST_UNSAMPLED=1` | Accept audit-unsampled submissions without replay (testnet throughput) | Removed — unsampled submissions must not settle |
| `YUKI_AUDIT_RATE` | Audit sampling rate (testnet uses 0.001) | Production minimum 1e-3 enforced in code |
| `YUKI_ALLOW_CPU_TRAINING=1` | Permit CPU-device task registration (drills, soak tests) | Removed — production tasks are GPU-bound |
| `YUKI_TRUST_CROSS_BACKEND=1` | Accept cross-backend evidence without referee attestation | Removed — cross-backend results require attestation |
| `YUKI_COMMIT_REVEAL=1` | Enforce commit-reveal delta binding | Enabled by default |

### v0.8 Revision 1 (December 2026)

Four mechanisms implemented and verified in the testnet since v0.7 are promoted from research/proposal to implemented status:

| Section | Change |
| --- | --- |
| 5.1 (new) | Byzantine-fault-tolerant coordinate-wise median/trimmed-mean delta aggregation (`src/yuki/aggregate.py`; `YUKI_AGGREGATION_METHOD` env var) |
| 6.1 (new) | Per-step Merkle certificates and O(log K) bisection auditing via `GET /text-bisect-step`; step-root fast-path in `challenge()`; `src/yuki/step_cert.py` |
| 6.2 (new) | Commit-reveal protocol: `delta_commitment` in `/text-commit`; `YUKI_REVEAL_DELAY_BLOCKS`; schema v39 |
| 6.3 (new) | Anti-cheat verification record: 8 attack vectors, all blocked; test evidence in `tests/test_audit_cheat_attacks.py` |
| 16.1 | Genesis allocation updated to 0 YUKI per the zero-premine amendment; v0.7 table retained as history |
| 27.1 (new) | Bandwidth experiment: top-k sparsification + int8 delta codec, opt-in, `src/yuki/delta_codec.py` |
| Preamble | tYuki testnet symbol documented explicitly |

Schema version: 39 (migration adds `text_commitments.delta_commitment` and `works.step_leaf_digest`).
Test suite: 1,456 tests collected; all pass on main except two known pre-existing config-struct mismatches in `test_gpu_worker_pool` and `test_miner`.

Sections 7–15, 17–26, 28–29 and all Appendices are unchanged from v0.7 Security Revision 1 and are not duplicated here to avoid creating a conflicting copy. The authoritative text for those sections remains `docs/whitepaper-v0.7-en.md`.

### v0.7 Security Revision 1 (December 2026)
No partner custody, issuance or settlement dependency; user-controlled native keys; Ed25519 + ML-DSA-44; indexed public keys; off-chain training and frozen batch commitments; proposed hybrid sessions, storage and migration.

### v0.7 Revision 2 (December 2026)
Settlement day is a 100-block epoch; gross issuance splits 1% protocol and 1% audit, leaving 98% for work; only redemption burns reduce supply; solo deployment pool replaced by one work pool with dynamic training/inference split.
