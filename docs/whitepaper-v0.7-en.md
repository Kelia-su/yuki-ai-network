PROJECT WHITEPAPER — Concept, Issuance and Technical Feasibility

# Yuki AI Network

A Community-Driven Distributed AI Network

Whitepaper v0.7 — December 2026 — English Edition — Security Revision 1

This edition uses YUKI as its sole asset. Contribution statistics are not assets; free quotas are rate limits. Security Revision 1 adds a proposed native self-custody wallet, post-quantum hybrid authorization and lightweight settlement. There is no custody, issuance or settlement partner. These additions are engineering designs, not implemented features. Sections 4–6, 14, 16 and 20–25 define their boundaries; Appendix B records outstanding validation.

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

A task result binds the work-unit ID, lease generation, model/data/code digests and artifact digest to its authenticated submission. Short-lived worker credentials may submit work but cannot transfer assets. Validated contributions enter the existing appeal and freeze workflow before any batch commitment. Timeout reassignment, checkpoint recovery and duplicate handling retain the rules above; adding signatures does not turn claimed steps into verified computation.

## 6. Verification of Useful Computation

Verification combines inexpensive checks on every submission with budgeted computational review. The first checks ownership, leases, digests, size, shape, finite values, revisions and duplicates. The second reruns selected steps on controlled executors, evaluates independently and investigates abnormal updates. Manifests and loss curves are node claims. Hashes establish content consistency, not the number of steps actually executed.

Sampling provides limited confidence, not trustless proof of useful computation. Risk-based review is stricter for new nodes and unusual submissions. Dispatch pauses if the complete verification budget is unavailable. Hidden evaluation sets are not assumed immune to leakage. The following controls work together:

- Independent review: duplicate executions are dedicated verification work with distinct execution IDs, paid from the operating budget and excluded from training rewards. Initial sampling may test 10%–20%; new nodes and high-risk submissions initially receive full review. Publish actual rates, sampling methods and confidence intervals.

- Safety response: initially there is no YUKI bond or automatic slashing. Suspected fraud is quarantined, new assignments paused, evidence retained and appeals allowed. Only fraud confirmed by review invalidates contributions that have not reached final settlement. A reviewer's disagreement with a node is not itself proof of cheating.

- Acceptance limits: an individual node's loss need not decrease, and local updates need not exactly match a reference direction. Calibrate numerical tolerances against honest cross-device baselines; anomalies trigger review. Model-release quality and acceptance of labor are separate decisions. Increase task value only after attack-injection, false-rejection and missed-detection experiments pass.

Before freezing, append correction events to update statistics and shares. Problems found after freezing retain the original manifest and require a discrepancy and incident report. YUKI already confirmed or transferred on-chain cannot be assumed retractable. Recovery, freezing or compensation requires legal authority and actual execution capability. Editing database balances must not conceal on-chain discrepancies.

Random challenges should bind a submission to its assigned work, round and fresh challenge rather than merely request another signed loss curve. Freeze challenge timing and sampling rules before experiments, and test copying, replay, selective submission, poisoning and collusion. Gradient shape, finite-value and distribution checks are screening tools. Numerical tolerances and detection rates require honest-device baselines and adversarial experiments; general-purpose zero-knowledge training proofs and fully trustless verification remain research topics.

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

Initially, each settlement day has one comparable rewarded training family with the same model, sequence length, effective batch, local steps and configuration. Accepted effective training tokens determine shares; steps are supplementary statistics. Padding, verification reruns and retries receive no rewards. Evaluation, data processing, research and verification remain non-asset statistics funded by operating budgets, outside the training denominator.

A work unit contains complete optimizer steps. Partial progress counts only if predefined as an independently acceptable subunit. Record work-unit ID, task configuration, lease generation, submission ID and settlement-manifest version separately. Verification copies have separate execution IDs; changing IDs cannot create duplicate training rewards.

Submissions move through pending verification, quarantine or acceptance, appeal, freeze, pending execution, and confirmation or non-issuance. Acceptance recognizes labor, not immediate minting. Participants may appeal within seven days of the initial decision. Freeze only after at least seven days have elapsed from day-end and all disputes for that day are resolved. Unresolved disputes delay the whole day's settlement under its original cap; delayed execution creates no new issuance allowance.

### 14.2 Reward Pools and Shares

At L0, all contribution issuance goes to training. Once a separately accepted inference-reward module takes effect prospectively, split contribution issuance 85% to training and 15% to inference. This is a reward split, distinct from Section 10's resource-time allocation. Each pool's issuance includes a 1% protocol fee; the remaining 99% is distributed by eligible weight within that pool.

Training uses effective tokens within one task family. Future inference rewards count only gateway-metered effective output tokens actually delivered for real requests. Exclude input tokens, undelivered output after cancellation, self-generated reward traffic and capacity probes. Initially there is no standby reward. Heterogeneous models require published buckets and budgets before their work may be combined.

After inference pools activate, a pool with zero effective work issues nothing, charges no fee and does not automatically transfer its budget to the other pool. L0's all-training configuration must be fixed before that day's tasks begin, never changed retrospectively to favor a pool. Unissued allowances expire without carryover or catch-up.

Shares use the frozen denominator for the same day and pool. Rewards vary with total network contributions; the daily issuance cap is not a fixed unit price. Node counts, registered accounts and uptime do not directly earn rewards.

### 14.3 Statistics, Settlement and Execution

Contribution events are append-only; corrections reference the original events. A frozen snapshot includes evidence digests, recipients, pool, denominator, cap, fee version and rounding rules. Each work_unit_id has one final beneficiary. Each execution instruction for a (day, pool, account, manifest version) has a unique idempotency key and is reconciled with on-chain transactions.

Check eligibility before task claiming. Shares for expired eligibility, restricted jurisdictions or accounts still ineligible at freeze are not redistributed. Retain the denominator and mark that account's share unissued, without indefinite token debt. Temporary execution failures retry the same frozen instruction without cross-day additional issuance. Reorganizations, uncertain minting or reconciliation discrepancies pause affected execution while historical statistics remain available.

### 14.4 Off-Chain Records and Batch Commitments

Proposed: retain accepted contribution events and evidence off-chain and commit only frozen settlement batches on-chain. A canonical leaf binds the domain and ChainID, assigned day, pool, account, work/evidence digest, manifest version, allocation and unique claim identifier. Specify leaf/internal-node domain separation, byte encoding, tree ordering and proof rules before implementation. Commit the root together with the gross budget, fee totals, manifest digest and authorization-policy version. Independent signatures by the required authorities must be verified individually; no ML-DSA signature aggregation is assumed.

A Merkle proof establishes inclusion relative to an accepted root, not truthful training, fair allocation or available evidence. Publish authorized recipients’ records, proofs and an accessible audit manifest before final execution, with retention and replication sufficient for disputes. Root authorization cannot bypass issuance caps or Section 14’s frozen denominator. Do not publish private training data, identity documents or secrets in leaves. Privacy of public rewards and linkable account records needs separate assessment.

Choose and test either protocol batch crediting or user claims before launch. Batch crediting must make each allocation idempotent and enforce the total. Claims additionally require proof validation, account authorization where required, spent-claim state and atomic duplicate prevention. Root replacement, reorganization, expiry and uncertain execution must never create a second issuance entitlement. The daily appeal/freeze period remains unchanged; transport batches do not create hourly reward caps.

Illustrative upper-bound comparison only: 100 workers submitting every 10 seconds create 864,000 records/day; one signed hourly summary per worker creates 2,400. At 2,484 signature bytes each, those hypothetical on-chain signature payloads are 2.146176 GB versus 5.9616 MB/day, a 99.72% reduction (decimal units). This compares two assumed recording policies, not measured network traffic or protocol signature aggregation. Actual costs include authority signatures, proofs, claims, root transactions, availability, retries and off-chain authenticated traffic. Production issuance remains daily under Section 16.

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
| Settlement day / month | UTC day; 30 days/month | Activation starts at d=0; m=floor(d/30)+1 |
| Initial daily gross cap | 1,000 YUKI | Includes treasury; not net user rewards |
| Monthly decay / tail cap | 2% / 50 YUKI/day | First reaches 50 in protocol month 150; not calendar-month extrapolation |
| 181 months | 5,430 days | About 14.88 years of 365 days |
| Contribution upper bound | 1,474,077.51850486 | Full pools, all eligible, before rounding |
| Genesis allocation | 306,300.00 | Separate from contribution schedule; pending review |
| Total supply upper bound | 1,780,377.51850486 | No burns; actual issuance may be lower |
| Maximum supply | None | Tail: ≤18,250 per 365 days; 18,300 per leap year |
| Protocol fee | 1% within actual gross contribution issuance | Users 99%, treasury 1%; rounding in 16.5 |

Table 6. Proposed Parameters (Simulation; Freeze Before Mainnet)

### 16.2 Issuance Schedule

Use UTC settlement days. Every 30 days from production activation form one protocol issuance month: m=1+floor(d/30), where d starts at zero. D(m)=max(1000×0.98^(m−1),50) is the daily gross cap across contribution pools, including the 1% protocol fee. It declines monthly and stays fixed within each month, rather than being continuously smooth. The testnet has a separate starting point.

![Daily gross YUKI issuance cap](assets/issuance-schedule-v0.7.png)

Figure 1. Daily Cap over 181 Protocol Months (30 Days per Month)

| Protocol Month | Daily Gross Cap (YUKI) | Monthly Cap (YUKI) | Cumulative Contribution Cap (YUKI) |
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

Genesis allocations total 306,300 YUKI and are accounted for separately from contribution caps. Activation still requires legal and funding checks. Table 8 gives the theoretical contribution maximum over 181 protocol months, including the treasury's 1%; treasury issuance is not added again. Lack of accepted work or eligible recipients reduces actual issuance. Perpetual tail issuance means there is no maximum supply.

| Category | Theoretical Quantity (YUKI) | Reference Share | Release / Purpose |
| --- | --- | --- | --- |
| Contribution issuance incl. treasury | 1,474,077.51850486 | 82.80% | Upper bound over 181 protocol months; user rewards 99%, treasury 1% |
| Team and advisers | 120,000.00 | 6.74% | Lock for 12×30 days from genesis, then linear release over 48×30 days |
| Ecosystem/community | 120,000.00 | 6.74% | Approved grants with disclosure; not funded cash |
| Proposed liquidity | 40,000.00 | 2.25% | Locked until arrangements are established; no listing promise |
| Compliance/emergency reserve | 26,300.00 | 1.48% | Audits, legal and emergencies; no retroactive test rewards |
| 181-month reference total | 1,780,377.51850486 | 100% (rounded components) | Theoretical upper bound, not maximum supply |

Table 8. YUKI Allocation

### 16.4 Daily Settlement

(1) Aggregate accepted weights by each work unit's assigned settlement day. Allow seven days for appeals after the initial decision. Freeze the whole day's manifest only after at least seven days from that day's end and resolution of every dispute. Assign cross-day tasks to a day at creation; recipients cannot select a more favorable cap afterward.

(2) Read the original day's D(m), pool version and eligibility status. A pool without effective weight issues zero. An empty training pool must not cause eligible inference work to be skipped.

(3) For a pool with effective work, its gross budget is D(m)×pool share. Distribute after the 1% fee using the frozen denominator. Ineligible shares remain unissued, never redistributed. The fee is included only in proportion to actual issuance, as specified below.

(4) Round down to units of 10^−12 YUKI (twelve decimals). Twelve places are required because tail issuance is 50 YUKI per day shared by 100 blocks and by every miner in a block: at eight places a share of 1e-9 floors to zero and the work is paid nothing. Remainders are unissued and never carried over. Check eligibility and previously executed instructions for every account and hash the frozen manifest.

(5) Execute minting or transfer and mark it pending. Confirm only after the chosen network's preannounced finality conditions pass. On timeout, inspect the original transaction and retry idempotently; local failure must not cause duplicate minting.

(6) Record assigned day, execution day, pool, manifest version, cap, denominator, rewards, treasury, unissued amount and transaction hash. Several delayed days may execute together, but each original day's cap remains independent.

(7) Reconcile daily: contribution issuance=user contribution rewards+treasury issuance. Total supply=actual genesis minting+cumulative contribution minting−confirmed burns. Pending, unissued and burned amounts are separate. Pending execution is not a received balance.

### 16.5 Settlement Examples

The examples assume L0, all recipients eligible, a 1% fee and one training family. Effective training tokens determine shares. Weights such as 100/1000 illustrate a consistent unit, not universal comparability across models.

| Scenario | Protocol Month | My / Network Weight | Gross Issuance | Treasury | My Net Reward |
| --- | --- | --- | --- | --- | --- |
| D1 | 1 | 100 / 1000 | 1000 | 10 | 99 |
| D2 | 1 | 100 / 5000 | 1000 | 10 | 19.8 |
| D3 | 1 | 0 / 0 | 0 | 0 | 0 |
| D4 | 1 | 0 / 1000 | 1000 | 10 | 0 |
| D5 | 2 | 100 / 1000 | 980 | 9.8 | 97.02 |
| D6 | 150 | 100 / 1000 | 50 | 0.5 | 4.95 |

Table 9. Six Settlement Scenarios

Let G_p be a nonempty pool's gross budget and s_i=w_i/Σw. An eligible account receives R_i=floor12(0.99×G_p×s_i); an ineligible account receives zero but remains in the denominator. Treasury issuance is F_p=floor12(ΣR_i/99), so actual gross issuance A_p=ΣR_i+F_p≤G_p and unissued allowance=G_p−A_p. Here floor12 rounds down to twelve decimal places. With all accounts eligible and no rounding, the treasury receives 1% of G_p. D1 pays the example user 99, rather than 100, YUKI.

### 16.6 Recognizing Effective Work

Recognize complete work units, not the claimed length of loss curves. Complete optimizer steps must match frozen configurations, effective tokens and checkpoints and pass required review. Unsubmitted, expired, duplicate, unauthorized or unverifiable computation does not count. Statistical recognition, settlement and model release are distinct states.

| Check | Acceptance and Measurement | Exception Handling |
| --- | --- | --- |
| Task identity | Full configuration hash, signature, assigned day and valid lease generation | Reject unauthorized/expired submissions; preserve evidence |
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

| Assumed Price (USDT/YUKI) | Initial Net Rewards: 990 YUKI/day | Tail Net Rewards: 49.5 YUKI/day |
| --- | --- | --- |
| 0.00714286 | approx. 15.5 devices | approx. 0.8 devices |
| 0.07142857 | approx. 155.0 devices | approx. 7.8 devices |
| 0.71428571 | approx. 1550.5 devices | approx. 77.5 devices |

Table 11. Cost Sensitivity (Neither a Price Forecast nor Hardware Advice)

The theoretical equivalent-device upper bound is net contributor rewards×assumed price/daily device cost. This predicts neither actual online nodes nor reward liquidity. Table 11 uses 990 net YUKI/day in month one and approximately USDT 0.4561/device/day. Device-equivalent figures use unrounded cost and price assumptions. Tail rewards are only 49.5 net YUKI/day. Long-term availability depends on voluntary supply and funded operations; perpetual capacity is not promised.

### 16.8 Supply and Inflation

With full issuance and no burns, the supply upper bound is genesis allocation plus daily caps. The end of protocol month 181 is day 5,430, approximately 14.88 years of 365 days, not exactly year 15. Thereafter, at most 18,250 YUKI is issued per 365 days, or 18,300 over a 366-day leap year. Actual issuance depends on effective contributions and eligibility.

| Time | Total Supply Upper Bound (YUKI) | Next 365-Day Gross Issuance / Opening Supply |
| --- | --- | --- |
| End of protocol month 181 | 1,780,377.51850486 | 1.03% |
| 5 further 365-day years | 1,871,627.52 | 0.98% |
| 15 further 365-day years | 2,054,127.52 | 0.89% |
| 35 further 365-day years | 2,419,127.52 | 0.75% |
| 85 further 365-day years | 3,331,627.52 | 0.55% |

Table 12. Tail-Issuance Supply Upper Bounds (365-Day Years, No Burns)

Total supply change=actual minting−confirmed burns. Circulating supply also depends on locks and transferability and is not synonymous with total supply. Net supply growth uses opening total supply as its denominator. Unissued allowances are not burns; locks and lost private keys do not automatically reduce total supply.

Tail issuance does not guarantee coverage of maintenance, node electricity or depreciation. Cash shortfalls for free inference, verification and compliance require funded resources under Section 26. A no-fee design cannot silently assume future service revenue will cover them.

### 16.9 Protocol Fee and Treasury

The protocol fee is 1% within gross contribution issuance, leaving 99% for users, without extra issuance. Eligibility gaps and rounding follow Section 16.5. If service redemption opens, burned YUKI goes neither to the treasury nor back to nodes, so it cannot directly pay fiat operating expenses.

Four treasury rules apply:

- Restricted use: audits, servers, bandwidth and verification only, excluding team compensation and marketing.

- Quarterly disclosure: itemize receipts, spending and balances alongside issuance reports.

- No voting: treasury YUKI does not vote, preventing issuance fees from buying operator control.

- No discretionary market sales: sales require an approved budget and at least 30 days' advance notice.

At full issuance, the treasury cap is 10 YUKI/day in month one and 0.5/day in the tail. Without a price and lawful realization route, these are not certain cash income. Initially budget against funded team resources or grants without promised returns. Do not count treasury and ecosystem allocations twice as spendable funds.

### 16.10 Issuance Authority Without Custody

No partner is delegated minting, settlement or asset custody. The proposed protocol must check frozen-manifest authorization, original-day and pool caps, fee/rounding rules, unique execution identifiers and finality before recognizing issuance. A valid operator signature alone cannot authorize arbitrary supply. Define independent approval roles, validator enforcement and treasury spending policies before production; two algorithms controlled by one signer do not provide two-person approval. If these roles cannot be safely staffed and reviewed, remain in valueless testing. Protocol authorities must have no general ability to sign transfers from user wallets.

## 16A. Deployment Pool: Solo Serving and Two-Pool Settlement

**Status: proposed, not implemented, and disabled at L0.** Section 14.2 permits no
inference or availability reward before a separately accepted inference module
takes effect, so nothing in this section is active. It is written down so the
parameters can be reviewed before any code exists.

What does exist is the part settlement needs from the database. Schema version 3
keys `sealed_windows` by `(day, window_id, pool)` and gives `treasury_payouts` the
same unique key, so two pools can seal the same window without colliding; earlier
rows backfill to the `training` pool. The migration runs on open inside one
transaction and refuses a database newer than the build. Whether a rollback or a
freeze should act per pool or per day is still an open decision, and no sealing
code takes a pool argument yet, which is why this section remains proposed rather
than partially active.

### 16A.1 Solo assignment

Serving is assigned *solo*: one request belongs to exactly one node, and that
node receives the request's whole budget. There is no standby share, no
readiness allowance and no split. Availability comes from rotation, not from
paying a second node to wait.

* A node serving a request must hold the whole model. Layer-sharded pipelines are
  allowed only when the model does not fit one device, and then the pipeline
  participates as a **single virtual identity** with one beneficiary; internal
  splitting is outside the protocol.
* Assignment order is derived from the hash of a **future** block, so the
  requester cannot grind identifiers until the request lands on its own node.
* The assigned node submits the generated tokens and the sampler parameters. The
  auditor replays the sequence with teacher forcing: the logits must match within
  the workload's epsilon and every sampled token must be inside the declared
  top-p set. Greedy decoding is not required and not assumed.
* If the node misses the deadline the request is reassigned; the first node earns
  zero. A request that nobody completes leaves its budget unissued.
* The pool opens only while daily requests are at least ten times the number of
  registered serving nodes; below that, rotation variance starves operators and
  the pool stays shut.

### 16A.2 Three levels of budget

| Level | Formula | Note |
| --- | --- | --- |
| Day | `D(m)` | Unchanged from Section 16.2 |
| Pool | `D(m) x pool share` | Shares sum to one; deployment band 5-15% |
| Block | `D(m) x pool share / 100` | Training settles per block |

Deployment settles **once per day** while it is young, because a block with a
single request would hand that request the entire block budget, which makes
self-dealing profitable. It moves to per-block settlement after the median
requests per block stays at or above 20 for seven consecutive days.

### 16A.3 Two pools in one block

A block carries one settlement per pool. Each pool has its own denominator,
because training tokens within a family and delivered output tokens are not
comparable (Section 16.4). The header carries, per pool, `cap`, `denominator`,
`user_total`, `treasury`, `unissued`, `manifest_digest` and `leaf_root`, plus
`pools_root = H(training_digest || deployment_digest)`. A single merged tree is
rejected: with pool tags on the leaves, a replayed leaf can be relabelled into the
higher-priced pool and the root alone will not show it.

The 1% fee is floored **per pool** and the two results are added. Taking the fee
on the combined total lets one quantum of rounding drift between pools and breaks
per-pool conservation; the difference is at most 1e-12 per block.

An empty pool still writes a manifest: `entries = []`, `denominator = 0`,
`user_total = 0`, `treasury = 0`, `unissued = cap`. Omitting it removes a row from
the daily reconciliation and makes "not issued" indistinguishable from
"misappropriated".

### 16A.4 Conservation

Per pool and per day:

```
cap = user rewards + treasury + unissued
```

Across pools and days:

```
sum(all block payouts) + sum(unissued) = D(m)
```

Because deployment settles daily while training settles per block, the identity
`sum(cap of one block) = B` no longer holds and must not be asserted. Conservation
moves up to the day.

The existing schema assumes one pool: `sealed_windows(day, window_id)` and
`treasury_payouts(day, window_id)` must gain a `pool` column before this section
can be implemented, and `reconcile()` must run per pool and then aggregate.

### 16A.5 Confirmation

Deployment rewards follow the same four-block confirmation and seven-day appeal
window as training. A pool that fails audit in one block only revokes that
pool's rows; the other pool's confirmation is unaffected.

The appeal window governs when a claim can be *heard*, not when a payout can be
*undone*. Before its settlement day is frozen a reward is pending, is not supply, and
minting has not happened, so it can be withdrawn. Once the window is sealed its
manifest commits the amount, and once confirmed the coins are in the worker's
balance; neither is reversible without breaking the state root and any transfer that
already spent them. A post-seal failure can therefore only be answered by slashing a
separate stake, which is why sealing must either wait until the appeal period ends or
be paired with a long-lived worker bond.

The first option is the one the node implements: sealing accepts a minimum age, so an
operator can require a day to be a full appeal period old before it is committed. Its
default is zero - an immediate seal - which is appropriate for a test network where
no value is at stake and wrong for anything else. A challenge that fails its replay
sets the work to `reverted` before sealing, and sealing pays only works that are still
`audited`, so the penalty is exclusion from the manifest rather than a clawback from a
balance.

### 16A.6 Known limits

* A single GPU can answer readiness-style probes for several identities by
  batching; rotation, a per-shard slot cap and staking bound the profit but do
  not remove it.
* Relaying a request to a machine that holds the weights cannot be detected when
  latency and bandwidth are good enough.
* Heterogeneous precision needs a per-workload epsilon; the measured split-K
  divergence of 1.8e-3 is too loose to separate a wrong model from a different
  reduction order.
* The coordinator alone decides that a deadline was missed, so a colluding
  coordinator and standby can force reassignment.
* Requesters that are also operators can bias assignment unless the seed comes
  from a future block and per-requester budgets are capped.

### 16A.7 Freeze, confirmation and revert are split deliberately

The three settlement operations do not share a unit, and conflating them breaks
one pool or the other:

* **Sealing, freezing and appeals act per `(day, window_id, pool)`.** A single
  disputed deployment request must not hold the training pool, which carries most
  of the budget, hostage for seven days.
* **Confirmation and prefix reverts act per block height, across pools.** Once a
  block is four deep the chain has already committed to both pools at that height;
  reverting one pool alone would leave the state root describing something the
  chain never agreed to, and could strand a transfer whose inputs mixed the two
  pools' credits.
* **Balances and total supply are not partitioned by pool.** The token is
  fungible; per-pool accounting is an aggregation over `pool` in
  `sealed_windows` and `treasury_payouts`, checked by `reconcile()` per pool and
  then summed.

This is the intended behaviour, not implemented behaviour: no sealing call takes
a pool argument yet, and the revert path still treats a window as one unit.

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

Before production, disclose the entity, control, self-custody responsibilities, execution protocol, asset rights, allocations, locks, treasury and risks. Issuance and burns must be verifiable daily; funds and related-party transactions are disclosed at least quarterly. Material security, funding or legal events require timely disclosure rather than waiting for quarter-end. Every claim of completion needs evidence.

### 18.4 Testnet and Mainnet Separation

The testnet is experimental and may reset, pause or clear balances. It offers no external redemption, official trading or economic-value promise. Transfer-restriction tests may transfer only between isolated test accounts. There is no mainnet mapping, promised airdrop, return or production reward eligibility. Mainnet user reward balances begin at zero. Genesis allocations remain separately disclosed under Section 16; do not claim zero initial total supply while ignoring genesis.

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
| Public testnet | Valueless test YUKI; non-sensitive public/synthetic data | Pools, 1% fee, rounding, appeal freezes, eligibility expiry, repeated execution, post-burn recovery, reorganizations/failures and resets |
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
| 14, 16 | Immediate settlement, corrections and eligibility debt conflicted | Seven-day appeals, daily freeze, original-day caps, idempotency, ineligible shares unissued |

Table 17. v0.7 Mechanism and Technical Changes

The following lists economic and operating changes against original locations. Appendix A details findings and evidence limits.

| Original Location | Finding | v0.7 Revision |
| --- | --- | --- |
| 16, Tables 6–12, Figure 1 | 30.4-day illustration mixed horizons/supply; fees omitted | 30-day protocol months; recalculate schedule, allocation, supply and net 99% rewards |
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
| Protocol issuance month | 30 consecutive UTC settlement days from activation |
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

## Appendix A. Review Scope, Findings and Revision Rationale

The review covered all 283 body paragraphs, 22 tables and one figure in Whitepaper v0.6, and all 335 body paragraphs, 53 tables (including code/SQL blocks) and three architecture/state diagrams in Technical Design v0.3. Headers, footers, versions and section mappings were checked. Referenced schema.sql, verify_schema.py, repositories, raw benchmarks and legal documents were not provided and are not verified.

### A.1 Mechanisms and Technology

A01. The earlier abstract and Section 14.1 excluded evaluation/inference from YUKI, while 14.2 introduced an inference pool. Section 16.4 stopped when training was empty, omitting valid inference. The revision uses training only at L0, future explicit 85/15 pools, and per-pool issuance decisions.

A02. Indefinitely pending minting in former Section 14.3 contradicted daily caps without carryover. Retries now execute the original frozen day's manifest, while ineligible shares remain unissued. Delays create no additional assigned-day allowance.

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

A13. Tail issuance after 181 months conflicted with entering the tail in month 150. The cap now first reaches 50/day in protocol month 150; month 181 is only a reporting horizon. Perpetual issuance guarantees neither a perpetual network nor fixed inflation.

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

Hypothesis: the 1,000/day cap, 2% decay, 50/day tail and 1% fee attract long-term voluntary supply.

Only arithmetic consistency has been checked, not price, liquidity, supply or profit. Production proposals need cost and participant research, without promised cost recovery.

### B05. Future Pool Split

Hypothesis: 85/15 reward pools and 8:2 resource planning suit actual workloads.

Their purposes differ. Real-request metering, self-traffic prevention and capacity-reservation experiments are required. Until acceptance, enable training only.

### B06. Issuance Execution

Hypothesis: the native execution protocol can enforce authorized caps, restricted transfers where required, finality, eight-decimal precision, reorganization/duplicate-execution handling, hybrid authorization and real supply reduction.

Consensus, validators and production execution are not specified or implemented. Require prototypes, independent review, separated permissions and transaction/supply reconciliation. There is no partner execution fallback; centralized training acceptance is not chain consensus.

### B07. Settlement Delay

Hypothesis: operations can support a seven-day appeal window and whole-day dispute freezes.

Test multi-day backlogs, restricted eligibility, denominator corrections, ownership conflicts and replay. Publish expected delays; do not force settlement through unresolved disputes.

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

Unverified: leaf encoding, authority policy, batch-credit versus claim mode, availability, proof retrieval, spent-claim state and root/reorganization handling. Demonstrate original-day caps and exactly-once economic effects. A Merkle root alone is not training verification.

### B18. Hybrid Node Sessions

Unverified: selected TLS library support, hybrid negotiation and post-quantum identity binding. Review the challenge/channel-binding profile, authentication composition, revocation, replay/downgrade tests and denial-of-service limits. A standardized key-exchange profile does not certify the application.

### B19. Resource and Storage Envelope

Unverified: latency, throughput, database growth and the 2-core/1.25 GB control-plane target. Transfer-size and signature-volume figures are arithmetic examples. Measure registration, proofs, consensus, archives, replication and fault workloads before setting support limits.

### B20. Independent Authority and Migration

Unresolved: validator admission/finality, issuance approvals, treasury permissions, upgrade activation/cutoffs and safe opt-in recovery. No custody or settlement partner will supply these roles. Independent review and authority separation remain production gates; a solo prototype stays in testing until they are achievable.
