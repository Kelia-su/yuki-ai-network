# Review Notes and Unverified Assumptions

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
