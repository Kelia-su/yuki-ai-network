# Proposed Roadmap

These are acceptance-gated research stages, not completed milestones or promised dates.

1. **Local prototype:** leases and fencing, unique settlement, event replay, quota concurrency, verification and recovery using CPU simulation and owned GPUs.
2. **Independent GPU tests:** at least two independent external nodes; same-base training, single-node controls, communication/recovery measurements and adversarial verification.
3. **Valueless public testnet:** simulated issuance, pools, fees, rounding, appeals, eligibility failures, duplicate execution, burn recovery, reorganizations and balance resets.
4. **Production issuance assessment:** legal entity and jurisdiction review, supported execution layer, external security review, separated authority and funded operating budget. Testing does not automatically authorize issuance.
5. **L1 inference assessment:** model quality, measured sustained capacity, privacy/security and funding gates. No public chat before all gates pass.
6. **Separate redemption pilot:** capacity reservation, transaction finality, idempotent service authorization and funded failure compensation. Inference opening does not automatically enable redemption.
7. **Later research:** heterogeneous task buckets, independent verification, multi-center scheduling and broader admission.

Detailed acceptance requirements are in whitepaper Sections 24–28. The initial 5k/50k/200k output-token/s tiers are planning assumptions, not verified service capacity.

## Security implementation sequence

1. **Cryptographic prototype:** canonical signing formats, Ed25519 + ML-DSA-44 verification, encrypted local backups and recovery vectors.
2. **Native account tests:** public-key registration, indexed transactions, nonces, key rotation and isolated execution rules.
3. **Training integration:** scoped worker identities, two independent external nodes, controlled verification and checkpoint recovery.
4. **Batch settlement tests:** frozen manifests, Merkle proofs, data availability, original-day caps and duplicate prevention.
5. **Network hardening:** hybrid sessions, validator and issuance authority review, migration cutoffs, resource benchmarks and external security review.

These stages are proposed. Production issuance, inference and redemption retain separate acceptance gates. See whitepaper Sections 20.6–20.10, 24.1 and 25.1, and Appendix B15–B20.
