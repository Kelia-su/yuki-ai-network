# Yuki AI Network

A proposed community-driven distributed AI training network.

**Status: research and design documentation.** This repository does not yet provide a verified production implementation, a live token issuance system, a public testnet, or an available chat service. Described controls and milestones are requirements, not claims of completion.

## Read the v0.7 whitepaper

- [Whitepaper — English, readable on GitHub](docs/whitepaper-v0.7-en.md)
- [Whitepaper — English DOCX](docs/Yuki_AI_Network_Whitepaper_v0.7_EN.docx)
- [Review findings and unverified assumptions](docs/review-notes-v0.7-en.md)
- [Review notes — English DOCX](docs/Yuki_AI_Network_v0.7_Review_Notes_EN.docx)

The English whitepaper now includes Security Revision 1: Ed25519 + ML-DSA-44 authorization, native wallet key management, indexed public keys, batch settlement, hybrid node communication and migration planning. These are proposed designs requiring implementation, experiments and independent review. Existing section numbering and issuance parameters are retained.

## Local prototype

A tested, single-process **simulation prototype** now lives in [`src/yuki/`](src/yuki) — see [IMPLEMENTATION.md](IMPLEMENTATION.md) for scope, the whitepaper-to-code mapping and the list of things it deliberately does not do.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m yuki verify     # reproduces the published schedule numbers
.\.venv\Scripts\python.exe -m yuki demo       # registration, signed transfer, frozen settlement, finality
.\.venv\Scripts\python.exe -m yuki train      # measured training -> settlement weights
.\.venv\Scripts\python.exe -m pytest          # 134 tests
```

It implements the issuance schedule, pool settlement arithmetic (1% fee, floor8, ineligible shares left unissued), frozen manifests with Merkle inclusion proofs, idempotent execution with reorg retry, native accounts with nonce/replay protection and hybrid key rotation, labelled wallet derivation, encrypted backups, lease fencing, event replay and quota reservations, plus a small measured training loop (numpy softmax LM, FedAvg, checkpoint resume) whose effective tokens feed settlement instead of declared numbers.

It is **not** a network, a consensus client, a training system or a production implementation. There is no peer-to-peer transport, no on-chain settlement, no verified training, no inference service and no real asset. Contribution weights are asserted inputs, not measured computation. Test YUKI has no value.

### Running instance

A read-only dashboard rendered by this prototype is deployed at
<https://yuki.topofcloud.top/> — the issuance schedule and the day-0 settlement
manifest, computed in-process, with Merkle proofs verified at request time.
Deployment details and rollback steps: [`deploy/web/README.md`](deploy/web/README.md).

The page is a simulation viewer, not a testnet: it accepts no input, has no
accounts, no chat and no chain.

## Core vision

Community GPUs contribute to training open, reproducible AI models. Accepted contributions can receive YUKI under a proposed issuance schedule. Users without GPUs may eventually use free, capacity-limited services.

YUKI is the proposed network reward asset. Test YUKI has no value, no production conversion and no promised airdrop.

The initial architecture is an accountable, centralized experiment. It does not claim trustless verification, implemented decentralized governance or proven Internet-scale training.

## Where feedback is useful

- Honest-device numerical tolerances, recomputation costs and adversarial verification.
- Local-training convergence, aggregation, stale updates and recovery.
- Settlement freezes, eligibility, fees, rounding and idempotent execution.
- End-to-end inference benchmarks and resource reservations.
- Plaintext exposure at inference nodes, data permissions and deletion.
- Funded operating costs, jurisdiction-specific legal review and practical implementation scope.

See [CONTRIBUTING](CONTRIBUTING.md) and the [proposed roadmap](ROADMAP.md). General technical feedback belongs in Issues. Do not post secrets, personal information or sensitive security details publicly.

## Important boundaries

No investment offer, guaranteed return, listing, buyback, fixed redemption value or perpetual service capacity is promised. Performance figures, funding, operating-entity status and implementation assumptions are explicitly unverified unless supporting evidence is published. A token burn does not generate operating cash, and transport encryption does not hide plaintext from an ordinary inference node operator.

## Licensing

A repository-wide license has not yet been selected. Public visibility alone does not grant an open-source license. Future software, model weights, data and documentation licenses must be specified separately, after third-party rights are reviewed. No license is asserted here for unprovided code, models or datasets.
