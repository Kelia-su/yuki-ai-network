# Yuki AI Network

**Train small models on ordinary GPUs. Make each segment replayable.**

Yuki is a research testnet for verifiable distributed AI training. Workers train fixed
segments of at most 256 optimizer steps on their own GPUs; auditors replay the same
segment from the same baseline and compare the model delta, checkpoint and optimizer
state. A result that cannot be replayed cannot settle.

- **Replay, not trust:** the default testnet audits every result.
- **Audit is paid work:** current split is 1% protocol, 1% audit pool, 98% work;
  a new account pays an additional 4% surcharge on its first 20 works.
- **Consumer-GPU scale:** 256-step segments, one CU = one reference GPU-second.

Read the short introduction: **[中文](docs/public-intro-zh.md)** | **[English](docs/public-intro-en.md)**.
Questions: **[FAQ 中文](docs/faq-zh.md)**.
For ready-to-publish posts and launch material, see the [launch kit](docs/launch-kit-zh.md).
There is also a single-file [landing page](site/index.html) for GitHub Pages or a VPS.

**Status: research, local training and native testnet prototypes.** This repository does not yet provide a verified production implementation, a live token issuance system, a public testnet, or an available chat service. Implementation and measured results are distinguished from proposed controls below.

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
.\.venv\Scripts\python.exe -m pytest
```

It implements the issuance schedule, pool settlement arithmetic (1% fee, floor12, ineligible shares left unissued), frozen manifests with Merkle inclusion proofs, idempotent execution with reorg retry, native accounts with nonce/replay protection and hybrid key rotation, labelled wallet derivation, encrypted backups, lease fencing, event replay and quota reservations, plus a small measured training loop (numpy softmax LM, FedAvg, checkpoint resume) whose effective tokens feed settlement instead of declared numbers.

The newer [text training path](docs/text-lm.md) trains a real byte-level causal Transformer, measures held-out loss, and safely resumes model/optimizer checkpoints. A local 478,976-parameter GPU experiment reduced validation loss from 5.759 to 2.355 after 500 steps; this is a small-model learning result, not a chat-quality claim. Install the optional training dependency with `pip install -e .[train]`. The original numpy demo remains available for accounting experiments.

A small research checkpoint is published in [release/yuki-genesis-0.1-research](release/yuki-genesis-0.1-research), with a model card, MIT license, manifest and a verifier. It is an open research artifact with no quality, correctness or production claim; it is not a chatbot. A pending OpenTimestamps proof over the release hash is included in that directory; it is not yet a confirmed Bitcoin attestation.

The native testnet library adds durable accounts, signed transfers and single-producer blocks. `native_rpc` provides a loopback integration API; `exchange_sandbox` tests signed withdrawal retries and reversible deposit observations. See [implementation evidence and limits](IMPLEMENTATION.md#12-native-testnet-and-measured-text-training-2026-12-06). These local components do not provide peer-to-peer consensus, a public testnet, an inference service, an exchange listing or a production asset. Test YUKI has no value.

The [local node launcher and independent worker](docs/native-testnet-node.md#local-launcher-python--m-yukinode_cli) now provide `python -m yuki.node_cli init/serve/status` and `python -m yuki.text_dispatch`. The optional `serve --text-dispatch` path distributes fixed tasks over loopback HTTP to a separately signing worker, replays results on CPU, and persists accepted work for native testnet settlement. Encrypted producer recovery, input authorization, restart retries and rejected-result recovery are exercised locally. This phase uses one machine and audits every submission.

### Training miner (CPU prototype)

`yuki-miner.cmd` provides a compact foreground interface with `-o` endpoint,
`-u` account, `-t` CPU threads and `-c` JSON configuration. It discovers assigned
text-training jobs, submits signed results, reconnects after interruptions and
recovers saved submissions after restart. Status separates accepted work,
rejections, network errors and retries; speed is measured in end-to-end training
targets per second. Configure an encrypted worker wallet and a coordinator
before running it:

```powershell
.\yuki-miner.cmd -c D:\YukiRuntime\miner\config.json --dry-run
.\yuki-miner.cmd -c D:\YukiRuntime\miner\config.json -t 1
```

Start from [the example configuration](configs/miner.example.json) and follow
[the node/worker setup](docs/native-testnet-node.md). Wallet passwords stay out
of the JSON configuration. The first version uses Python and PyTorch on CPU;
it is not a standalone native executable or a GPU mining implementation.
The tested environment must match the coordinator. Explicit private-LAN access
and SSH forwarding are available for controlled multi-machine experiments.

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

Genesis is zero-premine: no YUKI is created at block 0, and there is no team, adviser, ecosystem, liquidity or emergency token allocation. The v0.8 draft is in [docs/genesis-zero-premine-v0.8.md](docs/genesis-zero-premine-v0.8.md). No investment offer, guaranteed return, listing, buyback, fixed redemption value or perpetual service capacity is promised. Performance figures, funding, operating-entity status and implementation assumptions are explicitly unverified unless supporting evidence is published. A token burn does not generate operating cash, and transport encryption does not hide plaintext from an ordinary inference node operator.

## Licensing

Original repository code is released under the MIT License (see [LICENSE](LICENSE)). The research model in [release/yuki-genesis-0.1-research](release/yuki-genesis-0.1-research) is released under the same MIT License, with a separate FineWeb ODC-BY attribution in its NOTICE. Training data is not redistributed, and dataset licenses remain separate from the code/model license. This is a research artifact, not a quality or production claim.
