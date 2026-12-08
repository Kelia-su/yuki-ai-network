# Yuki AI Network: train small models on ordinary GPUs, and make each segment replayable

> Yuki is a research testnet for verifiable distributed AI training. Workers train fixed segments on their own GPUs; auditors replay the same segment from the same baseline and compare the result; the network settles only replayable work.

## Why

Distributed training usually assumes participants are honest. Yuki asks a narrower question:

> If training happens on machines that do not trust each other, how does the network know a worker actually trained instead of submitting a fabricated delta?

Our answer is not a token vote and not a majority poll. It is replay:

- split training into fixed segments of at most 256 optimizer steps;
- bind each segment to a baseline, corpus, config, start/end step and worker signature;
- replay the segment on a matching backend;
- compare the model delta, checkpoint hash, optimizer state and loss trace;
- reject anything that does not reproduce.

This proves that a segment was replayed. It does **not** prove convergence, data quality or that the model is useful.

## How it works

```mermaid
flowchart LR
    W[Worker GPU] -->|train fixed segment| W
    W -->|evidence + checkpoint| C[Coordinator]
    C -->|same-backend replay| A[Auditor]
    A -->|delta / optimizer / checkpoint| C
    C -->|pass| S[Settlement window]
    C -->|fail| R[Reject or challenge]
    S -->|4 blocks| P[Reward confirmed]
```

## What is interesting here

1. **Replay, not trust.** The default testnet replays every result. A result that cannot be replayed cannot settle.
2. **Audit is paid work.** The current testnet splits gross issuance into 1% protocol, 1% audit and 98% work. A new account pays an additional 4% surcharge on its first 20 works (so 94% work reward), taken out of the work pool, not minted.
3. **Consumer-GPU scale.** One segment is at most 256 steps. One CU is one reference GPU-second; CPU audit time converts at 63:1. This is for small models, fine-tuning, teaching and protocol research, not GPT-scale training.

## Where the project is

| Capability | Status |
|---|---|
| Native testnet, accounts, signatures, transfers, single-producer blocks | Local/LAN |
| Text training segments, checkpoints, evidence | Working |
| Same-backend replay audit | Working |
| 1% + 1% + 4% settlement split | Working |
| Audit pool, task-level audit rewards, 4-block confirmation | Working |
| 256-step limit | Working |
| Challenge, replay, bans | Working |
| Three-GPU LAN test | Workers submitted; same-backend result audited, heterogeneous results went to `pending_review` |
| Public HTTPS access | Not yet; code currently allows loopback/RFC1918 only |
| P2P consensus, open public testnet | Not implemented |
| Token sale, mainnet, chat service | None |

The three-GPU result is deliberately reported as a partial success: a 3070 coordinator could audit the 3070 result, but not the two 5060 results. That exposed the real constraint: **auditors must match the worker backend**, or the protocol needs replica comparison.

## How to help

- Run the local demo and break it.
- Read the whitepaper and attack the assumptions.
- Test on a consumer GPU and report audit results.
- Review cross-backend audit, replica comparison, sampling, P2P task distribution, sybil resistance or small-model quality.

```bash
git clone https://github.com/Kelia-su/yuki-ai-network
cd yuki-ai-network
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m yuki demo
.venv/bin/python -m pytest
```

## What it is not

- Not a chatbot service.
- Not a GPU marketplace.
- Not a live token: test YUKI has no value, no sale, no airdrop.
- Not fully decentralized: the current coordinator is centralized and the chain has a single producer.
- Not a proof of training: replay proves a segment reproduced within tolerance, not that the model converged.

## Links

- [Whitepaper v0.7](whitepaper-v0.7-en.md)
- [Status](STATUS.md)
- [Three-GPU test](three-gpu-block-test.md)
- [Audit economy](audit-economy-protocol.md)
- [Chinese FAQ](faq-zh.md)
- [Landing page](../site/index.html)
