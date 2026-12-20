# Yuki AI Network — FAQ (English)

> English is the default edition. [中文版 / Chinese edition](faq-zh.md)

## 1. What is Yuki?

A research testnet for distributed AI training. Ordinary GPUs train fixed segments of a small model; independent auditors replay those segments from the same baseline and compare results element-by-element. Only reproducible results are settled.

It is not a chatbot, not a GPU marketplace, and not a launched public mainnet.

## 2. Is it a blockchain?

Today it is a native testnet ledger with accounts, post-quantum signatures (Ed25519 + ML-DSA-44), transfers, blocks and settlement records, run by a centralized coordinator with a single active block producer.

Multi-producer v5 blocks (round-robin proposer, signed commit certificates) are implemented, tested and **activated on the internal research testnet** with a 3-of-3 validator set. The accurate description is: a centralized research testnet with coordinator-proposed, multi-signed blocks — not an open P2P consensus network.

## 3. Is there a token? Does test YUKI have value?

There is no token issuance, no sale, no airdrop. Test YUKI (display symbol tYUKI) exists only for testnet accounting and has **no value**. There is no testnet-to-mainnet mapping.

## 4. Why replay instead of zero-knowledge proofs?

Replay is what can be run, tested and used to catch fakes today. Zero-knowledge training proofs remain a research problem — expensive and complex. Yuki runs the protocol on reproducibility first and treats stronger proofs as future work.

## 5. What can an ordinary GPU train here?

Byte-level causal-Transformer segments on a small model — useful for:

- small-model pretraining/fine-tuning experiments
- distributed-training protocol research
- audit and verification experiments
- teaching

It is not training GPT-class models.

## 6. How long is a segment?

Segments are sized by the miner's declared intensity gear: 16 / 32 / 64 / 128 local steps (eco / normal / heavy / max). A segment is a verification window, not the whole training run. Larger jobs are split into multiple segments, each audited and unlocked independently; segments are aggregated by coordinate-wise median (Byzantine-tolerant) with an outer SGD-Nesterov step between rounds (DiLoCo-style).

## 7. Why did only one GPU's result pass the three-GPU test?

Because the strict same-backend path requires the auditor to replay on identical hardware. A CPU referee path exists for cross-backend results: the coordinator replays on CPU with looser tolerances and requires a referee attestation. The 5060 result was eventually cleared through that path.

The remaining gap: CPU-referee tolerances are calibrated only up to 64 steps (~1.287e-4 relative-L2 measured), and CUDA thresholds are provisional. "Any GPU auditing any GPU" is not yet fully solved — it needs external hardware variety to recalibrate the tolerance envelope.

## 8. Can I join from the public internet?

Reading is public: the dashboard, block explorer and read-only API are live at <https://yukiainetwork.com>.

Joining as a miner is not yet open registration: write endpoints require an operator-issued LAN token, and the node currently runs a manual test clock. Public miner onboarding opens with the public testnet phase; until then, participation is coordinated with the operator.

## 9. How do auditors get paid?

The protocol fee structure inside gross issuance is: 1% audit pool, 1% protocol fee (0.9% treasury + 0.1% founder when configured), 98% work rewards. Audit tasks are metered in compute units with task-level receipts confirmed after 4 blocks. These are testnet rules, not yield promises; test tokens have no value.

## 10. What happens if a worker cheats?

- Results are replayed and compared; mismatches in delta/checkpoint/optimizer state are rejected.
- Confirmed fraud leads to account bans and freezing of unattributed rewards; already-settled payouts cannot be clawed back.
- A challenge mechanism can force a replay of any submission.
- Anti-cheat guards block quantisation forgery, stale evidence, wrong step counts and zero deltas (attack-injection tested).

In trust-unsampled mode (testnet-only flag), only sampling and challenges catch cheating — which is why mainnet hard-disables that flag.

## 11. Why are commitments needed?

Before uploading, a worker signs a commitment to the checkpoint and evidence digests; the coordinator additionally stores a delta commitment (commit-reveal with a minimum reveal delay). This means results cannot be swapped after upload, mismatched results are rejected cheaply, and challenges pin the exact evidence. It proves "this is the result you committed to", not that training was correct.

## 12. Can the code be used in production?

No. It is a research prototype: centralized coordinator, SQLite storage, one active producer, no independent security audit, no sybil-resistant identity. It suits research, teaching and testing — not real assets.

## 13. How can I participate?

- Run the local demo (`python -m yuki demo`) and file issues.
- Read the whitepaper (v0.9) and challenge its assumptions.
- Have a GPU? Help test heterogeneous auditing and replay tolerance.
- Review the protocol and training code.
- Help benchmark small-model experiments.

Nothing needs to be purchased.

## 14. What if only cross-GPU hashes + lowest loss are available today?

You can produce a candidate ranking explicitly labelled as an experiment — but do not call it an audit:

```bash
python scripts/candidate_ranking.py \
  --corpus corpus.txt \
  --checkpoint 3070=out-3070/result.pt \
  --checkpoint 5060-win=out-5060/result.pt
```

It checks step/config/corpus consistency, records checkpoint SHA-256 digests and ranks by validation loss. It does not prove the training path and cannot be used for settlement. See [experimental candidate ranking](experimental-candidate-ranking.md).

## 15. What is next?

In rough priority order:

1. Public testnet phase: UTC-driven automatic block production, open miner onboarding, multi-week soak.
2. Heterogeneous-GPU audit matching (same-result replication across devices).
3. Audit sampling and challenge-rate calibration on external hardware.
4. Mainnet gates: independent security audit, genesis freeze, multi-producer activation.

---

If your question is not answered here, open an issue. We prefer "this assumption fails" over "looks impressive".
