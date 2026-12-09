# Yuki Genesis 0.1 Research

**Status: research artifact. No quality, correctness, safety or production claim.**

This is a small byte-level autoregressive language model trained on streamed
FineWeb text. It is published so the checkpoint, configuration and training
metadata can be inspected and reproduced. It is not a chatbot and does not
produce reliable English.

## At a glance

| Field | Value |
|---|---|
| Model ID | `yuki-genesis-0.1-research` |
| Parameters | 470,784 |
| Architecture | byte-level Transformer, 2 layers, 4 heads, d_model=128, context=64 |
| Training | 21 × 64MB streamed FineWeb blocks, 10,752 steps |
| Effective tokens | 11,010,048 |
| Best validation loss | 1.790895 (512 KiB holdout) |
| Final train loss | 1.829880 |
| License | MIT (code, weights and metadata) |
| Data | FineWeb, ODC-BY-1.0; data not redistributed |
| Bitcoin / chain / token | none |

## Sample

Prompt:

```text
The future of artificial intelligence
```

Greedy-ish sample with temperature 0.8, top_k 40, 60 new tokens:

```text
singtorra area has being in a process to cach your menth.ci
```

This is not coherent English. The sample is included deliberately so nobody
mistakes the checkpoint for a usable model.

## Intended use

- Inspecting a small byte-level Transformer checkpoint
- Reproducing the training/format pipeline
- Testing checkpoint loading, hashing and release verification
- Research on audit/provenance formats

## Not intended for

- Chatbots, assistants or customer-facing text generation
- Factual, legal, medical, safety or financial decisions
- Production inference
- Any claim that the model is "Yuki" or that it represents the Yuki network

## Files

```text
model.pt        checkpoint (5.5 MB)
manifest.json   machine-readable metadata and hashes
MODEL_CARD.md   this file
README.md       release overview
LICENSE         MIT
NOTICE.md       FineWeb attribution
checksums.txt   SHA-256 checksums
```

## Loading

From the repository root:

```python
from yuki import text_lm

result = text_lm.generate_from_checkpoint(
    "release/yuki-genesis-0.1-research/model.pt",
    "The future of artificial intelligence",
    max_new_tokens=60,
    device="cpu",
    seed=7,
    temperature=0.8,
    top_k=40,
)
print(result["text"])
```

`max_new_tokens` must be ≤ 64 because the model context is 64 bytes.

## Verification

```bash
python scripts/verify_model_release.py release/yuki-genesis-0.1-research
```

The verifier checks the manifest hashes, the checkpoint SHA-256 and the loaded
step/config. It does not evaluate quality.

## Training disclosure

The model was trained by a streaming trainer that pulled one block at a time
from FineWeb. The full dataset was never downloaded. The checkpoint's corpus
metadata describes only the last 64MB block; it is not a full corpus manifest.

No Bitcoin anchoring, on-chain model registry, wallet, token or payment logic is
part of this release.
