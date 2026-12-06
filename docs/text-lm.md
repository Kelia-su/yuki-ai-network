# Text LM (stage 2): real corpus, measured training, safe resume

This is the new default training entry point.  The old numpy experiment
(`yuki.training`, `yuki train`) remains only for the original accounting tests;
it is a synthetic learnable sequence, not a language model.

## What is implemented

- Byte-level causal Transformer: 2 layers, 4 heads, width 128, feed-forward 512,
  byte vocabulary 256, context 128, dropout 0.  UTF-8 text is fed as raw bytes,
  so no tokenizer download or vocabulary file is required.
- Optional PyTorch dependency (`pip install -e .[train]`); importing `yuki` or
  the accounting CLI does not import torch.
- Contiguous byte splits (default 80/10/10).  Every training/eval window is
  `context + 1` bytes and lies wholly inside one split.  The optimizer/run_steps
  receives only the train-split view; validation/test bytes are never sampled.
- Effective tokens are `steps * batch * context` (one next-byte target per
  position); samples are `steps * batch`.  Both are reported separately.
- Checkpoint contains model, optimizer, completed step, config digest, corpus
  summary and weights digest.  Saved via temporary file + atomic replace and
  loaded with `torch.load(..., weights_only=True)`.  Wrong corpus/config/format
  and inconsistent token counts are rejected.
- Deterministic minibatch selection from `(seed, step)`, dropout 0, TF32 off,
  cuDNN autotuning off, deterministic algorithms requested (`warn_only=True`).
  Resume replays step selection and optimizer state, but bitwise equality is
  **conditional**: `warn_only=True` may fall back to a valid but
  nondeterministic kernel, and the attention backend/cuBLAS environment are not
  pinned.  CPU resume equality is what the test checks; GPU equality must be
  measured on the same torch/CUDA/GPU/driver/cuBLAS environment.  The report
  records `bitwise_reproducibility: conditional`, `guaranteed_bitwise: false`,
  the TF32/warn-only settings and the cuBLAS workspace config.  Cross-device
  numerical differences are expected, not evidence of cheating.
- JSON report records torch/CUDA/GPU, parameters, steps, samples, effective
  tokens, train/validation/test loss and perplexity, timing, checkpoint SHA256,
  the actual train partition bounds/hash, task id and a P1-facing task/pool
  projection.

## Not implemented / not claimed

This is a small model, not a chat assistant. The newer `text_work` adapter
connects fixed text-training segments to independent CPU replay and native
testnet settlement; see [native testnet node](native-testnet-node.md).
It requires the actual result checkpoint, compares its model delta with signed
evidence, and compares its optimizer with an independently replayed segment.
The training CLI alone does not submit or settle work. PoolService `TaskSpec` v1 counts
`steps * batch` for the numpy head task; a Transformer step has
`steps * batch * context` targets.  Reusing v1 would **understate** work by
`context` (it counts samples, not predicted bytes).  The `TrainingTask` descriptor exposes task id, baseline digest,
config digest, corpus digest, context and work units. The separate versioned
`text_work` path preserves these semantics without changing the older numpy
task type. No shares or settlement transactions are produced by the training
CLI itself.

## Alice acceptance run (500 GPU steps)

Corpus: `X:\Yuki\datasets\alice-pg11\corpus.txt`, 151095 bytes, SHA256
`b44b499274ef98e0bc12c190ee08d9c63480b7c96946101a540a0cb24b3a944c`.
It is a local validation corpus; the data is not copied into the repository.

```powershell
$env:PYTHONPATH = "X:\Yuki\yuki-ai-network\src"
& "X:\Yuki\runtime\py311-torch\Scripts\python.exe" -m yuki.text_lm train `
  --corpus "X:\Yuki\datasets\alice-pg11\corpus.txt" `
  --sha256 b44b499274ef98e0bc12c190ee08d9c63480b7c96946101a540a0cb24b3a944c `
  --checkpoint "X:\Yuki\runs\alice-lm\ckpt.pt" `
  --report "X:\Yuki\runs\alice-lm\report.json" `
  --steps 500 --device cuda
```

Expected accounting: 500 steps × 16 batch × 128 context = **1,024,000
effective targets**; 8,000 samples.  Judge the result by validation/test loss
and perplexity in the report, not by the loss on the batches it trained on.

Resume (checkpoint is validated against the corpus before continuing):

```powershell
& "X:\Yuki\runtime\py311-torch\Scripts\python.exe" -m yuki.text_lm resume `
  --corpus "X:\Yuki\datasets\alice-pg11\corpus.txt" `
  --checkpoint "X:\Yuki\runs\alice-lm\ckpt.pt" --steps 250 --device cuda
```

Evaluate held-out splits:

```powershell
& "X:\Yuki\runtime\py311-torch\Scripts\python.exe" -m yuki.text_lm eval `
  --corpus "X:\Yuki\datasets\alice-pg11\corpus.txt" `
  --checkpoint "X:\Yuki\runs\alice-lm\ckpt.pt" --split all --device cuda
```

Generate (max 128 new bytes because the model's positional context is 128;
longer prompts are truncated to the last 128 bytes):

```powershell
& "X:\Yuki\runtime\py311-torch\Scripts\python.exe" -m yuki.text_lm generate `
  --checkpoint "X:\Yuki\runs\alice-lm\ckpt.pt" --prompt "Alice was" `
  --max-new-tokens 64 --temperature 0.8 --device cuda
```

## Short CPU smoke (not run in the headless edits workspace)

This uses the same code with a small model so it finishes quickly; the
checkpoint is not compatible with the 500-step default-config run.

```powershell
& "X:\Yuki\runtime\py311-torch\Scripts\python.exe" -m yuki.text_lm train `
  --corpus "X:\Yuki\datasets\alice-pg11\corpus.txt" `
  --checkpoint "X:\Yuki\runs\alice-smoke\ckpt.pt" --report "X:\Yuki\runs\alice-smoke\report.json" `
  --steps 2 --device cpu --context 32 --d-model 32 --n-head 4 --n-layer 1 --d-ff 64 --batch 4
```

Tests (real prose fixtures, CPU):

```powershell
$env:PYTHONPATH = "X:\Yuki\yuki-ai-network\src"
& "X:\Yuki\runtime\py311-torch\Scripts\python.exe" -m pytest tests\test_text_lm.py -q
```
