# Strict V3 cross-device replay experiment

This standalone experiment checks a fixed 128-update byte prediction task.
It does not change the network, miner, consensus, or settlement rules.
The frozen engine is the implementation used to collect the traces.
The earlier bounded21 PyTorch AdamW trial and ordinary FP32 training use
different arithmetic and cannot be checked against this fixture.

## Reproduce

Run from this directory with Python 3.11+ and NumPy and PyTorch installed.
The unit tests only need the standard library.

    python test_replay.py
    python replay.py --device cpu
    python replay.py --device cuda
    python replay.py --device cuda --candidate /path/to/A100-run
    python replay.py --device cuda --fault weight
    python benchmark.py --device cuda --rounds 3

The fault command should exit with code 1 and report step 17 weights.
Other faults are batch, skip and moment. A candidate prefix identifies
a local JSON pair [record, metadata] and a binary state file with the
same prefix and .json and .bin extensions. Use local experiment files only.
To capture a candidate on the training machine, run the following Python
from this directory, then copy both files to the replay machine.

    import json
    from pathlib import Path
    import engine
    from replay import reference, verify
    ref = reference()
    result, state, info = engine.train("cuda", ref["task"])
    verify(ref, result, state)
    Path("run.json").write_text(json.dumps([result, info]))
    Path("run.bin").write_bytes(state)

Training reads pg11.txt from the working directory or fetches Project
Gutenberg ebook 11 from the URL in engine.py. Only bytes [10000,140000)
are used and their SHA-256 is checked before training. No corpus is
redistributed. If the upstream text changes, supply a matching local copy.
The fixture uses NumPy RandomState seed 42, a 1024-128-256 MLP, batches
of 512, and task-dependent offsets. The task identifier is public test
data. Source and fixture hashes use normalized LF line endings.

## Evidence

Eight runs cover Windows CPU, RTX 3070 Laptop, Linux Colab T4 (three),
L4 and A100-SXM4-40GB (two). All 28 pairwise comparisons matched at
128/128 steps and differed by zero final state bytes. No G4 result is
claimed. The last server labelled G4 actually reported A100 in both
PyTorch and NVML. A fresh GPU replay of the A100 candidate on the 3070
also matched. The final CPU validation cross-entropy was 2.070161581.

- reference.json contains the common record once. Each row contains
  step, offset, little-endian float32 loss hex, and SHA-256 digests of
  gradients, updated weights and optimizer state. The 1,970,688-byte
  final state serializes parameters, Adam first moments, then second
  moments in little-endian float32. Each group follows W1, b1, W2, b2.
- runs.json lists the environments, timings and hashes of the original
  JSON captures and state files. Original binaries stay local. The
  published measurements are observations, not hardware attestations.
- faults.json contains first divergent rows and summaries from four
  separate 128-step A100 runs. Each fault was injected at step 17.
  Shifting one batch, skipping one optimizer update, modifying one
  weight and modifying one first moment all failed at that step.
  The weight change left all 128 loss values and validation CE unchanged.
  Full local CPU replay reproduced all four faulty traces and state hashes.

## Optimization and limits

The reference rounds scaled operands to bounded integer values and uses
FP64 for dot products of length at most 1024. The sum of absolute products
is bounded by 2^52. Softmax, optimizer updates and other operations run
on the host. This is a hybrid small-model experiment.

The optional benchmark replaces two dense products with host gathers
and indexed sums using the four active one-hot entries per example.
Other products still use the requested device. This specialization is
only for the fixed model. The benchmark checks every trace and final
state against the original fixture. On one RTX 3070 Laptop, after one
warm-up pair and three alternating pairs, median loop time fell from
4.094 s to 3.475 s (15.1%). See benchmark.txt. Timing includes transfers
and hashing, excludes data loading and validation, and depends on host
load. These results do not predict large-model performance.

A valid result can be copied. The original lab ledger accepted a valid
copy arriving first under the same identity. Separate ledgers could
each accept it once. Changes to self-reported device, elapsed time and
validation CE also passed the lab result check. This tool reports local
validation metrics and makes no identity, hardware or payment decision.
Any deployment needs authenticated assignments and a shared atomic
settlement record. This published task must never be used to award credit.
