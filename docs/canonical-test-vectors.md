# Canonical test vectors v1

A node that cannot reproduce the canonical reference must not be trusted to audit. These
vectors are the admission check: every input of a step is fixed, and the expected loss
and weight hash are published.

```
python -m yuki.canonical_vectors --device cpu
python -m yuki.canonical_vectors --device cuda --json
python -m yuki.canonical_vectors --vector text-lm-small-v1
```

Exit code 0 means every selected vector passed, 1 means a mismatch, 2 means an unknown
vector id.

## Version 1

| Vector | Configuration | Expected loss | Expected hash (SHA-256 of updated weights) |
| --- | --- | --- | --- |
| `tiny-block-v1` | 1 layer, width 16, 2 heads, ff 32, context 8, batch 2, vocab 16 | 6.825744152069092 | `3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892` |
| `text-lm-small-v1` | 2 layers, width 128, 4 heads, ff 512, context 128, batch 16, vocab 256 | 5.545186519622803 | `ba7767dd99a924339fe58d26d26f54c8e9a1944e0550ab86100a5f97118c1fe6` |

Both vectors were confirmed on four environments before publication:

```
Windows CPU, RTX 3070 (Windows), RTX 5060 (Windows), RTX 5060 (Linux)
```

The initial weights, token windows, targets, learning rate, betas, epsilon and weight
decay are all defined in `src/yuki/canonical_vectors.py`; nothing is random.

## What is fixed, and why

A vector pins everything that can influence the result:

* model dimensions, layer count, head count and vocabulary;
* initial parameter values (a deterministic formula, not a seed);
* the token and target windows;
* the mask and attention scaling;
* the optimiser settings and the order in which parameters are hashed.

Hashing iterates parameters in sorted name order and includes the name bytes, so a
reordering of parameters cannot silently produce the same digest.

## Rules for changing vectors

1. A vector belongs to a specification version (`SPEC_VERSION`). The version and its
   vectors are published together.
2. A published vector is never edited. If the implementation or the definition of a step
   changes, publish a new specification version with new vectors; old nodes keep passing
   the old version and are marked as running it.
3. A vector that fails on a machine is a machine problem first, not a test problem. Run
   it on a known-good environment before changing anything.

## What the vectors do not cover yet

* The data pipeline (corpus hashing, window derivation) and multi-step segments with
  carried optimiser state.
* Numerical limits such as non-finite gradients.
* Node admission wiring: the command exists, but the coordinator does not yet require a
  fresh passing report before assigning work.

Those are the next steps for this layer; the vectors themselves are the foundation.
