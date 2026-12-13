#!/usr/bin/env python3
"""Low-VRAM card (8 GB) PoUW feasibility probe.

Measures Yuki ByteTransformer peak VRAM and tokens/s across model sizes,
and evaluates savings from gradient checkpointing and mixed precision.

Usage:
    python scripts/low_vram_probe.py

Output:
    For each configuration: param count / peak VRAM / tokens_per_sec /
    mean loss (first 5 steps), plus a recommendation summary.

Note: this script only benchmarks; it does not write to the ledger or
submit any results.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from yuki.text_lm import (
    TrainingConfig,
    build_model,
    causal_mask,
    make_optimizer,
    run_steps,
    configure_determinism,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  VRAM: {total_vram:.1f} GB")
print()

# ---------------------------------------------------------------------------
# Configurations to test (name, d_model, n_layer, n_head, d_ff, context, batch)
# ---------------------------------------------------------------------------
CONFIGS = [
    # name            d    L   h   ff   ctx  bs   note
    ("tiny-256",     256,  4,  8, 1024, 256, 16, "testnet production config"),
    ("small-25M",    512,  6,  8, 2048, 512,  8, "25M params"),
    ("medium-85M",   768, 12, 12, 3072, 512,  4, "85M params"),
    ("medium-85M-gc",768, 12, 12, 3072, 512,  4, "85M + grad_checkpoint"),
    ("large-350M",  1024, 24, 16, 4096, 512,  2, "350M params"),
    ("large-350M-gc",1024,24, 16, 4096, 512,  2, "350M + grad_checkpoint"),
    ("xl-1B",       1280, 36, 20, 5120, 512,  2, "~1B params, plain fp32"),
    ("xl-1B-gc",   1280, 36, 20, 5120, 512,  2, "~1B + grad_checkpoint"),
]

PROBE_STEPS = 5


def enable_gradient_checkpointing(model: nn.Module) -> None:
    """Patch TransformerEncoder layers to use gradient checkpointing."""
    encoder: nn.TransformerEncoder = model.encoder  # type: ignore[attr-defined]
    original_forward = encoder.forward

    def ckpt_forward(src, mask=None, src_key_padding_mask=None, is_causal=None):
        output = src
        for layer in encoder.layers:
            def make_fn(l):
                def fn(x):
                    return l(x, src_mask=mask, is_causal=False)
                return fn
            output = torch_checkpoint(make_fn(layer), output, use_reentrant=False)
        if encoder.norm is not None:
            output = encoder.norm(output)
        return output

    encoder.forward = ckpt_forward


def probe_config(
    name: str, d_model: int, n_layer: int, n_head: int,
    d_ff: int, context: int, batch: int, note: str,
    grad_checkpoint: bool = False,
) -> dict:
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    cfg = TrainingConfig(
        d_model=d_model, n_layer=n_layer, n_head=n_head,
        d_ff=d_ff, context=context, batch=batch,
    )
    model = build_model(cfg).to(DEVICE)
    opt = make_optimizer(model, cfg)
    nparams = sum(p.numel() for p in model.parameters())

    if grad_checkpoint:
        enable_gradient_checkpointing(model)

    if DEVICE == "cuda":
        after_alloc = torch.cuda.memory_allocated() / 1024**2
    else:
        after_alloc = 0.0

    # Synthetic corpus: random bytes
    import numpy as np
    corpus_len = batch * context * (PROBE_STEPS + 20) + context + 2
    rng = np.random.default_rng(42)
    tokens = rng.integers(0, 256, size=corpus_len, dtype=np.uint8)

    configure_determinism(cfg.seed)

    # Warm-up 1 step
    try:
        losses_warm = run_steps(
            model, opt, tokens, cfg,
            start_step=0, steps=1, device=DEVICE,
        )
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            return {
                "name": name, "params_M": round(nparams / 1e6, 1),
                "peak_MB": "OOM", "tokens_per_sec": 0,
                "loss": None, "note": note, "oom": True,
            }
        raise

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    try:
        losses = run_steps(
            model, opt, tokens, cfg,
            start_step=1, steps=PROBE_STEPS, device=DEVICE,
        )
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            return {
                "name": name, "params_M": round(nparams / 1e6, 1),
                "peak_MB": "OOM", "tokens_per_sec": 0,
                "loss": None, "note": note, "oom": True,
            }
        raise
    elapsed = time.perf_counter() - t0

    if DEVICE == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    else:
        peak_mb = 0.0

    tokens_per_sec = (PROBE_STEPS * batch * context) / elapsed
    mean_loss = sum(losses) / len(losses) if losses else float("nan")

    # Clean up
    del model, opt
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return {
        "name": name,
        "params_M": round(nparams / 1e6, 1),
        "peak_MB": round(peak_mb),
        "tokens_per_sec": round(tokens_per_sec),
        "loss": round(mean_loss, 3),
        "note": note,
        "oom": False,
    }


def main() -> None:
    results = []
    print(f"{'Name':<20} {'Params':>8} {'PeakMB':>8} {'tok/s':>8} {'loss':>7}  Note")
    print("-" * 80)
    for row in CONFIGS:
        name, d, L, h, ff, ctx, bs, note = row
        gc = "-gc" in name
        r = probe_config(name, d, L, h, ff, ctx, bs, note, grad_checkpoint=gc)
        results.append(r)
        peak = r["peak_MB"] if isinstance(r["peak_MB"], str) else f"{r['peak_MB']}MB"
        loss_s = f"{r['loss']:.3f}" if r["loss"] is not None else " OOM"
        print(f"{name:<20} {r['params_M']:>7.1f}M {peak:>8} {r['tokens_per_sec']:>8} {loss_s:>7}  {note}")

    print()
    print("=" * 80)
    print("Summary (8GB VRAM budget = 7500MB usable):")
    for r in results:
        if isinstance(r["peak_MB"], str):
            verdict = "X OOM"
        elif r["peak_MB"] > 7500:
            verdict = "X exceeds 8GB"
        elif r["peak_MB"] > 6000:
            verdict = "! tight fit"
        else:
            verdict = "OK fits"
        gc_tag = " (grad_checkpoint)" if "-gc" in r["name"] else ""
        print(f"  {r['name']:<20}  {verdict}{gc_tag}")
    print()

    # Save JSON for reference
    import json
    out = ROOT / "calibration-cpu-referee" / "low_vram_probe.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
