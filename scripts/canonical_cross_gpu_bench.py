"""Cross-GPU canonical training benchmark.

Runs canonical_model.training_step() at both tiny (fixture) and
production (d_model=256) scale, on the local device, and prints:
  - device name
  - loss value
  - weight SHA-256
  - wall-clock time per step (single step + 128-step loop)

Run on each machine, then compare the SHA-256 hashes.
Usage:
    python scripts/canonical_cross_gpu_bench.py          # auto-detect CUDA
    python scripts/canonical_cross_gpu_bench.py cpu      # force CPU
"""
import sys, time, hashlib, importlib.util, pathlib, os

# Allow running from repo root without install
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from yuki import canonical_model as cm
from yuki import canonical_ops as c

DEVICE = sys.argv[1] if len(sys.argv) > 1 else ("cuda" if torch.cuda.is_available() else "cpu")

def device_label():
    if DEVICE == "cuda":
        return f"cuda:{torch.cuda.get_device_name(0)} | torch {torch.__version__} | {sys.platform}"
    return f"cpu | torch {torch.__version__} | {sys.platform}"

def run_tiny():
    """Single step, fixture size (d_model=16) — matches existing reference hash."""
    t0 = time.perf_counter()
    loss, digest = cm.training_step(DEVICE)
    dt = time.perf_counter() - t0
    return loss, digest, dt

def build_params_prod(device):
    """Production-sized params: d_model=256, batch=32, context=64, 4 heads."""
    dim, ffn, heads, head_dim = 256, 1024, 4, 64
    vocab, seq, batch = 512, 64, 32
    def param(shape):
        count = 1
        for s in shape: count *= s
        return ((torch.arange(count, dtype=c.DTYPE).reshape(*shape) % 128) - 64.0).mul(1/64.0).to(device)
    zeros = lambda n: torch.zeros(n, dtype=c.DTYPE, device=device)
    ones  = lambda n: torch.ones(n,  dtype=c.DTYPE, device=device)
    return {
        "tok":   param((vocab, dim)), "pos": param((seq, dim)),
        "w_q":   param((dim, dim)),   "b_q": zeros(dim),
        "w_k":   param((dim, dim)),   "b_k": zeros(dim),
        "w_v":   param((dim, dim)),   "b_v": zeros(dim),
        "w_o":   param((dim, dim)),   "b_o": zeros(dim),
        "w1":    param((ffn, dim)),   "b1":  zeros(ffn),
        "w2":    param((dim, ffn)),   "b2":  zeros(dim),
        "g1":    ones(dim),           "be1": zeros(dim),
        "g2":    ones(dim),           "be2": zeros(dim),
        "out_w": param((vocab, dim)), "out_b": zeros(vocab),
        "heads": heads, "head_dim": head_dim, "seq": seq, "batch": batch,
    }

def one_prod_step(params, device):
    dim   = params["w_q"].shape[0]
    vocab = params["tok"].shape[0]
    seq   = params["seq"]
    batch = params["batch"]
    heads = params["heads"]
    head_dim = params["head_dim"]

    learnable = {k: v.detach().clone().requires_grad_(True)
                 for k, v in params.items() if torch.is_tensor(v)}

    tokens  = torch.randint(0, vocab, (batch, seq), device=device, generator=torch.Generator(device).manual_seed(42))
    targets = torch.roll(tokens, -1, dims=1)
    mask = torch.full((seq, seq), -1e9, dtype=c.DTYPE, device=device).triu(1)

    h = c.embedding(learnable["tok"], tokens) + learnable["pos"].unsqueeze(0)
    normed = cm.layer_norm(h, learnable["g1"], learnable["be1"])
    attended = cm.attention(normed,
        learnable["w_q"], learnable["b_q"],
        learnable["w_k"], learnable["b_k"],
        learnable["w_v"], learnable["b_v"],
        learnable["w_o"], learnable["b_o"],
        heads, head_dim, mask)
    h = h + attended
    normed2 = cm.layer_norm(h, learnable["g2"], learnable["be2"])
    hidden = cm.gelu(cm.linear(normed2, learnable["w1"], learnable["b1"]))
    h = h + cm.linear(hidden, learnable["w2"], learnable["b2"])
    logits = cm.linear(h, learnable["out_w"], learnable["out_b"])

    flat_logits  = logits.reshape(batch * seq, -1)
    flat_targets = targets.reshape(batch * seq)
    probs  = c.softmax_fixed(flat_logits)
    picked = probs.gather(1, flat_targets.unsqueeze(1)).squeeze(1)
    loss = c.sum_fixed(-c.log_fixed(picked).unsqueeze(0), 1)[0] * (1.0 / (batch * seq))
    loss.backward()

    settings = dict(lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01)
    updated = {}
    for name, value in learnable.items():
        grad = value.grad if value.grad is not None else torch.zeros_like(value)
        updated[name] = c.adamw_step(value.detach(), grad, **settings)
    return float(loss.detach().cpu()), updated

def run_prod_single():
    params = build_params_prod(DEVICE)
    t0 = time.perf_counter()
    loss, updated = one_prod_step(params, DEVICE)
    dt = time.perf_counter() - t0
    digest = hashlib.sha256()
    for name in sorted(updated):
        digest.update(name.encode())
        digest.update(updated[name].detach().to("cpu").contiguous().numpy().tobytes())
    return loss, digest.hexdigest(), dt

def run_prod_128():
    """128 consecutive steps from the same starting params."""
    params = build_params_prod(DEVICE)
    t0 = time.perf_counter()
    for i in range(128):
        loss, updated = one_prod_step(params, DEVICE)
        # feed updated weights back as new params
        for k in list(params.keys()):
            if k in updated:
                params[k] = updated[k].detach().requires_grad_(False)
    dt = time.perf_counter() - t0
    digest = hashlib.sha256()
    for name in sorted(updated):
        digest.update(name.encode())
        digest.update(updated[name].detach().to("cpu").contiguous().numpy().tobytes())
    return loss, digest.hexdigest(), dt

# ── main ──────────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Device : {device_label()}")
print(f"{'='*60}")

print("\n[1] tiny fixture (d_model=16, 1 step) — reference hash check")
loss, digest, dt = run_tiny()
print(f"  loss   : {loss:.6f}")
print(f"  hash   : {digest}")
print(f"  time   : {dt*1000:.1f} ms")
REFERENCE = "3abe31d105b6457f0f231231e86298ad0c51ea2f72dd96798bf6ae763ed7a892"
print(f"  match  : {'YES' if digest == REFERENCE else 'NO  <-- canonical path broken on this device'}")

print("\n[2] production scale (d_model=256, batch=32, ctx=64, 1 step)")
loss2, digest2, dt2 = run_prod_single()
print(f"  loss   : {loss2:.6f}")
print(f"  hash   : {digest2}")
print(f"  time   : {dt2*1000:.1f} ms / step")

print("\n[3] production scale — 128 steps")
loss3, digest3, dt3 = run_prod_128()
print(f"  loss   : {loss3:.6f}")
print(f"  hash   : {digest3}  <-- compare across machines")
print(f"  time   : {dt3:.2f} s total  ({dt3/128*1000:.1f} ms/step avg)")
print(f"  throughput: {128/dt3:.1f} steps/s")
print()
