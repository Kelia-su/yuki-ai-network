"""Train the canonical reference on a real corpus and sample from it.

The point is not throughput.  It is to check that the canonical path is a working
training implementation rather than a deterministic but useless one: the loss must fall,
and greedy samples must move from noise to something resembling the corpus.

The corpus is a UTF-8 text file read as bytes (byte vocabulary, like text_lm).  Batches
are deterministic windows, the optimiser is a canonical AdamW with explicit moment
state, and sampling uses argmax over the canonical logits.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("YUKI_SRC", str(ROOT / "src")))

import torch  # noqa: E402

from yuki import canonical_ops as c  # noqa: E402
from yuki.canonical_model import attention, gelu, layer_norm, linear  # noqa: E402

DT = c.DTYPE


def build(vocab, seq, dim, heads, ffn, layers, device):
    head_dim = dim // heads

    def param(shape, scale):
        count = 1
        for size in shape:
            count *= size
        values = (torch.arange(count, dtype=DT) % 256) / 256.0 - 0.5
        return (values * scale).reshape(*shape).to(device).requires_grad_(True)

    zeros = lambda n: torch.zeros(n, dtype=DT, device=device, requires_grad=True)  # noqa: E731
    ones = lambda n: torch.ones(n, dtype=DT, device=device, requires_grad=True)    # noqa: E731
    blocks = []
    for _ in range(layers):
        blocks.append({
            "w_q": param((dim, dim), 0.06), "b_q": zeros(dim),
            "w_k": param((dim, dim), 0.06), "b_k": zeros(dim),
            "w_v": param((dim, dim), 0.06), "b_v": zeros(dim),
            "w_o": param((dim, dim), 0.06), "b_o": zeros(dim),
            "w1": param((ffn, dim), 0.05), "b1": zeros(ffn),
            "w2": param((dim, ffn), 0.05), "b2": zeros(dim),
            "g1": ones(dim), "be1": zeros(dim),
            "g2": ones(dim), "be2": zeros(dim),
        })
    return {
        "tok": param((vocab, dim), 0.1), "pos": param((seq, dim), 0.02),
        "blocks": blocks, "g": ones(dim), "be": zeros(dim),
        "out_w": param((vocab, dim), 0.05), "out_b": zeros(vocab),
        "head_dim": head_dim,
    }


def all_tensors(model):
    found = {}

    def walk(prefix, value):
        if torch.is_tensor(value):
            found[prefix] = value
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(f"{prefix}.{index}", item)
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(f"{prefix}.{key}", item)

    walk("m", model)
    return found


def forward(model, tokens, targets, mask):
    h = c.embedding(model["tok"], tokens) + model["pos"].unsqueeze(0)
    for block in model["blocks"]:
        h = h + attention(layer_norm(h, block["g1"], block["be1"]),
                          block["w_q"], block["b_q"], block["w_k"], block["b_k"],
                          block["w_v"], block["b_v"], block["w_o"], block["b_o"],
                          model["heads"], model["head_dim"], mask)
        h = h + linear(gelu(linear(layer_norm(h, block["g2"], block["be2"]),
                                   block["w1"], block["b1"])), block["w2"], block["b2"])
    h = layer_norm(h, model["g"], model["be"])
    logits = linear(h, model["out_w"], model["out_b"])
    flat = logits.reshape(-1, logits.shape[-1])
    picked = c.softmax_fixed(flat).gather(1, targets.reshape(-1).unsqueeze(1)).squeeze(1)
    loss = c.sum_fixed(-c.log_fixed(picked).unsqueeze(0), 1)[0] * (1.0 / targets.numel())
    return loss, logits


def sample(model, corpus, prompt_bytes, length, mask):
    tokens = torch.tensor([[b for b in prompt_bytes]], dtype=torch.long, device=mask.device)
    out = list(prompt_bytes)
    for _ in range(length):
        window = tokens[:, -model["seq"]:]
        if window.shape[1] < model["seq"]:
            pad = torch.zeros((1, model["seq"] - window.shape[1]), dtype=torch.long,
                              device=mask.device)
            window = torch.cat([pad, window], dim=1)
        with torch.no_grad():
            _, logits = forward(model, window, window, mask)
        nxt = int(logits[0, -1].argmax().item())
        out.append(nxt)
        tokens = torch.cat([tokens, torch.tensor([[nxt]], dtype=torch.long,
                                                 device=mask.device)], dim=1)
    return bytes(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(ROOT / "docs" / "whitepaper-v0.7-en.md"))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seq", type=int, default=32)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ffn", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-every", type=int, default=100)
    args = parser.parse_args(argv)

    corpus = Path(args.corpus).read_bytes()
    split = max(args.seq * 2, int(len(corpus) * 0.9))
    train_corpus, eval_corpus = corpus[:split], corpus[split:]
    if len(corpus) < args.seq * args.batch + 2:
        raise SystemExit("corpus too small for the requested window")
    vocab = 256
    device = args.device
    mask = torch.full((args.seq, args.seq), -1e9, dtype=DT, device=device).triu(1)
    model = build(vocab, args.seq, args.dim, args.heads, args.ffn, args.layers, device)
    model["heads"] = args.heads
    model["seq"] = args.seq
    params = all_tensors(model)
    moments = {name: (torch.zeros_like(value), torch.zeros_like(value))
               for name, value in params.items()}
    beta1, beta2 = 0.9, 0.999
    one_minus_beta1, one_minus_beta2 = 1.0 - beta1, 1.0 - beta2

    prompt = b"The proposed "
    samples = []
    started = time.perf_counter()
    losses = []
    for step in range(1, args.steps + 1):
        span = args.batch * args.seq
        offset = ((step - 1) * span) % max(1, len(train_corpus) - span - 1)
        window = train_corpus[offset:offset + span + 1]
        tokens = torch.tensor(
            [[window[i * args.seq + j] for j in range(args.seq)] for i in range(args.batch)],
            dtype=torch.long, device=device)
        targets = torch.tensor(
            [[window[i * args.seq + j + 1] for j in range(args.seq)] for i in range(args.batch)],
            dtype=torch.long, device=device)
        loss, _ = forward(model, tokens, targets, mask)
        model_any = [value for value in params.values()]
        for value in model_any:
            value.grad = None
        loss.backward()
        lr_t = args.lr * (0.5 ** ((step - 1) // 200))
        for name, value in params.items():
            grad = value.grad if value.grad is not None else torch.zeros_like(value)
            m, v = moments[name]
            m = beta1 * m + one_minus_beta1 * grad
            v = beta2 * v + one_minus_beta2 * grad * grad
            correction1 = 1.0 - beta1 ** step
            correction2 = 1.0 - beta2 ** step
            mhat = m * c.recip(torch.full_like(m, correction1))
            vhat = v * c.recip(torch.full_like(v, correction2))
            denom = c.sqrt_fixed(vhat) + 1e-8
            updated = value.detach() - (lr_t * mhat) * c.recip(denom)
            value.data.copy_(updated)
            moments[name] = (m, v)
        losses.append(float(loss.detach().cpu()))
        if step % args.sample_every == 0 or step == args.steps:
            with torch.no_grad():
                eval_losses = []
                for index in range(10):
                    start = (index * args.seq) % max(1, len(eval_corpus) - args.seq - 1)
                    chunk = eval_corpus[start:start + args.seq + 1]
                    if len(chunk) < args.seq + 1:
                        continue
                    e_tokens = torch.tensor([[chunk[j] for j in range(args.seq)]],
                                            dtype=torch.long, device=device)
                    e_targets = torch.tensor([[chunk[j + 1] for j in range(args.seq)]],
                                             dtype=torch.long, device=device)
                    with torch.no_grad():
                        e_loss, _ = forward(model, e_tokens, e_targets, mask)
                    eval_losses.append(float(e_loss.detach().cpu()))
                if eval_losses:
                    print(json.dumps({"step": step, "eval_loss": round(sum(eval_losses) / len(eval_losses), 4)}), flush=True)
        if step % 10 == 0 or step == 1:
            avg = sum(losses[-10:]) / len(losses[-10:])
            print(json.dumps({"step": step, "loss": round(avg, 4),
                              "elapsed_s": round(time.perf_counter() - started, 1)}), flush=True)
        if step % args.sample_every == 0 or step == args.steps:
            samples.append({"step": step,
                            "text": sample(model, corpus, prompt, 60, mask).decode("utf-8", "replace")})
    print(json.dumps({"samples": samples, "final_loss": round(sum(losses[-10:]) / 10, 4),
                      "total_s": round(time.perf_counter() - started, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
