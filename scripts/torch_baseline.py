"""Reference baseline: the same architecture and data with ordinary PyTorch ops.

Purpose: decide whether the canonical trainer plateaus because of a bug in its
hand-written backward, or because a 100k-parameter byte model on a 60 kB corpus simply
does not learn more.  If this baseline reaches a similar loss and produces similarly
degenerate greedy samples, the canonical implementation is behaviourally correct and the
limit is scale, not arithmetic.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("YUKI_SRC", str(ROOT / "src")))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import canonical_train  # noqa: E402


class Block(torch.nn.Module):
    def __init__(self, dim, heads, ffn):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.w_q = torch.nn.Parameter(torch.zeros(dim, dim))
        self.b_q = torch.nn.Parameter(torch.zeros(dim))
        self.w_k = torch.nn.Parameter(torch.zeros(dim, dim))
        self.b_k = torch.nn.Parameter(torch.zeros(dim))
        self.w_v = torch.nn.Parameter(torch.zeros(dim, dim))
        self.b_v = torch.nn.Parameter(torch.zeros(dim))
        self.w_o = torch.nn.Parameter(torch.zeros(dim, dim))
        self.b_o = torch.nn.Parameter(torch.zeros(dim))
        self.w1 = torch.nn.Parameter(torch.zeros(ffn, dim))
        self.b1 = torch.nn.Parameter(torch.zeros(ffn))
        self.w2 = torch.nn.Parameter(torch.zeros(dim, ffn))
        self.b2 = torch.nn.Parameter(torch.zeros(dim))
        self.g1 = torch.nn.Parameter(torch.ones(dim))
        self.be1 = torch.nn.Parameter(torch.zeros(dim))
        self.g2 = torch.nn.Parameter(torch.ones(dim))
        self.be2 = torch.nn.Parameter(torch.zeros(dim))

    def forward(self, h, mask):
        batch, seq, dim = h.shape
        normed = F.layer_norm(h, (dim,), self.g1, self.be1, 1e-5)
        q = F.linear(normed, self.w_q, self.b_q).reshape(batch, seq, self.heads, self.head_dim)
        k = F.linear(normed, self.w_k, self.b_k).reshape(batch, seq, self.heads, self.head_dim)
        v = F.linear(normed, self.w_v, self.b_v).reshape(batch, seq, self.heads, self.head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim) + mask
        probs = torch.softmax(scores, dim=-1)
        out = (probs @ v).transpose(1, 2).reshape(batch, seq, dim)
        h = h + F.linear(out, self.w_o, self.b_o)
        normed = F.layer_norm(h, (dim,), self.g2, self.be2, 1e-5)
        hidden = F.gelu(F.linear(normed, self.w1, self.b1), approximate="tanh")
        return h + F.linear(hidden, self.w2, self.b2)


class Model(torch.nn.Module):
    def __init__(self, vocab, seq, dim, heads, ffn, layers):
        super().__init__()
        self.tok = torch.nn.Parameter(torch.zeros(vocab, dim))
        self.pos = torch.nn.Parameter(torch.zeros(seq, dim))
        self.blocks = torch.nn.ModuleList([Block(dim, heads, ffn) for _ in range(layers)])
        self.g = torch.nn.Parameter(torch.ones(dim))
        self.be = torch.nn.Parameter(torch.zeros(dim))
        self.out_w = torch.nn.Parameter(torch.zeros(vocab, dim))
        self.out_b = torch.nn.Parameter(torch.zeros(vocab))

    def forward(self, tokens, mask):
        h = F.embedding(tokens, self.tok) + self.pos.unsqueeze(0)
        for block in self.blocks:
            h = block(h, mask)
        h = F.layer_norm(h, (h.shape[-1],), self.g, self.be, 1e-5)
        return F.linear(h, self.out_w, self.out_b)


def copy_weights(model, params):
    with torch.no_grad():
        model.tok.copy_(params["tok"])
        model.pos.copy_(params["pos"])
        for index, block in enumerate(model.blocks):
            source = params["blocks"][index]
            for name in ("w_q", "b_q", "w_k", "b_k", "w_v", "b_v", "w_o", "b_o",
                         "w1", "b1", "w2", "b2", "g1", "be1", "g2", "be2"):
                getattr(block, name).copy_(source[name])
        model.g.copy_(params["g"])
        model.be.copy_(params["be"])
        model.out_w.copy_(params["out_w"])
        model.out_b.copy_(params["out_b"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(ROOT / "docs" / "whitepaper-v0.7-en.md"))
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seq", type=int, default=48)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ffn", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args(argv)

    corpus = Path(args.corpus).read_bytes()
    split = max(args.seq * 2, int(len(corpus) * 0.9))
    train_corpus, eval_corpus = corpus[:split], corpus[split:]
    mask = torch.full((args.seq, args.seq), -1e9).triu(1)

    params = canonical_train.build(256, args.seq, args.dim, args.heads, args.ffn, args.layers, "cpu")
    model = Model(256, args.seq, args.dim, args.heads, args.ffn, args.layers)
    copy_weights(model, params)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)

    started = time.perf_counter()
    losses = []
    for step in range(1, args.steps + 1):
        span = args.batch * args.seq
        offset = ((step - 1) * span) % max(1, len(train_corpus) - span - 1)
        window = train_corpus[offset:offset + span + 1]
        tokens = torch.tensor(
            [[window[i * args.seq + j] for j in range(args.seq)] for i in range(args.batch)],
            dtype=torch.long)
        targets = torch.tensor(
            [[window[i * args.seq + j + 1] for j in range(args.seq)] for i in range(args.batch)],
            dtype=torch.long)
        logits = model(tokens, mask)
        loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        for group in optimizer.param_groups:
            group["lr"] = args.lr * (0.5 ** ((step - 1) // 200))
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 100 == 0:
            print(json.dumps({"step": step, "loss": round(sum(losses[-10:]) / 10, 4),
                              "elapsed_s": round(time.perf_counter() - started, 1)}), flush=True)

    model.eval()
    eval_losses = []
    with torch.no_grad():
        for index in range(10):
            start = (index * args.seq) % max(1, len(eval_corpus) - args.seq - 1)
            chunk = eval_corpus[start:start + args.seq + 1]
            if len(chunk) < args.seq + 1:
                continue
            e_tokens = torch.tensor([[chunk[j] for j in range(args.seq)]], dtype=torch.long)
            e_targets = torch.tensor([[chunk[j + 1] for j in range(args.seq)]], dtype=torch.long)
            eval_losses.append(float(F.cross_entropy(model(e_tokens, mask).reshape(-1, 256),
                                                     e_targets.reshape(-1))))

    prompt = b"The proposed "
    generated = list(prompt)
    tokens = torch.tensor([[b for b in prompt]], dtype=torch.long)
    for _ in range(60):
        window = tokens[:, -args.seq:]
        if window.shape[1] < args.seq:
            window = torch.cat([torch.zeros((1, args.seq - window.shape[1]), dtype=torch.long), window], 1)
        with torch.no_grad():
            logits = model(window, mask)
        nxt = int(logits[0, -1].argmax())
        generated.append(nxt)
        tokens = torch.cat([tokens, torch.tensor([[nxt]])], 1)

    print(json.dumps({
        "eval_loss": round(sum(eval_losses) / len(eval_losses), 4),
        "final_loss": round(sum(losses[-10:]) / 10, 4),
        "sample": bytes(generated).decode("utf-8", "replace"),
        "total_s": round(time.perf_counter() - started, 1),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
