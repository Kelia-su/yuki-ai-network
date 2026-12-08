"""One training step in canonical L1 arithmetic; prints a weight hash.

Run on different machines and compare the hash.  A matching hash means the step is
reproducible bit-for-bit, which is what makes a zero-tolerance audit possible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from yuki import canonical_ops as c  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    device = torch.device(args.device)

    batch, dim, hidden, vocab = 4, 8, 16, 6
    x = torch.arange(batch * dim, dtype=c.DTYPE, device=device).reshape(batch, dim) * (1.0 / 64.0) - 1.0
    targets = torch.tensor([0, 3, 5, 1], dtype=torch.long, device=device)
    w1 = (torch.arange(hidden * dim, dtype=c.DTYPE, device=device).reshape(hidden, dim) - 100.0) * (1.0 / 128.0)
    b1 = torch.zeros(hidden, dtype=c.DTYPE, device=device)
    w2 = (torch.arange(vocab * hidden, dtype=c.DTYPE, device=device).reshape(vocab, hidden) - 40.0) * (1.0 / 96.0)
    b2 = torch.zeros(vocab, dtype=c.DTYPE, device=device)

    h = c.mm(x, w1.transpose(0, 1)) + b1
    a = torch.where(h > 0, h, torch.zeros_like(h))
    logits = c.mm(a, w2.transpose(0, 1)) + b2
    probs = c.softmax_fixed(logits)
    picked = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    loss = c.sum_fixed(c.log_fixed(picked).unsqueeze(0), 1)[0] * (0.0 - 1.0 / batch)

    dlogits = probs.clone()
    dlogits[torch.arange(batch, device=device), targets] -= 1.0
    dlogits = dlogits * (1.0 / batch)
    da = c.mm(dlogits, w2)
    dw2 = c.mm(dlogits.transpose(0, 1), a)
    db2 = c.sum_fixed(dlogits, 0)
    dh = torch.where(h > 0, da, torch.zeros_like(da))
    dw1 = c.mm(dh.transpose(0, 1), x)
    db1 = c.sum_fixed(dh, 0)

    settings = dict(lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01)
    w1 = c.adamw_step(w1, dw1, **settings)
    b1 = c.adamw_step(b1, db1, **settings)
    w2 = c.adamw_step(w2, dw2, **settings)
    b2 = c.adamw_step(b2, db2, **settings)

    digest = hashlib.sha256()
    for name, tensor in (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2)):
        digest.update(name.encode())
        digest.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
    print(json.dumps({
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
        "loss": repr(float(loss.detach().cpu())),
        "hash": digest.hexdigest(),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
