"""Experimental sparse first layer. Run as a single-process benchmark only."""
import argparse
import statistics
from unittest.mock import patch

import numpy as np

import engine
from replay import reference, verify

dense = engine.product


def indices(x):
    # The first layer receives four one-hot blocks per example.
    columns = np.argmax(x.reshape(512, 4, 256), axis=2) + 256 * np.arange(4)
    if np.count_nonzero(x) != 2048 or not (x[np.arange(512)[:, None], columns] == 1).all():
        raise ValueError("invalid one-hot input")
    return columns


def sparse(a, b, device):
    # Only specialize the two products involving the fixed one-hot input.
    # In both cases, encode(1) times its scale is exactly 1.
    if a.shape == (512, 1024) and b.shape == (1024, 128):
        codes, scale = engine.encode(b)
        total = codes[indices(a)].sum(axis=1)
    elif a.shape == (128, 512) and b.shape == (512, 1024):
        codes, scale = engine.encode(a)
        columns = indices(b)
        total = np.zeros((1024, 128), dtype=np.float64)
        for block in columns.T:
            np.add.at(total, block, codes.T)
        total = total.T
    else:
        return dense(a, b, device)
    return (total * scale).astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    ref = reference()
    timings = {"dense": [], "sparse": []}
    for i in range(args.rounds + 1):
        order = [dense, sparse] if i % 2 == 0 else [sparse, dense]
        for fn in order:
            # Keep the versioned training source byte-identical to the original.
            with patch.object(engine, "product", fn):
                record, state, meta = engine.train(args.device, ref["task"])
            verify(ref, record, state)
            key = "dense" if fn is dense else "sparse"
            print(i, key, meta["device"], meta["seconds"], "MATCH", flush=True)
            if i:
                timings[key].append(meta["seconds"])
    print("medians", {k: statistics.median(v) for k, v in timings.items()})
