"""Split-K probe: extreme aspect ratios that force different reduction strategies.

Ordinary square matmuls keep K small relative to M*N, so cuBLAS uses a single
pass and both GPUs agree to the last bit.  Tall-K shapes (K >> M*N) are where
split-K reductions appear; if the two architectures choose different splits,
the absolute difference should jump well above float32 epsilon.

    python scripts/splitk_probe.py run --out splitk_local.pt
    python scripts/splitk_probe.py compare splitk_local.pt splitk_remote.pt
"""

from __future__ import annotations

import argparse

import torch

# (name, m, k, n) — K is deliberately much larger than m*n in the first case.
SHAPES = [
    ("dot_like_k16384", 512, 16384, 512),
    ("tall_skinny_k8192", 8192, 8192, 64),
    ("batched_vec_k4096", 4096, 4096, 1),
]


def run(out: str) -> int:
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator = torch.Generator(device="cpu").manual_seed(20261206)
    results = {}
    for name, m, k, n in SHAPES:
        a = torch.randn(m, k, generator=generator)
        b = torch.randn(k, n, generator=generator)
        a, b = a.to(device), b.to(device)
        product = a @ b
        results[name] = product.detach().cpu().clone()
        del a, b, product
        torch.cuda.empty_cache()

    torch.save(
        {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [],
            "torch": torch.__version__,
            "shapes": SHAPES,
            "results": results,
        },
        out,
    )
    print(f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | saved {out}")
    return 0


def compare(left_path: str, right_path: str) -> int:
    left = torch.load(left_path, map_location="cpu", weights_only=False)
    right = torch.load(right_path, map_location="cpu", weights_only=False)
    print(f"A: {left['device']} sm{left['capability']} | B: {right['device']} sm{right['capability']}")
    print(f"torch {left['torch']} / {right['torch']}\n")
    print(f"{'shape':<20} {'elements':>10} {'max_abs':>12} {'mean_abs':>12} {'max_rel':>12} {'bitwise':>9}")
    worst = 0.0
    for name, m, k, n in SHAPES:
        a = left["results"][name].double()
        b = right["results"][name].double()
        diff = (a - b).abs()
        rel = diff / torch.maximum(a.abs(), b.abs()).clamp_min(1e-30)
        bitwise = bool(torch.equal(left["results"][name], right["results"][name]))
        worst = max(worst, float(diff.max()))
        print(f"{name:<20} {a.numel():>10} {float(diff.max()):>12.3e} {float(diff.mean()):>12.3e} "
              f"{float(rel.max()):>12.3e} {str(bitwise):>9}")
    print(f"\nworst absolute difference {worst:.3e}")
    print("float32 epsilon near 1.0 is 1.19e-07; anything much larger indicates a")
    print("different reduction order, not ordinary rounding.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--out", required=True)
    cmp_cmd = sub.add_parser("compare")
    cmp_cmd.add_argument("left")
    cmp_cmd.add_argument("right")
    args = parser.parse_args()
    if args.command == "run":
        return run(args.out)
    return compare(args.left, args.right)


if __name__ == "__main__":
    raise SystemExit(main())
