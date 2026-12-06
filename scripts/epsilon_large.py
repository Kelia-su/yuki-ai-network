"""Large-shape numerical divergence probe (looks for split-K effects).

The small probe in ``epsilon_probe.py`` measured zero error on a 16-wide model.
This one uses 4096-wide matmuls, where cuBLAS may pick split-K reductions that
differ between SM generations.

Both machines share the repository directory, so results are saved as .pt files
and compared in memory — no transfer and no giant JSON.

    python scripts/epsilon_large.py run --out E:/.../large_local.pt
    python scripts/epsilon_large.py compare large_local.pt large_remote.pt
"""

from __future__ import annotations

import argparse

import torch

WIDTH = 4096
OUT = 512
BATCH = 32
STEPS = 10
LR = 0.01


class WideNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(WIDTH, WIDTH)
        self.fc2 = torch.nn.Linear(WIDTH, OUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


def run(out: str, steps: int = STEPS) -> int:
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WideNet().to(device)
    optimiser = torch.optim.SGD(model.parameters(), lr=LR)
    loss_fn = torch.nn.MSELoss()

    generator = torch.Generator(device="cpu").manual_seed(20261206)
    batches = [
        (torch.randn(BATCH, WIDTH, generator=generator), torch.randn(BATCH, OUT, generator=generator))
        for _ in range(steps)
    ]
    losses = []
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        optimiser.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimiser.step()
        losses.append(float(loss.item()))

    torch.save(
        {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [],
            "torch": torch.__version__,
            "dtype": "float32",
            "steps": steps,
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "params": {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
        },
        out,
    )
    print(f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | "
          f"loss {losses[0]:.6f} -> {losses[-1]:.6f} | saved {out}")
    return 0


def compare(left_path: str, right_path: str) -> int:
    left = torch.load(left_path, map_location="cpu", weights_only=False)
    right = torch.load(right_path, map_location="cpu", weights_only=False)
    print(f"A: {left['device']} sm{left['capability']} torch {left['torch']}")
    print(f"B: {right['device']} sm{right['capability']} torch {right['torch']}")
    print(f"loss A {left['loss_last']:.10f} | B {right['loss_last']:.10f} "
          f"| diff {abs(left['loss_last'] - right['loss_last']):.3e}\n")
    print(f"{'tensor':<12} {'elements':>10} {'max_rel':>12} {'mean_rel':>12} {'max_abs':>12} {'allclose':>9}")
    overall_max = 0.0
    total = 0
    acc = 0.0
    for name in sorted(left["params"]):
        a = left["params"][name].double().flatten()
        b = right["params"][name].double().flatten()
        diff = (a - b).abs()
        scale = torch.maximum(a.abs(), b.abs()).clamp_min(1e-30)
        rel = diff / scale
        overall_max = max(overall_max, float(rel.max()))
        acc += float(rel.sum())
        total += rel.numel()
        print(f"{name:<12} {a.numel():>10} {float(rel.max()):>12.3e} {float(rel.mean()):>12.3e} "
              f"{float(diff.max()):>12.3e} {str(bool(torch.allclose(a, b, rtol=0, atol=0))):>9}")
    print(f"\nGLOBAL max relative error {overall_max:.3e} | mean {acc / total:.3e}")
    print(f"epsilon (10x margin): {overall_max * 10:.3e}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--out", required=True)
    run_cmd.add_argument("--steps", type=int, default=STEPS)
    cmp_cmd = sub.add_parser("compare")
    cmp_cmd.add_argument("left")
    cmp_cmd.add_argument("right")
    args = parser.parse_args()
    if args.command == "run":
        return run(args.out, args.steps)
    return compare(args.left, args.right)


if __name__ == "__main__":
    raise SystemExit(main())
