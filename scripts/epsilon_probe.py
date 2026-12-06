"""Measure cross-device numerical divergence (the epsilon for verification).

Runs an identical fixed-seed training loop on whatever GPU is present, dumps the
parameters, and compares two runs element-wise.

    python scripts/epsilon_probe.py run --out local.json --steps 200
    python scripts/epsilon_probe.py compare local.json remote.json
"""

from __future__ import annotations

import argparse
import json
import platform

import torch


class TinyNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(16, 32)
        self.fc2 = torch.nn.Linear(32, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


def make_data(steps: int, batch: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(20261206)
    batches = []
    for _ in range(steps):
        x = torch.randn(batch, 16, generator=generator, dtype=torch.float64)
        y = torch.randn(batch, 8, generator=generator, dtype=torch.float64)
        batches.append((x, y))
    return batches


def run(steps: int, batch: int, lr: float, out: str) -> int:
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyNet().to(device=device, dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    losses = []
    for x, y in make_data(steps, batch):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    payload = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "steps": steps,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "params": {name: tensor.detach().cpu().reshape(-1).tolist() for name, tensor in model.state_dict().items()},
    }
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    print(f"{payload['device']} | torch {payload['torch']} | loss {losses[0]:.6f} -> {losses[-1]:.6f} | {out}")
    return 0


def compare(left_path: str, right_path: str) -> int:
    left = json.load(open(left_path, encoding="utf-8"))
    right = json.load(open(right_path, encoding="utf-8"))
    print(f"A: {left['device']} sm{left['capability']} torch {left['torch']}")
    print(f"B: {right['device']} sm{right['capability']} torch {right['torch']}")
    print(f"loss A {left['loss_last']:.10f} | B {right['loss_last']:.10f} | diff {abs(left['loss_last'] - right['loss_last']):.3e}\n")

    print(f"{'tensor':<14} {'elements':>9} {'max_rel':>12} {'mean_rel':>12} {'max_abs':>12}")
    overall_max = 0.0
    overall_mean = 0.0
    total = 0
    for name in sorted(left["params"]):
        a = left["params"][name]
        b = right["params"][name]
        if len(a) != len(b):
            raise SystemExit(f"shape mismatch in {name}")
        rels = []
        abses = []
        for pa, pb in zip(a, b):
            diff = abs(pa - pb)
            scale = max(abs(pa), abs(pb), 1e-30)
            rels.append(diff / scale)
            abses.append(diff)
        max_rel = max(rels)
        mean_rel = sum(rels) / len(rels)
        overall_max = max(overall_max, max_rel)
        overall_mean += sum(rels)
        total += len(rels)
        print(f"{name:<14} {len(a):>9} {max_rel:>12.3e} {mean_rel:>12.3e} {max(abses):>12.3e}")
    print(f"\nGLOBAL max relative error {overall_max:.3e} | mean {overall_mean / total:.3e}")
    print(f"epsilon (suggested tolerance, 10x margin): {overall_max * 10:.3e}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--out", required=True)
    run_cmd.add_argument("--steps", type=int, default=200)
    run_cmd.add_argument("--batch", type=int, default=32)
    run_cmd.add_argument("--lr", type=float, default=0.05)
    cmp_cmd = sub.add_parser("compare")
    cmp_cmd.add_argument("left")
    cmp_cmd.add_argument("right")
    args = parser.parse_args()
    if args.command == "run":
        return run(args.steps, args.batch, args.lr, args.out)
    return compare(args.left, args.right)


if __name__ == "__main__":
    raise SystemExit(main())
