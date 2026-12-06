"""One real distributed training round across two GPUs.

Coordinator mode splits a round into units, runs half locally, launches the
other half on the second machine over SSH, then aggregates and reports
throughput and straggler behaviour.  Worker mode is the same file: it loads the
shared base checkpoint, trains its units, and writes results.

Every unit starts from the *same* base weights and a fixed data seed, so the
aggregate is a legitimate average and each unit is independently reproducible.

    python scripts/distributed_round.py run --units 8 --steps 40
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

WIDTH = 256
OUT = 64
BATCH = 64


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(WIDTH, WIDTH)
        self.fc2 = torch.nn.Linear(WIDTH, OUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


def batches(seed: int, steps: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return [
        (torch.randn(BATCH, WIDTH, generator=generator), torch.randn(BATCH, OUT, generator=generator))
        for _ in range(steps)
    ]


def train_unit(base_path: Path, unit: int, seed: int, steps: int, out_dir: Path) -> dict:
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net().to(device)
    model.load_state_dict(torch.load(base_path, map_location="cpu"))
    optimiser = torch.optim.SGD(model.parameters(), lr=0.02)
    loss_fn = torch.nn.MSELoss()

    started = time.time()
    losses = []
    for x, y in batches(seed, steps):
        x, y = x.to(device), y.to(device)
        optimiser.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimiser.step()
        losses.append(float(loss.item()))
    elapsed = time.time() - started

    payload = {
        "unit": unit,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "steps": steps,
        "tokens": steps * BATCH,
        "seconds": round(elapsed, 3),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "weights": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_dir / f"unit_{unit:02d}.pt")
    return {key: payload[key] for key in ("unit", "device", "steps", "tokens", "seconds", "loss_first", "loss_last")}


def evaluate(weights: dict, seed: int = 999) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net().to(device)
    model.load_state_dict(weights)
    loss_fn = torch.nn.MSELoss()
    total = 0.0
    count = 0
    for x, y in batches(seed, 4):
        with torch.no_grad():
            total += float(loss_fn(model(x.to(device)), y.to(device)).item())
        count += 1
    return total / count


def run(units: int, steps: int, root: Path) -> int:
    run_dir = root / "runs" / time.strftime("round-%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    base_path = run_dir / "base.pt"

    torch.manual_seed(1234)
    base_model = Net()
    torch.save(base_model.state_dict(), base_path)
    base_loss = evaluate(base_model.state_dict())
    print(f"round dir {run_dir}")
    print(f"base loss {base_loss:.6f} | {units} units x {steps} steps x {BATCH} batch\n")

    local_units = list(range(units // 2))
    remote_units = list(range(units // 2, units))

    # Launch the remote half first so both GPUs work concurrently.
    import paramiko

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect("192.0.2.10", username="REDACTED-USER", password=os.environ["YUKI_PASSWORD"], timeout=15,
                   allow_agent=False, look_for_keys=False)
    remote_root = str(root).replace("X:\\", "E:\\7320130\\")
    rel = run_dir.relative_to(root).as_posix().replace("/", "\\\\")
    remote_cmd = (
        f'cmd /c "D:\\yuki\\venv\\Scripts\\python.exe {remote_root}\\scripts\\distributed_round.py worker '
        f'--base {remote_root}\\{rel}\\base.pt --out {remote_root}\\{rel} '
        f'--units {",".join(map(str, remote_units))} --steps {steps}"'
    )
    _stdin, stdout, stderr = client.exec_command(remote_cmd, timeout=1800)
    remote_started = time.time()

    local_started = time.time()
    local_results = [
        train_unit(base_path, unit, seed=1000 + unit, steps=steps, out_dir=run_dir)
        for unit in local_units
    ]
    local_elapsed = time.time() - local_started

    remote_out = stdout.read().decode("utf-8", "replace") + stderr.read().decode("utf-8", "replace")
    remote_elapsed = time.time() - remote_started
    client.close()
    if remote_out.strip():
        print("remote worker:", remote_out.strip()[-300:])

    results = []
    for path in sorted(run_dir.glob("unit_*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        results.append({key: payload[key] for key in ("unit", "device", "steps", "tokens", "seconds",
                                                      "loss_first", "loss_last")})

    print(f"\n{'unit':>4} {'device':<28} {'steps':>6} {'tokens':>8} {'seconds':>8} {'loss':>10}")
    for item in results:
        print(f"{item['unit']:>4} {item['device']:<28} {item['steps']:>6} {item['tokens']:>8} "
              f"{item['seconds']:>8.3f} {item['loss_last']:>10.6f}")

    weights = {
        name: torch.stack([torch.load(p, map_location="cpu", weights_only=False)["weights"][name]
                           for p in sorted(run_dir.glob("unit_*.pt"))]).mean(dim=0)
        for name in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")
    }
    aggregate_loss = evaluate(weights)
    print(f"\naggregate loss {aggregate_loss:.6f} (base {base_loss:.6f})")
    print(f"local half {local_elapsed:.2f}s | remote half {remote_elapsed:.2f}s | "
          f"straggler ratio {max(local_elapsed, remote_elapsed) / min(local_elapsed, remote_elapsed):.2f}x")
    print(f"round throughput {len(results) * steps * BATCH / max(local_elapsed, remote_elapsed):.0f} tokens/s")

    summary = {
        "units": results,
        "base_loss": base_loss,
        "aggregate_loss": aggregate_loss,
        "local_seconds": round(local_elapsed, 3),
        "remote_seconds": round(remote_elapsed, 3),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def worker(base: str, out: str, units: list[int], steps: int) -> int:
    for unit in units:
        info = train_unit(Path(base), unit, seed=1000 + unit, steps=steps, out_dir=Path(out))
        print(json.dumps(info))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--units", type=int, default=8)
    run_cmd.add_argument("--steps", type=int, default=40)
    run_cmd.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    work = sub.add_parser("worker")
    work.add_argument("--base", required=True)
    work.add_argument("--out", required=True)
    work.add_argument("--units", required=True)
    work.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    if args.command == "run":
        return run(args.units, args.steps, Path(args.root))
    return worker(args.base, args.out, [int(u) for u in args.units.split(",")], args.steps)


if __name__ == "__main__":
    raise SystemExit(main())
