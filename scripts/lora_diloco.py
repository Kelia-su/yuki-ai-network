"""LoRA + low-frequency synchronisation (DiLoCo-style) across two GPU machines.

Preparation for the "large model" path: the base network is frozen and only
rank-8 adapters are trained locally for K steps; every K steps the adapters are
averaged across nodes and everything continues from the average.  What travels
between machines is the adapter, not the model - that is the whole point.

This is *FedAvg on adapters*, not full DiLoCo (no outer momentum yet).  It is
the smallest honest experiment that answers: how much data moves, and does the
averaged adapter still improve?

    python scripts/lora_diloco.py run --rounds 3 --steps 40
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

WIDTH, HIDDEN, OUT = 512, 512, 128
BATCH, RANK = 64, 8
LR, OUTER_LR, MOMENTUM = 0.5, 1.0, 0.9


class Base(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(WIDTH, HIDDEN)
        self.fc2 = torch.nn.Linear(HIDDEN, OUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


class LoRALinear(torch.nn.Module):
    def __init__(self, frozen: torch.nn.Linear, rank: int) -> None:
        super().__init__()
        self.frozen = frozen
        for parameter in self.frozen.parameters():
            parameter.requires_grad_(False)
        self.a = torch.nn.Parameter(torch.zeros(rank, frozen.in_features))
        self.b = torch.nn.Parameter(torch.zeros(frozen.out_features, rank))
        torch.nn.init.normal_(self.a, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.frozen(x) + (x @ self.a.T) @ self.b.T


class Adapted(torch.nn.Module):
    def __init__(self, base_state: dict) -> None:
        super().__init__()
        base = Base()
        base.load_state_dict(base_state)
        self.fc1 = LoRALinear(base.fc1, RANK)
        self.fc2 = LoRALinear(base.fc2, RANK)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))

    def adapter_state(self) -> dict:
        return {
            name: parameter.detach().cpu()
            for name, parameter in self.named_parameters()
            if parameter.requires_grad and (name.endswith(".a") or name.endswith(".b"))
        }

    def load_adapter(self, state: dict) -> None:
        own = {name: p for name, p in self.named_parameters() if p.requires_grad}
        for name, tensor in state.items():
            if name not in own:
                raise KeyError(f"not an adapter parameter: {name}")
            own[name].data.copy_(tensor.to(own[name].device))


def data(seed: int, steps: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return [
        (torch.randn(BATCH, WIDTH, generator=generator), torch.randn(BATCH, OUT, generator=generator))
        for _ in range(steps)
    ]


def train_local(base_state: dict, adapter_state: dict, seed: int, steps: int) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Adapted(base_state).to(device)
    model.load_adapter(adapter_state)
    optimiser = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=LR)
    loss_fn = torch.nn.MSELoss()
    started = time.time()
    losses = []
    for x, y in data(seed, steps):
        x, y = x.to(device), y.to(device)
        optimiser.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimiser.step()
        losses.append(float(loss.item()))
    return {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seconds": round(time.time() - started, 3),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "adapter": {name: tensor.cpu() for name, tensor in model.adapter_state().items()},
    }


def evaluate(base_state: dict, adapter_state: dict) -> float:
    model = Adapted(base_state)
    model.load_adapter(adapter_state)
    loss_fn = torch.nn.MSELoss()
    total, count = 0.0, 0
    for x, y in data(777, 4):
        with torch.no_grad():
            total += float(loss_fn(model(x), y).item())
        count += 1
    return total / count


def run(rounds: int, steps: int, root: Path) -> int:
    run_dir = root / "runs" / time.strftime("lora-%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    base = Base()
    base_state = {name: tensor.cpu() for name, tensor in base.state_dict().items()}
    torch.save(base_state, run_dir / "base.pt")

    # Standard LoRA initialisation: A random, B zero. Starting both at zero makes
    # every gradient identically zero, so the adapter would never move.
    adapter = {name: tensor.clone() for name, tensor in Adapted(base_state).adapter_state().items()}
    momentum: dict = {}
    merged_losses: list[float] = []
    adapter_bytes = sum(t.numel() * t.element_size() for t in adapter.values())
    full_bytes = sum(t.numel() * t.element_size() for t in base_state.values())
    print(f"round dir {run_dir}")
    print(f"base {full_bytes / 1024:.0f} KiB | adapter {adapter_bytes / 1024:.1f} KiB | "
          f"ratio 1:{full_bytes / adapter_bytes:.0f}\n")

    import paramiko

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect("192.0.2.10", username="REDACTED-USER", password=os.environ["YUKI_PASSWORD"], timeout=15,
                   allow_agent=False, look_for_keys=False)
    remote_root = str(root).replace("X:\\", "E:\\7320130\\")
    rel = run_dir.relative_to(root).as_posix().replace("/", "\\")

    for round_index in range(1, rounds + 1):
        torch.save(adapter, run_dir / f"adapter_in_{round_index}.pt")
        remote_cmd = (
            f'cmd /c "D:\\yuki\\venv\\Scripts\\python.exe {remote_root}\\scripts\\lora_diloco.py worker '
            f'--base {remote_root}\\{rel}\\base.pt --adapter {remote_root}\\{rel}\\adapter_in_{round_index}.pt '
            f'--out {remote_root}\\{rel}\\adapter_out_remote_{round_index}.pt '
            f'--seed {2000 + round_index} --steps {steps}"'
        )
        remote_started = time.time()
        _stdin, stdout, stderr = client.exec_command(remote_cmd, timeout=1800)

        local_result = train_local(base_state, adapter, seed=1000 + round_index, steps=steps)
        remote_out = stdout.read().decode("utf-8", "replace") + stderr.read().decode("utf-8", "replace")
        remote_seconds = round(time.time() - remote_started, 3)
        if not remote_out.strip():
            raise RuntimeError(f"remote worker produced no output: {remote_out[-300:]!r}")
        remote_result = json.loads(remote_out.strip().splitlines()[-1])

        remote_adapter = torch.load(run_dir / f"adapter_out_remote_{round_index}.pt", map_location="cpu", weights_only=False)
        # DiLoCo outer step: pseudo-gradient = sync point - trained point, averaged.
        pseudo = {
            name: ((adapter[name] - local_result["adapter"][name])
                   + (adapter[name] - remote_adapter[name])) / 2
            for name in adapter
        }
        momentum = {
            name: MOMENTUM * momentum.get(name, torch.zeros_like(pseudo[name])) + pseudo[name]
            for name in pseudo
        }
        merged = {name: adapter[name] - OUTER_LR * momentum[name] for name in adapter}
        norm = sum(float(v.norm()) for v in merged.values())
        if not norm > 0:
            raise RuntimeError("adapter did not change: LoRA parameters are dead (check init and requires_grad)")
        loss = evaluate(base_state, merged)
        torch.save(merged, run_dir / f"adapter_merged_{round_index}.pt")
        merged_losses.append(loss)
        print(f"round {round_index}: "
              f"local {local_result['seconds']:.2f}s loss {local_result['loss_first']:.4f}->{local_result['loss_last']:.4f} | "
              f"remote {remote_seconds:.2f}s loss {remote_result['loss_first']:.4f}->{remote_result['loss_last']:.4f} | "
              f"merged eval {loss:.9f} adapter_norm {sum(float(v.norm()) for v in merged.values()):.3e}")
        adapter = merged

    total_bytes = adapter_bytes * 2 * 2 * rounds  # down + up, two nodes
    print(f"\ncommunication for {rounds} rounds: {total_bytes / 1024:.0f} KiB "
          f"(equivalent full-model sync would be {full_bytes * 2 * 2 * rounds / 1024 / 1024:.1f} MiB)")
    monotonic = all(b <= a for a, b in zip(merged_losses, merged_losses[1:]))
    print(f"merged eval monotonic decreasing: {monotonic} | losses {[round(x, 9) for x in merged_losses]}")
    json.dump({"rounds": rounds, "steps": steps, "merged_losses": merged_losses, "monotonic": monotonic, "adapter_bytes": adapter_bytes,
               "full_bytes": full_bytes, "total_bytes": total_bytes},
              (run_dir / "summary.json").open("w"), indent=2)
    client.close()
    return 0


def worker(base: str, adapter: str, out: str, seed: int, steps: int) -> int:
    base_state = torch.load(base, map_location="cpu")
    adapter_state = torch.load(adapter, map_location="cpu")
    result = train_local(base_state, adapter_state, seed, steps)
    torch.save(result["adapter"], out)
    print(json.dumps({"device": result["device"], "seconds": result["seconds"],
                      "loss_first": result["loss_first"], "loss_last": result["loss_last"]}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--rounds", type=int, default=3)
    run_cmd.add_argument("--steps", type=int, default=40)
    run_cmd.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    work = sub.add_parser("worker")
    work.add_argument("--base", required=True)
    work.add_argument("--adapter", required=True)
    work.add_argument("--out", required=True)
    work.add_argument("--seed", type=int, required=True)
    work.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    if args.command == "run":
        return run(args.rounds, args.steps, Path(args.root))
    return worker(args.base, args.adapter, args.out, args.seed, args.steps)


if __name__ == "__main__":
    raise SystemExit(main())
