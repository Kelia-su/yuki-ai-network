"""Resident worker with a line protocol, warm-up and a configurable model size.

The remote worker is started once and then receives units as JSON lines.  Two
warm-up units are discarded per side so CUDA context / cuBLAS handle creation
does not pollute the latency statistics.  Width and batch are configurable so
the same harness can be run at a size where compute, not kernel launch,
dominates.

    python scripts/resident_worker.py run --units 16 --steps 100 --width 1024 --batch 128
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distributed_round as dr  # noqa: E402

WARMUP_UNITS = 2


def worker(base: str, out: str, width: int, batch: int) -> int:
    dr.WIDTH, dr.BATCH = width, batch
    base_path = Path(base)
    out_dir = Path(out)
    print("READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        command = json.loads(line)
        if command.get("stop"):
            break
        unit = int(command["unit"])
        info = dr.train_unit(
            base_path,
            unit,
            seed=int(command.get("seed", 1000 + unit)),
            steps=int(command.get("steps", 60)),
            out_dir=out_dir,
        )
        print(json.dumps({key: info[key] for key in ("unit", "device", "seconds", "loss_last")}), flush=True)
    return 0


def stats(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "p50": round(statistics.median(ordered), 4),
        "p95": round(ordered[max(0, int(len(ordered) * 0.95) - 1)], 4),
        "max": round(ordered[-1], 4),
        "mean": round(statistics.fmean(ordered), 4),
    }


def run(units: int, steps: int, width: int, batch: int, root: Path) -> int:
    import paramiko

    dr.WIDTH, dr.BATCH = width, batch
    run_dir = root / "runs" / time.strftime("resident-%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    base_path = run_dir / "base.pt"
    torch.manual_seed(1234)
    torch.save(dr.Net().state_dict(), base_path)

    remote_root = str(root).replace("X:\\", "E:\\7320130\\")
    rel = run_dir.relative_to(root).as_posix().replace("/", "\\")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect("192.0.2.10", username="REDACTED-USER", password=os.environ["YUKI_PASSWORD"], timeout=15,
                   allow_agent=False, look_for_keys=False)
    started = time.time()
    command = (
        f'cmd /c "D:\\yuki\\venv\\Scripts\\python.exe {remote_root}\\scripts\\resident_worker.py worker '
        f'--base {remote_root}\\{rel}\\base.pt --out {remote_root}\\{rel} '
        f'--width {width} --batch {batch}"'
    )
    stdin, stdout, stderr = client.exec_command(command, timeout=None)
    ready = stdout.readline().strip()
    if ready != "READY":
        raise RuntimeError(f"remote worker failed to start: {ready!r} {stderr.read()!r}")
    boot_seconds = time.time() - started
    print(f"remote worker ready in {boot_seconds:.2f}s | model {width} wide, batch {batch}")
    print(f"warming up {WARMUP_UNITS} units per side (discarded)\n")

    for index in range(WARMUP_UNITS):
        stdin.write(json.dumps({"unit": 900 + index, "steps": steps, "seed": 1}) + "\n")
        stdin.flush()
        dr.train_unit(base_path, 800 + index, seed=1, steps=steps, out_dir=run_dir)
        stdout.readline()

    half = units // 2
    local_times: list[float] = []
    remote_times: list[float] = []
    loop_started = time.time()
    for index in range(half):
        remote_unit = index + half
        stdin.write(json.dumps({"unit": remote_unit, "steps": steps, "seed": 1000 + remote_unit}) + "\n")
        stdin.flush()

        local = dr.train_unit(base_path, index, seed=1000 + index, steps=steps, out_dir=run_dir)
        local_times.append(local["seconds"])

        reply = stdout.readline().strip()
        if not reply:
            raise RuntimeError("remote worker closed the connection")
        remote_times.append(json.loads(reply)["seconds"])
    wall = time.time() - loop_started
    stdin.write(json.dumps({"stop": True}) + "\n")
    stdin.flush()
    stdout.readline()
    client.close()

    local_stats = stats(local_times)
    remote_stats = stats(remote_times)
    print(f"{'':<10} {'n':>3} {'p50':>8} {'p95':>8} {'max':>8} {'mean':>8}")
    for label, item in (("3070", local_stats), ("5060", remote_stats)):
        print(f"{label:<10} {item['n']:>3} {item['p50']:>8.3f} {item['p95']:>8.3f} "
              f"{item['max']:>8.3f} {item['mean']:>8.3f}")
    tokens = units * steps * batch
    print(f"\nunits {units} x {steps} steps x {batch} batch = {tokens} tokens")
    print(f"steady-state wall {wall:.2f}s | throughput {tokens / wall:.0f} tokens/s")
    ratio = max(local_stats["p50"], remote_stats["p50"]) / min(local_stats["p50"], remote_stats["p50"])
    print(f"slowest/fastest p50 ratio {ratio:.2f}x")
    print(f"max/p50: 3070 {local_stats['max'] / local_stats['p50']:.2f}x | "
          f"5060 {remote_stats['max'] / remote_stats['p50']:.2f}x")

    json.dump({"units": units, "steps": steps, "width": width, "batch": batch,
               "boot_seconds": round(boot_seconds, 3), "wall_seconds": round(wall, 3),
               "local": local_stats, "remote": remote_stats,
               "throughput_tokens_per_s": round(tokens / wall, 1), "p50_ratio": round(ratio, 2)},
              (run_dir / "summary.json").open("w"), indent=2)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--units", type=int, default=16)
    run_cmd.add_argument("--steps", type=int, default=60)
    run_cmd.add_argument("--width", type=int, default=256)
    run_cmd.add_argument("--batch", type=int, default=64)
    run_cmd.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    work = sub.add_parser("worker")
    work.add_argument("--base", required=True)
    work.add_argument("--out", required=True)
    work.add_argument("--width", type=int, default=256)
    work.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if args.command == "run":
        return run(args.units, args.steps, args.width, args.batch, Path(args.root))
    return worker(args.base, args.out, args.width, args.batch)


if __name__ == "__main__":
    raise SystemExit(main())
