"""A round driven by the leased task queue instead of a hand-written list.

The coordinator no longer hands out fixed slices: it creates a queue, claims a
task (which issues a fencing token), sends it to the resident worker, trains its
own task, then completes both against the queue.  Expired leases go back to the
queue and are retried, and a late reply carrying a stale token is rejected
instead of overwriting a reassigned task.

    python scripts/queued_round.py run --units 12 --steps 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import distributed_round as dr  # noqa: E402
from yuki.taskqueue import TaskQueue, TaskQueueError  # noqa: E402


def run(units: int, steps: int, root: Path) -> int:
    import paramiko

    run_dir = root / "runs" / time.strftime("queued-%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    base_path = run_dir / "base.pt"
    torch.manual_seed(1234)
    torch.save(dr.Net().state_dict(), base_path)

    queue = TaskQueue.from_specs([(f"u{index}", steps, 1000 + index) for index in range(units)])
    remote_root = str(root).replace("X:\\", "E:\\7320130\\")
    rel = run_dir.relative_to(root).as_posix().replace("/", "\\")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect("192.0.2.10", username="REDACTED-USER", password=os.environ["YUKI_PASSWORD"], timeout=15,
                   allow_agent=False, look_for_keys=False)
    command = (
        f'cmd /c "D:\\yuki\\venv\\Scripts\\python.exe {remote_root}\\scripts\\resident_worker.py worker '
        f'--base {remote_root}\\{rel}\\base.pt --out {remote_root}\\{rel}"'
    )
    stdin, stdout, stderr = client.exec_command(command, timeout=None)
    if stdout.readline().strip() != "READY":
        raise RuntimeError(f"remote worker failed: {stderr.read()!r}")

    now = 0
    stale_rejections = 0
    started = time.time()
    while queue.pending():
        now += 1
        local_claim = queue.claim("3070", now=now, lease_seconds=300)
        remote_claim = queue.claim("5060", now=now, lease_seconds=300)
        if remote_claim is not None:
            remote_task, remote_token = remote_claim
            stdin.write(json.dumps({"unit": int(remote_task.unit_id[1:]), "steps": remote_task.steps,
                                    "seed": remote_task.seed, "token": remote_token}) + "\n")
            stdin.flush()
        if local_claim is not None:
            local_task, local_token = local_claim
            info = dr.train_unit(base_path, int(local_task.unit_id[1:]), seed=local_task.seed,
                                 steps=local_task.steps, out_dir=run_dir)
            queue.complete("3070", local_task.unit_id, local_token, info, now=now)
        if remote_claim is not None:
            reply = stdout.readline().strip()
            if not reply:
                raise RuntimeError("remote worker closed the connection")
            info = json.loads(reply)
            try:
                queue.complete("5060", remote_task.unit_id, remote_token, info, now=now)
            except TaskQueueError:
                stale_rejections += 1

    stdin.write(json.dumps({"stop": True}) + "\n")
    stdin.flush()
    stdout.readline()
    client.close()

    wall = time.time() - started
    stats = queue.stats()
    tokens = sum(task.steps for task in queue.done()) * dr.BATCH
    print(f"queue: {stats['total']} tasks, states {stats['by_state']}, attempts {stats['attempts']}")
    print(f"stale-token rejections {stale_rejections}")
    print(f"wall {wall:.2f}s | {tokens} tokens | {tokens / wall:.0f} tokens/s")
    json.dump({"queue": stats, "stale_rejections": stale_rejections,
               "wall_seconds": round(wall, 3), "tokens": tokens},
              (run_dir / "summary.json").open("w"), indent=2)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--units", type=int, default=12)
    run_cmd.add_argument("--steps", type=int, default=60)
    run_cmd.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    return run(args.units, args.steps, Path(args.root))


if __name__ == "__main__":
    raise SystemExit(main())
