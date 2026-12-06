"""Two-way pull protocol: the worker asks for work instead of being given it.

Protocol (one JSON object per line):

    worker      -> {"claim": true, "worker": "5060"}
    coordinator -> {"task": {"unit_id": "u3", "steps": 60, "seed": 1003}, "token": 7}
    worker      -> {"unit": "u3", "token": 7, "seconds": 0.21, "loss_last": 1.07}
    coordinator -> {"ack": true}
    ...
    coordinator -> {"done": true}          when the queue is empty

The token is the queue's fencing token.  If a lease expired and the task was
reassigned, the late result is answered with {"ack": false} and has no effect.

The coordinator trains its own tasks in the gap between assigning a task and
reading the worker's result, so both GPUs stay busy without threads.

    python scripts/pull_round.py run --units 12 --steps 60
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


def worker(base: str, out: str) -> int:
    base_path, out_dir = Path(base), Path(out)
    print("READY", flush=True)
    while True:
        print(json.dumps({"claim": True, "worker": "5060"}), flush=True)
        line = sys.stdin.readline()
        if not line:
            break
        message = json.loads(line)
        if message.get("done"):
            break
        task = message["task"]
        token = message["token"]
        info = dr.train_unit(
            base_path,
            int(task["unit_id"][1:]),
            seed=int(task["seed"]),
            steps=int(task["steps"]),
            out_dir=out_dir,
        )
        print(json.dumps({"unit": task["unit_id"], "token": token,
                          "seconds": info["seconds"], "loss_last": info["loss_last"]}), flush=True)
        sys.stdin.readline()  # ack
    return 0


def run(units: int, steps: int, root: Path) -> int:
    import paramiko

    run_dir = root / "runs" / time.strftime("pull-%Y%m%d-%H%M%S")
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
        f'cmd /c "D:\\yuki\\venv\\Scripts\\python.exe {remote_root}\\scripts\\pull_round.py worker '
        f'--base {remote_root}\\{rel}\\base.pt --out {remote_root}\\{rel}"'
    )
    stdin, stdout, stderr = client.exec_command(command, timeout=None)
    if stdout.readline().strip() != "READY":
        raise RuntimeError(f"remote worker failed: {stderr.read()!r}")

    now = 0
    stale = 0
    served_remote = 0
    started = time.time()
    while True:
        now += 1
        claim = json.loads(stdout.readline().strip() or "{}")
        if not claim.get("claim"):
            raise RuntimeError(f"protocol violation: {claim}")

        remote_claim = queue.claim("5060", now=now, lease_seconds=300)
        if remote_claim is None:
            stdin.write(json.dumps({"done": True}) + "\n")
            stdin.flush()
            break
        remote_task, remote_token = remote_claim
        stdin.write(json.dumps({"task": {"unit_id": remote_task.unit_id, "steps": remote_task.steps,
                                         "seed": remote_task.seed}, "token": remote_token}) + "\n")
        stdin.flush()
        served_remote += 1

        # Local node works while the remote GPU is busy.
        local_claim = queue.claim("3070", now=now, lease_seconds=300)
        if local_claim is not None:
            local_task, local_token = local_claim
            info = dr.train_unit(base_path, int(local_task.unit_id[1:]), seed=local_task.seed,
                                 steps=local_task.steps, out_dir=run_dir)
            queue.complete("3070", local_task.unit_id, local_token, info, now=now)

        result = json.loads(stdout.readline().strip())
        try:
            queue.complete("5060", result["unit"], result["token"], result, now=now)
            ack = True
        except TaskQueueError:
            ack = False
            stale += 1
        stdin.write(json.dumps({"ack": ack}) + "\n")
        stdin.flush()

    client.close()
    wall = time.time() - started
    stats = queue.stats()
    tokens = sum(task.steps for task in queue.done()) * dr.BATCH
    print(f"queue {stats['total']} tasks, states {stats['by_state']}, attempts {stats['attempts']}")
    print(f"remote tasks served {served_remote} | stale acks {stale}")
    print(f"wall {wall:.2f}s | {tokens} tokens | {tokens / wall:.0f} tokens/s")
    json.dump({"queue": stats, "stale": stale, "served_remote": served_remote,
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
    work = sub.add_parser("worker")
    work.add_argument("--base", required=True)
    work.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "run":
        return run(args.units, args.steps, Path(args.root))
    return worker(args.base, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
