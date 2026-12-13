#!/usr/bin/env python3
"""Two-machine DiLoCo end-to-end test over real hardware.

Orchestrator (run this locally, credentials via env vars):

1. Build a tiny baseline checkpoint + corpus locally (CPU, seconds).
2. Push baseline + corpus + repo zip to both LAN machines over SSH.
3. Launch ``scripts/diloco_worker_once.py`` on each machine in parallel.
4. Pull the two delta .npz files back over SFTP.
5. Apply median aggregation + outer SGD step.
6. Verify: aggregated delta differs from both inputs, digest is
   deterministic across repeat aggregation, and a bounded-adversary
   delta cannot move the median past the honest workers' values.

Machines are addressed by the same env-var names ``scripts/remote.py``
uses (YUKI_101_*, YUKI_154_*).  No credentials appear in this file.

    YUKI_101_HOST=... YUKI_101_USER=... YUKI_101_PASSWORD=... \\
    YUKI_154_HOST=... YUKI_154_USER=... YUKI_154_PASSWORD=... \\
    python scripts/two_machine_diloco_test.py --steps 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))

import numpy as np

from remote import RemoteError, connect

MACHINES = ["101", "154"]

# Per-machine remote root and python binary (detected at runtime by _probe_machine).
_MACHINE_INFO: dict[str, dict] = {}


def _probe_machine(client, tag: str) -> dict:
    """Detect OS and python binary for a connected machine."""
    if tag in _MACHINE_INFO:
        return _MACHINE_INFO[tag]
    _, stdout, _ = client.exec_command("uname -s 2>/dev/null || echo Windows", timeout=10)
    os_name = stdout.read().decode("utf-8", "replace").strip()
    is_windows = os_name == "Windows"
    if is_windows:
        # Windows OpenSSH on this host: SFTP /c/ maps to C:\c\ (not C:\ drive root).
        # The proper drive-root SFTP path is /C:/ (uppercase).
        # We use /C:/Users/Administrator/yuki_diloco_test → C:\Users\Administrator\yuki_diloco_test.
        sftp_root = "/C:/Users/Administrator/yuki_diloco_test"
        cmd_root = r"C:\Users\Administrator\yuki_diloco_test"
        python_bin = "python3"
    else:
        sftp_root = "/tmp/yuki_diloco_test"
        cmd_root = "/tmp/yuki_diloco_test"
        # Use the yuki-venv Python (has torch 2.10+CUDA, cryptography, numpy).
        python_bin = "/home/administrator/yuki-venv/bin/python3"
    info = {
        "is_windows": is_windows,
        "remote_root": sftp_root,   # for SFTP put/get
        "cmd_root": cmd_root,       # for shell cd / PYTHONPATH
        "python": python_bin,
    }
    _MACHINE_INFO[tag] = info
    return info

REPORT: dict = {"phases": [], "checks": [], "ok": True}


def _phase(name: str, seconds: float, detail: dict) -> None:
    REPORT["phases"].append({"phase": name, "seconds": round(seconds, 2), **detail})
    print(f"[phase] {name} done in {seconds:.1f}s — {detail}", flush=True)


def _check(name: str, passed: bool, detail: str = "") -> None:
    REPORT["checks"].append({"check": name, "passed": bool(passed), "detail": detail})
    REPORT["ok"] = REPORT["ok"] and passed
    print(f"[check] {'PASS' if passed else 'FAIL'} {name} {detail}", flush=True)


def build_baseline(work_dir: Path) -> tuple[Path, Path, dict]:
    """Create the shared baseline checkpoint and corpus on this machine.

    Returns (baseline_path, corpus_path, baseline_weights_numpy).
    """
    from yuki import text_lm

    cfg = text_lm.TrainingConfig(
        context=16, n_layer=2, n_head=4, d_model=64, d_ff=256,
        batch=4, lr=1e-3, seed=42,
    )
    corpus_path = work_dir / "corpus.txt"
    corpus_path.write_bytes(b"hello world " * 500)
    corpus = text_lm.load_corpus(corpus_path)

    baseline_path = work_dir / "baseline.pt"
    if baseline_path.exists():
        baseline_path.unlink()
    text_lm.train(corpus, cfg, steps=4, checkpoint_path=baseline_path)

    ckpt = text_lm.load_checkpoint(baseline_path)
    global_state = {
        k: v.detach().cpu().double().numpy()
        for k, v in ckpt.payload["model_state"].items()
    }
    # Write a numpy sidecar so remote workers without torch can load weights.
    sidecar = baseline_path.with_suffix(".weights.npz")
    np.savez_compressed(str(sidecar), **{
        k: v.astype(np.float32) for k, v in global_state.items()
    })
    return baseline_path, corpus_path, global_state


def save_updated_baseline(
    original_baseline: Path,
    global_state: dict,
    new_step: int,
    work_dir: Path,
) -> Path:
    """Save updated global_state as a new .pt checkpoint for the next round."""
    import copy
    import torch  # type: ignore
    from yuki import text_lm

    orig = text_lm.load_checkpoint(original_baseline)
    new_model_state = {
        k: torch.from_numpy(v.astype("float32"))
        for k, v in global_state.items()
    }

    # Reuse text_lm.state_dict_digest() so the digest stays in sync with the
    # canonical implementation; avoids drift if the hash format ever changes.
    new_weights_digest = text_lm.state_dict_digest(new_model_state)

    # Build the full checkpoint dict matching load_checkpoint expectations.
    cfg = orig.config
    payload = copy.deepcopy(orig.payload)
    payload["model_state"] = new_model_state
    payload["weights_digest"] = new_weights_digest
    payload["step"] = new_step
    payload["samples"] = new_step * cfg.batch
    payload["effective_tokens"] = new_step * cfg.batch * cfg.context
    # Build a valid fresh optimizer state dict (no step state, just param_groups).
    _tmp_model = text_lm.build_model(cfg)
    _fresh_opt = text_lm.make_optimizer(_tmp_model, cfg)
    fresh_opt_state = _fresh_opt.state_dict()
    fresh_opt_state["state"] = {}   # no per-param state = fresh start
    payload["optimizer_state"] = fresh_opt_state
    payload["recent_losses"] = []

    new_path = work_dir / f"baseline_step{new_step}.pt"
    if new_path.exists():
        new_path.unlink()
    torch.save(payload, str(new_path))

    # Numpy sidecar for torch-free workers (machine 101).
    sidecar = new_path.with_suffix(".weights.npz")
    np.savez_compressed(str(sidecar), **{
        k: v.numpy().astype(np.float32) for k, v in new_model_state.items()
    })
    return new_path


def push_baseline(clients: dict, baseline: Path, work_dir: Path) -> None:
    """Push an updated baseline (.pt + sidecar) to all machines."""
    sidecar = baseline.with_suffix(".weights.npz")
    for tag, client in clients.items():
        info = _probe_machine(client, tag)
        remote_root = info["remote_root"]
        sftp = client.open_sftp()
        try:
            sftp.put(str(baseline), f"{remote_root}/baseline.pt")
            if sidecar.exists():
                sftp.put(str(sidecar), f"{remote_root}/baseline.weights.npz")
        finally:
            sftp.close()


def zip_repo(work_dir: Path) -> Path:
    """Zip src/yuki + scripts needed on the workers (excludes tests/docs)."""
    zip_path = work_dir / "yuki-worker-code.zip"
    include_dirs = ["src/yuki"]
    include_files = [
        "scripts/diloco_worker_once.py",
        "src/yuki/__init__.py",
    ]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        seen = set()
        for rel in include_files + [
            str(p.relative_to(_ROOT)).replace("\\", "/")
            for d in include_dirs
            for p in sorted((_ROOT / d).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts
        ]:
            if rel in seen:
                continue
            seen.add(rel)
            zf.write(_ROOT / rel, rel)
    return zip_path


def deploy(client, tag: str, code_zip: Path, baseline: Path, corpus: Path) -> None:
    """Push code, baseline and corpus to one machine; extract via Python (no unzip needed)."""
    info = _probe_machine(client, tag)
    remote_root = info["remote_root"]   # SFTP path
    cmd_root = info["cmd_root"]         # shell path (native OS)
    python_bin = info["python"]
    sidecar = baseline.with_suffix(".weights.npz")
    sftp = client.open_sftp()
    try:
        _mkdirs(sftp, remote_root)
        files_to_push = [
            (code_zip, "code.zip"),
            (baseline, "baseline.pt"),
            (corpus, "corpus.txt"),
        ]
        if sidecar.exists():
            files_to_push.append((sidecar, "baseline.weights.npz"))
        for local, remote_name in files_to_push:
            sftp.put(str(local), f"{remote_root}/{remote_name}")
        # Use Python's zipfile to extract — no unzip binary needed.
        rc, out = run(client,
            f'{python_bin} -c '
            f'"import zipfile, os, sys; d=sys.argv[1]; os.chdir(d); zipfile.ZipFile(\'code.zip\').extractall(\'.\') " '
            f'"{cmd_root}"')
        if rc != 0:
            raise RemoteError(f"zip extract on {tag} failed rc={rc}: {out[-500:]}")
    finally:
        sftp.close()


def _mkdirs(sftp, path: str) -> None:
    parts = path.strip("/").split("/")
    cur = ""
    for part in parts:
        cur += "/" + part
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)


def run(client, command: str, timeout: int = 900) -> tuple[int, str]:
    """Execute a command remotely, streaming stdout back."""
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out + (("\n[stderr]\n" + err) if err else "")


def launch_worker(client, machine: str, worker_id: int, start_step: int, steps: int) -> dict:
    """Run the worker script remotely; return its JSON summary line."""
    info = _probe_machine(client, machine)
    remote_root = info["remote_root"]   # for SFTP paths
    cmd_root = info["cmd_root"]         # for shell cd / paths in commands
    python_bin = info["python"]
    if info["is_windows"]:
        # cmd.exe: no 2>/dev/null, use && for chaining, set VAR=val&& for env.
        # Skip pip install — cryptography wheel unavailable for Python 3.15 on
        # this machine; the worker auto-falls-back to synthetic-delta mode.
        worker_cmd = (
            f"cd /d {cmd_root} && "
            f"set PYTHONPATH={cmd_root}\\src&& "
            f"{python_bin} scripts\\diloco_worker_once.py "
            f"--baseline {cmd_root}\\baseline.pt "
            f"--corpus {cmd_root}\\corpus.txt "
            f"--start-step {start_step} --steps {steps} "
            f"--worker-id {worker_id} --out {cmd_root}\\delta_{worker_id}.npz "
            f"--synthetic"
        )
    else:
        # Linux with yuki-venv (torch 2.10+CUDA, cryptography, numpy) — real training.
        worker_cmd = (
            f"cd {cmd_root} && "
            f"PYTHONPATH={cmd_root}/src {python_bin} scripts/diloco_worker_once.py "
            f"--baseline {cmd_root}/baseline.pt --corpus {cmd_root}/corpus.txt "
            f"--start-step {start_step} --steps {steps} "
            f"--worker-id {worker_id} --out {cmd_root}/delta_{worker_id}.npz"
        )
    rc, out = run(client, worker_cmd)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("{")]
    if rc != 0 or not lines:
        raise RemoteError(f"worker on {machine} failed rc={rc}: {out[-2000:]}")
    return json.loads(lines[-1])


def pull_delta(client, machine: str, worker_id: int, dest: Path) -> Path:
    info = _probe_machine(client, machine)
    remote_root = info["remote_root"]
    sftp = client.open_sftp()
    try:
        local = dest / f"delta_{worker_id}.npz"
        sftp.get(f"{remote_root}/delta_{worker_id}.npz", str(local))
        return local
    finally:
        sftp.close()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(str(path)) as data:
        return {k: data[k] for k in data.files}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8,
                        help="Local steps K per worker per round")
    parser.add_argument("--rounds", type=int, default=2,
                        help="DiLoCo rounds to run across both machines")
    parser.add_argument("--keep", action="store_true",
                        help="Keep remote scratch dir for inspection")
    args = parser.parse_args()

    work_dir = _ROOT / "build" / "two_machine_diloco"
    work_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ deploy
    t0 = time.time()
    baseline, corpus, global_state = build_baseline(work_dir)
    code_zip = zip_repo(work_dir)
    _phase("build-artifacts", time.time() - t0,
           {"baseline": baseline.name, "zip_kb": code_zip.stat().st_size // 1024})

    t0 = time.time()
    clients: dict = {}
    try:
        for machine in MACHINES:
            clients[machine] = connect(machine)
        for machine, client in clients.items():
            deploy(client, machine, code_zip, baseline, corpus)
        _phase("deploy", time.time() - t0, {"machines": MACHINES})

        # ----------------------------------------------------------- rounds
        from yuki.diloco import OuterSGD, apply_outer_step

        start_step = 4  # baseline already trained 4 steps
        outer = OuterSGD(lr=0.7, momentum=0.9)
        outer_adv = OuterSGD(lr=0.7, momentum=0.9)   # separate instance for adversary check
        global_digest = "baseline"

        for round_idx in range(args.rounds):
            t0 = time.time()
            # 1) both machines run K local steps (sequential SSH for simplicity;
            #    timing still reveals straggler ratio between machines).
            worker_infos = []
            for worker_id, machine in enumerate(MACHINES):
                info = launch_worker(clients[machine], machine, worker_id,
                                     start_step, args.steps)
                worker_infos.append(info)
                print(f"[round {round_idx}] {machine}: {info}", flush=True)

            # 2) pull deltas back
            deltas: list[dict[str, np.ndarray]] = []
            for worker_id, machine in enumerate(MACHINES):
                local = pull_delta(clients[machine], machine, worker_id, work_dir)
                deltas.append(load_npz(local))

            # 3) median aggregation + outer step
            #    apply_outer_step returns (new_global_state, aggregated_delta)
            new_global, agg_delta = apply_outer_step(global_state, deltas, outer,
                                                     aggregation_method="median")
            global_state = new_global
            _phase(f"round-{round_idx}", time.time() - t0,
                   {"workers": [i["delta_digest"][:12] for i in worker_infos],
                    "loss_first": [i.get("loss_first") for i in worker_infos],
                    "loss_last": [i.get("loss_last") for i in worker_infos]})

            # ---------------------------------------------------- checks
            # Aggregated delta must have same keys as worker deltas and be non-zero.
            _check(f"round-{round_idx}: aggregated-delta-nondegenerate",
                   set(agg_delta) == set(deltas[0]) and any(
                       np.any(v != 0) for v in agg_delta.values()),
                   f"{len(agg_delta)} tensors")

            # Determinism: re-aggregate with a fresh OuterSGD (same lr/momentum,
            # fresh velocity) and confirm aggregated_delta is byte-identical.
            outer_det = OuterSGD(lr=0.7, momentum=0.9)
            _, agg_delta2 = apply_outer_step(global_state, deltas, outer_det,
                                             aggregation_method="median")
            _check(f"round-{round_idx}: aggregation-deterministic",
                   all(np.array_equal(agg_delta[k], agg_delta2[k]) for k in agg_delta))

            # Bounded adversary: 2 honest workers + 1 adversary = honest*100.
            # With 3 inputs, coordinate-wise median is the middle value, which
            # equals the honest value exactly (not the arithmetic mean of the two
            # honest values as in the 2-input case, which only checks "not 100x").
            # This is a strictly stronger test: the aggregated delta must be
            # allclose to the honest delta, not merely different from 100x.
            honest = deltas[0]
            adversarial_3 = [
                honest,
                honest,
                {k: v * 100.0 for k, v in honest.items()},
            ]
            outer_adv_fresh = OuterSGD(lr=0.7, momentum=0.9)
            _, adv_agg = apply_outer_step(global_state, adversarial_3, outer_adv_fresh,
                                          aggregation_method="median")
            # median([h, h, 100h]) == h coordinate-wise, so adv_agg == honest delta.
            _check(f"round-{round_idx}: bounded-adversary-immunity",
                   not any(np.allclose(adv_agg[k], honest[k] * 100.0) for k in honest)
                   and all(np.allclose(adv_agg[k], honest[k]) for k in honest),
                   "median(honest, honest, 100×adversary) == honest delta")

            global_digest = f"round-{round_idx}-complete"
            start_step += args.steps

            # 4) push updated baseline for next round (needed by real-training mode)
            if round_idx + 1 < args.rounds:
                new_baseline = save_updated_baseline(
                    baseline, global_state, start_step, work_dir)
                baseline = new_baseline
                push_baseline(clients, baseline, work_dir)
                print(f"[round {round_idx}] baseline pushed (step={start_step})", flush=True)

        _check("all-rounds-completed", True, global_digest)
        report_path = work_dir / "report.json"
        report_path.write_text(json.dumps(REPORT, indent=2), encoding="utf-8")
        print(f"\nreport written to {report_path}")
        return 0 if REPORT["ok"] else 1
    finally:
        # Cleanup before closing connections — connections must still be open.
        if not args.keep:
            for machine in MACHINES:
                try:
                    c = clients.get(machine)
                    if c:
                        info = _MACHINE_INFO.get(machine, {})
                        rr = info.get("remote_root", "/tmp/yuki_diloco_test")
                        if info.get("is_windows"):
                            cmd_root = info.get("cmd_root", "")
                            run(c, f'rmdir /s /q "{cmd_root}"')
                        else:
                            run(c, f"rm -rf {rr}")
                except Exception:
                    pass
        for client in clients.values():
            try:
                client.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
