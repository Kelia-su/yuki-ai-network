#!/usr/bin/env python3
"""Local probe: VPS sends a job bundle, workers fetch slices, return fits.

This is a protocol/bandwidth/anti-cheat simulation, not GPU training. The
public-dataset URL + byte range + slice SHA256 are the important part; the fit
is a deterministic least-squares toy so the probe runs on any host.
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import multiprocessing as mp
from pathlib import Path
import threading
import time
import urllib.request

import numpy as np


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_dataset(path: Path, size: int = 2 * 1024 * 1024) -> None:
    seed = b"The quick brown fox jumps over the lazy dog. " * 64
    path.write_bytes((seed * (size // len(seed) + 1))[:size])


class RangeHandler(http.server.BaseHTTPRequestHandler):
    dataset_path = ""

    def log_message(self, *_args):
        return

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/dataset.bin":
            self.send_response(404)
            self.end_headers()
            return
        raw = Path(self.dataset_path).read_bytes()
        header = self.headers.get("Range", "")
        if not header.startswith("bytes="):
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        start_text, end_text = header[6:].split("-", 1)
        start = int(start_text)
        end = len(raw) - 1 if not end_text else int(end_text)
        end = min(end, len(raw) - 1)
        body = raw[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(raw)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def fetch_range(url: str, start: int, length: int) -> bytes:
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read()
    if len(data) != length:
        raise RuntimeError(f"short range read: {len(data)} != {length}")
    return data


def fit_slice(raw: bytes, dim: int = 32) -> list[float]:
    values = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
    width = dim + 1
    rows = len(values) // width
    if rows < dim * 2:
        raise ValueError("slice is too short for the fit")
    matrix = values[: rows * width].reshape(rows, width)
    design = np.column_stack((matrix[:, :dim], np.ones(rows)))
    target = matrix[:, dim]
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    return [float(value) for value in coefficients[:dim]]


def worker(index: int, bundle: bytes, result_queue, tamper: float,
           wrong_range: bool, replay: bool) -> None:
    jobs = json.loads(bundle)["jobs"]
    job = jobs[index % len(jobs)]
    start = int(job["byte_start"])
    length = int(job["byte_length"])
    if wrong_range:
        start = start + 1
    raw = fetch_range(job["source_url"], start, length)
    observed = sha256(raw)
    coefficients = fit_slice(raw, int(job["config"]["dim"]))
    if tamper:
        coefficients = [value + tamper for value in coefficients]
    result = {
        "worker": index,
        "job_id": jobs[0]["job_id"] if replay else job["job_id"],
        "slice_sha256": observed,
        "device": "cpu",
        "coefficients": coefficients,
    }
    result_queue.put(result)


def make_jobs(dataset: bytes, url: str, jobs: int, replicas: int,
              length: int, dim: int) -> list[dict]:
    result = []
    step = max(1, (len(dataset) - length) // max(1, jobs))
    for index in range(jobs):
        start = index * step
        piece = dataset[start:start + length]
        result.append({
            "job_id": sha256(f"{index}:{start}:{length}:{dim}".encode()),
            "dataset_id": "local-probe",
            "source_url": url,
            "byte_start": start,
            "byte_length": length,
            "slice_sha256": sha256(piece),
            "replicas": replicas,
            "config": {"dim": dim, "tolerance": 1e-6},
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--length", type=int, default=65536)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--tamper-worker", type=int, default=-1)
    parser.add_argument("--tamper-epsilon", type=float, default=1e-3)
    parser.add_argument("--wrong-range-worker", type=int, default=-1)
    parser.add_argument("--replay-worker", type=int, default=-1)
    parser.add_argument("--dataset", default=str(
        Path("E:/Yuki-Unattended-20261211/job-bundle-dataset.bin")))
    args = parser.parse_args()
    total_workers = args.jobs * args.replicas

    dataset_path = Path(args.dataset)
    build_dataset(dataset_path)
    dataset = dataset_path.read_bytes()

    RangeHandler.dataset_path = str(dataset_path)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/dataset.bin"
    try:
        jobs = make_jobs(dataset, url, args.jobs, args.replicas,
                         args.length, args.dim)
        bundle = json.dumps({"bundle_id": sha256(b"probe"),
                             "jobs": jobs}).encode()
        context = mp.get_context("spawn")
        queue = context.Queue()
        processes = []
        started = time.perf_counter()
        for index in range(total_workers):
            process = context.Process(
                target=worker,
                args=(index, bundle, queue,
                      args.tamper_epsilon if index == args.tamper_worker else 0.0,
                      index == args.wrong_range_worker,
                      index == args.replay_worker))
            process.start()
            processes.append(process)
        results = [queue.get(timeout=60) for _ in range(total_workers)]
        for process in processes:
            process.join(timeout=10)
        elapsed = time.perf_counter() - started
    finally:
        server.shutdown()
        server.server_close()

    result_bytes = sum(len(json.dumps(item).encode()) for item in results)
    expected = {job["job_id"]: job for job in jobs}
    groups: dict[str, list[dict]] = {}
    violations = []
    for item in results:
        job = expected.get(item["job_id"])
        if job is None:
            violations.append({"worker": item["worker"], "reason": "replayed/unknown job_id"})
            continue
        if item["slice_sha256"] != job["slice_sha256"]:
            violations.append({"worker": item["worker"], "reason": "slice hash mismatch"})
            continue
        groups.setdefault(item["job_id"], []).append(item)

    comparisons = []
    for job_id, items in sorted(groups.items()):
        coefficients = np.asarray([item["coefficients"] for item in items])
        max_abs = float(np.max(np.abs(coefficients[0] - coefficients[1:]))) if len(items) > 1 else 0.0
        comparisons.append({"job_id": job_id, "replicas": len(items),
                            "max_pairwise_abs": max_abs,
                            "agree": max_abs <= 1e-6})
        if max_abs > 1e-6:
            violations.append({"job_id": job_id, "reason": "fit mismatch",
                               "max_abs": max_abs})

    dataset_fetched = sum(job["byte_length"] for job in jobs) * args.replicas
    report = {
        "workers": total_workers,
        "jobs": args.jobs,
        "replicas_per_job": args.replicas,
        "vps_to_workers_bundle_bytes": len(bundle) * total_workers,
        "worker_to_vps_result_bytes": result_bytes,
        "worker_dataset_fetch_bytes": dataset_fetched,
        "vps_egress_saving_ratio": round(dataset_fetched / max(1, len(bundle) * total_workers), 2),
        "elapsed_seconds": round(elapsed, 3),
        "comparisons": comparisons,
        "violations": violations,
        "anti_cheat_ok": not violations,
    }
    print(json.dumps(report, indent=2))
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
