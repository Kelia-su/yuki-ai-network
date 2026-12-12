#!/usr/bin/env python3
"""End-to-end probe: job bundle + public Range fetch + real TextWork training.

VPS builds a bundle containing only slice locators, assignment parameters, and
baseline digests. Workers fetch the slice through yuki.datafetch, run the real
fixed segment with text_work.run_worker_segment, and return evidence. The VPS
compares evidence and measures bundle/result bytes.

The dataset is public Tiny Shakespeare; this is still a controlled testnet probe.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time

from yuki import canonical, text_lm, text_work
from yuki.crypto.hybrid import HybridKeyPair
from yuki.fileio import atomic_replace
from yuki.job_bundle import sign_bundle, verify_bundle
from yuki.datafetch import SliceRef, fetch_slice

DATASET_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt")
ALLOW_HOSTS = ("raw.githubusercontent.com",)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write *data* to *path* atomically (temp file + fsync + os.replace).

    A crash, full disk or interrupted copy must never leave a truncated
    ``.bin`` in either the index cache or the worker cache: a short file with
    the right hash-derived name would poison a later cache hit and be served as
    if it were the verified slice.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def stage_worker_slice(job: dict, cache: Path) -> Path:
    """Copy an offline-indexed slice into the worker cache atomically."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{job['slice_sha256']}.bin"
    if not target.exists():
        atomic_write_bytes(target, Path(job["slice_path"]).read_bytes())
    return target


def fetch_probe(url: str, start: int, length: int, cache: Path) -> bytes:
    """Fetch without knowing the slice hash yet (VPS indexing step)."""
    import urllib.request
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{start + length - 1}",
                      "Accept-Encoding": "identity"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last = None
    for attempt in range(4):
        try:
            with opener.open(request, timeout=90) as response:
                data = response.read()
            if len(data) != length:
                raise RuntimeError(f"short probe read: {len(data)} != {length}")
            return data
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < 3:
                time.sleep(1 + attempt)
    raise RuntimeError(f"probe range fetch failed: {last}")


def bundle_config(cfg: dict) -> dict:
    return {key: (canonical.decimal_text(value) if isinstance(value, float)
                  else value) for key, value in cfg.items()}


def config_from_job(job: dict) -> dict:
    cfg = dict(job["config"])
    for key in ("lr", "weight_decay"):
        if key in cfg:
            cfg[key] = float(cfg[key])
    return cfg


def build_job(index: int, start: int, length: int, cache: Path,
              cfg_dict: dict, config_digest: str,
              offline_slice: Path | None = None) -> dict:
    if offline_slice is not None:
        raw = offline_slice.read_bytes()
        start, length = 0, len(raw)
    else:
        # Align to a newline so load_corpus gets valid UTF-8.
        head = fetch_probe(DATASET_URL, start, 4096, cache)
        newline = head.find(b"\n")
        if newline >= 0:
            start += newline + 1
        raw = fetch_probe(DATASET_URL, start, length, cache)
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        # Fall back to the nearest safe prefix.
        raw = raw.decode("utf-8", errors="ignore").encode("utf-8")
    slice_path = cache / f"{sha256(raw)}.bin"
    atomic_write_bytes(slice_path, raw)
    return {
        "job_id": sha256(f"tiny-{index}-{start}-{length}-{config_digest}".encode()),
        "source_url": DATASET_URL,
        "byte_start": start,
        "byte_length": len(raw),
        "slice_sha256": sha256(raw),
        "slice_path": str(slice_path),
        "config": bundle_config(cfg_dict),
    }


def build_baseline(job: dict, cache: Path, baseline_steps: int) -> dict:
    cfg = text_lm.TrainingConfig(**config_from_job(job))
    corpus = text_lm.load_corpus(job["slice_path"], expected_sha256=job["slice_sha256"])
    baseline = cache / f"baseline-{job['job_id'][:16]}.pt"
    if not baseline.exists():
        text_lm.train(corpus, cfg, steps=baseline_steps,
                      checkpoint_path=baseline, device="cpu")
    loaded = text_lm.load_checkpoint(baseline)
    return {
        "baseline_path": str(baseline),
        "baseline_file_sha256": text_lm.checkpoint_sha256(baseline),
        "baseline_weights_digest": loaded.payload["weights_digest"],
    }


def worker(index: int, envelope: bytes, expected_signer: str, cache_dir: str,
           out_dir: str, tamper: bool, device: str, result_queue,
           expected_chain_id: int | None = None,
           expected_network: str | None = None) -> None:
    try:
        signed = json.loads(envelope.decode("utf-8"))
        # H3 fix: enforce chain_id/network binding so a bundle signed for
        # chain A cannot be accepted by a worker running on chain B.
        jobs = verify_bundle(
            signed,
            expected_signer_hex=expected_signer,
            expected_chain_id=expected_chain_id,
            expected_network=expected_network,
        )["jobs"]
        job = jobs[index % len(jobs)]
        baseline = job["baseline"]
        cfg = text_lm.TrainingConfig(**config_from_job(job))
        cache_path = Path(cache_dir) / f"{job['slice_sha256']}.bin"
        cache_hit = cache_path.is_file()
        slice_path = fetch_slice(
            SliceRef(job["source_url"], job["byte_start"],
                     job["byte_length"], job["slice_sha256"]),
            allow_hosts=ALLOW_HOSTS, cache_dir=Path(cache_dir))
        assignment = text_work.TextWorkAssignment(
            task_id=job["job_id"][:32],
            account=hashlib.sha256(b"probe-account").digest(),
            config=cfg,
            corpus_sha256=job["slice_sha256"],
            baseline_file_sha256=baseline["baseline_file_sha256"],
            baseline_weights_digest=baseline["baseline_weights_digest"],
            start_step=job["baseline_steps"],
            end_step=job["baseline_steps"] + job["steps"],
            device=device,
        )
        work_dir = Path(out_dir) / f"work-{index}-{job['job_id'][:12]}"
        started = time.perf_counter()
        result = text_work.run_worker_segment(
            assignment, baseline_path=baseline["baseline_path"],
            corpus_path=str(slice_path), work_dir=work_dir)
        elapsed = time.perf_counter() - started
        evidence = Path(result.evidence_path).read_bytes()
        if tamper:
            _, delta = text_work.parse_evidence(evidence)
            name = sorted(delta)[0]
            delta[name] = delta[name].copy()
            delta[name].flat[0] += 0.01
            evidence = text_work.encode_evidence(
                assignment, delta=delta,
                result_checkpoint_sha256=result.checkpoint_sha256,
                losses=list(result.losses))
        result_queue.put({
            "worker": index,
            "job_id": job["job_id"],
            "cache_hit": cache_hit,
            "slice_sha256": job["slice_sha256"],
            "assignment_digest": result.assignment_digest,
            "evidence_digest": result.evidence_digest,
            "delta_digest": result.delta_digest,
            "checkpoint_sha256": result.checkpoint_sha256,
            "evidence_b64": base64.b64encode(evidence).decode("ascii"),
            "seconds": round(elapsed, 3),
        })
    except Exception as exc:  # noqa: BLE001
        result_queue.put({"worker": index, "job_id": job["job_id"],
                          "error": f"{type(exc).__name__}: {exc}"})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--replicas", type=int, default=2,
                        help="workers per job (alias: --workers)")
    parser.add_argument("--workers", type=int, default=None,
                        help="alias for --replicas; explicit worker count")
    parser.add_argument("--length", type=int, default=131072)
    parser.add_argument("--baseline-steps", type=int, default=2)
    parser.add_argument("--cache", default=r"E:\Yuki-Unattended-20261211\job-train-worker-cache")
    parser.add_argument("--index-cache", default=r"E:\Yuki-Unattended-20261211\job-train-index-cache")
    parser.add_argument("--out", default=r"E:\Yuki-Unattended-20261211\job-train-out")
    parser.add_argument("--tamper-worker", type=int, default=-1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--offline-slice", default=None,
                        help="local slice file; skip all parent network fetches")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if args.workers is not None:
        if args.workers < 1:
            parser.error("--workers must be >= 1")
        args.replicas = args.workers
    if args.replicas < 1:
        parser.error("--replicas must be >= 1")
    cache = Path(args.cache)
    index_cache = Path(args.index_cache)
    out = Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    index_cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "context": args.context, "n_layer": args.layers, "n_head": args.heads,
        "d_model": args.d_model, "d_ff": args.d_ff, "batch": args.batch,
        "eval_batch": args.batch, "lr": args.lr,
        "weight_decay": 0.0, "seed": 20261212, "precision": "float32",
    }
    jobs = []
    for index in range(args.jobs):
        start = index * (args.length + 65536)
        config_digest = text_lm.TrainingConfig(**cfg).digest()
        offline = Path(args.offline_slice) if args.offline_slice else None
        job = build_job(index, start, args.length, index_cache, cfg,
                        config_digest, offline_slice=offline)
        if args.offline_slice:
            # Worker cache entry for the already-local slice; atomic so a
            # crashed run cannot leave a truncated file under a valid hash name.
            stage_worker_slice(job, cache)
        job["baseline"] = build_baseline(job, index_cache, args.baseline_steps)
        job["steps"] = args.steps
        job["baseline_steps"] = args.baseline_steps
        jobs.append(job)
    key = HybridKeyPair.generate()
    # Probe uses a fixed chain/network so the worker's verify_bundle call can
    # enforce them (H3 fix: without these the bundle has no binding and a bundle
    # from a different chain would pass signature verification unchecked).
    PROBE_CHAIN_ID = 0
    PROBE_NETWORK = "yuki-probe"
    bundle = {"bundle_id": sha256(b"train-probe"), "jobs": jobs,
              "expires_height": 999999}
    envelope = sign_bundle(bundle, key,
                           chain_id=PROBE_CHAIN_ID, network=PROBE_NETWORK)
    envelope_bytes = json.dumps(envelope).encode()
    signer_hex = key.public_key.to_bytes().hex()

    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = []
    total = args.jobs * args.replicas
    for index in range(total):
        job = jobs[index % len(jobs)]
        process = context.Process(
            target=worker,
            args=(index, envelope_bytes, signer_hex, str(cache), str(out),
                  index == args.tamper_worker, args.device, queue,
                  PROBE_CHAIN_ID, PROBE_NETWORK))
        process.start()
        processes.append(process)
    results = [queue.get(timeout=300) for _ in range(total)]
    for process in processes:
        process.join(timeout=20)
    errors = [item for item in results if "error" in item]
    valid = [item for item in results if "error" not in item]
    evidence_bytes = sum(len(item["evidence_b64"]) for item in valid)
    comparisons = []
    for job in jobs:
        items = [item for item in valid if item["job_id"] == job["job_id"]]
        if len(items) < 2:
            continue
        evidence = [base64.b64decode(item["evidence_b64"]) for item in items]
        try:
            from yuki.replication import compare_replicas
            verdict = compare_replicas(evidence, atol=1e-3)
            comparisons.append({
                "job_id": job["job_id"], "replicas": len(items),
                "agree": verdict.agree, "status": verdict.status,
                "max_abs": verdict.worst_abs,
                "outlier": verdict.outlier,
            })
        except Exception as exc:  # noqa: BLE001
            comparisons.append({
                "job_id": job["job_id"], "replicas": len(items),
                "agree": False, "status": "unparseable",
                "error": f"{type(exc).__name__}: {exc}",
            })
    report = {
        "jobs": args.jobs,
        "workers": total,
        "bundle_bytes": len(envelope_bytes),
        "result_bytes": sum(len(json.dumps(item).encode()) for item in results),
        "evidence_bytes_b64": evidence_bytes,
        "dataset_fetch_bytes": args.jobs * args.replicas * args.length,
        "cache_hits": sum(bool(item.get("cache_hit")) for item in valid),
        "comparisons": comparisons,
        "errors": errors,
        "comparisons_complete": len(comparisons) == args.jobs,
        "anti_cheat_ok": (not errors and len(comparisons) == args.jobs
                          and all(item["agree"] for item in comparisons)),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["anti_cheat_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
