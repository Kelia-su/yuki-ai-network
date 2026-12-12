#!/usr/bin/env python3
"""Calibrate the CPU-referee envelope against a real CUDA worker segment.

Runs one real fixed segment twice:

1. on the CUDA device named by ``--device`` (default ``cuda``), producing
   worker evidence and a worker checkpoint exactly as a network worker would;
2. on CPU float32 through the referee path
   (``text_work._execute_fixed_segment(..., device_override="cpu")``).

It then measures the divergence between the two runs (model delta max_abs /
relative_l2 / cosine, optimizer-state max_abs) and finishes with a real
end-to-end ``audit_worker_result_cpu_referee`` verdict over the CUDA evidence,
which is the acceptance check for the envelope stored in
``yuki.text_work._REFEREE_ENVELOPE``.

This script writes only under ``--out`` (default on D:). It never touches the
node database used by the testnet.

Usage (CUDA interpreter)::

    set PYTHONPATH=D:\\Yuki\\yuki-ai-network\\src
    X:\\Yuki\\runtime\\py311-torch\\Scripts\\python.exe -B ^
        scripts\\cpu_referee_calibration.py --steps 32 --out D:\\Yuki\\calib
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from yuki import text_lm, text_work  # noqa: E402
from yuki.crypto.hybrid import HybridKeyPair  # noqa: E402

CORPUS_TEXT = (
    "Alice was beginning to get very tired of sitting by her sister on the "
    "bank, and of having nothing to do: once or twice she had peeped into the "
    "book her sister was reading, but it had no pictures or conversations in "
    "it, and what is the use of a book, thought Alice, without pictures or "
    "conversations. So she was considering in her own mind whether the "
    "pleasure of making a daisy-chain would be worth the trouble of getting "
    "up and picking the daisies, when suddenly a White Rabbit with pink eyes "
    "ran close by her. "
) * 8


def _flat_delta(evidence: bytes) -> dict[str, np.ndarray]:
    _, delta = text_work.parse_evidence(evidence)
    return delta


def _concat(delta: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(delta[name], dtype=np.float64).ravel()
                           for name in sorted(delta)])


def _relative_l2(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left))
    if denom == 0.0:
        return 0.0 if float(np.linalg.norm(right)) == 0.0 else math.inf
    return float(np.linalg.norm(left - right) / denom)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    na = float(np.linalg.norm(left))
    nb = float(np.linalg.norm(right))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(left, right) / (na * nb))


def _tensor_max_abs(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> tuple[float, str]:
    worst = 0.0
    worst_name = ""
    for name in sorted(left):
        diff = float(np.max(np.abs(
            np.asarray(left[name], dtype=np.float64)
            - np.asarray(right[name], dtype=np.float64))))
        if diff > worst:
            worst, worst_name = diff, name
    return worst, worst_name


def _optimizer_max_abs(worker_state, referee_state) -> dict[str, float]:
    """Element-wise max-abs difference per optimizer-state tensor name."""
    report: dict[str, float] = {}

    def walk(left, right, prefix="state"):
        torch = text_lm._torch()
        if torch.is_tensor(left) and torch.is_tensor(right):
            if left.is_floating_point():
                a = left.detach().cpu().numpy().astype(np.float64)
                b = right.detach().cpu().numpy().astype(np.float64)
                report[prefix] = float(np.max(np.abs(a - b)))
            return
        if isinstance(left, dict) and isinstance(right, dict):
            for key in left:
                if key in right:
                    walk(left[key], right[key], f"{prefix}.{key}")
        elif isinstance(left, list) and isinstance(right, list):
            for index, (a, b) in enumerate(zip(left, right)):
                walk(a, b, f"{prefix}[{index}]")

    walk(worker_state, referee_state)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--baseline-steps", type=int, default=2)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--out", default=r"D:\Yuki\calibration-cpu-referee")
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="referee-calib-", dir=str(out_root)) as tmp:
        work = Path(tmp)

        corpus_path = work / "corpus.txt"
        corpus_path.write_text(CORPUS_TEXT, encoding="utf-8")
        corpus = text_lm.load_corpus(corpus_path)

        cfg = text_lm.TrainingConfig(
            context=args.context, n_layer=args.layers, n_head=args.heads,
            d_model=args.d_model, d_ff=args.d_ff, batch=args.batch,
            eval_batch=args.batch, lr=args.lr, precision="float32",
            seed=args.seed)

        baseline_path = work / "baseline.pt"
        text_lm.train(corpus, cfg, steps=args.baseline_steps,
                      checkpoint_path=baseline_path, report_path=None,
                      device="cpu")
        loaded = text_lm.load_checkpoint(
            baseline_path, expected_config=cfg,
            expected_corpus_sha256=corpus.sha256)

        key = HybridKeyPair.from_seeds(b"\xa1" * 32, b"\xa2" * 32)
        assignment = text_work.TextWorkAssignment(
            task_id=f"referee-calib-{args.steps}",
            account=hashlib.sha256(b"calib-account").digest(),
            config=cfg,
            corpus_sha256=corpus.sha256,
            baseline_file_sha256=text_lm.checkpoint_sha256(baseline_path),
            baseline_weights_digest=str(loaded.payload["weights_digest"]),
            start_step=args.baseline_steps,
            end_step=args.baseline_steps + args.steps,
            device=args.device)

        worker_dir = work / "worker"
        worker = text_work.run_worker_segment(
            assignment, baseline_path=baseline_path,
            corpus_path=corpus_path, work_dir=worker_dir)

        referee_dir = work / "referee"
        referee = text_work._execute_fixed_segment(
            assignment, baseline_path=baseline_path,
            corpus_path=corpus_path, work_dir=referee_dir,
            device_override="cpu")

        worker_evidence = Path(worker.evidence_path).read_bytes()
        referee_evidence = Path(referee["evidence_path"]).read_bytes()
        header, _ = text_work.parse_evidence(worker_evidence)
        worker_backend = header.get("backend", {})
        referee_backend = text_lm.backend_fingerprint("cpu")

        w_delta = _flat_delta(worker_evidence)
        r_delta = _flat_delta(referee_evidence)
        delta_max_abs, delta_worst_tensor = _tensor_max_abs(w_delta, r_delta)
        w_flat = _concat(w_delta)
        r_flat = _concat(r_delta)

        worker_ckpt = text_lm.load_checkpoint(
            Path(worker.checkpoint_path),
            expected_config=cfg, expected_corpus_sha256=corpus.sha256)
        referee_ckpt = text_lm.load_checkpoint(
            Path(referee["checkpoint_path"]),
            expected_config=cfg, expected_corpus_sha256=corpus.sha256)
        opt_report = _optimizer_max_abs(
            worker_ckpt.payload["optimizer_state"],
            referee_ckpt.payload["optimizer_state"])

        share = text_work.build_signed_share(
            assignment, evidence_digest=worker.evidence_digest, key_pair=key)
        audit_dir = work / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        verdict = text_work.audit_worker_result_cpu_referee(
            assignment,
            evidence_bytes=worker_evidence,
            signed_share=share,
            public_key=key.public_key,
            baseline_path=baseline_path,
            corpus_path=corpus_path,
            auditor_dir=audit_dir,
            result_checkpoint_path=Path(worker.checkpoint_path))

        result = {
            "steps": args.steps,
            "worker_device": assignment.device,
            "worker_backend": worker_backend,
            "referee_backend_device": referee_backend.get("device"),
            "delta_max_abs": delta_max_abs,
            "delta_worst_tensor": delta_worst_tensor,
            "delta_relative_l2": _relative_l2(w_flat, r_flat),
            "delta_cosine": _cosine(w_flat, r_flat),
            "optimizer_max_abs": opt_report,
            "envelope": text_work.referee_tolerance_for_steps(args.steps),
            "referee_verdict_passed": bool(verdict.passed),
            "referee_verdict_reason": verdict.reason,
            "referee_verdict_stats": verdict.stats,
        }
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        summary_path = out_root / f"calib-{args.device}-{args.steps}steps.json"
        summary_path.write_text(
            json.dumps(result, indent=2, sort_keys=True, default=str),
            encoding="utf-8")
        print(f"\nsummary written: {summary_path}")
        return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
