"""Rank candidate checkpoints by validation loss.  This is not an audit.

Why this exists
---------------
Cross-GPU hash comparison cannot establish that two honest workers computed the
same thing: float reduction order, cuBLAS/cuDNN kernels, TF32 and driver versions
all differ, so SHA256 differs even for correct work.  When the network can only
offer hash + validation loss for now, this script makes that limitation explicit:
it recomputes validation loss from each checkpoint and ranks the candidates.

What it proves
--------------
* the checkpoint file is readable and its step is known;
* its SHA256 and weights digest;
* validation loss recomputed here, not the self-reported training loss.

What it does not prove
----------------------
* that the worker followed the assigned training path;
* that the model is better in general;
* that a candidate did not train on the validation split;
* that the lowest loss is the correct result.

Use it for experiments and candidate triage, never as the only settlement rule.

Example
-------
    python scripts/candidate_ranking.py \
      --corpus D:\\YukiRuntime\\trial-gpu-lan\\corpus.txt \
      --checkpoint 3070=out-3070/result.pt \
      --checkpoint 5060-win=out-5060-win/result.pt \
      --checkpoint 5060-linux=out-5060-linux/result.pt \
      --json ranking.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[1]


sys.path.insert(0, str(_repo_root() / "src"))

from yuki import text_lm  # noqa: E402


def _parse_checkpoint(value: str) -> tuple[str, pathlib.Path]:
    if "=" in value:
        label, raw = value.split("=", 1)
    else:
        raw = value
        label = pathlib.Path(raw).stem
    path = pathlib.Path(raw).expanduser()
    if not label.strip():
        raise argparse.ArgumentTypeError("checkpoint label must not be empty")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"checkpoint not found: {path}")
    return label.strip(), path


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=pathlib.Path, default=None,
                        help="corpus file; validation loss is recomputed when given")
    parser.add_argument("--checkpoint", type=_parse_checkpoint, action="append",
                        required=True, metavar="LABEL=PATH",
                        help="candidate checkpoint; repeat for each candidate")
    parser.add_argument("--device", default="auto", help="cpu, cuda or auto (default: auto)")
    parser.add_argument("--expect-step", type=int, default=None,
                        help="require every checkpoint to have this step")
    parser.add_argument("--allow-incompatible", action="store_true",
                        help="allow different configs/corpora; the losses are then not comparable")
    parser.add_argument("--json", type=pathlib.Path, default=None,
                        help="write the full result as JSON")
    args = parser.parse_args(argv)

    if len(args.checkpoint) < 2:
        parser.error("give at least two --checkpoint values to rank candidates")
    if args.corpus is not None and not args.corpus.is_file():
        parser.error(f"corpus not found: {args.corpus}")
    corpus = text_lm.load_corpus(args.corpus) if args.corpus is not None else None

    rows: list[dict[str, Any]] = []
    config_digests: set[str] = set()
    corpus_digests: set[str] = set()
    for label, path in args.checkpoint:
        loaded = text_lm.load_checkpoint(
            path,
            expected_corpus_sha256=corpus.sha256 if corpus is not None else None,
        )
        if args.expect_step is not None and loaded.step != args.expect_step:
            parser.error(f"{label}: step {loaded.step} != expected {args.expect_step}")
        config_digests.add(loaded.config.digest())
        corpus_digests.add(corpus.sha256 if corpus is not None else loaded.corpus["sha256"])
        row: dict[str, Any] = {
            "label": label,
            "path": str(path.resolve()),
            "step": loaded.step,
            "checkpoint_sha256": _sha256(path),
            "weights_digest": loaded.payload.get("weights_digest"),
            "config_digest": loaded.config.digest(),
            "corpus_sha256": corpus.sha256 if corpus is not None else loaded.corpus["sha256"],
            "val_loss": None,
            "val_perplexity": None,
            "val_targets": None,
        }
        if corpus is not None:
            evaluation = text_lm.evaluate_checkpoint(
                corpus, path, splits=("val",), device=args.device)
            val = evaluation["splits"]["val"]
            row["val_loss"] = float(val["loss"])
            row["val_perplexity"] = float(val["perplexity"])
            row["val_targets"] = int(val["targets"])
        rows.append(row)

    if (len(config_digests) > 1 or len(corpus_digests) > 1) and not args.allow_incompatible:
        parser.error("candidates use different configs or corpora; "
                     "validation losses are not comparable (use --allow-incompatible)")

    rows.sort(key=lambda row: (row["val_loss"] is None, row["val_loss"] or 0.0, row["label"]))
    unique_hashes = len({row["checkpoint_sha256"] for row in rows})
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        row["checkpoint_hash_unique"] = sum(
            1 for other in rows if other["checkpoint_sha256"] == row["checkpoint_sha256"]) == 1

    print("candidate ranking by recomputed validation loss")
    print("This is an experiment, not an audit: a low loss does not prove the training path.")
    print()
    print(f"{'rank':<4}  {'label':<16}  {'step':<4}  {'val_loss':<10}  "
          f"{'perplexity':<10}  checkpoint_sha256")
    for row in rows:
        loss = "-" if row["val_loss"] is None else f"{row['val_loss']:.6f}"
        ppl = "-" if row["val_perplexity"] is None else f"{row['val_perplexity']:.3f}"
        print(f"{row['rank']:<4}  {row['label']:<16}  {row['step']:<4}  "
              f"{loss:<9}  {ppl:<10}  {row['checkpoint_sha256'][:16]}...")
    print()
    print(f"unique checkpoint hashes: {unique_hashes}/{len(rows)} "
          f"(different hashes are expected across GPUs)")
    if corpus is None:
        print("no --corpus given: metadata only, no validation loss ranking")
    else:
        print(f"corpus sha256: {corpus.sha256}")
        print("loss is recomputed from the checkpoint on the fixed validation split; "
              "it is not the worker's reported training loss")

    result = {
        "format": "yuki-candidate-ranking/v1",
        "warning": "experimental ranking only; not an audit and not settlement evidence",
        "corpus": None if corpus is None else {"path": str(args.corpus.resolve()),
                                               "sha256": corpus.sha256},
        "device": args.device,
        "unique_checkpoint_hashes": unique_hashes,
        "candidates": rows,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
