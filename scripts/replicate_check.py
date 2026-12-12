"""Compare evidence files produced by replicas of one segment.

    python scripts/replicate_check.py a.bin b.bin c.bin [--atol 1e-4] [--json]

Exit status: 0 when all replicas agree, 1 when they disagree, 2 when the inputs cannot
be compared at all.  A two-replica disagreement does not say which side is wrong; with
three or more the module reports the replica that disagrees with every other one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yuki import text_work  # noqa: E402
from yuki.replication import (  # noqa: E402
    ReplicationError, compare_replicas, tolerance_for_steps)



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", nargs="+", help="evidence files, one per replica")
    parser.add_argument("--atol", default=None,
                        help="absolute tolerance; default is tolerance_for_steps(evidence steps)")
    parser.add_argument("--rtol", default=None,
                        help="relative tolerance; default comes from the step policy")
    parser.add_argument("--by", default="coordinate", choices=("coordinate", "assignment"),
                        help="replicas share a coordinate but not an assignment digest")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    return parser


def resolve_tolerance(evidences: list[bytes], *, atol=None, rtol=None) -> dict:
    """Use the calibrated step policy unless the caller explicitly overrides it."""
    headers = [text_work.parse_evidence(raw)[0] for raw in evidences]
    steps = {int(header.get("steps", 0)) for header in headers}
    if len(steps) != 1 or next(iter(steps)) < 1:
        raise ReplicationError("evidence steps are missing or inconsistent")
    policy = tolerance_for_steps(next(iter(steps)))
    return {"steps": policy["steps"],
            "atol": float(atol) if atol is not None else policy["atol"],
            "rtol": float(rtol) if rtol is not None else policy["rtol"]}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        evidences = [Path(name).read_bytes() for name in args.evidence]
        tolerance = resolve_tolerance(
            evidences, atol=args.atol, rtol=args.rtol)
        verdict = compare_replicas(
            evidences, rtol=tolerance["rtol"], atol=tolerance["atol"],
            by=args.by)
    except (OSError, ReplicationError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    result = verdict.to_dict()
    if args.json:
        print(json.dumps(result))
    else:
        print(f"replicas of {verdict.assignment_digest[:16]}... (compared by {args.by})")
        print(f"steps       {tolerance['steps']} -> atol {tolerance['atol']:.3g}")
        print(f"replicas    {verdict.replicas}")
        print(f"agree       {verdict.agree}")
        print(f"worst       {verdict.worst_abs:.3e} absolute, "
              f"{verdict.worst_ratio:.2f}x of tolerance "
              f"({verdict.worst_tensor}, replicas {verdict.worst_pair})")
        if verdict.outlier is not None:
            print(f"outlier     replica {verdict.outlier}")
        print("pairwise (ratio of tolerance):")
        for row in verdict.pairwise:
            print("  " + "  ".join(f"{value:8.2f}" for value in row))
    return 0 if verdict.agree else 1


if __name__ == "__main__":
    raise SystemExit(main())
