"""Replay the fixed public Strict V3 workload. Never authorizes payments."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF_SHA = "6c66eb1b3a5579efeafe87ec9b72db4b98f071c2a5782a67ad41f8fd02fa1454"


def reference():
    source = (HERE / "reference.json").read_text(encoding="utf-8")
    if hashlib.sha256(source.encode()).hexdigest() != REF_SHA:
        raise ValueError("reference fixture mismatch")
    ref = json.loads(source)
    code = (HERE / "engine.py").read_text(encoding="utf-8")
    if hashlib.sha256(code.encode()).hexdigest() != ref["task"]["engine"]:
        raise ValueError("engine mismatch")
    return ref


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def verify(ref, record, state):
    if not isinstance(record, dict) or record.keys() != ref.keys():
        raise ValueError("record fields")
    for name in ("task", "initial"):
        if canonical(ref[name]) != canonical(record[name]):
            raise ValueError(name)
    rows = record["trace"]
    if not isinstance(rows, list) or len(rows) != len(ref["trace"]):
        raise ValueError("trace length")
    fields = ["step", "offset", "loss", "gradient", "weights", "optimizer"]
    for i, (expected, actual) in enumerate(zip(ref["trace"], rows), 1):
        if not isinstance(actual, list) or len(actual) != len(fields):
            raise ValueError(f"step {i} malformed")
        for label, x, y in zip(fields, expected, actual):
            if canonical(x) != canonical(y):
                raise ValueError(f"step {i} {label}")
    if record["state"] != ref["state"] or len(state) != 1970688:
        raise ValueError("state manifest")
    if hashlib.sha256(state).hexdigest() != ref["state"]:
        raise ValueError("state bytes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--candidate", type=Path, help="local prefix for .json and .bin")
    parser.add_argument("--fault", choices=["batch", "skip", "weight", "moment"], default="")
    args = parser.parse_args()
    ref = reference()
    if args.candidate:
        if args.fault:
            parser.error("choose either a candidate or fault injection")
        # Only read local experiment artifacts. Reported hardware, timing and
        # validation metrics are never part of the verified result.
        candidate, _ = json.loads(Path(str(args.candidate) + ".json").read_bytes())
        blob = Path(str(args.candidate) + ".bin").read_bytes()
        verify(ref, candidate, blob)
    import engine
    record, state, meta = engine.train(args.device, ref["task"], args.fault)
    verify(ref, record, state)
    if args.candidate and blob != state:
        raise ValueError("candidate differs from replay")
    print("MATCH 128/128", meta["device"], "local validation CE", meta["ce"])


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"REJECT: {error}") from error
