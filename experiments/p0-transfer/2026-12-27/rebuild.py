"""Rebuild both probes into a temporary directory and run three opt-in rounds."""
import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--timed", action="store_true", help="use the instrumented repeat build")
args = parser.parse_args()
src = root / ("timed" if args.timed else "p2p-sidecar")
tags = "noboltdb,nosqlite,nowebtorrent"
env = dict(os.environ, CGO_ENABLED="0", GOARCH="amd64", GOFLAGS="-buildvcs=false",
           GOTOOLCHAIN="local", YUKI_PROBE_TEST="1")
env.pop("GOOS", None)


def go(*cmd, **extra):
    subprocess.run(["go", *cmd], env={**env, **extra}, cwd=src, check=True)


with tempfile.TemporaryDirectory() as tmp:
    go("version")
    go("vet", "-tags", tags, "./...")
    for system, name in [("linux", "yuki-p2p"), ("windows", "yuki-p2p.exe")]:
        path = Path(tmp) / name
        go("build", "-trimpath", "-tags", tags, "-ldflags", "-s -w", "-o", str(path), ".", GOOS=system)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(name, digest, flush=True)
        if args.timed:
            expected = (root / "timed-results.json").read_text()
            import json
            valid = digest == json.loads(expected)["binary_sha256"][name]
        else:
            valid = path.read_bytes() == (root / "bin" / name).read_bytes()
        if not valid:
            raise SystemExit(f"rebuild mismatch: {name}")
    go("test", "-tags", tags, "-count=3", "-v", "-timeout=450s", ".", YUKI_PROBE_BIN=tmp)
