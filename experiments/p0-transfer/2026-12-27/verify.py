"""Verify the archived P0 evidence offline with Python 3.10+ (no third party modules)."""
import hashlib
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")


def check_files(manifest):
    for line in (ROOT / manifest).read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
        print(name, "OK")


def fixture():
    # Independent BEP 3 encoding of the two-file info dictionary.
    blocks = [bytes([i]) * (1 << 20) for i in range(1, 66)]
    pieces = b"".join(hashlib.sha1(block).digest() for block in blocks)
    raw = (b"d5:filesld6:lengthi67108864e4:pathl10:target.binee"
           b"d6:lengthi1048576e4:pathl10:unused.bineee"
           b"4:name5:probe12:piece lengthi1048576e6:pieces1300:" + pieces + b"e")
    return hashlib.sha1(raw).hexdigest(), hashlib.sha256(b"".join(blocks[:64])).hexdigest()


def check_archive():
    check_files("SHA256SUMS.txt")
    for archive, prefix in [("Yuki-P0-Source.zip", "p2p-sidecar/"), ("Yuki-P0-Probes.zip", "bin/")]:
        with zipfile.ZipFile(ROOT / archive) as z:
            assert z.testzip() is None
            files = {n for n in z.namelist() if n.startswith(prefix)}
            assert files == {prefix + f.name for f in (ROOT / prefix).iterdir() if f.is_file()}
            for name in files:
                assert z.read(name) == (ROOT / name).read_bytes(), name
    cases = Counter(re.findall(r"^--- PASS: (Test\w+) ", (ROOT / "original-tests.txt").read_text(), re.M))
    assert len(cases) == 14 and set(cases.values()) == {3}


def check_runs(filename, timed):
    data = json.loads((ROOT / filename).read_text())
    infohash, digest = fixture()
    assert data["infohash"] == infohash and data["piece_size_bytes"] == 1048576
    assert data["protocol"] == "BitTorrent v1 (BEP 3)"
    expected = {(m, a, b) for m in ["tracker", "dht", "pex"]
                for a, b in [("windows", "linux"), ("linux", "windows")]}
    for r in data["runs"]:
        expected.remove((r["mode"], r["sender"], r["receiver"]))
        assert r["source"] == {"tracker": "Tr", "dht": "Hg", "pex": "X"}[r["mode"]]
        assert r["useful_bytes"] == 67108864 and r["sha256"] == digest
        assert r["result"] == "pass" and r["unused"] == "absent"
        if timed:
            elapsed, discovery, transfer = (r[k] for k in
                ("elapsed_seconds", "discovery_seconds", "transfer_seconds"))
            assert elapsed >= discovery + transfer - 0.000002 and discovery >= 0 and transfer > 0
            for field, seconds in (("throughput_mib_s", elapsed), ("transfer_mib_s", transfer)):
                assert math.isclose(r[field], 64 / seconds, rel_tol=0.0001)
        else:
            assert r.get("elapsed_seconds") is None
    assert not expected
    print(filename, "6/6 consistent", infohash)


def check_repeat_evidence():
    data = json.loads((ROOT / "timed-results.json").read_text())
    raw = (ROOT / "timed-output.txt").read_text().strip().split("\n\n")
    assert len(raw) == len(data["runs"]) == 6
    for row, block in zip(data["runs"], raw):
        lines = block.splitlines()
        assert lines[0] == "## {mode} {sender} -> {receiver}".format(**row)
        passed, = [line for line in lines if line.startswith("PASS fetch ")]
        fields = dict(tok.split("=", 1) for tok in passed.split() if "=" in tok)
        assert fields["infohash"] == data["infohash"] and fields["sha256"] == row["sha256"]
        assert fields["unused"] == "absent" and fields["selected"] == fields["useful"] == "67108864"
        assert fields["sources"] == row["source"] + ":67108864"
        assert fields.get("discovery", "tracker") == row["mode"]
        if row["mode"] == "dht":
            assert fields["tracker"] == "off"
        else:
            assert fields["dht"] == "off"
        for key in ("elapsed_seconds", "discovery_seconds", "transfer_seconds",
                    "throughput_mib_s", "transfer_mib_s"):
            assert float(fields[key]) == row[key], key
    tests = (ROOT / "timed-tests.txt").read_text()
    cases = Counter(re.findall(r"^--- PASS: (Test\w+) ", tests, re.M))
    assert len(cases) == 17 and set(cases.values()) == {3}
    for fact in ("completed_pieces=[0 1 2]", "completed_prefix=1036231", "max_chunk_offset=3145728",
                 "zero_tail_bytes=2151473", "wanted_file_bytes=2109497", "unused_prio=0"):
        assert tests.count(fact) == 3, fact
    print("Timed output and three local boundary runs consistent")


if __name__ == "__main__":
    check_archive()
    check_runs("results.json", False)
    check_runs("timed-results.json", True)
    check_repeat_evidence()
