"""Full payout pipeline: HTTP share -> audit -> settlement -> 4-block credit.

This is the integration the demo was missing.  Nothing is credited unless it
passed a real replay, and nothing becomes spendable until four more blocks exist.

    miner trains -> signs share -> POST /share -> pool verifies signature
        -> pool replays the whole short segment (audit)
        -> only audited_pass shares enter settlement
        -> credit is pending -> four blocks later it is available
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import urllib.request
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(r"X:\Yuki\yuki-ai-network")
sys.path.insert(0, str(ROOT / "src"))

from yuki import units  # noqa: E402
from yuki.artefacts import ArtefactStore  # noqa: E402
from yuki.audit import (  # noqa: E402
    AUDITED_PASS,
    AUDIT_FAILED,
    Auditor,
    Submission,
    TaskSpec,
    delta_digest,
)
from yuki.credits import CONFIRMATIONS, CreditLedger  # noqa: E402
from yuki.crypto import HybridKeyPair, HybridSignature  # noqa: E402
from yuki.shares import Share, ShareError, ShareLedger, SignedShare  # noqa: E402
from yuki.training import TrainConfig, Trainer, build_corpus  # noqa: E402

STEPS = 60
BATCH = 16
BITES = 12  # tokens per step in this toy task

SPEC = TaskSpec(
    task_id="task-0001", base_digest="a" * 64, shard_digest="b" * 64,
    data_order="shard-order-v1", code_version="training.py@1", steps=STEPS,
    batch=BATCH, optimizer="sgd(0.5)", seed=20261206, precision="float64",
)

import tempfile

STORE = ArtefactStore(Path(tempfile.mkdtemp(prefix='yuki-artefacts-')))
LEDGER = ShareLedger()
AUDITOR = Auditor()
ARTEFACTS: dict[str, dict] = {}
KEYS: dict[str, HybridKeyPair] = {}


class Handler(BaseHTTPRequestHandler):
    def _json(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/share":
            self._json({"error": "not found"}, 404)
            return
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        key = KEYS.get(data["account"])
        if key is None:
            self._json({"error": "unknown account"}, 403)
            return
        share = Share(
            account=bytes.fromhex(data["account"]),
            work_unit_id=data["work_unit_id"],
            tokens=int(data["tokens"]),
            evidence_digest=bytes.fromhex(data["evidence_digest"]),
            device=data.get("device", ""),
        )
        signed = SignedShare(share, HybridSignature.from_bytes(bytes.fromhex(data["signature"])))
        try:
            LEDGER.submit(signed, key.public_key)
        except ShareError as exc:
            self._json({"error": str(exc)}, 400)
            return
        ARTEFACTS[data["account"]] = data["artefact_id"]
        self._json({"accepted": True, "artefact_id": data["artefact_id"]})

    def log_message(self, *args) -> None:
        pass


def run_delta(steps: int) -> dict[str, np.ndarray]:
    cfg = TrainConfig(lr=0.5, batch=BATCH, seed=SPEC.seed)
    base = Trainer(cfg, worker=0)
    before = {name: value.copy() for name, value in base.params.items()}
    tokens = build_corpus(cfg, seed_offset=int(SPEC.shard_digest[:4], 16) % 97)
    base.train_steps(steps, tokens=tokens)
    return {name: base.params[name] - before[name] for name in before}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    server = ThreadingHTTPServer(("127.0.0.1", 8097), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:8097"
    print(f"task {SPEC.task_id} | spec {SPEC.digest[:16]}… | audit threshold rtol 1e-6 atol 1e-9\n")

    miners = {"honest": STEPS, "lazy": STEPS - 20}
    accounts = {}
    for name, steps in miners.items():
        key = HybridKeyPair.generate()
        account = bytes([len(accounts) + 1]) * 32
        accounts[name] = account
        KEYS[account.hex()] = key
        delta = run_delta(steps)
        cid, artefact = STORE.upload(delta)
        share = Share(account=account, work_unit_id=f"u-{name}", tokens=steps * BITES,
                      evidence_digest=hashlib.sha256(artefact).digest(), device=name)
        signed = share.sign(key)
        payload = json.dumps({
            "account": account.hex(), "work_unit_id": share.work_unit_id,
            "tokens": share.tokens, "evidence_digest": share.evidence_digest.hex(),
            "device": name, "signature": signed.signature.to_bytes().hex(),
            "artefact_id": cid,
        }).encode()
        request = urllib.request.Request(f"{url}/share", data=payload,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            print(f"{name:<7} share accepted={json.loads(response.read())['accepted']} steps={steps}")

        fetched = STORE.fetch(cid, expected_digest=share.evidence_digest)
        AUDITOR.submit(Submission(SPEC.task_id, account, fetched, delta_digest(fetched)), SPEC)

    # A share signed by the wrong miner must fail at the transport.
    forged = Share(account=accounts["honest"], work_unit_id="u-evil", tokens=10**6,
                   evidence_digest=bytes([7]) * 32).sign(KEYS[list(KEYS)[1]])
    payload = json.dumps({
        "account": accounts["honest"].hex(), "work_unit_id": "u-evil",
        "tokens": forged.share.tokens, "evidence_digest": forged.share.evidence_digest.hex(),
        "device": "x", "signature": forged.signature.to_bytes().hex(),
        "artefact": "00", "delta": {},
    }).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(f"{url}/share", data=payload,
                                                      headers={"Content-Type": "application/json"}), timeout=30)
        print("forged share ACCEPTED (bad)")
    except Exception as exc:  # noqa: BLE001
        print(f"forged share rejected: HTTP {getattr(exc, 'code', '?')}")

    print("\naudit (full replay of the committed spec)")
    for name, account in accounts.items():
        record = AUDITOR.audit(account, SPEC, lambda spec: run_delta(spec.steps))
        print(f"  {name:<7} {record.status:<14} max_abs {record.stats.max_abs:.3e}")

    eligible = AUDITOR.settle_eligible()
    print(f"\nsettlement eligible: {len(eligible)}/{len(AUDITOR.records())}")

    credits = CreditLedger()
    block = 0
    credits.advance(0)
    for submission in eligible:
        credits.credit(submission.account, Decimal("5"), reason="block 0 settlement")
    print(f"block 0 credits: " + ", ".join(
        f"{name}={units.format_amount(credits.pending(account), places=2)}"
        for name, account in accounts.items()))

    for step in range(1, CONFIRMATIONS + 1):
        credits.advance(step)
        available = {name: units.format_amount(credits.available(account), places=2)
                     for name, account in accounts.items()}
        print(f"block {step} available: {available}")

    print(f"\nfinal: " + ", ".join(
        f"{name}: pending {units.format_amount(credits.pending(account), places=2)} "
        f"available {units.format_amount(credits.available(account), places=2)}"
        for name, account in accounts.items()))
    statuses = AUDITOR.status_counts()
    print(f"audit statuses: {statuses}")
    assert statuses.get(AUDITED_PASS, 0) == 1 and statuses.get(AUDIT_FAILED, 0) == 1
    server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
