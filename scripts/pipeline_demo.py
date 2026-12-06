"""Full payout pipeline: HTTP share -> pool audit -> settlement -> 4-block credit.

This demo is deliberately thin on the client side.  It uploads a result and
POSTs a task-bound v2 share; the pool service fetches the artefact, verifies the
signature and task, replays the fixed spec and decides the audit status.  The
demo never calls the auditor itself, so an independent client that only POSTs
gets exactly the same treatment.

Nothing is credited unless the bound work item passed the replay, and nothing
becomes spendable until four more blocks exist.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(r"X:\Yuki\yuki-ai-network")
sys.path.insert(0, str(ROOT / "src"))

from yuki import units  # noqa: E402
from yuki.artefacts import ArtefactStore  # noqa: E402
from yuki.audit import AUDITED_PASS, AUDIT_FAILED, TaskSpec  # noqa: E402
from yuki.credits import CONFIRMATIONS, CreditLedger  # noqa: E402
from yuki.crypto import HybridKeyPair  # noqa: E402
from yuki.issuance import PoolShares  # noqa: E402
from yuki.pool import PoolService  # noqa: E402
from yuki.pool_http import make_server  # noqa: E402
from yuki.settlement import (  # noqa: E402
    DayBudget,
    POOL_TRAINING,
    SettlementEngine,
)
from yuki.shares import Share  # noqa: E402
from yuki.training import TrainConfig, Trainer, build_corpus  # noqa: E402

STEPS = 60
BATCH = 16

SPEC = TaskSpec(
    task_id="task-0001", base_digest="a" * 64, shard_digest="b" * 64,
    data_order="shard-order-v1", code_version="training.py@1", steps=STEPS,
    batch=BATCH, optimizer="sgd(0.5)", seed=20261206, precision="float64",
)

import tempfile  # noqa: E402

STORE = ArtefactStore(Path(tempfile.mkdtemp(prefix="yuki-artefacts-")))
POOL = PoolService(STORE)


def run_delta(steps: int) -> dict[str, np.ndarray]:
    cfg = TrainConfig(lr=0.5, batch=BATCH, seed=SPEC.seed)
    base = Trainer(cfg, worker=0)
    before = {name: value.copy() for name, value in base.params.items()}
    tokens = build_corpus(cfg, seed_offset=int(SPEC.shard_digest[:4], 16) % 97)
    base.train_steps(steps, tokens=tokens)
    return {name: base.params[name] - before[name] for name in before}


def post_share(url: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{url}/share",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    POOL.register_task(SPEC, lambda spec: run_delta(spec.steps))
    server = make_server(POOL)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"task {SPEC.task_id} | spec {SPEC.digest[:16]}… | audit threshold rtol 1e-6 atol 1e-9\n")

    miners = {"honest": STEPS, "lazy": STEPS - 20}
    accounts = {}
    assignments = {}
    try:
        for name, steps in miners.items():
            key = HybridKeyPair.generate()
            account = bytes([len(accounts) + 1]) * 32
            accounts[name] = account
            POOL.register_account(account, key.public_key)
            assignment = POOL.assignment(SPEC.task_id, account)
            assignments[name] = assignment
            delta = run_delta(steps)
            cid, artefact = STORE.upload(delta)
            # Both claim the full task-derived work; the lazy result must fail replay.
            share = Share(
                account=account,
                work_unit_id=assignment.work_unit_id,
                tokens=SPEC.work_units,
                evidence_digest=hashlib.sha256(artefact).digest(),
                device=name,
                task_id=SPEC.task_id,
                spec_digest=SPEC.digest,
            )
            signed = share.sign(key)
            payload = {
                "account": account.hex(), "work_unit_id": share.work_unit_id,
                "tokens": share.tokens, "evidence_digest": share.evidence_digest.hex(),
                "device": name, "task_id": share.task_id,
                "spec_digest": share.spec_digest,
                "signature": signed.signature.to_bytes().hex(),
                "artefact_id": cid,
            }
            code, body = post_share(url, payload)
            print(f"{name:<7} POST={code} status={body.get('status')} "
                  f"work={body.get('weight')} unit={body.get('work_unit_id', '')[:12]}…")

        # A valid task-bound share signed by the wrong miner must fail transport.
        honest = accounts["honest"]
        forged = Share(
            account=honest,
            work_unit_id=assignments["honest"].work_unit_id,
            tokens=SPEC.work_units,
            evidence_digest=bytes([7]) * 32,
            task_id=SPEC.task_id,
            spec_digest=SPEC.digest,
        ).sign(HybridKeyPair.generate())
        code, body = post_share(url, {
            "account": honest.hex(),
            "work_unit_id": forged.share.work_unit_id,
            "tokens": forged.share.tokens,
            "evidence_digest": forged.share.evidence_digest.hex(),
            "device": "forger", "task_id": forged.share.task_id,
            "spec_digest": forged.share.spec_digest,
            "signature": forged.signature.to_bytes().hex(),
            "artefact_id": "00" * 32,
        })
        print(f"forged share rejected: HTTP {code} {body.get('error', '')}")

        eligible = POOL.settleable()
        print(f"\nsettlement eligible: {len(eligible)}/{len(POOL.auditor.records())} bound work items")
        for work in eligible:
            print(f"  {work.account.hex()[:8]}… weight={units.format_amount(work.weight)} "
                  f"evidence={work.result_digest.hex()[:16]}…")

        budget = DayBudget(0)
        per_block = budget.take(units.floor8(budget.cap / 100))
        engine = SettlementEngine()
        events = POOL.contribution_events(day=0, accepted_height=1)
        for event in events:
            engine.add_event(event)
        engine.resolve_disputes(0)
        eligible_accounts = sorted({work.account for work in eligible})
        manifest = engine.freeze(
            day=0, pool=POOL_TRAINING, shares=PoolShares.l0(),
            current_day=8, height=100, eligible=eligible_accounts,
            cap_override=per_block,
        )

        credits = CreditLedger()
        credits.advance(0)
        for entry in manifest.entries:
            if entry.allocation > 0:
                credits.credit(entry.account, entry.allocation, reason="block 0 settlement")
        print(f"block 0 budget {units.format_amount(per_block)} | "
              f"denominator {units.format_amount(manifest.denominator, places=0)} | "
              f"user {units.format_amount(manifest.user_total)} | "
              f"treasury {units.format_amount(manifest.treasury)}")
        print("block 0 credits: " + ", ".join(
            f"{name}={units.format_amount(credits.pending(account))}"
            for name, account in accounts.items()))

        for step in range(1, CONFIRMATIONS + 1):
            credits.advance(step)
            available = {name: units.format_amount(credits.available(account))
                         for name, account in accounts.items()}
            print(f"block {step} available: {available}")

        print("\nfinal: " + ", ".join(
            f"{name}: pending {units.format_amount(credits.pending(account))} "
            f"available {units.format_amount(credits.available(account))}"
            for name, account in accounts.items()))
        statuses = POOL.auditor.status_counts()
        print(f"audit statuses: {statuses}")
        assert statuses.get(AUDITED_PASS, 0) == 1 and statuses.get(AUDIT_FAILED, 0) == 1
        assert len(eligible) == 1
        assert len(manifest.entries) == 1
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
