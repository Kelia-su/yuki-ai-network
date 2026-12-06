"""Pool with a real /share endpoint: signed submissions set the payout weights.

Flow exercised end to end:

1. miner registers its hybrid public key with the pool (identity);
2. miner signs a share (account, unit, tokens, artefact hash) and POSTs it;
3. pool verifies the signature against the registered key, de-duplicates and
   only then counts the weight;
4. one block is settled with the daily budget split by verified share weight;
5. the block header is signed, stored, and the miner verifies it.

    python scripts/share_pool_demo.py
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.request
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(r"X:\Yuki\yuki-ai-network") / "src"))

from yuki import canonical, units  # noqa: E402
from yuki.accounts import AccountRegistry, registration_message  # noqa: E402
from yuki.chain import build_block, sign_block, verify_block  # noqa: E402
from yuki.crypto import HybridKeyPair, HybridPublicKey, HybridSignature, Wallet  # noqa: E402
from yuki.issuance import PoolShares  # noqa: E402
from yuki.settlement import (  # noqa: E402
    ContributionEvent,
    DayBudget,
    ExecutionLedger,
    POOL_TRAINING,
    SettlementEngine,
)
from yuki.shares import Share, ShareError, ShareLedger, SignedShare  # noqa: E402

LEDGER = ShareLedger()
KEYS: dict[str, HybridPublicKey] = {}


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
        length = int(self.headers.get("Content-Length", "0"))
        data = json.loads(self.rfile.read(length))
        account = data["account"]
        public_key = KEYS.get(account)
        if public_key is None:
            self._json({"error": "unknown account"}, 403)
            return
        share = Share(
            account=bytes.fromhex(account),
            work_unit_id=data["work_unit_id"],
            tokens=int(data["tokens"]),
            evidence_digest=bytes.fromhex(data["evidence_digest"]),
            device=data.get("device", ""),
        )
        signed = SignedShare(share=share, signature=HybridSignature.from_bytes(bytes.fromhex(data["signature"])))
        try:
            LEDGER.submit(signed, public_key)
        except ShareError as exc:
            self._json({"error": str(exc)}, 400)
            return
        self._json({"accepted": True, "total_tokens": sum(LEDGER.totals().values())})

    def log_message(self, *args) -> None:
        pass


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    server = ThreadingHTTPServer(("127.0.0.1", 8098), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:8098"

    registry = AccountRegistry()
    wallets = {label: Wallet.generate(account=f"miner-{label}") for label in ("3070", "5060")}
    addresses = {}
    keys = {}
    for label, wallet in wallets.items():
        pair = wallet.key_pair(1)
        msg = registration_message(pair.public_key, network=registry.network,
                                   suite=registry.suite, activation_height=registry.height)
        addresses[label] = registry.register(pair.public_key, pair.sign(msg, ctx=canonical.MLDSA_CTX_POP))
        keys[label] = pair
        KEYS[addresses[label].hex()] = pair.public_key
    tw = Wallet.generate(account="pool")
    tp = tw.key_pair(1)
    tmsg = registration_message(tp.public_key, network=registry.network, suite=registry.suite,
                                activation_height=registry.height)
    treasury = registry.register(tp.public_key, tp.sign(tmsg, ctx=canonical.MLDSA_CTX_POP))

    # Miners submit signed shares over HTTP.
    plan = {"3070": 3840, "5060": 3840}
    for label, tokens in plan.items():
        pair = keys[label]
        share = Share(account=addresses[label], work_unit_id=f"u-{label}", tokens=tokens,
                      evidence_digest=__import__("hashlib").sha256(f"{label}-artefact".encode()).digest(),
                      device=label)
        signed = share.sign(pair)
        payload = json.dumps({
            "account": addresses[label].hex(),
            "work_unit_id": share.work_unit_id,
            "tokens": share.tokens,
            "evidence_digest": share.evidence_digest.hex(),
            "device": label,
            "signature": signed.signature.to_bytes().hex(),
        }).encode()
        request = urllib.request.Request(f"{url}/share", data=payload,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            print(f"submit {label}: {json.loads(response.read())}")

    # A forged share must be rejected by the pool.
    forged_share = Share(account=addresses["3070"], work_unit_id="u-evil", tokens=10**6,
                         evidence_digest=bytes([3]) * 32)
    forged = forged_share.sign(keys["5060"])  # signed by the wrong miner
    payload = json.dumps({
        "account": forged_share.account.hex(), "work_unit_id": forged_share.work_unit_id,
        "tokens": forged_share.tokens, "evidence_digest": forged_share.evidence_digest.hex(),
        "device": "x", "signature": forged.signature.to_bytes().hex(),
    }).encode()
    request = urllib.request.Request(f"{url}/share", data=payload,
                                     headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=10)
        print("forged share ACCEPTED (bad)")
    except Exception as exc:  # noqa: BLE001
        print(f"forged share rejected: {exc.code if hasattr(exc, 'code') else type(exc).__name__}")

    # Settle one block from verified share weights.
    totals = LEDGER.totals()
    budget = DayBudget(0)
    per_block = budget.take(units.floor8(budget.cap / 100))
    engine = SettlementEngine()
    for account, tokens in totals.items():
        engine.add_event(ContributionEvent(
            event_id=f"e-{account.hex()[:8]}", work_unit_id=f"w-{account.hex()[:8]}",
            account=account, pool=POOL_TRAINING, weight=units.as_decimal(tokens),
            evidence_digest=bytes([5]) * 32, settlement_day=0, accepted_height=1))
    engine.resolve_disputes(0)
    manifest = engine.freeze(day=0, pool=POOL_TRAINING, shares=PoolShares.l0(), current_day=8,
                             height=100, eligible=list(addresses.values()), cap_override=per_block)
    ledger = ExecutionLedger(registry, treasury_account=treasury)
    ledger.set_genesis(units.ZERO)
    ledger.execute(manifest)
    for instruction in ledger.instructions():
        instruction.status = "confirmed"

    producer = HybridKeyPair.generate()
    header = sign_block(build_block(None, manifest, slot=0, signer=producer), producer)
    verify_block(header, producer.public_key)
    print(f"\nblock 0 {header.hash[:16]}… signed | user {header.user_total} treasury {header.treasury}")
    print(f"share totals { {label: totals.get(addresses[label], 0) for label in plan} }")
    print("\nbalances")
    for label, wallet in wallets.items():
        print(f"  {label:<5} {units.format_amount(registry.account(wallet.address(1)).balance):>16} YUKI")
    print(f"  pool   {units.format_amount(registry.account(treasury).balance):>16} YUKI")
    registry.check_supply()
    print("  supply check OK")
    server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
