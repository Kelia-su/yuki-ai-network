"""Official-pool mode: one producer, per-block reward split, HTTP pull.

Model (as chosen):

* the pool operator is the only block producer;
* every 14.4 minutes it settles the shares accepted in that window and pays
  ``daily_cap / 100`` split by weight;
* miners never push anything: they poll ``/head`` and ``/block/<height>`` and
  verify the chain locally.

This script does exactly that with a real HTTP server, so the pull path is
exercised rather than imagined.

    python scripts/pool_http.py run --blocks 3
"""

from __future__ import annotations

import glob
import json
import sys
import threading
import time
import urllib.request
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

ROOT = Path(r"X:\Yuki\yuki-ai-network")
sys.path.insert(0, str(ROOT / "src"))

from yuki import canonical, issuance, units  # noqa: E402
from yuki.accounts import AccountRegistry, registration_message  # noqa: E402
from yuki.chain import (
    BLOCKS_PER_DAY,
    BlockHeader,
    build_block,
    sign_block,
    verify_block,
    verify_chain,
)  # noqa: E402
from yuki.crypto import HybridKeyPair, Wallet  # noqa: E402
from yuki.issuance import PoolShares  # noqa: E402
from yuki.settlement import (  # noqa: E402
    ContributionEvent,
    ExecutionLedger,
    POOL_TRAINING,
    SettlementEngine,
)

BLOCKS: list[BlockHeader] = []


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/head":
            self._send({"height": len(BLOCKS) - 1})
        elif self.path.startswith("/block/"):
            try:
                height = int(self.path.rsplit("/", 1)[1])
                self._send(BLOCKS[height].to_dict())
            except (ValueError, IndexError):
                self._send({"error": "no such block"}, 404)
        else:
            self._send({"error": "not found"}, 404)

    def log_message(self, *args) -> None:
        pass


def pull(url: str, height: int, producer_key) -> BlockHeader:
    with urllib.request.urlopen(f"{url}/block/{height}", timeout=10) as response:
        header = BlockHeader.from_dict(json.loads(response.read()))
    verify_block(header, producer_key)
    return header


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    blocks = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    runs = sorted(glob.glob(str(ROOT / "runs" / "*")))
    unit_files = sorted(Path(runs[-1]).glob("unit_*.pt")) if runs else []
    if not unit_files:
        print("no unit results")
        return 1

    daily = issuance.cap_for_day(0)
    per_block = units.floor8(daily / Decimal(BLOCKS_PER_DAY))
    print(f"pool mode | day cap {units.format_amount(daily, places=2)} | "
          f"{BLOCKS_PER_DAY} blocks | per block {units.format_amount(per_block, places=4)}\n")

    wallets = {label: Wallet.generate(account=f"miner-{label}") for label in ("3070", "5060")}
    registry = AccountRegistry()
    addresses = {}
    for label, wallet in wallets.items():
        pair = wallet.key_pair(1)
        msg = registration_message(pair.public_key, network=registry.network,
                                   suite=registry.suite, activation_height=registry.height)
        addresses[label] = registry.register(pair.public_key, pair.sign(msg, ctx=canonical.MLDSA_CTX_POP))
    tw = Wallet.generate(account="pool")
    tp = tw.key_pair(1)
    tmsg = registration_message(tp.public_key, network=registry.network, suite=registry.suite,
                                activation_height=registry.height)
    pool_account = registry.register(tp.public_key, tp.sign(tmsg, ctx=canonical.MLDSA_CTX_POP))
    ledger = ExecutionLedger(registry, treasury_account=pool_account)
    ledger.set_genesis(units.ZERO)

    server = ThreadingHTTPServer(("127.0.0.1", 8099), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:8099"

    producer = HybridKeyPair.generate()
    print(f"producer {producer.public_key.fingerprint().hex()[:16]}…"
)
    previous = None
    for block in range(blocks):
        engine = SettlementEngine()
        for index, path in enumerate(unit_files):
            if index % blocks != block:
                continue
            payload = torch.load(path, map_location="cpu", weights_only=False)
            label = "3070" if "3070" in payload["device"] else "5060"
            engine.add_event(ContributionEvent(
                event_id=f"u{payload['unit']}", work_unit_id=f"u{payload['unit']}",
                account=addresses[label], pool=POOL_TRAINING,
                weight=units.as_decimal(int(payload["tokens"])), evidence_digest=bytes(32),
                settlement_day=block, accepted_height=1,
            ))
        engine.resolve_disputes(block)
        manifest = engine.freeze(day=block, pool=POOL_TRAINING, shares=PoolShares.l0(),
                                 current_day=block + 8, height=100,
                                 eligible=list(addresses.values()), cap_override=per_block)
        ledger.execute(manifest)
        for instruction in ledger.instructions():
            instruction.status = "confirmed"
        header = sign_block(build_block(previous, manifest, slot=block, signer=producer), producer)
        BLOCKS.append(header)
        print(f"produced block {header.index}: {header.hash[:16]}… user {header.user_total}")
        previous = header

    # Miner side: pull everything over HTTP and verify.
    head = json.loads(urllib.request.urlopen(f"{url}/head", timeout=10).read())["height"]
    pulled = [pull(url, height, producer.public_key) for height in range(head + 1)]
    verify_chain(pulled)
    print(f"\nminer pulled {len(pulled)} blocks over HTTP, chain + signatures verified")
    total_user = sum(Decimal(block.user_total) for block in pulled)
    total_treasury = sum(Decimal(block.treasury) for block in pulled)
    print(f"pulled totals: user {units.format_amount(total_user)} | "
          f"treasury {units.format_amount(total_treasury)}")

    print("\nbalances")
    for label, wallet in wallets.items():
        print(f"  {label:<5} {units.format_amount(registry.account(wallet.address(1)).balance):>12} YUKI")
    print(f"  pool   {units.format_amount(registry.account(pool_account).balance):>9} YUKI")
    registry.check_supply()
    print("  supply check OK")
    server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
