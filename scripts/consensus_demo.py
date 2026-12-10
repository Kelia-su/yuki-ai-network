"""Run a four-validator local BFT demo and print the committed state."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from yuki.consensus.chain import Chain, ChainParams  # noqa: E402
from yuki.consensus.node import ConsensusNode  # noqa: E402


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


async def wait_height(nodes, height: int, timeout: float = 8.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        if all(node.chain.head.header.height >= height for node in nodes):
            return
        if loop.time() >= deadline:
            raise TimeoutError(f"cluster did not reach height {height}")
        await asyncio.sleep(0.02)


async def main() -> int:
    validators = tuple(digest(f"val{i}") for i in range(4))
    params = ChainParams(chain_id=7, validators=validators)
    balances = {digest("alice"): 100}
    nodes = [
        ConsensusNode(Chain.genesis(params, balances), i, port=0, tls_required=False)
        for i in range(4)
    ]
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        # height 1, round 0: proposer is validators[1].
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        hashes = {node.chain.head.header.hash_hex() for node in nodes}
        roots = {node.chain.ledger.root_hex() for node in nodes}
        if len(hashes) != 1 or len(roots) != 1:
            raise RuntimeError("validators diverged")
        print(json.dumps({
            "height": nodes[0].chain.head.header.height,
            "block_hash": next(iter(hashes)),
            "ledger_root": next(iter(roots)),
            "validators": len(nodes),
            "finality": "3 of 4 precommits (prototype)",
        }, indent=2))
        return 0
    finally:
        for node in nodes:
            await node.stop()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
