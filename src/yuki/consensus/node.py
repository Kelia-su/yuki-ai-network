"""Minimal networked BFT node for the consensus prototype.

The node combines the deterministic chain, the BFT vote state machine and the
asyncio P2P transport. Signatures here are deterministic test signatures, not
hybrid cryptographic signatures; this is a liveness/safety skeleton, not a
production validator.
"""
from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field

from .bft import BFTEngine, BFTError
from .chain import Chain, ChainError
from .p2p import P2PClient, P2PError, P2PServer
from .types import Block, ConsensusError, Vote


class NodeError(RuntimeError):
    pass


def test_signature(chain_id: int, height: int, round_no: int, phase: str,
                   validator: str, block_hash: str) -> str:
    """Deterministic placeholder signature for the prototype only."""
    material = "|".join([
        str(chain_id), str(height), str(round_no), phase, validator, block_hash,
    ]).encode("utf-8")
    return hashlib.sha256(b"YUKI/test-signature/v1|" + material).hexdigest()


@dataclass
class ConsensusNode:
    chain: Chain
    validator_index: int
    host: str = "127.0.0.1"
    port: int = 0
    peers: dict[str, tuple[str, int]] = field(default_factory=dict)
    _server: P2PServer | None = field(default=None, init=False, repr=False)
    _clients: dict[str, P2PClient] = field(default_factory=dict, init=False, repr=False)
    _engine: BFTEngine = field(init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _background: set[asyncio.Task] = field(default_factory=set, init=False, repr=False)
    _prevote_sent: set[tuple[int, int]] = field(default_factory=set, init=False, repr=False)
    _precommit_sent: set[tuple[int, int]] = field(default_factory=set, init=False, repr=False)
    _committed_height: int = field(default=-1, init=False)

    def __post_init__(self) -> None:
        if not 0 <= self.validator_index < len(self.chain.params.validators):
            raise NodeError("validator_index out of range")
        self.validator = self.chain.params.validators[self.validator_index]
        self._engine = BFTEngine(
            chain_id=self.chain.params.chain_id,
            validators=self.chain.params.validators,
            height=self.chain.head.header.height + 1,
            round=0,
        )

    @property
    def node_id(self) -> str:
        return self.validator

    @property
    def engine(self) -> BFTEngine:
        return self._engine

    async def start(self) -> None:
        self._server = P2PServer(
            self.host, self.port, node_id=self.node_id, handler=self._handle)
        await self._server.start()
        self.port = self._server.bound_port

    async def connect_peers(self, peers: dict[str, tuple[str, int]]) -> None:
        self.peers = dict(peers)
        for node_id, (host, port) in self.peers.items():
            if node_id == self.node_id:
                continue
            client = P2PClient(host, port, node_id=self.node_id)
            self._clients[node_id] = client
            try:
                await client.request({"type": "HELLO", "height": self.chain.head.header.height})
            except (P2PError, OSError, EOFError, asyncio.TimeoutError):
                # Peers may start at different times; requests retry lazily.
                pass

    async def sync_from(self, peer: str) -> int:
        """Fetch and apply blocks from one connected peer."""
        client = self._clients.get(peer)
        if client is None:
            raise NodeError(f"unknown peer: {peer}")
        response = await client.request({
            "type": "GET_BLOCKS", "from": self.chain.head.header.height + 1})
        if response.get("type") != "BLOCKS":
            raise NodeError(f"peer returned {response.get('type')!r}")
        applied = 0
        for raw in response.get("blocks", []):
            block = Block.from_dict(raw)
            if block.header.height <= self.chain.head.header.height:
                continue
            self.chain.apply_block(block)
            applied += 1
        return applied

    async def stop(self) -> None:
        for task in list(self._background):
            task.cancel()
        if self._background:
            await asyncio.gather(*self._background, return_exceptions=True)
        for client in self._clients.values():
            await client.close()
        if self._server is not None:
            await self._server.stop()

    async def _handle(self, peer: str, message: dict) -> dict | None:
        kind = message.get("type")
        try:
            if kind == "HELLO":
                return {"type": "HELLO_ACK", "height": self.chain.head.header.height}
            if kind == "PROPOSAL":
                block = Block.from_dict(message.get("block", {}))
                self._spawn(self._on_proposal(block))
                return {"type": "ACK"}
            if kind == "VOTE":
                vote = Vote.from_dict(message.get("vote", {}))
                self._spawn(self._on_vote(vote))
                return {"type": "ACK"}
            if kind == "COMMIT":
                block = Block.from_dict(message.get("block", {}))
                self._spawn(self._on_commit(block))
                return {"type": "ACK"}
            if kind == "GET_BLOCKS":
                start = int(message.get("from", 0))
                return {"type": "BLOCKS", "blocks": [
                    block.to_dict() for block in self.chain.blocks[start:]
                ]}
            return {"type": "ERROR", "error": f"unknown message type: {kind!r}"}
        except (ConsensusError, ChainError, ValueError, TypeError) as exc:
            return {"type": "ERROR", "error": str(exc)}

    def _spawn(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def propose(self, *, timestamp: int) -> Block:
        async with self._lock:
            height = self.chain.head.header.height + 1
            if self._engine.height != height or self._engine.round != 0:
                self._reset_engine(height, 0)
            if self._engine.proposer() != self.node_id:
                raise NodeError("local validator is not the proposer")
            block = self.chain.build_block(
                (), timestamp=timestamp, proposer=self.node_id,
                signature=test_signature(
                    self.chain.params.chain_id, height, 0, "propose",
                    self.node_id, "candidate"))
            self._engine.propose(block)
        await self._broadcast({"type": "PROPOSAL", "block": block.to_dict()})
        await self._cast_vote("prevote")
        return block

    async def _on_proposal(self, block: Block) -> None:
        async with self._lock:
            if block.header.height <= self.chain.head.header.height:
                return
            if self._engine.proposal is not None:
                return
            try:
                self.chain.validate_block(block)
                self._engine.propose(block)
            except (ChainError, BFTError):
                return
        await self._cast_vote("prevote")

    async def _cast_vote(self, phase: str) -> None:
        async with self._lock:
            if self._engine.proposal_hash is None:
                return
            key = (self._engine.height, self._engine.round)
            marker = self._prevote_sent if phase == "prevote" else self._precommit_sent
            if key in marker:
                return
            marker.add(key)
            vote = Vote(
                chain_id=self.chain.params.chain_id,
                validator=self.node_id,
                height=self._engine.height,
                block_hash=self._engine.proposal_hash,
                round=self._engine.round,
                phase=phase,
                signature=test_signature(
                    self.chain.params.chain_id, self._engine.height,
                    self._engine.round, phase, self.node_id,
                    self._engine.proposal_hash),
            )
            self._engine.add_vote(vote)
        await self._broadcast({"type": "VOTE", "vote": vote.to_dict()})
        await self._maybe_advance()

    async def _on_vote(self, vote: Vote) -> None:
        async with self._lock:
            try:
                self._engine.add_vote(vote)
            except BFTError:
                return
        await self._maybe_advance()

    async def _maybe_advance(self) -> None:
        block = None
        async with self._lock:
            if self._engine.proposal is None:
                return
            if self._engine.has_prevote_quorum():
                marker = (self._engine.height, self._engine.round)
                if marker not in self._precommit_sent:
                    self._precommit_sent.add(marker)
                    vote = Vote(
                        chain_id=self.chain.params.chain_id,
                        validator=self.node_id,
                        height=self._engine.height,
                        block_hash=self._engine.proposal_hash,
                        round=self._engine.round,
                        phase="precommit",
                        signature=test_signature(
                            self.chain.params.chain_id, self._engine.height,
                            self._engine.round, "precommit", self.node_id,
                            self._engine.proposal_hash),
                    )
                    self._engine.add_vote(vote)
                    block = self._engine.proposal
        if block is not None:
            await self._broadcast({"type": "VOTE", "vote": vote.to_dict()})
        async with self._lock:
            if self._engine.commit_certificate() is None:
                return
            proposal = self._engine.proposal
            if proposal is None or proposal.header.height <= self.chain.head.header.height:
                return
            self.chain.apply_block(proposal)
            self._committed_height = proposal.header.height
            self._reset_engine(proposal.header.height + 1, 0)
        await self._broadcast({"type": "COMMIT", "block": proposal.to_dict()})

    async def _on_commit(self, block: Block) -> None:
        async with self._lock:
            if block.header.height <= self.chain.head.header.height:
                return
            try:
                self.chain.apply_block(block)
                self._committed_height = block.header.height
                self._reset_engine(block.header.height + 1, 0)
            except ChainError:
                return

    async def _broadcast(self, message: dict) -> None:
        clients = list(self._clients.items())
        if not clients:
            return
        async def send(node_id, client):
            try:
                await client.request(message)
            except (P2PError, OSError, EOFError, asyncio.TimeoutError):
                return
        await asyncio.gather(*(send(node_id, client) for node_id, client in clients))

    def _reset_engine(self, height: int, round_no: int) -> None:
        self._engine = BFTEngine(
            chain_id=self.chain.params.chain_id,
            validators=self.chain.params.validators,
            height=height,
            round=round_no,
        )
        self._prevote_sent.clear()
        self._precommit_sent.clear()
