"""Minimal networked BFT node for the consensus prototype.

The node combines the deterministic chain, the BFT vote state machine and the
asyncio P2P transport. Signatures here are deterministic test signatures, not
hybrid cryptographic signatures; this is a liveness/safety skeleton, not a
production validator.
"""
from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field, replace

from .bft import BFTEngine, BFTError
from .chain import Chain, ChainError
from .p2p import P2PClient, P2PError, P2PServer
from .types import Block, CommitCertificate, ConsensusError, Transaction, Vote


class NodeError(RuntimeError):
    pass


def test_signature(chain_id: int, height: int, round_no: int, phase: str,
                   validator: str, block_hash: str) -> str:
    """Deterministic placeholder signature for the prototype only."""
    material = "|".join([
        str(chain_id), str(height), str(round_no), phase, validator, block_hash,
    ]).encode("utf-8")
    return hashlib.sha256(b"YUKI/test-signature/v1|" + material).hexdigest()


def verify_test_vote(vote: Vote) -> bool:
    expected = test_signature(
        vote.chain_id, vote.height, vote.round, vote.phase,
        vote.validator, vote.block_hash)
    return vote.signature == expected


def verify_test_proposal(block: Block) -> bool:
    header = block.header
    expected = test_signature(
        header.chain_id, header.height, 0, "propose", header.proposer,
        header.hash_hex())
    return header.signature == expected


@dataclass
class ConsensusNode:
    chain: Chain
    validator_index: int
    host: str = "127.0.0.1"
    port: int = 0
    max_sync_blocks: int = 32
    peers: dict[str, tuple[str, int]] = field(default_factory=dict)
    _server: P2PServer | None = field(default=None, init=False, repr=False)
    _clients: dict[str, P2PClient] = field(default_factory=dict, init=False, repr=False)
    _engine: BFTEngine = field(init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _background: set[asyncio.Task] = field(default_factory=set, init=False, repr=False)
    _prevote_sent: set[tuple[int, int]] = field(default_factory=set, init=False, repr=False)
    _precommit_sent: set[tuple[int, int]] = field(default_factory=set, init=False, repr=False)
    _committed_height: int = field(default=-1, init=False)
    _certificates: dict[int, CommitCertificate] = field(default_factory=dict, init=False, repr=False)
    _pending_proposals: dict[int, Block] = field(default_factory=dict, init=False, repr=False)
    mempool: list[Transaction] = field(default_factory=list, init=False, repr=False)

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
        """Fetch and apply certified blocks from one connected peer."""
        client = self._clients.get(peer)
        if client is None:
            raise NodeError(f"unknown peer: {peer}")
        applied = 0
        start = self.chain.head.header.height + 1
        while True:
            response = await client.request({"type": "GET_BLOCKS", "from": start})
            if response.get("type") != "BLOCKS":
                raise NodeError(f"peer returned {response.get('type')!r}")
            blocks = response.get("blocks")
            certs = response.get("certificates")
            if not isinstance(blocks, list) or not isinstance(certs, list):
                raise NodeError("peer returned malformed block/certificate lists")
            if len(blocks) != len(certs):
                raise NodeError("peer returned mismatched blocks/certificates")
            if len(blocks) > self.max_sync_blocks:
                raise NodeError("peer returned too many blocks")
            if not blocks:
                break
            batch_applied = 0
            try:
                async with self._lock:
                    for raw_block, raw_cert in zip(blocks, certs):
                        block = Block.from_dict(raw_block)
                        expected = self.chain.head.header.height + 1
                        if block.header.height != expected:
                            raise NodeError(
                                f"non-contiguous sync block: {block.header.height} != {expected}")
                        cert = CommitCertificate.from_dict(raw_cert)
                        self._verify_certificate(cert, block)
                        self.chain.apply_block(block)
                        self._certificates[block.header.height] = cert
                        self._committed_height = block.header.height
                        batch_applied += 1
                        applied += 1
            finally:
                if batch_applied:
                    self._reset_engine(self.chain.head.header.height + 1, 0)
            if batch_applied == 0:
                raise NodeError("peer made no sync progress")
            start = self.chain.head.header.height + 1
            if len(blocks) < self.max_sync_blocks:
                break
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
                certificate = CommitCertificate.from_dict(
                    message.get("certificate", {}))
                self._spawn(self._on_commit(block, certificate))
                return {"type": "ACK"}
            if kind == "GET_BLOCKS":
                start = message.get("from", 0)
                if isinstance(start, bool) or not isinstance(start, int) or start < 0:
                    return {"type": "ERROR", "error": "from must be a non-negative integer"}
                blocks = self.chain.blocks[start:start + self.max_sync_blocks]
                certificates = []
                for block in blocks:
                    if block.header.height == 0:
                        certificates.append(None)
                    else:
                        cert = self._certificates.get(block.header.height)
                        if cert is None:
                            return {"type": "ERROR",
                                    "error": "missing finality certificate"}
                        certificates.append(cert.to_dict())
                return {"type": "BLOCKS", "blocks": [b.to_dict() for b in blocks],
                        "certificates": certificates,
                        "next": start + len(blocks)}
            return {"type": "ERROR", "error": f"unknown message type: {kind!r}"}
        except (ConsensusError, ChainError, ValueError, TypeError) as exc:
            return {"type": "ERROR", "error": str(exc)}

    def _spawn(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def submit_transaction(self, transaction: Transaction) -> None:
        if not isinstance(transaction, Transaction):
            raise NodeError("transaction must be a Transaction")
        if transaction.chain_id != self.chain.params.chain_id:
            raise NodeError("transaction chain_id mismatch")
        if any(tx.digest() == transaction.digest() for tx in self.mempool):
            raise NodeError("duplicate transaction")
        if len(self.mempool) >= 1024:
            raise NodeError("mempool is full")
        self.mempool.append(transaction)

    async def propose(self, *, timestamp: int) -> Block:
        async with self._lock:
            height = self.chain.head.header.height + 1
            if self._engine.height != height or self._engine.round != 0:
                self._reset_engine(height, 0)
            if self._engine.proposer() != self.node_id:
                raise NodeError("local validator is not the proposer")
            block = self.chain.build_block(
                tuple(self.mempool), timestamp=timestamp, proposer=self.node_id)
            signature = test_signature(
                self.chain.params.chain_id, height, 0, "propose",
                self.node_id, block.header.hash_hex())
            block = Block(replace(block.header, signature=signature),
                          block.transactions)
            self._engine.propose(block)
        await self._broadcast({"type": "PROPOSAL", "block": block.to_dict()})
        await self._cast_vote("prevote", block.header.height, 0,
                              block.header.hash_hex())
        return block

    async def _on_proposal(self, block: Block) -> None:
        if not verify_test_proposal(block):
            return
        async with self._lock:
            if block.header.height <= self.chain.head.header.height:
                return
            if block.header.height > self._engine.height:
                if (block.header.height > self._engine.height + 1
                        or block.header.chain_id != self.chain.params.chain_id
                        or block.header.proposer != self._engine.proposer(
                            block.header.height, 0)
                        or block.header.height in self._pending_proposals
                        or len(self._pending_proposals) >= 2):
                    return
                self._pending_proposals[block.header.height] = block
                return
            if self._engine.proposal is not None:
                return
            try:
                self.chain.validate_block(block)
                self._engine.propose(block)
            except (ChainError, BFTError):
                return
            height, round_no, block_hash = (
                self._engine.height, self._engine.round,
                self._engine.proposal_hash)
        await self._cast_vote("prevote", height, round_no, block_hash)

    async def _cast_vote(self, phase: str, height: int, round_no: int,
                         block_hash: str | None) -> None:
        async with self._lock:
            if block_hash is None:
                return
            if (self._engine.height != height
                    or self._engine.round != round_no
                    or self._engine.proposal_hash != block_hash):
                return
            key = (height, round_no)
            marker = self._prevote_sent if phase == "prevote" else self._precommit_sent
            if key in marker:
                return
            marker.add(key)
            vote = Vote(
                chain_id=self.chain.params.chain_id,
                validator=self.node_id,
                height=height,
                block_hash=block_hash,
                round=round_no,
                phase=phase,
                signature=test_signature(
                    self.chain.params.chain_id, height, round_no, phase,
                    self.node_id, block_hash),
            )
            self._engine.add_vote(vote)
        await self._broadcast({"type": "VOTE", "vote": vote.to_dict()})
        await self._maybe_advance()

    async def _on_vote(self, vote: Vote) -> None:
        if not verify_test_vote(vote):
            return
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
        certificate = None
        async with self._lock:
            certificate = self._engine.commit_certificate()
            if certificate is None:
                return
            proposal = self._engine.proposal
            if proposal is None or proposal.header.height <= self.chain.head.header.height:
                return
            try:
                self._verify_certificate(certificate, proposal)
                self.chain.apply_block(proposal)
            except (ChainError, NodeError):
                return
            self._certificates[proposal.header.height] = certificate
            self._committed_height = proposal.header.height
            included = {tx.digest() for tx in proposal.transactions}
            self.mempool = [tx for tx in self.mempool if tx.digest() not in included]
            self._reset_engine(proposal.header.height + 1, 0)
        await self._broadcast({"type": "COMMIT", "block": proposal.to_dict(),
                               "certificate": certificate.to_dict()})

    async def _on_commit(self, block: Block,
                         certificate: CommitCertificate) -> None:
        async with self._lock:
            if block.header.height <= self.chain.head.header.height:
                return
            try:
                self._verify_certificate(certificate, block)
                self.chain.apply_block(block)
            except (ChainError, NodeError):
                return
            self._certificates[block.header.height] = certificate
            self._committed_height = block.header.height
            self._reset_engine(block.header.height + 1, 0)

    def _verify_certificate(self, certificate: CommitCertificate,
                            block: Block) -> None:
        if certificate.chain_id != self.chain.params.chain_id:
            raise NodeError("certificate chain_id mismatch")
        if certificate.height != block.header.height:
            raise NodeError("certificate height mismatch")
        if certificate.block_hash != block.header.hash_hex():
            raise NodeError("certificate block_hash mismatch")
        if not certificate.has_threshold(
                len(self.chain.params.validators),
                self.chain.params.validators):
            raise NodeError("certificate lacks a 2/3 precommit quorum")
        precommits = certificate.precommits
        if len(certificate.votes) != len(precommits):
            raise NodeError("certificate contains unrelated votes")
        if len({vote.validator for vote in precommits}) != len(precommits):
            raise NodeError("certificate contains duplicate validators")
        if block.header.proposer != self._engine.proposer(
                block.header.height, certificate.round):
            raise NodeError("block proposer does not match certificate round")
        for vote in precommits:
            if vote.validator not in self.chain.params.validators:
                raise NodeError("certificate contains a non-validator vote")
            if not verify_test_vote(vote):
                raise NodeError("certificate contains an invalid vote signature")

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
        pending = self._pending_proposals.pop(height, None)
        if pending is not None:
            self._spawn(self._on_proposal(pending))
