"""Minimal networked BFT node for the consensus prototype.

The node combines the deterministic chain, the BFT vote state machine and the
asyncio P2P transport. Signatures here are deterministic test signatures, not
hybrid cryptographic signatures; this is a liveness/safety skeleton, not a
production validator.
"""
from __future__ import annotations

import asyncio
import hashlib
import ssl
import json
from .. import canonical
from dataclasses import dataclass, field, replace

from .bft import BFTEngine, BFTError
from .chain import Chain, ChainError
from .ledger import LedgerError
from .p2p import P2PClient, P2PError, P2PServer
from .store import ConsensusStore
from .vote_journal import SqliteVoteJournal
from .signing import (
    PROPOSAL_CTX, PROPOSAL_ENVELOPE_CTX, ROUND_CTX, VOTE_CTX,
    Validator, sign, validator_id,
)
from .types import (
    Block, CommitCertificate, ConsensusError, PolkaCertificate, Transaction, Vote,
)


class NodeError(RuntimeError):
    pass


_HEX_LOWER = frozenset("0123456789abcdef")


def _is_valid_fingerprint(value: object) -> bool:
    return (isinstance(value, str)
            and len(value) == 64
            and all(ch in _HEX_LOWER for ch in value))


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
    key_pair: object | None = None
    validator_public_keys: dict[str, Validator] | None = None
    store_path: str | None = None
    round_timeout: float = 5.0
    p2p_ssl_context: object | None = None
    p2p_client_ssl_context: object | None = None
    p2p_require_tls_identity: bool = False
    p2p_cert_fingerprints: dict[str, str] | None = None
    tls_required: bool = True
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
    _store: ConsensusStore | None = field(default=None, init=False, repr=False)
    _vote_journal: SqliteVoteJournal | None = field(default=None, init=False, repr=False)
    _timeout_task: asyncio.Task | None = field(default=None, init=False, repr=False)
    _stopping: bool = field(default=False, init=False, repr=False)
    # H4 fix: bucket votes by round so counts for round R never include
    # votes cast for a different round.  Structure: {round_no: set(sender)}.
    # The old dict[str, int] stored only the highest round per sender and then
    # counted `value >= round_no`, mixing votes from multiple rounds and making
    # the threshold arithmetic non-monotonic.
    _round_change_votes: dict[int, set] = field(
        default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0 <= self.validator_index < len(self.chain.params.validators):
            raise NodeError("validator_index out of range")
        self.validator = self.chain.params.validators[self.validator_index]
        if self.tls_required:
            if self.p2p_ssl_context is None or self.p2p_client_ssl_context is None:
                raise NodeError(
                    "production consensus requires TLS server/client contexts")
            if not self.p2p_require_tls_identity:
                raise NodeError(
                    "production consensus requires mTLS certificate identity")
            for label, context in (("server", self.p2p_ssl_context),
                                   ("client", self.p2p_client_ssl_context)):
                if not isinstance(context, ssl.SSLContext):
                    raise NodeError(
                        f"{label} TLS context must be an ssl.SSLContext")
                if context.verify_mode != ssl.CERT_REQUIRED:
                    raise NodeError(
                        f"{label} TLS context must require certificates")
                if context.minimum_version < ssl.TLSVersion.TLSv1_2:
                    raise NodeError(
                        f"{label} TLS context must require TLS 1.2+")
            if self.key_pair is None or not self.validator_public_keys:
                raise NodeError(
                    "production consensus requires hybrid validator signatures")
            self.p2p_cert_fingerprints = self._validate_cert_fingerprints(
                self.p2p_cert_fingerprints, require_all_peers=True)
        self._hybrid = self.key_pair is not None
        if self._hybrid:
            if self.validator_public_keys is None:
                raise NodeError("hybrid mode requires validator_public_keys")
            actual = validator_id(self.key_pair.public_key)
            if actual != self.validator:
                raise NodeError("local validator id does not match key pair")
            if set(self.validator_public_keys) != set(self.chain.params.validators):
                raise NodeError("validator_public_keys do not match validator set")
        if self.store_path is not None:
            # Same SQLite file as ConsensusStore: a crash can no longer leave
            # the vote journal and the committed-block store disagreeing across
            # two separate database files (split-brain on recovery).
            self._vote_journal = SqliteVoteJournal(str(self.store_path))
        self._engine = BFTEngine(
            chain_id=self.chain.params.chain_id,
            validators=self.chain.params.validators,
            height=self.chain.head.header.height + 1,
            round=0,
            journal=self._vote_journal,
        )

    @property
    def node_id(self) -> str:
        return self.validator

    @property
    def engine(self) -> BFTEngine:
        return self._engine

    def _validate_cert_fingerprints(
            self, fingerprints: dict[str, str] | None, *,
            require_all_peers: bool = True) -> dict[str, str]:
        if not isinstance(fingerprints, dict):
            raise NodeError(
                "production consensus requires certificate fingerprint pins")
        validators = set(self.chain.params.validators)
        expected_peers = validators - {self.validator}
        actual_keys = set(fingerprints.keys())
        extra = actual_keys - validators
        if extra:
            raise NodeError(
                "p2p_cert_fingerprints contains unknown validator(s)")
        if require_all_peers:
            missing = expected_peers - actual_keys
            if missing:
                raise NodeError(
                    "p2p_cert_fingerprints is missing validator fingerprint(s)")
        validated: dict[str, str] = {}
        for peer_id, fp in fingerprints.items():
            if not _is_valid_fingerprint(fp):
                raise NodeError(
                    f"invalid certificate fingerprint for validator {peer_id!r}")
            validated[peer_id] = fp
        return validated

    def _verify_proposal(self, block: Block) -> bool:
        if not self._hybrid:
            return verify_test_proposal(block)
        validator = self.validator_public_keys.get(block.header.proposer)
        if validator is None:
            return False
        return validator.verify(
            block.header.hash(), block.header.signature, ctx=PROPOSAL_CTX)

    def _verify_vote(self, vote: Vote) -> bool:
        if not self._hybrid:
            return verify_test_vote(vote)
        validator = self.validator_public_keys.get(vote.validator)
        if validator is None:
            return False
        return validator.verify(
            vote.signing_digest(), vote.signature, ctx=VOTE_CTX)

    def _proposal_signature(self, block: Block) -> str:
        if self._hybrid:
            return sign(self.key_pair, block.header.hash(), ctx=PROPOSAL_CTX)
        return test_signature(
            block.header.chain_id, block.header.height, 0, "propose",
            self.node_id, block.header.hash_hex())

    def _vote_signature(self, phase: str, height: int, round_no: int,
                        block_hash: str) -> str:
        if self._hybrid:
            # Build the unsigned vote body exactly as the receiver will.
            unsigned = Vote(
                chain_id=self.chain.params.chain_id,
                validator=self.node_id,
                height=height,
                block_hash=block_hash,
                round=round_no,
                phase=phase,
                signature="0" * 128,
            )
            return sign(self.key_pair, unsigned.signing_digest(), ctx=VOTE_CTX)
        return test_signature(
            self.chain.params.chain_id, height, round_no, phase,
            self.node_id, block_hash)

    async def start(self) -> None:
        if self.store_path is not None and self._store is None:
            self._store = ConsensusStore(self.store_path)
            for height, block_json, cert_json in self._store.load_blocks():
                if height <= self.chain.head.header.height:
                    continue
                block = Block.from_dict(json.loads(block_json))
                certificate = CommitCertificate.from_dict(json.loads(cert_json))
                self._verify_certificate(certificate, block)
                self.chain.apply_block(block)
                self._certificates[height] = certificate
            persisted = self._store.load_state()
            desired = max(self.chain.head.header.height + 1, int(persisted["height"]))
            self._reset_engine(desired, int(persisted["round"]) if int(persisted["height"]) == desired else 0)
            if persisted.get("engine_json") and int(persisted["height"]) == desired:
                saved = json.loads(str(persisted["engine_json"]))
                if saved.get("locked_block") is not None:
                    self._engine.locked_block = Block.from_dict(
                        saved["locked_block"])
                self._engine.locked_round = int(saved.get("locked_round", -1))
                if saved.get("valid_block") is not None:
                    self._engine.valid_block = Block.from_dict(
                        saved["valid_block"])
                self._engine.valid_round = int(saved.get("valid_round", -1))
                if saved.get("polka") is not None:
                    self._engine.polka = PolkaCertificate.from_dict(saved["polka"])
            for prior in self._store.load_votes():
                if (str(prior["validator"]) != self.node_id):
                    continue
                if (int(prior["height"]) == self._engine.height
                        and int(prior["round"]) == self._engine.round):
                    marker = (int(prior["height"]), int(prior["round"]))
                    if prior["phase"] == "prevote":
                        self._prevote_sent.add(marker)
                    elif prior["phase"] == "precommit":
                        self._precommit_sent.add(marker)
        if self.tls_required:
            self.p2p_cert_fingerprints = self._validate_cert_fingerprints(
                self.p2p_cert_fingerprints, require_all_peers=False)
        self._server = P2PServer(
            self.host, self.port, node_id=self.node_id, handler=self._handle,
            allowed_node_ids=set(self.chain.params.validators),
            ssl_context=self.p2p_ssl_context,
            require_tls_identity=self.p2p_require_tls_identity,
            allowed_cert_fingerprints=self.p2p_cert_fingerprints)
        await self._server.start()
        self.port = self._server.bound_port
        self._persist_state()
        if self.round_timeout and self.round_timeout > 0:
            self._timeout_task = asyncio.create_task(self._timeout_loop())

    async def connect_peers(self, peers: dict[str, tuple[str, int]]) -> None:
        if self.tls_required:
            fingerprints = self._validate_cert_fingerprints(
                self.p2p_cert_fingerprints, require_all_peers=True)
            for node_id in peers:
                if node_id == self.node_id:
                    continue
                if node_id not in fingerprints:
                    raise NodeError(
                        f"missing certificate fingerprint for peer {node_id!r}")
        else:
            fingerprints = self.p2p_cert_fingerprints or {}
        self.peers = dict(peers)
        for node_id, (host, port) in self.peers.items():
            if node_id == self.node_id:
                continue
            fingerprint = fingerprints.get(node_id)
            if self.tls_required and fingerprint is None:
                raise NodeError(
                    f"missing certificate fingerprint for peer {node_id!r}")
            client = P2PClient(
                host, port, node_id=self.node_id,
                ssl_context=self.p2p_client_ssl_context,
                expected_peer_id=node_id,
                expected_cert_fingerprint=fingerprint)
            self._clients[node_id] = client
            try:
                await client.request({"type": "HELLO", "height": self.chain.head.header.height})
            except (P2PError, OSError, EOFError, asyncio.TimeoutError):
                # Peers may start at different times; requests retry lazily.
                pass

    async def update_cert_fingerprints(
            self, fingerprints: dict[str, str] | None) -> int:
        if self.tls_required:
            fingerprints = self._validate_cert_fingerprints(
                fingerprints, require_all_peers=False)
        self.p2p_cert_fingerprints = fingerprints
        closed = 0
        for node_id, client in list(self._clients.items()):
            if fingerprints is not None and node_id not in fingerprints:
                # Revoked peer: remove it entirely. Clearing the expected
                # fingerprint would make the next reconnect fail open.
                self._clients.pop(node_id, None)
                await client.close()
                closed += 1
                continue
            expected = None if fingerprints is None else fingerprints[node_id]
            await client.update_expected_fingerprint(expected)
            if fingerprints is None:
                closed += 1
        if self._server is None:
            return closed
        closed += await self._server.update_cert_fingerprints(fingerprints)
        return closed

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
            applied_txs: set[bytes] = set()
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
                        applied_txs.update(tx.digest() for tx in block.transactions)
                        self._certificates[block.header.height] = cert
                        if self._store is not None:
                            self._store.save_block(
                                block.header.height, block.header.hash_hex(),
                                json.dumps(block.to_dict(), sort_keys=True),
                                json.dumps(cert.to_dict(), sort_keys=True))
                        self._committed_height = block.header.height
                        batch_applied += 1
                        applied += 1
            finally:
                if batch_applied:
                    async with self._lock:
                        self._reset_engine(self.chain.head.header.height + 1, 0)
                        self.mempool = [tx for tx in self.mempool
                                        if tx.digest() not in applied_txs]
                        self._persist_state()
            if batch_applied == 0:
                raise NodeError("peer made no sync progress")
            start = self.chain.head.header.height + 1
            if len(blocks) < self.max_sync_blocks:
                break
        return applied

    def _persist_state(self, *, conn=None) -> None:
        if self._store is None:
            return
        engine_json = json.dumps({
            "locked_block": (self._engine.locked_block.to_dict()
                             if self._engine.locked_block is not None else None),
            "locked_round": self._engine.locked_round,
            "valid_block": (self._engine.valid_block.to_dict()
                            if self._engine.valid_block is not None else None),
            "valid_round": self._engine.valid_round,
            "polka": (self._engine.polka.to_dict()
                      if self._engine.polka is not None else None),
        }, sort_keys=True)
        self._store.save_state(
            height=self._engine.height,
            round_no=self._engine.round,
            committed=self._engine.committed,
            proposal_hash=self._engine.proposal_hash,
            engine_json=engine_json,
            conn=conn,
        )

    async def stop(self) -> None:
        self._stopping = True
        if self._timeout_task is not None:
            self._timeout_task.cancel()
            await asyncio.gather(self._timeout_task, return_exceptions=True)
            self._timeout_task = None
        for task in list(self._background):
            task.cancel()
        if self._background:
            await asyncio.gather(*self._background, return_exceptions=True)
        for client in self._clients.values():
            await client.close()
        if self._server is not None:
            await self._server.stop()
        if self._store is not None:
            self._persist_state()
            self._store.close()
            self._store = None
        if self._vote_journal is not None:
            self._vote_journal.close()
            self._vote_journal = None

    def _proposal_envelope_message(self, height: int, round_no: int,
                                   valid_round: int, block_hash: str) -> bytes:
        return canonical.tagged(PROPOSAL_ENVELOPE_CTX, canonical.canonical_json({
            "chain_id": self.chain.params.chain_id,
            "height": height,
            "round": round_no,
            "valid_round": valid_round,
            "block_hash": block_hash,
            "sender": self.node_id,
        }))

    def _proposal_envelope_signature(self, height: int, round_no: int,
                                     valid_round: int, block_hash: str) -> str:
        if self._hybrid:
            return sign(
                self.key_pair,
                self._proposal_envelope_message(
                    height, round_no, valid_round, block_hash),
                ctx=PROPOSAL_ENVELOPE_CTX)
        return test_signature(
            self.chain.params.chain_id, height, round_no,
            "proposal-envelope", self.node_id,
            block_hash + ":" + str(valid_round))

    def _verify_proposal_envelope(self, sender: str, height: int, round_no: int,
                                  valid_round: int, block_hash: str,
                                  signature: str) -> bool:
        if sender not in self.chain.params.validators:
            return False
        if sender != self._engine.proposer(height, round_no):
            return False
        if self._hybrid:
            validator = self.validator_public_keys.get(sender)
            if validator is None:
                return False
            return validator.verify(
                canonical.tagged(PROPOSAL_ENVELOPE_CTX, canonical.canonical_json({
                    "chain_id": self.chain.params.chain_id,
                    "height": height,
                    "round": round_no,
                    "valid_round": valid_round,
                    "block_hash": block_hash,
                    "sender": sender,
                })),
                signature, ctx=PROPOSAL_ENVELOPE_CTX)
        return signature == test_signature(
            self.chain.params.chain_id, height, round_no,
            "proposal-envelope", sender, block_hash + ":" + str(valid_round))

    def _round_change_message(self, height: int, round_no: int) -> bytes:
        from .. import canonical
        return canonical.tagged(ROUND_CTX, canonical.canonical_json({
            "chain_id": self.chain.params.chain_id,
            "height": height,
            "round": round_no,
            "sender": self.node_id,
        }))

    def _round_change_signature(self, height: int, round_no: int) -> str:
        if self._hybrid:
            return sign(self.key_pair, self._round_change_message(height, round_no),
                        ctx=ROUND_CTX)
        return test_signature(
            self.chain.params.chain_id, height, round_no, "round-change",
            self.node_id, "0" * 64)

    def _verify_round_change(self, sender: str, height: int, round_no: int,
                             signature: str) -> bool:
        if sender not in self.chain.params.validators:
            return False
        if self._hybrid:
            validator = self.validator_public_keys.get(sender)
            if validator is None:
                return False
            from .. import canonical
            message = canonical.tagged(ROUND_CTX, canonical.canonical_json({
                "chain_id": self.chain.params.chain_id,
                "height": height,
                "round": round_no,
                "sender": sender,
            }))
            return validator.verify(message, signature, ctx=ROUND_CTX)
        return signature == test_signature(
            self.chain.params.chain_id, height, round_no, "round-change",
            sender, "0" * 64)

    async def _timeout_loop(self) -> None:
        last_round: tuple[int, int] | None = None
        while not self._stopping:
            await asyncio.sleep(float(self.round_timeout))
            if self._stopping:
                return
            async with self._lock:
                current = (self._engine.height, self._engine.round)
                if current != last_round:
                    # The round changed since the previous tick (commit,
                    # quorum round-change or a peer's ROUND_CHANGE we
                    # followed).  Restart the timer for the new round instead
                    # of firing an immediate stale ROUND_CHANGE: without this
                    # reset, elapsed time is counted across round boundaries
                    # and the timeout fires early for rounds that just began.
                    last_round = current
                    continue
                if self.chain.head.header.height >= self._engine.height:
                    continue
                if self._engine.committed:
                    continue
                try:
                    self._engine.start_round(
                        height=self._engine.height,
                        round=self._engine.round + 1)
                except BFTError:
                    continue
                # A commit or a quorum round-change can jump many rounds at
                # once.  Drop vote buckets for the rounds we skipped so stale
                # votes can never satisfy a future round's threshold.
                advanced = self._engine.round
                self._round_change_votes = {
                    r: bucket for r, bucket in self._round_change_votes.items()
                    if r >= advanced}
                self._persist_state()
                height = self._engine.height
                round_no = self._engine.round
                last_round = (height, round_no)
            await self._broadcast({
                "type": "ROUND_CHANGE", "height": height, "round": round_no,
                "sender": self.node_id,
                "signature": self._round_change_signature(height, round_no)})
            if self._engine.proposer() == self.node_id:
                try:
                    await self._propose_current()
                except Exception:
                    continue

    async def _on_round_change(self, height: int, round_no: int,
                               sender: str) -> None:
        threshold = (len(self.chain.params.validators) - 1) // 3 + 1
        async with self._lock:
            if height != self._engine.height or round_no <= self._engine.round:
                return
            # H4 fix: bucket by exact round so only votes for the same round
            # count toward the threshold.  The old flat dict[str,int] with
            # `value >= round_no` mixed votes from different rounds.
            # Large-jump fix: a quorum for round N > current+1 is valid; drop
            # buckets for all skipped rounds after the jump to prevent stale
            # vote counts from leaking into future rounds.
            bucket = self._round_change_votes.setdefault(round_no, set())
            bucket.add(sender)
            if len(bucket) < threshold:
                return
            try:
                self._engine.start_round(height=height, round=round_no)
            except BFTError:
                return
            # Drop buckets for rounds we skipped, keep only round_no and above.
            self._round_change_votes = {
                r: b for r, b in self._round_change_votes.items() if r >= round_no}
            self._persist_state()
        if self._engine.proposer() == self.node_id:
            await self._propose_current()

    async def _propose_current(self) -> Block | None:
        async with self._lock:
            if self._engine.proposal is not None:
                return self._engine.proposal
            if self._engine.proposer() != self.node_id:
                return None
            known = self._engine.locked_block
            if known is not None:
                block = known
                valid_round = self._engine.locked_round
                polka = self._engine.polka
            else:
                timestamp = max(
                    1, self.chain.head.header.timestamp + 1)
                try:
                    block = self.chain.build_block(
                        tuple(self.mempool), timestamp=timestamp,
                        proposer=self.node_id)
                except ChainError:
                    valid = []
                    trial = self.chain.ledger.clone()
                    for candidate in self.mempool:
                        step = trial.clone()
                        try:
                            step.apply(candidate)
                        except LedgerError:
                            continue
                        trial = step
                        valid.append(candidate)
                    self.mempool = valid
                    if not valid:
                        return None
                    block = self.chain.build_block(
                        tuple(valid), timestamp=timestamp,
                        proposer=self.node_id)
                valid_round = -1
                polka = None
                if self._hybrid:
                    block = Block(
                        replace(block.header,
                                signature=self._proposal_signature(block)),
                        block.transactions)
                else:
                    block = Block(
                        replace(block.header, signature=test_signature(
                            self.chain.params.chain_id, block.header.height, 0,
                            "propose", self.node_id, block.header.hash_hex())),
                        block.transactions)
            try:
                self._engine.propose(
                    block, valid_round=valid_round, polka=polka,
                    allow_reproposal=polka is not None)
            except BFTError:
                return None
            self._persist_state()
        envelope = self._proposal_envelope_signature(
            block.header.height, self._engine.round, valid_round,
            block.header.hash_hex())
        message = {"type": "PROPOSAL", "block": block.to_dict(),
                   "height": block.header.height,
                   "round": self._engine.round,
                   "valid_round": valid_round,
                   "sender": self.node_id,
                   "envelope_signature": envelope}
        if polka is not None:
            message["polka"] = polka.to_dict()
        await self._broadcast(message)
        await self._cast_vote("prevote", block.header.height,
                              self._engine.round, block.header.hash_hex())
        return block

    async def _handle(self, peer: str, message: dict) -> dict | None:
        kind = message.get("type")
        try:
            if kind == "HELLO":
                return {"type": "HELLO_ACK", "height": self.chain.head.header.height}
            if kind == "PROPOSAL":
                block = Block.from_dict(message.get("block", {}))
                valid_round = message.get("valid_round", -1)
                height = message.get("height")
                round_no = message.get("round")
                sender = message.get("sender")
                envelope = message.get("envelope_signature")
                if (isinstance(height, bool) or not isinstance(height, int)
                        or isinstance(round_no, bool) or not isinstance(round_no, int)
                        or isinstance(valid_round, bool)
                        or not isinstance(valid_round, int)
                        or block.header.height != height
                        or not isinstance(sender, str)
                        or not isinstance(envelope, str)
                        or not self._verify_proposal_envelope(
                            sender, height, round_no, valid_round,
                            block.header.hash_hex(), envelope)):
                    return {"type": "ERROR", "error": "invalid proposal envelope"}
                raw_polka = message.get("polka")
                polka = (PolkaCertificate.from_dict(raw_polka)
                         if raw_polka is not None else None)
                self._spawn(self._on_proposal(block, height, round_no, valid_round, polka))
                return {"type": "ACK"}
            if kind == "ROUND_CHANGE":
                height = message.get("height")
                round_no = message.get("round")
                sender = message.get("sender")
                signature = message.get("signature")
                if (isinstance(height, bool) or not isinstance(height, int)
                        or isinstance(round_no, bool)
                        or not isinstance(round_no, int)
                        or not 0 <= height <= 2**63 - 1
                        or not 0 <= round_no <= 2**63 - 1
                        or not isinstance(sender, str)
                        or not isinstance(signature, str)
                        or not self._verify_round_change(
                            sender, height, round_no, signature)):
                    return {"type": "ERROR", "error": "invalid round change"}
                self._spawn(self._on_round_change(height, round_no, sender))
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
            if self._engine.height != height:
                self._reset_engine(height, 0)
            if self._engine.round != 0:
                raise NodeError("use _propose_current for a non-zero round")
            if self._engine.proposer() != self.node_id:
                raise NodeError("local validator is not the proposer")
            block = self.chain.build_block(
                tuple(self.mempool), timestamp=timestamp, proposer=self.node_id)
            signature = test_signature(
                self.chain.params.chain_id, height, 0, "propose",
                self.node_id, block.header.hash_hex()) if not self._hybrid else ""
            block = Block(replace(block.header, signature=signature),
                          block.transactions)
            if self._hybrid:
                block = Block(replace(block.header,
                                      signature=self._proposal_signature(block)),
                              block.transactions)
            self._engine.propose(block)
            self._persist_state()
        envelope = self._proposal_envelope_signature(
            block.header.height, 0, -1, block.header.hash_hex())
        await self._broadcast({"type": "PROPOSAL", "block": block.to_dict(),
                               "height": block.header.height, "round": 0,
                               "valid_round": -1, "sender": self.node_id,
                               "envelope_signature": envelope})
        await self._cast_vote("prevote", block.header.height, 0,
                              block.header.hash_hex())
        return block

    async def _on_proposal(self, block: Block, height: int, round_no: int,
                           valid_round: int = -1,
                           polka: PolkaCertificate | None = None) -> None:
        if not self._verify_proposal(block):
            return
        if height != block.header.height:
            return
        async with self._lock:
            if height == self._engine.height and round_no != self._engine.round:
                return
            if block.header.height <= self.chain.head.header.height:
                return
            if block.header.height > self._engine.height:
                if (block.header.height > self._engine.height + 1
                        or block.header.chain_id != self.chain.params.chain_id
                        or block.header.proposer != self._engine.proposer(
                            block.header.height, 0)
                        or round_no != 0 or valid_round != -1 or polka is not None
                        or block.header.height in self._pending_proposals
                        or len(self._pending_proposals) >= 2):
                    return
                self._pending_proposals[block.header.height] = block
                return
            if self._engine.proposal is not None:
                return
            try:
                self.chain.validate_block(block)
                if polka is not None:
                    for vote in polka.prevotes:
                        if not self._verify_vote(vote):
                            return
                self._engine.propose(block, valid_round=valid_round,
                                     polka=polka,
                                     allow_reproposal=polka is not None)
                self._persist_state()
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
                signature=(self._vote_signature(phase, height, round_no, block_hash)
                           if self._hybrid else test_signature(
                               self.chain.params.chain_id, height, round_no,
                               phase, self.node_id, block_hash)),
            )
            self._engine.add_vote(vote)
            if self._store is not None:
                try:
                    with self._store.transaction() as conn:
                        self._store.save_vote(
                            height=height, round_no=round_no, phase=phase,
                            validator=self.node_id, block_hash=block_hash,
                            signature=vote.signature, conn=conn)
                        self._persist_state(conn=conn)
                except Exception:
                    marker.discard(key)
                    return
            else:
                self._persist_state()
        await self._broadcast({"type": "VOTE", "vote": vote.to_dict()})
        await self._maybe_advance()

    async def _on_vote(self, vote: Vote) -> None:
        if not self._verify_vote(vote):
            return
        async with self._lock:
            try:
                self._engine.add_vote(vote)
            except BFTError:
                return
            if self._store is not None:
                with self._store.transaction() as conn:
                    self._store.save_vote(
                        height=vote.height, round_no=vote.round, phase=vote.phase,
                        validator=vote.validator, block_hash=vote.block_hash,
                        signature=vote.signature, conn=conn)
                    self._persist_state(conn=conn)
            else:
                self._persist_state()
        await self._maybe_advance()

    async def _maybe_advance(self) -> None:
        block = None
        async with self._lock:
            if self._engine.proposal is None:
                return
            if self._engine.has_prevote_quorum():
                # Lock and retain the Polka proof even if this node never sees
                # a local precommit quorum before the round timeout.
                self._engine.prevote_certificate()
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
                        signature=(self._vote_signature(
                            "precommit", self._engine.height, self._engine.round,
                            self._engine.proposal_hash) if self._hybrid else
                            test_signature(
                                self.chain.params.chain_id, self._engine.height,
                                self._engine.round, "precommit", self.node_id,
                                self._engine.proposal_hash)),
                    )
                    self._engine.add_vote(vote)
                    if self._store is not None:
                        with self._store.transaction() as conn:
                            self._store.save_vote(
                                height=self._engine.height, round_no=self._engine.round,
                                phase="precommit", validator=self.node_id,
                                block_hash=self._engine.proposal_hash,
                                signature=vote.signature, conn=conn)
                            self._persist_state(conn=conn)
                    else:
                        self._persist_state()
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
            if self._store is not None:
                with self._store.transaction() as conn:
                    self._store.save_block(
                        proposal.header.height, proposal.header.hash_hex(),
                        json.dumps(proposal.to_dict(), sort_keys=True),
                        json.dumps(certificate.to_dict(), sort_keys=True),
                        conn=conn)
                    self._persist_state(conn=conn)
            else:
                self._persist_state()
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
            included = {tx.digest() for tx in block.transactions}
            self.mempool = [tx for tx in self.mempool if tx.digest() not in included]
            if self._store is not None:
                with self._store.transaction() as conn:
                    self._store.save_block(
                        block.header.height, block.header.hash_hex(),
                        json.dumps(block.to_dict(), sort_keys=True),
                        json.dumps(certificate.to_dict(), sort_keys=True),
                        conn=conn)
                    self._committed_height = block.header.height
                    self._reset_engine(block.header.height + 1, 0)
                    self._persist_state(conn=conn)
            else:
                self._committed_height = block.header.height
                self._reset_engine(block.header.height + 1, 0)
                self._persist_state()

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
        for vote in precommits:
            if vote.validator not in self.chain.params.validators:
                raise NodeError("certificate contains a non-validator vote")
            if not self._verify_vote(vote):
                raise NodeError("certificate contains an invalid vote signature")

    async def _broadcast(self, message: dict) -> None:
        clients = list(self._clients.items())
        if not clients:
            return
        async def send(node_id, client):
            try:
                await asyncio.wait_for(
                    client.request(message),
                    timeout=max(0.1, min(1.0, float(self.round_timeout) / 2)))
            except (P2PError, OSError, EOFError, asyncio.TimeoutError):
                return
        for node_id, client in clients:
            self._spawn(send(node_id, client))

    def _reset_engine(self, height: int, round_no: int) -> None:
        self._engine = BFTEngine(
            chain_id=self.chain.params.chain_id,
            validators=self.chain.params.validators,
            height=height,
            round=round_no,
            journal=self._vote_journal,
        )
        self._prevote_sent.clear()
        self._precommit_sent.clear()
        self._round_change_votes.clear()
        pending = self._pending_proposals.pop(height, None)
        if pending is not None:
            self._spawn(self._on_proposal(pending, height, 0))
