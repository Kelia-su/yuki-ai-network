"""Four-node networked BFT prototype test."""
from __future__ import annotations

import asyncio
import datetime
import hashlib
import ssl

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from yuki.consensus.chain import Chain, ChainParams
from yuki.consensus.node import ConsensusNode, NodeError, test_signature as make_test_signature
from yuki.consensus.p2p import P2PClient, certificate_fingerprint
from yuki.consensus.signing import TX_CTX, Validator, validator_id
from yuki.crypto.hybrid import HybridKeyPair
from yuki.consensus.types import CommitCertificate, Transaction, Vote


def digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def params() -> ChainParams:
    return ChainParams(chain_id=7, validators=tuple(digest(f"val{i}") for i in range(4)))


async def wait_height(nodes, height: int, timeout: float = 8.0) -> None:
    async def wait_one(node):
        deadline = asyncio.get_running_loop().time() + timeout
        while node.chain.head.header.height < height:
            if asyncio.get_running_loop().time() > deadline:
                raise TimeoutError(
                    f"{node.node_id} stuck at {node.chain.head.header.height}")
            await asyncio.sleep(0.02)
    await asyncio.gather(*(wait_one(node) for node in nodes))


async def scenario() -> None:
    p = params()
    balances = {digest("alice"): 100}
    nodes = [
        ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False)
        for i in range(4)
    ]
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        # Height 1, round 0: proposer is validators[1].
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        hashes = {node.chain.head.header.hash_hex() for node in nodes}
        roots = {node.chain.ledger.root_hex() for node in nodes}
        assert len(hashes) == 1
        assert len(roots) == 1
        assert all(node.chain.head.header.height == 1 for node in nodes)
    finally:
        for node in nodes:
            await node.stop()


async def sync_scenario() -> None:
    p = params()
    balances = {digest("alice"): 100}
    source_chain = Chain.genesis(p, balances, require_signatures=False)
    block = source_chain.produce_block(
        (), timestamp=1, proposer=p.validators[1])
    votes = tuple(
        Vote(chain_id=7, validator=p.validators[i], height=1,
             block_hash=block.header.hash_hex(), round=0, phase="precommit",
             signature=make_test_signature(7, 1, 0, "precommit", p.validators[i],
                                      block.header.hash_hex()))
        for i in range(3))
    source = ConsensusNode(source_chain, 0, port=0, tls_required=False)
    source._certificates[1] = CommitCertificate(
        chain_id=7, height=1, round=0, block_hash=block.header.hash_hex(),
        votes=votes)
    target = ConsensusNode(Chain.genesis(p, balances, require_signatures=False), 2, port=0, tls_required=False)
    try:
        await source.start()
        await target.start()
        await target.connect_peers({source.node_id: (source.host, source.port)})
        assert await target.sync_from(source.node_id) == 1
        assert target.chain.head.header.hash_hex() == source.chain.head.header.hash_hex()
        assert target.chain.ledger.root_hex() == source.chain.ledger.root_hex()
    finally:
        await target.stop()
        await source.stop()


def test_production_node_requires_tls_and_mtls():
    p = params()
    chain = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    with pytest.raises(NodeError):
        ConsensusNode(chain, 0)


def _production_tls_contexts() -> tuple[ssl.SSLContext, ssl.SSLContext]:
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.verify_mode = ssl.CERT_REQUIRED
    server_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    client_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_ctx.check_hostname = False
    client_ctx.verify_mode = ssl.CERT_REQUIRED
    client_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return server_ctx, client_ctx


def _production_validator_fixtures():
    keys = [HybridKeyPair.generate() for _ in range(4)]
    ids = tuple(validator_id(key.public_key) for key in keys)
    validators = {vid: Validator(vid, key.public_key)
                  for vid, key in zip(ids, keys)}
    p = ChainParams(chain_id=7, validators=ids)
    return keys, ids, validators, p


def test_production_node_rejects_missing_incomplete_extra_and_invalid_fingerprints():
    keys, ids, validators, p = _production_validator_fixtures()
    server_ctx, client_ctx = _production_tls_contexts()
    peer_pins = {ids[i]: digest(f"cert-{i}") for i in range(1, 4)}

    def make_node(fingerprints):
        chain = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
        return ConsensusNode(
            chain, 0,
            key_pair=keys[0],
            validator_public_keys=validators,
            p2p_ssl_context=server_ctx,
            p2p_client_ssl_context=client_ctx,
            p2p_require_tls_identity=True,
            p2p_cert_fingerprints=fingerprints,
            tls_required=True,
        )

    # Missing or empty fingerprint maps must fail closed.
    with pytest.raises(NodeError):
        make_node(None)
    with pytest.raises(NodeError):
        make_node({})
    # Incomplete map (missing one peer validator) must fail.
    with pytest.raises(NodeError):
        make_node({ids[1]: peer_pins[ids[1]], ids[2]: peer_pins[ids[2]]})
    # Extra unknown validator must fail.
    with pytest.raises(NodeError):
        make_node({**peer_pins, digest("unknown-validator"): "a" * 64})
    # Invalid fingerprint formats must fail (uppercase, wrong length, non-hex, non-str).
    for bad_fp in ("A" * 64, "a" * 63, "a" * 65, "g" * 64, "", None, 12345):
        with pytest.raises(NodeError):
            make_node({**peer_pins, ids[1]: bad_fp})

    # Complete map for every OTHER validator (without self) succeeds.
    node_peers_only = make_node(peer_pins)
    assert node_peers_only.p2p_cert_fingerprints == peer_pins

    # Full map including self (with valid lowercase hex) also succeeds.
    all_pins = {**peer_pins, ids[0]: digest("cert-0")}
    node_with_self = make_node(all_pins)
    assert node_with_self.p2p_cert_fingerprints == all_pins


def test_production_connect_peers_fails_closed_on_incomplete_pins():
    keys, ids, validators, p = _production_validator_fixtures()
    server_ctx, client_ctx = _production_tls_contexts()
    peer_pins = {ids[i]: digest(f"cert-{i}") for i in range(1, 4)}
    chain = Chain.genesis(p, {digest("alice"): 100}, require_signatures=False)
    node = ConsensusNode(
        chain, 0,
        key_pair=keys[0],
        validator_public_keys=validators,
        p2p_ssl_context=server_ctx,
        p2p_client_ssl_context=client_ctx,
        p2p_require_tls_identity=True,
        p2p_cert_fingerprints=dict(peer_pins),
        tls_required=True,
    )

    async def scenario():
        # Clearing the fingerprint map after construction must fail closed.
        node.p2p_cert_fingerprints = None
        with pytest.raises(NodeError):
            await node.connect_peers({ids[1]: ("127.0.0.1", 1)})
        assert node._clients == {}

        # Dropping one peer fingerprint must fail closed.
        node.p2p_cert_fingerprints = {ids[1]: peer_pins[ids[1]]}
        with pytest.raises(NodeError):
            await node.connect_peers({ids[1]: ("127.0.0.1", 1)})
        assert node._clients == {}

        # Unknown peer not present in the complete pin map must fail closed.
        node.p2p_cert_fingerprints = dict(peer_pins)
        with pytest.raises(NodeError):
            await node.connect_peers({digest("rogue"): ("127.0.0.1", 1)})
        assert node._clients == {}

        # Production update_cert_fingerprints must reject None (fail-open).
        with pytest.raises(NodeError):
            await node.update_cert_fingerprints(None)

    asyncio.run(scenario())


def _issue_validator_cert(tmp_path, name: str, ou: str, ca_key, ca_cert):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, name),
        x509.NameAttribute(NameOID.ORGANIZATIONAL_UNIT_NAME, ou),
    ])
    cert = (x509.CertificateBuilder().subject_name(subject)
            .issuer_name(ca_cert.subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
            .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(ca_key, hashes.SHA256()))
    cert_path = tmp_path / f"{name}.pem"
    key_path = tmp_path / f"{name}.key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption()))
    fp = certificate_fingerprint(cert.public_bytes(serialization.Encoding.DER))
    assert fp is not None
    return cert_path, key_path, fp


def test_production_mtls_nodes_connect_with_complete_pins(tmp_path):
    keys, ids, validators, p = _production_validator_fixtures()
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "node-mtls-ca")])
    ca_cert = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
               .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
               .not_valid_before(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
               .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1))
               .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
               .sign(ca_key, hashes.SHA256()))
    ca_path = tmp_path / "ca.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))

    cert0, key0, fp0 = _issue_validator_cert(tmp_path, "val0", ids[0], ca_key, ca_cert)
    cert1, key1, fp1 = _issue_validator_cert(tmp_path, "val1", ids[1], ca_key, ca_cert)
    all_fps = {ids[0]: fp0, ids[1]: fp1, ids[2]: digest("val2"), ids[3]: digest("val3")}

    def make_contexts(cert_path, key_path):
        s_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        s_ctx.verify_mode = ssl.CERT_REQUIRED
        s_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        s_ctx.load_verify_locations(ca_path)
        s_ctx.load_cert_chain(cert_path, key_path)
        c_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        c_ctx.check_hostname = False
        c_ctx.verify_mode = ssl.CERT_REQUIRED
        c_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        c_ctx.load_verify_locations(ca_path)
        c_ctx.load_cert_chain(cert_path, key_path)
        return s_ctx, c_ctx

    s0, c0 = make_contexts(cert0, key0)
    s1, c1 = make_contexts(cert1, key1)
    pins0 = {vid: fp for vid, fp in all_fps.items() if vid != ids[0]}
    pins1 = {vid: fp for vid, fp in all_fps.items() if vid != ids[1]}
    node0 = ConsensusNode(
        Chain.genesis(p, {digest("alice"): 100}, require_signatures=False), 0,
        key_pair=keys[0], validator_public_keys=validators,
        p2p_ssl_context=s0, p2p_client_ssl_context=c0,
        p2p_require_tls_identity=True, p2p_cert_fingerprints=pins0,
        tls_required=True, port=0, round_timeout=0,
    )
    node1 = ConsensusNode(
        Chain.genesis(p, {digest("alice"): 100}, require_signatures=False), 1,
        key_pair=keys[1], validator_public_keys=validators,
        p2p_ssl_context=s1, p2p_client_ssl_context=c1,
        p2p_require_tls_identity=True, p2p_cert_fingerprints=pins1,
        tls_required=True, port=0, round_timeout=0,
    )

    async def scenario():
        try:
            await node0.start()
            await node1.start()
            await node0.connect_peers({node1.node_id: (node1.host, node1.port)})
            client = node0._clients[node1.node_id]
            assert client.expected_cert_fingerprint == fp1
            reply = await client.request({"type": "HELLO", "height": 0})
            assert reply["type"] == "HELLO_ACK"
            # Revoking peer 1 removes its outbound client rather than unpinning it.
            remaining = {vid: fp for vid, fp in pins0.items() if vid != ids[1]}
            closed = await node0.update_cert_fingerprints(remaining)
            assert closed >= 1
            assert node1.node_id not in node0._clients
        finally:
            await node0.stop()
            await node1.stop()

    asyncio.run(scenario())


def test_revoked_outbound_client_is_removed_not_unpinned():
    p = params()
    node = ConsensusNode(
        Chain.genesis(p, {digest("alice"): 100}, require_signatures=False),
        0, tls_required=False)

    class FakeClient:
        closed = False
        expected = "old-fingerprint"

        async def close(self):
            self.closed = True

        async def update_expected_fingerprint(self, fingerprint):
            self.expected = fingerprint

    client = FakeClient()
    node._clients["peer-b"] = client

    async def scenario():
        await node.update_cert_fingerprints({})
        assert "peer-b" not in node._clients
        assert client.closed is True
        assert client.expected == "old-fingerprint"

    asyncio.run(scenario())


def test_peer_block_sync():
    asyncio.run(sync_scenario())


async def multi_height_scenario() -> None:
    p = params()
    balances = {digest("alice"): 100}
    nodes = [ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False) for i in range(4)]
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        # height 2 proposer is validators[2].
        await nodes[2].propose(timestamp=2)
        await wait_height(nodes, 2)
        assert len({n.chain.head.header.hash_hex() for n in nodes}) == 1
        assert all(n.chain.head.header.height == 2 for n in nodes)
    finally:
        for node in nodes:
            await node.stop()


async def forged_commit_scenario() -> None:
    p = params()
    target = ConsensusNode(Chain.genesis(p, {digest("alice"): 100}, require_signatures=False), 0, port=0, tls_required=False)
    client = None
    try:
        await target.start()
        block = target.chain.build_block((), timestamp=1, proposer=p.validators[1])
        client = P2PClient("127.0.0.1", target.port, node_id=p.validators[0])
        response = await client.request({
            "type": "COMMIT", "block": block.to_dict()})
        assert response["type"] == "ERROR"
        await asyncio.sleep(0.1)
        assert target.chain.head.header.height == 0
    finally:
        if client is not None:
            await client.close()
        await target.stop()


async def transaction_scenario() -> None:
    p = params()
    alice, bob = digest("alice"), digest("bob")
    nodes = [ConsensusNode(Chain.genesis(p, {alice: 100}, require_signatures=False), i, port=0, tls_required=False)
             for i in range(4)]
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        nodes[1].submit_transaction(Transaction(
            tx_type="TRANSFER", chain_id=7, nonce=0, sender=alice,
            payload={"to": bob, "amount": 25}))
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        assert all(node.chain.ledger.balance(alice) == 75 for node in nodes)
        assert all(node.chain.ledger.balance(bob) == 25 for node in nodes)
        assert nodes[1].mempool == []
    finally:
        for node in nodes:
            await node.stop()


async def settlement_scenario() -> None:
    authority_key = HybridKeyPair.generate()
    authority = digest("settlement-authority")
    worker, treasury, audit, founder = (digest("worker"), digest("treasury"),
                                        digest("audit"), digest("founder"))
    p = ChainParams(chain_id=7, validators=params().validators,
                    settlement_authority=authority, treasury_account=treasury,
                    audit_account=audit, founder_account=founder,
                    settlement_cap=10000)
    nodes = [ConsensusNode(Chain.genesis(
        p, {authority: 10000}, account_keys={authority: authority_key.public_key},
        require_signatures=True), i, port=0, tls_required=False)
        for i in range(4)]
    payload = {"work_id": "c" * 64, "manifest_digest": "c" * 64,
               "worker": worker, "work": 9800,
               "treasury_account": treasury, "treasury": 100,
               "audit_account": audit, "audit": 90,
               "founder_account": founder, "founder": 10}
    unsigned = Transaction(tx_type="SETTLE", chain_id=7, nonce=0,
                           sender=authority, payload=payload)
    signed = Transaction(
        tx_type="SETTLE", chain_id=7, nonce=0, sender=authority, payload=payload,
        signature=authority_key.sign(
            unsigned.signing_digest(), ctx=TX_CTX).to_bytes().hex())
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        nodes[1].submit_transaction(signed)
        await nodes[1].propose(timestamp=1)
        await wait_height(nodes, 1)
        for node in nodes:
            assert node.chain.ledger.balance(worker) == 9800
            assert node.chain.ledger.balance(treasury) == 100
            assert node.chain.ledger.balance(audit) == 90
            assert node.chain.ledger.balance(founder) == 10
            assert node.chain.ledger.balance(authority) == 0
    finally:
        for node in nodes:
            await node.stop()


def test_four_nodes_settle_work_treasury_audit_founder():
    asyncio.run(settlement_scenario())


def test_four_nodes_settle_a_transfer():
    asyncio.run(transaction_scenario())


def test_commit_without_finality_certificate_is_rejected():
    asyncio.run(forged_commit_scenario())


async def timeout_scenario() -> None:
    p = params()
    balances = {digest("alice"): 100}
    nodes = [ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False,
                           round_timeout=0.3) for i in range(4)]
    try:
        for node in nodes:
            await node.start()
        endpoints = {node.node_id: (node.host, node.port) for node in nodes}
        for node in nodes:
            await node.connect_peers(endpoints)
        # Height 1, round 0 proposer is validators[1]. Take it offline.
        await nodes[1].stop()
        await wait_height([nodes[0], nodes[2], nodes[3]], 1, timeout=8.0)
        hashes = {node.chain.head.header.hash_hex()
                  for node in (nodes[0], nodes[2], nodes[3])}
        assert len(hashes) == 1
        assert all(node.chain.head.header.height == 1
                   for node in (nodes[0], nodes[2], nodes[3]))
    finally:
        for node in nodes:
            await node.stop()


def test_round_timeout_changes_proposer_after_offline_leader():
    asyncio.run(timeout_scenario())


def test_two_consecutive_blocks_commit():
    asyncio.run(multi_height_scenario())


def test_four_nodes_commit_one_block():
    asyncio.run(scenario())


async def run_with_offline(offline_count: int) -> list[ConsensusNode]:
    p = params()
    balances = {digest("alice"): 100}
    nodes = [ConsensusNode(Chain.genesis(p, balances, require_signatures=False), i, port=0, tls_required=False) for i in range(4)]
    for node in nodes:
        await node.start()
    endpoints = {node.node_id: (node.host, node.port) for node in nodes}
    for node in nodes:
        await node.connect_peers(endpoints)
    for node in nodes[4 - offline_count:]:
        await node.stop()
    try:
        await nodes[1].propose(timestamp=1)
        if offline_count == 1:
            await wait_height(nodes[:3], 1)
        else:
            await asyncio.sleep(0.8)
            assert all(node.chain.head.header.height == 0 for node in nodes[:2])
    finally:
        for node in nodes:
            await node.stop()
    return nodes


def test_one_validator_offline_still_commits():
    asyncio.run(run_with_offline(1))


def test_two_validators_offline_stall_without_commit():
    asyncio.run(run_with_offline(2))
