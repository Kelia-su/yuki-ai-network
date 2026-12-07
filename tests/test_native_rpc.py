"""Exercise the real socket boundary and canonical inclusion after rollback."""
import json
import threading
from decimal import Decimal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from yuki import SIGNATURE_SUITE, canonical, units
from yuki.accounts import TransferEnvelope, registration_message
from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode
from yuki.native_rpc import make_server
from yuki.exchange_sandbox import ExchangeSandbox


def test_rpc_signed_transfer_inclusion_restart_and_reorg(tmp_path):
    producer = HybridKeyPair.generate()
    node = NativeNode(tmp_path / "rpc.db", network="yuki-testnet", producer_key=producer)
    server = make_server(node)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:" + str(server.server_port)

    def call(path, payload=None):
        request = Request(base + path, data=None if payload is None else json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            return json.load(response)

    def register(key):
        proof = key.sign(registration_message(key.public_key, network=node.network,
                         suite=SIGNATURE_SUITE, activation_height=node.status()["height"]),
                         ctx=canonical.MLDSA_CTX_POP)
        return bytes.fromhex(call("/register", {"public_key": key.public_key.to_bytes().hex(),
                                               "proof": proof.to_bytes().hex()})["address"])

    try:
        alice_key, bob_key = HybridKeyPair.generate(), HybridKeyPair.generate()
        alice, bob = register(alice_key), register(bob_key)
        node.testnet_faucet(alice, Decimal("10"))
        node.produce_block()  # target rollback snapshot contains accounts/funding
        envelope = TransferEnvelope(sender=alice, recipient=bob, amount=Decimal("2"),
                                    fee=Decimal("0"), nonce=0, expiry_height=100, key_version=1)
        signed = {"envelope": envelope.to_bytes().hex(), "signature": alice_key.sign(
                  envelope.signing_message(), ctx=envelope.signing_ctx()).to_bytes().hex()}
        sandbox = ExchangeSandbox(tmp_path / "exchange.db", base, confirmations=2)
        sandbox.enqueue_withdrawal("withdrawal-1", signed["envelope"], signed["signature"])
        receipt = sandbox.broadcast("withdrawal-1")
        sandbox.close()
        sandbox = ExchangeSandbox(tmp_path / "exchange.db", base, confirmations=2)
        assert sandbox.broadcast("withdrawal-1") == receipt
        assert call("/transfer", signed) == receipt
        txid = receipt["txid"]
        assert call("/transaction/" + txid)["confirmations"] == 0
        assert sandbox.observe_deposit(txid, bob.hex())["state"] == "pending"
        node.produce_block()
        view = call("/transaction/" + txid)
        assert view["status"] == "included" and view["confirmations"] == 1
        assert call("/account/" + alice.hex())["next_nonce"] == 1
        assert call("/block/2")["hash"] == view["block_hash"]
        node.produce_block()
        assert call("/transaction/" + txid)["confirmations"] == 2
        assert sandbox.observe_deposit(txid, bob.hex())["state"] == "credited"
        assert sandbox.observe_deposit(txid, bob.hex())["state"] == "credited"
        assert sandbox.db.execute("SELECT COUNT(*) FROM deposits").fetchone()[0] == 1
        node.rollback_to(1)
        assert sandbox.observe_deposit(txid, bob.hex())["state"] == "reverted"
        assert call("/transaction/" + txid)["status"] == "reverted"
        assert call("/transaction/" + txid)["confirmations"] == 0
        call("/transfer", signed)
        node.produce_block()
        assert call("/transaction/" + txid)["confirmations"] == 1
        with pytest.raises(HTTPError) as error:
            call("/faucet", {"amount": "999"})
        assert error.value.code == 404
        with pytest.raises(HTTPError):
            call("/transfer", {**signed, "signature": "00"})
        sandbox.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        node.store.close()
    restored = NativeNode(tmp_path / "rpc.db", network="yuki-testnet", producer_key=producer)
    assert restored.account(bob).balance == Decimal("2")
    restored.store.close()


def test_rpc_loopback_only(tmp_path):
    with pytest.raises(ValueError):
        make_server(None, "0.0.0.0")


def test_sandbox_withdrawal_lifecycle_reorg_resend_and_identity_pin(tmp_path):
    producer = HybridKeyPair.generate()
    node = NativeNode(tmp_path / "rpc.db", network="yuki-testnet", producer_key=producer)
    other = NativeNode(tmp_path / "other.db", network="yuki-testnet",
                       producer_key=HybridKeyPair.generate())
    server = make_server(node)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = "http://127.0.0.1:" + str(server.server_port)

    def register(key):
        proof = key.sign(registration_message(key.public_key, network=node.network,
                         suite=SIGNATURE_SUITE, activation_height=node.status()["height"]),
                         ctx=canonical.MLDSA_CTX_POP)
        return node.register(key.public_key, proof)

    sandbox = None
    try:
        hot_key, user_key = HybridKeyPair.generate(), HybridKeyPair.generate()
        hot, user = register(hot_key), register(user_key)
        node.testnet_faucet(hot, Decimal("10"))
        node.produce_block()  # height 1 snapshot: accounts and hot-wallet funding
        envelope = TransferEnvelope(sender=hot, recipient=user, amount=Decimal("4"),
                                    fee=Decimal("0"), nonce=0, expiry_height=100, key_version=1)
        signature = hot_key.sign(envelope.signing_message(), ctx=envelope.signing_ctx())
        sandbox = ExchangeSandbox(tmp_path / "exchange.db", base, confirmations=2)
        txid = sandbox.enqueue_withdrawal("w-1", envelope.to_bytes().hex(), signature.to_bytes().hex())
        assert sandbox.observe_withdrawal("w-1")["state"] == "queued"
        assert sandbox.broadcast("w-1")["txid"] == txid
        assert sandbox.observe_withdrawal("w-1")["state"] == "accepted"
        node.produce_block()  # height 2 includes it
        seen = sandbox.observe_withdrawal("w-1")
        assert seen["state"] == "included" and seen["confirmations"] == 1
        node.produce_block()
        confirmed = sandbox.observe_withdrawal("w-1")
        assert confirmed["state"] == "confirmed" and confirmed["block_hash"] == seen["block_hash"]
        # A lost-response retry must not regress an observed confirmation.
        sandbox.broadcast("w-1")
        assert sandbox.db.execute("SELECT state FROM withdrawals WHERE request_id='w-1'").fetchone()[0] == "confirmed"

        node.rollback_to(1)
        reverted = sandbox.observe_withdrawal("w-1")
        assert reverted["state"] == "reverted" and reverted["confirmations"] == 0
        assert node.account(user).balance == units.ZERO
        assert sandbox.broadcast("w-1")["txid"] == txid  # original bytes only
        assert sandbox.observe_withdrawal("w-1")["state"] == "accepted"
        node.produce_block()
        node.produce_block()
        assert sandbox.observe_withdrawal("w-1")["state"] == "confirmed"
        assert node.account(user).balance == Decimal("4")
        state = node.reconcile()
        assert state["reconciled"] is True and state["mint_sources_reconciled"] is True
        assert sandbox.observe_deposit(txid, user.hex())["state"] == "credited"

        # A different chain behind the same loopback port must not be observed.
        before = sandbox.db.execute("SELECT * FROM withdrawals").fetchall()
        server.node = other
        with pytest.raises(ValueError, match="identity changed"):
            sandbox.observe_withdrawal("w-1")
        with pytest.raises(ValueError, match="identity changed"):
            sandbox.observe_deposit(txid, user.hex())
        with pytest.raises(ValueError, match="identity changed"):
            sandbox.broadcast("w-1")
        assert sandbox.db.execute("SELECT * FROM withdrawals").fetchall() == before
        server.node = node
        assert sandbox.observe_withdrawal("w-1")["state"] == "confirmed"
    finally:
        if sandbox is not None:
            sandbox.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        node.store.close()
        other.store.close()
