"""P2P transport tests for the consensus prototype."""
from __future__ import annotations

import asyncio
import datetime
import ssl

import pytest

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from yuki.consensus.p2p import (
    validator_identity_from_cert,
    certificate_fingerprint,
    MAX_FRAME,
    P2PClient,
    P2PError,
    P2PServer,
    encode_frame,
    read_frame,
)


def test_frame_round_trip_and_limits():
    async def scenario():
        frame = encode_frame({"type": "PING", "value": 1})
        assert int.from_bytes(frame[:4], "big") == len(frame) - 4
        reader = asyncio.StreamReader()
        reader.feed_data(frame)
        reader.feed_eof()
        assert await read_frame(reader) == {"type": "PING", "value": 1}
        with pytest.raises(P2PError):
            encode_frame({"bad": object()})
        with pytest.raises(P2PError):
            encode_frame({"big": "x" * (MAX_FRAME + 1)})

    asyncio.run(scenario())


def test_request_response_and_broadcast():
    async def scenario():
        received = []

        async def handler(peer, message):
            received.append((peer, message))
            if message.get("type") == "PING":
                return {"type": "PONG", "nonce": message.get("nonce")}
            return None

        server = P2PServer("127.0.0.1", 0, node_id="server", handler=handler)
        await server.start()
        port = server.bound_port
        clients = [
            P2PClient("127.0.0.1", port, node_id=f"client-{i}")
            for i in range(2)
        ]
        try:
            for i, client in enumerate(clients):
                response = await client.request({"type": "PING", "nonce": i})
                assert response["type"] == "PONG" and response["nonce"] == i
            # Both clients have sent a frame, so the server has registered them.
            assert await server.broadcast({"type": "BLOCK", "height": 1}) == 2
            for client in clients:
                message = await asyncio.wait_for(client.receive(), timeout=2)
                assert message == {"type": "BLOCK", "height": 1}
            assert len(received) == 2
        finally:
            for client in clients:
                await client.close()
            await server.stop()

    asyncio.run(scenario())


def test_client_reconnects_after_peer_restart():
    async def scenario():
        async def handler(peer, message):
            return {"type": "PONG"}

        first = P2PServer("127.0.0.1", 0, node_id="first", handler=handler)
        await first.start()
        port = first.bound_port
        client = P2PClient("127.0.0.1", port, node_id="client")
        second = None
        try:
            assert (await client.request({"type": "PING"}))["type"] == "PONG"
            await first.stop()
            second = P2PServer("127.0.0.1", port, node_id="second",
                               handler=handler)
            await second.start()
            # First request may see the old EOF and reset; retry must reconnect.
            for _ in range(2):
                try:
                    response = await client.request({"type": "PING"})
                    break
                except P2PError:
                    continue
            else:
                raise AssertionError("client did not reconnect")
            assert response["type"] == "PONG"
        finally:
            await client.close()
            if second is not None:
                await second.stop()
            await first.stop()

    asyncio.run(scenario())


def test_tls_request_response(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
            .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1))
            .sign(key, hashes.SHA256()))
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption()))
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(cert_path, key_path)
    client_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_ctx.check_hostname = False
    client_ctx.verify_mode = ssl.CERT_NONE

    async def scenario():
        async def handler(peer, message):
            return {"type": "PONG"}
        server = P2PServer("127.0.0.1", 0, node_id="server", handler=handler,
                           ssl_context=server_ctx)
        await server.start()
        client = P2PClient("127.0.0.1", server.bound_port, node_id="client",
                           ssl_context=client_ctx)
        try:
            response = await client.request({"type": "PING"})
            assert response["type"] == "PONG"
        finally:
            await client.close()
            await server.stop()

    asyncio.run(scenario())


def test_malformed_frame_is_rejected():
    async def scenario():
        reader = asyncio.StreamReader()
        reader.feed_data((0).to_bytes(4, "big"))
        reader.feed_eof()
        with pytest.raises(P2PError):
            await read_frame(reader)

        reader = asyncio.StreamReader()
        reader.feed_data((MAX_FRAME + 1).to_bytes(4, "big"))
        reader.feed_eof()
        with pytest.raises(P2PError):
            await read_frame(reader)

    asyncio.run(scenario())


def _make_cert(tmp_path, name, ou, ca_key, ca_cert):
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
    return cert_path, key_path


def test_mtls_certificate_identity_must_match_node_id(tmp_path):
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-ca")])
    ca_cert = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
               .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
               .not_valid_before(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
               .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1))
               .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
               .sign(ca_key, hashes.SHA256()))
    ca_path = tmp_path / "ca.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    valid_id = "a" * 64
    other_id = "b" * 64
    server_cert, server_key = _make_cert(tmp_path, "server", "server", ca_key, ca_cert)
    client_cert, client_key = _make_cert(tmp_path, "client", valid_id, ca_key, ca_cert)
    rogue_cert, rogue_key = _make_cert(tmp_path, "rogue", other_id, ca_key, ca_cert)

    def contexts(cert, key):
        client_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        client_ctx.check_hostname = False
        client_ctx.verify_mode = ssl.CERT_REQUIRED
        client_ctx.load_verify_locations(ca_path)
        client_ctx.load_cert_chain(cert, key)
        return client_ctx

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(server_cert, server_key)
    server_ctx.verify_mode = ssl.CERT_REQUIRED
    server_ctx.load_verify_locations(ca_path)
    good_ctx = contexts(client_cert, client_key)
    rogue_ctx = contexts(rogue_cert, rogue_key)

    async def scenario():
        async def handler(peer, message):
            return {"type": "PONG", "peer": peer}
        server = P2PServer("127.0.0.1", 0, node_id="server", handler=handler,
                           allowed_node_ids={valid_id}, ssl_context=server_ctx,
                           require_tls_identity=True)
        await server.start()
        port = server.bound_port
        good = P2PClient("127.0.0.1", port, node_id=valid_id,
                         ssl_context=good_ctx)
        rogue = P2PClient("127.0.0.1", port, node_id=valid_id,
                          ssl_context=rogue_ctx)
        try:
            assert (await good.request({"type": "PING"}))["type"] == "PONG"
            with pytest.raises(P2PError):
                await rogue.request({"type": "PING"})
        finally:
            await good.close()
            await rogue.close()
            await server.stop()

    asyncio.run(scenario())


def test_certificate_fingerprint_pinning_rotation_and_revocation(tmp_path):
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "pin-ca")])
    ca_cert = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
               .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
               .not_valid_before(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
               .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1))
               .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
               .sign(ca_key, hashes.SHA256()))
    ca_path = tmp_path / "pin-ca.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    vid = "c" * 64
    server_cert, server_key = _make_cert(tmp_path, "pin-server", "server", ca_key, ca_cert)
    old_cert, old_key = _make_cert(tmp_path, "pin-old", vid, ca_key, ca_cert)
    new_cert, new_key = _make_cert(tmp_path, "pin-new", vid, ca_key, ca_cert)

    def fingerprint(path):
        cert = x509.load_pem_x509_certificate(path.read_bytes())
        return certificate_fingerprint(cert.public_bytes(serialization.Encoding.DER))

    def client_ctx(cert, key):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(ca_path)
        ctx.load_cert_chain(cert, key)
        return ctx

    def server_ctx():
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(server_cert, server_key)
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(ca_path)
        return ctx

    async def try_client(pin, cert, key):
        async def handler(peer, message):
            return {"type": "PONG"}
        server = P2PServer("127.0.0.1", 0, node_id="server", handler=handler,
                           allowed_node_ids={vid}, ssl_context=server_ctx(),
                           require_tls_identity=True,
                           allowed_cert_fingerprints={vid: pin})
        await server.start()
        client = P2PClient("127.0.0.1", server.bound_port, node_id=vid,
                           ssl_context=client_ctx(cert, key))
        try:
            return await client.request({"type": "PING"})
        finally:
            await client.close()
            await server.stop()

    async def scenario():
        assert (await try_client(fingerprint(old_cert), old_cert, old_key))["type"] == "PONG"
        with pytest.raises(P2PError):
            await try_client(fingerprint(old_cert), new_cert, new_key)  # rotated cert not pinned
        assert (await try_client(fingerprint(new_cert), new_cert, new_key))["type"] == "PONG"

    asyncio.run(scenario())


def test_hot_certificate_revocation_closes_live_connection(tmp_path):
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "revoke-ca")])
    ca_cert = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
               .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
               .not_valid_before(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
               .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1))
               .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
               .sign(ca_key, hashes.SHA256()))
    ca_path = tmp_path / "revoke-ca.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    vid = "d" * 64
    server_cert, server_key = _make_cert(tmp_path, "revoke-server", "server", ca_key, ca_cert)
    old_cert, old_key = _make_cert(tmp_path, "revoke-old", vid, ca_key, ca_cert)
    new_cert, new_key = _make_cert(tmp_path, "revoke-new", vid, ca_key, ca_cert)

    def fp(path):
        cert = x509.load_pem_x509_certificate(path.read_bytes())
        return certificate_fingerprint(cert.public_bytes(serialization.Encoding.DER))

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(server_cert, server_key)
    server_ctx.verify_mode = ssl.CERT_REQUIRED
    server_ctx.load_verify_locations(ca_path)
    def cctx(cert, key):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(ca_path)
        ctx.load_cert_chain(cert, key)
        return ctx

    async def scenario():
        async def handler(peer, message):
            return {"type": "PONG"}
        server = P2PServer("127.0.0.1", 0, node_id="server", handler=handler,
                           allowed_node_ids={vid}, ssl_context=server_ctx,
                           require_tls_identity=True,
                           allowed_cert_fingerprints={vid: fp(old_cert)})
        await server.start()
        old_client = P2PClient("127.0.0.1", server.bound_port, node_id=vid,
                               ssl_context=cctx(old_cert, old_key),
                               expected_peer_id="server")
        new_client = None
        try:
            assert (await old_client.request({"type": "PING"}))["type"] == "PONG"
            closed = await server.update_cert_fingerprints({vid: fp(new_cert)})
            assert closed == 1
            with pytest.raises(P2PError):
                await old_client.request({"type": "PING"})
            new_client = P2PClient("127.0.0.1", server.bound_port, node_id=vid,
                                   ssl_context=cctx(new_cert, new_key),
                                   expected_peer_id="server")
            assert (await new_client.request({"type": "PING"}))["type"] == "PONG"
        finally:
            await old_client.close()
            if new_client is not None:
                await new_client.close()
            await server.stop()

    asyncio.run(scenario())


def test_pre_frame_tls_rejection_does_not_read_or_consume_slot():
    valid_id = "e" * 64
    unknown_id = "f" * 64
    good_der = b"good-peer-cert-der"
    revoked_der = b"revoked-peer-cert-der"
    good_fp = certificate_fingerprint(good_der)
    assert good_fp is not None

    class TrackingServer(P2PServer):
        def __init__(self, *args, **kwargs):
            self.peak_active = 0
            super().__init__(*args, **kwargs)

        @property
        def _active(self) -> int:
            return self._active_count

        @_active.setter
        def _active(self, value: int) -> None:
            self._active_count = value
            if value > self.peak_active:
                self.peak_active = value

    class ExplodingReader:
        async def readexactly(self, n: int) -> bytes:
            raise AssertionError("must not read a frame before TLS validation")

    class FakeSSLObject:
        def __init__(self, peercert, der):
            self._peercert = peercert
            self._der = der

        def getpeercert(self, binary_form: bool = False):
            return self._der if binary_form else self._peercert

    class FakeWriter:
        def __init__(self, peercert, ssl_obj):
            self._info = {"peercert": peercert, "ssl_object": ssl_obj}
            self.closed = False

        def get_extra_info(self, key: str, default=None):
            return self._info.get(key, default)

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            pass

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.verify_mode = ssl.CERT_REQUIRED

    async def handler(peer, message):
        return {"type": "PONG"}

    server = TrackingServer(
        "127.0.0.1", 0, node_id="server", handler=handler,
        allowed_node_ids={valid_id}, max_connections=1,
        ssl_context=server_ctx, require_tls_identity=True,
        allowed_cert_fingerprints={valid_id: good_fp},
    )

    def cert_dict(ou: str) -> dict:
        return {"subject": ((("organizationalUnitName", ou),),)}

    async def scenario():
        cases = [
            # Revoked / wrong fingerprint for an allowed validator id.
            FakeWriter(cert_dict(valid_id), FakeSSLObject(cert_dict(valid_id), revoked_der)),
            # Unknown validator identity not in allowed_node_ids.
            FakeWriter(cert_dict(unknown_id), FakeSSLObject(cert_dict(unknown_id), good_der)),
            # Missing client certificate / missing OU.
            FakeWriter(None, None),
        ]
        for writer in cases:
            await server._handle(ExplodingReader(), writer)  # type: ignore[arg-type]
            assert writer.closed is True
            assert server._active == 0
            assert server.peak_active == 0

    asyncio.run(scenario())


def test_revoked_and_unknown_certs_do_not_exhaust_connection_slots(tmp_path):
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "slot-ca")])
    ca_cert = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
               .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
               .not_valid_before(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
               .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1))
               .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
               .sign(ca_key, hashes.SHA256()))
    ca_path = tmp_path / "slot-ca.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    valid_id = "1" * 64
    unknown_id = "2" * 64
    server_cert, server_key = _make_cert(tmp_path, "slot-server", "server", ca_key, ca_cert)
    good_cert, good_key = _make_cert(tmp_path, "slot-good", valid_id, ca_key, ca_cert)
    revoked_cert, revoked_key = _make_cert(tmp_path, "slot-revoked", valid_id, ca_key, ca_cert)
    unknown_cert, unknown_key = _make_cert(tmp_path, "slot-unknown", unknown_id, ca_key, ca_cert)

    def fp(path):
        cert = x509.load_pem_x509_certificate(path.read_bytes())
        return certificate_fingerprint(cert.public_bytes(serialization.Encoding.DER))

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(server_cert, server_key)
    server_ctx.verify_mode = ssl.CERT_REQUIRED
    server_ctx.load_verify_locations(ca_path)

    def client_ctx(cert, key):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(ca_path)
        ctx.load_cert_chain(cert, key)
        return ctx

    async def scenario():
        async def handler(peer, message):
            return {"type": "PONG"}

        server = P2PServer(
            "127.0.0.1", 0, node_id="server", handler=handler,
            allowed_node_ids={valid_id}, max_connections=1, read_timeout=5.0,
            ssl_context=server_ctx, require_tls_identity=True,
            allowed_cert_fingerprints={valid_id: fp(good_cert)},
        )
        await server.start()
        good_client = None
        silent_writers = []
        try:
            # Silent TLS connections with revoked or unknown certs must be
            # closed immediately without reading a frame or consuming the slot.
            for bad_cert, bad_key in ((revoked_cert, revoked_key),
                                      (unknown_cert, unknown_key)):
                reader, writer = await asyncio.open_connection(
                    "127.0.0.1", server.bound_port,
                    ssl=client_ctx(bad_cert, bad_key))
                silent_writers.append(writer)
                eof = await asyncio.wait_for(reader.read(1), timeout=1.0)
                assert eof == b""
                assert server._active == 0

            # With max_connections=1, the legitimate pinned peer must succeed.
            good_client = P2PClient(
                "127.0.0.1", server.bound_port, node_id=valid_id,
                ssl_context=client_ctx(good_cert, good_key),
                expected_peer_id="server",
                expected_cert_fingerprint=fp(server_cert),
            )
            assert (await good_client.request({"type": "PING"}))["type"] == "PONG"
        finally:
            for writer in silent_writers:
                writer.close()
                try:
                    await writer.wait_closed()
                except (ConnectionError, OSError):
                    pass
            if good_client is not None:
                await good_client.close()
            await server.stop()

    asyncio.run(scenario())


def test_same_peer_multiple_connections_broadcast_and_cleanup():
    async def scenario():
        async def handler(peer, message):
            if message.get("type") == "PING":
                return {"type": "PONG", "nonce": message.get("nonce")}
            return None

        server = P2PServer(
            "127.0.0.1", 0, node_id="server", handler=handler,
            max_connections=2,
        )
        await server.start()
        port = server.bound_port
        client_a = P2PClient("127.0.0.1", port, node_id="peer-1")
        client_b = P2PClient("127.0.0.1", port, node_id="peer-1")
        client_c = P2PClient("127.0.0.1", port, node_id="peer-1", timeout=1.0)
        try:
            assert (await client_a.request({"type": "PING", "nonce": 1}))["nonce"] == 1
            assert (await client_b.request({"type": "PING", "nonce": 2}))["nonce"] == 2
            assert len(server._writers["peer-1"]) == 2
            assert server._active == 2

            # max_connections counts connections, not distinct peers.
            with pytest.raises(P2PError):
                await client_c.request({"type": "PING", "nonce": 3})

            assert await server.broadcast({"type": "BLOCK", "height": 7}) == 2
            assert await asyncio.wait_for(client_a.receive(), timeout=2) == {
                "type": "BLOCK", "height": 7,
            }
            assert await asyncio.wait_for(client_b.receive(), timeout=2) == {
                "type": "BLOCK", "height": 7,
            }

            # Closing one connection removes only that writer.
            await client_a.close()
            for _ in range(50):
                if len(server._writers.get("peer-1", {})) == 1:
                    break
                await asyncio.sleep(0.02)
            assert len(server._writers.get("peer-1", {})) == 1
            assert await server.broadcast({"type": "BLOCK", "height": 8}) == 1
            assert await asyncio.wait_for(client_b.receive(), timeout=2) == {
                "type": "BLOCK", "height": 8,
            }

            # Closing the last connection deletes the empty peer entry.
            await client_b.close()
            for _ in range(50):
                if "peer-1" not in server._writers:
                    break
                await asyncio.sleep(0.02)
            assert "peer-1" not in server._writers
            assert server._active == 0
        finally:
            await client_a.close()
            await client_b.close()
            await client_c.close()
            await server.stop()

    asyncio.run(scenario())


def test_broadcast_removes_only_failed_writer_for_peer():
    class FakeWriter:
        def __init__(self, fail: bool = False):
            self.fail = fail
            self.frames: list[bytes] = []

        def is_closing(self) -> bool:
            return False

        def write(self, data: bytes) -> None:
            self.frames.append(data)

        async def drain(self) -> None:
            if self.fail:
                raise ConnectionResetError("broken pipe")

    async def scenario():
        async def handler(peer, message):
            return None

        server = P2PServer("127.0.0.1", 0, node_id="server", handler=handler)
        healthy = FakeWriter(fail=False)
        broken = FakeWriter(fail=True)
        server._writers["peer-1"] = {
            healthy: "fp-a",  # type: ignore[dict-item]
            broken: "fp-b",  # type: ignore[dict-item]
        }

        sent = await server.broadcast({"type": "BLOCK", "height": 1})
        assert sent == 1
        assert len(healthy.frames) == 1
        assert list(server._writers["peer-1"].keys()) == [healthy]

        # When the last remaining writer fails, the empty peer entry is deleted.
        healthy.fail = True
        sent = await server.broadcast({"type": "BLOCK", "height": 2})
        assert sent == 0
        assert "peer-1" not in server._writers

    asyncio.run(scenario())


def test_hot_certificate_rotation_and_revocation_closes_all_writers_for_peer(tmp_path):
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "multi-revoke-ca")])
    ca_cert = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
               .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
               .not_valid_before(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
               .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1))
               .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
               .sign(ca_key, hashes.SHA256()))
    ca_path = tmp_path / "multi-revoke-ca.pem"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    vid = "3" * 64
    server_cert, server_key = _make_cert(tmp_path, "multi-server", "server", ca_key, ca_cert)
    old_cert, old_key = _make_cert(tmp_path, "multi-old", vid, ca_key, ca_cert)
    new_cert, new_key = _make_cert(tmp_path, "multi-new", vid, ca_key, ca_cert)

    def fp(path):
        cert = x509.load_pem_x509_certificate(path.read_bytes())
        return certificate_fingerprint(cert.public_bytes(serialization.Encoding.DER))

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(server_cert, server_key)
    server_ctx.verify_mode = ssl.CERT_REQUIRED
    server_ctx.load_verify_locations(ca_path)

    def cctx(cert, key):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(ca_path)
        ctx.load_cert_chain(cert, key)
        return ctx

    async def scenario():
        async def handler(peer, message):
            return {"type": "PONG"}

        server = P2PServer(
            "127.0.0.1", 0, node_id="server", handler=handler,
            allowed_node_ids={vid}, ssl_context=server_ctx,
            require_tls_identity=True,
            allowed_cert_fingerprints={vid: fp(old_cert)},
        )
        await server.start()
        old_c1 = P2PClient("127.0.0.1", server.bound_port, node_id=vid,
                           ssl_context=cctx(old_cert, old_key),
                           expected_peer_id="server")
        old_c2 = P2PClient("127.0.0.1", server.bound_port, node_id=vid,
                           ssl_context=cctx(old_cert, old_key),
                           expected_peer_id="server")
        new_c1 = None
        new_c2 = None
        try:
            assert (await old_c1.request({"type": "PING"}))["type"] == "PONG"
            assert (await old_c2.request({"type": "PING"}))["type"] == "PONG"
            assert len(server._writers[vid]) == 2

            # Both simultaneous connections for the same peer receive broadcast.
            assert await server.broadcast({"type": "BLOCK", "height": 1}) == 2
            assert await asyncio.wait_for(old_c1.receive(), timeout=2) == {
                "type": "BLOCK", "height": 1,
            }
            assert await asyncio.wait_for(old_c2.receive(), timeout=2) == {
                "type": "BLOCK", "height": 1,
            }

            # Disabling pinning (None) does not close existing live connections.
            assert await server.update_cert_fingerprints(None) == 0
            assert len(server._writers[vid]) == 2
            assert (await old_c1.request({"type": "PING"}))["type"] == "PONG"
            assert (await old_c2.request({"type": "PING"}))["type"] == "PONG"

            # Rotating the pin closes and removes ALL old connections for the peer.
            closed = await server.update_cert_fingerprints({vid: fp(new_cert)})
            assert closed == 2
            assert vid not in server._writers
            with pytest.raises(P2PError):
                await old_c1.request({"type": "PING"})
            with pytest.raises(P2PError):
                await old_c2.request({"type": "PING"})

            # New connections using the rotated certificate work and receive broadcast.
            new_c1 = P2PClient("127.0.0.1", server.bound_port, node_id=vid,
                               ssl_context=cctx(new_cert, new_key),
                               expected_peer_id="server")
            new_c2 = P2PClient("127.0.0.1", server.bound_port, node_id=vid,
                               ssl_context=cctx(new_cert, new_key),
                               expected_peer_id="server")
            assert (await new_c1.request({"type": "PING"}))["type"] == "PONG"
            assert (await new_c2.request({"type": "PING"}))["type"] == "PONG"
            assert len(server._writers[vid]) == 2
            assert await server.broadcast({"type": "BLOCK", "height": 2}) == 2
            assert await asyncio.wait_for(new_c1.receive(), timeout=2) == {
                "type": "BLOCK", "height": 2,
            }
            assert await asyncio.wait_for(new_c2.receive(), timeout=2) == {
                "type": "BLOCK", "height": 2,
            }

            # Full revocation (missing pin) also closes ALL writers for the peer.
            closed = await server.update_cert_fingerprints({})
            assert closed == 2
            assert server._writers == {}
            with pytest.raises(P2PError):
                await new_c1.request({"type": "PING"})
            with pytest.raises(P2PError):
                await new_c2.request({"type": "PING"})
        finally:
            await old_c1.close()
            await old_c2.close()
            if new_c1 is not None:
                await new_c1.close()
            if new_c2 is not None:
                await new_c2.close()
            await server.stop()

    asyncio.run(scenario())


def test_certificate_identity_requires_exactly_one_non_empty_ou():
    assert validator_identity_from_cert(
        {"subject": ((("organizationalUnitName", "a" * 64),),)}
    ) == "a" * 64
    assert validator_identity_from_cert(
        {"subject": ((("organizationalUnitName", "a" * 64),),
                     (("organizationalUnitName", "b" * 64),))}
    ) is None
    assert validator_identity_from_cert(
        {"subject": ((("organizationalUnitName", ""),),)}
    ) is None
    assert validator_identity_from_cert({"subject": ()}) is None
