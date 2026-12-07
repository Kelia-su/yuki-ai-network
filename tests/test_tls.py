"""TLS for the dispatch server: the handshake happens before any HTTP byte."""

from __future__ import annotations

import datetime
import ipaddress
import threading
import urllib.request
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from yuki.crypto.hybrid import HybridKeyPair
from yuki.crypto.wallet import Wallet
from yuki.native_node import NativeNode
from yuki.text_dispatch import DispatchError, TextCoordinator, make_server, validate_endpoint


def make_cert(tmp_path: Path) -> tuple[Path, Path]:
    """A self-signed certificate for 127.0.0.1, which is all this deployment needs."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName(
            [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    return cert_path, key_path


def start(tmp_path: Path, **kwargs):
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    treasury = Wallet.generate(account="tls-treasury", network="yuki-testnet")
    node = NativeNode(tmp_path / "node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate(),
                      treasury_account=treasury.address())
    coordinator = TextCoordinator(node, tmp_path / "coordinator")
    server = make_server(coordinator, **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return node, coordinator, server, thread


def test_https_round_trip_with_the_certificate_as_ca(tmp_path):
    cert, key = make_cert(tmp_path)
    node, _, server, thread = start(tmp_path, tls_cert=cert, tls_key=key)
    port = server.server_port
    try:
        context = __import__("ssl").create_default_context(cafile=str(cert))
        with urllib.request.urlopen(f"https://127.0.0.1:{port}/health",
                                    context=context, timeout=20) as response:
            assert response.status == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)
        node.store.close()


def test_plaintext_client_cannot_talk_to_a_tls_port(tmp_path):
    cert, key = make_cert(tmp_path)
    node, _, server, thread = start(tmp_path, tls_cert=cert, tls_key=key)
    port = server.server_port
    try:
        with pytest.raises(Exception):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10).read()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)
        node.store.close()


def test_tls_needs_both_files(tmp_path):
    cert, _ = make_cert(tmp_path)
    node, coordinator, server, thread = start(tmp_path / "base")
    server.shutdown()
    server.server_close()
    thread.join(10)
    try:
        # Refused before a socket is bound, so a missing key cannot leave a
        # half-configured listener behind.
        with pytest.raises(DispatchError):
            make_server(coordinator, tls_cert=cert)
    finally:
        node.store.close()


def test_endpoint_validator_accepts_https_and_still_refuses_other_schemes():
    assert validate_endpoint("https://127.0.0.1:1").startswith("https://")
    with pytest.raises(DispatchError):
        validate_endpoint("ftp://127.0.0.1:1")
    with pytest.raises(DispatchError):
        validate_endpoint("https://example.com:443")
