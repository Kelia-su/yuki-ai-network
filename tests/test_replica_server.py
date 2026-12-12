"""Tests for the mTLS HTTP server wrapping ReplicaOperatorAPI."""

from __future__ import annotations

import datetime
import hashlib
import http.client
import ipaddress
import json
import os
import socket
import ssl
import time
import threading
from functools import lru_cache
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from yuki import SIGNATURE_SUITE, canonical, text_lm
from yuki.crypto.address import address_commitment
from yuki.crypto.hybrid import HybridKeyPair
from yuki.http_limits import (
    DEFAULT_MAX_CONCURRENT_REQUESTS,
    DEFAULT_REQUEST_QUEUE_SIZE,
)
from yuki.native_node import NativeNode
from yuki.replica_http import MAX_BODY
from yuki.replica_server import (
    DEFAULT_OPERATOR_OU,
    DEFAULT_WORKER_OU,
    OPERATOR_POST_PATHS,
    make_replica_server,
)


@lru_cache(maxsize=None)
def _worker_key(index: int) -> HybridKeyPair:
    return HybridKeyPair.from_seeds(bytes([index + 1]) * 32, bytes([index + 11]) * 32)


def _backend_hash() -> str:
    return hashlib.sha256(
        canonical.canonical_json(text_lm.backend_fingerprint("cpu"))
    ).hexdigest()


def _slots() -> list[dict]:
    return [
        {
            "worker_public_key_hex": _worker_key(0).public_key.to_bytes().hex(),
            "account_hex": "11" * 32,
            "backend_hash": _backend_hash(),
            "commitment": "b" * 64,
        },
        {
            "worker_public_key_hex": _worker_key(1).public_key.to_bytes().hex(),
            "account_hex": "22" * 32,
            "backend_hash": _backend_hash(),
            "commitment": "d" * 64,
        },
    ]


def _group_payload(coordinate: str = "a" * 64) -> dict:
    return {
        "coordinate_digest": coordinate,
        "steps": 32,
        "settlement_day": 0,
        "assignment_account_hex": "11" * 32,
        "allow_unregistered_workers": True,
        "window_id": "mtls-window",
        "total_weight": 10,
        "slots": _slots(),
        "require_commitment": False,
    }


def _reveal_signature(node: NativeNode, coordinate: str, slot: int, digests: dict) -> str:
    return _worker_key(slot).sign(
        canonical.canonical_json({
            "domain": "yuki-replica-reveal/v1",
            "coordinate_digest": coordinate,
            "slot": slot,
            "chain_id": node.chain_id,
            "worker_account": address_commitment(
                _worker_key(slot).public_key,
                network=node.network,
                suite=SIGNATURE_SUITE,
            ).hex(),
            "payout_account": _slots()[slot]["account_hex"],
            **digests,
        }),
        ctx=canonical.MLDSA_CTX_REPLICA,
    ).to_bytes().hex()


def _make_ca(directory: Path, common_name: str):
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(key, hashes.SHA256())
    )
    ca_path = directory / f"{common_name}.pem"
    ca_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return key, cert, ca_path


def _issue_cert(
    directory: Path,
    prefix: str,
    *,
    ca_key,
    ca_cert,
    common_name: str,
    ous: tuple[str, ...] = (),
    is_server: bool = False,
) -> tuple[Path, Path]:
    key = ec.generate_private_key(ec.SECP256R1())
    attrs = [x509.NameAttribute(NameOID.COMMON_NAME, common_name)]
    for ou in ous:
        attrs.append(x509.NameAttribute(NameOID.ORGANIZATIONAL_UNIT_NAME, ou))
    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(x509.Name(attrs))
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
    )
    if is_server:
        builder = builder.add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        ).add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
    else:
        builder = builder.add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]),
            critical=False,
        )
    cert = builder.sign(ca_key, hashes.SHA256())
    cert_path = directory / f"{prefix}-cert.pem"
    key_path = directory / f"{prefix}-key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


def _make_pki(tmp_path: Path) -> dict[str, Path]:
    pki_dir = tmp_path / "pki"
    pki_dir.mkdir(parents=True, exist_ok=True)
    ca_key, ca_cert, ca_path = _make_ca(pki_dir, "replica-ca")
    wrong_ca_key, wrong_ca_cert, wrong_ca_path = _make_ca(pki_dir, "wrong-ca")

    server_cert, server_key = _issue_cert(
        pki_dir,
        "server",
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="127.0.0.1",
        is_server=True,
    )
    operator_cert, operator_key = _issue_cert(
        pki_dir,
        "operator",
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="operator-1",
        ous=(DEFAULT_OPERATOR_OU,),
    )
    worker_cert, worker_key = _issue_cert(
        pki_dir,
        "worker",
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="worker-1",
        ous=(DEFAULT_WORKER_OU,),
    )
    other_cert, other_key = _issue_cert(
        pki_dir,
        "other",
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="other-1",
        ous=("yuki-other-role",),
    )
    no_ou_cert, no_ou_key = _issue_cert(
        pki_dir,
        "no-ou",
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="no-ou-1",
        ous=(),
    )
    multi_ou_cert, multi_ou_key = _issue_cert(
        pki_dir,
        "multi-ou",
        ca_key=ca_key,
        ca_cert=ca_cert,
        common_name="ambiguous-1",
        ous=(DEFAULT_OPERATOR_OU, DEFAULT_WORKER_OU),
    )
    wrong_client_cert, wrong_client_key = _issue_cert(
        pki_dir,
        "wrong-client",
        ca_key=wrong_ca_key,
        ca_cert=wrong_ca_cert,
        common_name="operator-wrong-ca",
        ous=(DEFAULT_OPERATOR_OU,),
    )
    now = datetime.datetime.now(datetime.timezone.utc)
    operator_serial = x509.load_pem_x509_certificate(operator_cert.read_bytes()).serial_number

    def write_crl(name, *, issuer=ca_cert.subject, signer=ca_key,
                  last_update=None, next_update=None, revoked=(), number=None, delta_base=None):
        builder = (
            x509.CertificateRevocationListBuilder()
            .issuer_name(issuer)
            .last_update(last_update or now - datetime.timedelta(minutes=5))
            .next_update(next_update or now + datetime.timedelta(hours=1))
        )
        if number is not None:
            builder = builder.add_extension(x509.CRLNumber(number), critical=False)
        if delta_base is not None:
            builder = builder.add_extension(x509.DeltaCRLIndicator(delta_base), critical=True)
        for serial in revoked:
            builder = builder.add_revoked_certificate(
                x509.RevokedCertificateBuilder()
                .serial_number(serial)
                .revocation_date(now - datetime.timedelta(minutes=10))
                .build()
            )
        path = pki_dir / f"{name}.pem"
        path.write_bytes(builder.sign(signer, hashes.SHA256()).public_bytes(serialization.Encoding.PEM))
        return path

    crls = {
        "crl": write_crl("crl"),
        "revoked_crl": write_crl("revoked-crl", revoked=(operator_serial,)),
        "wrong_issuer_crl": write_crl(
            "wrong-issuer-crl", issuer=wrong_ca_cert.subject, signer=wrong_ca_key
        ),
        # Matching issuer names alone must not authenticate a CRL.
        "wrong_signature_crl": write_crl("wrong-signature-crl", signer=wrong_ca_key),
        "expired_crl": write_crl(
            "expired-crl", last_update=now - datetime.timedelta(hours=2),
            next_update=now - datetime.timedelta(hours=1),
        ),
        "future_crl": write_crl(
            "future-crl", last_update=now + datetime.timedelta(minutes=10)
        ),
    }
    return {
        **crls,
        "write_crl": write_crl,
        "ca": ca_path,
        "wrong_ca": wrong_ca_path,
        "wrong_ca_cert": wrong_ca_cert,
        "wrong_ca_key": wrong_ca_key,
        "server_cert": server_cert,
        "server_key": server_key,
        "operator_cert": operator_cert,
        "operator_key": operator_key,
        "worker_cert": worker_cert,
        "worker_key": worker_key,
        "other_cert": other_cert,
        "other_key": other_key,
        "no_ou_cert": no_ou_cert,
        "no_ou_key": no_ou_key,
        "multi_ou_cert": multi_ou_cert,
        "multi_ou_key": multi_ou_key,
        "wrong_client_cert": wrong_client_cert,
        "wrong_client_key": wrong_client_key,
    }


def _client_context(
    ca_path: Path,
    cert_path: Path | None = None,
    key_path: Path | None = None,
) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=str(ca_path))
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    if cert_path is not None and key_path is not None:
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    return ctx


def _request(
    port: int,
    method: str,
    path: str,
    *,
    context: ssl.SSLContext,
    payload: dict | None = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    conn = http.client.HTTPSConnection("127.0.0.1", port, context=context, timeout=15)
    try:
        req_headers = dict(headers or {})
        body = raw_body
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


def _start_server(tmp_path: Path, *, crl_name: str = "crl", audit_log_path=None,
                  max_concurrent=None):
    pki = _make_pki(tmp_path)
    node = NativeNode(
        tmp_path / "node.db",
        network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
    )
    server = make_replica_server(
        node,
        "127.0.0.1",
        0,
        server_cert=pki["server_cert"],
        server_key=pki["server_key"],
        client_ca=pki["ca"],
        crl_path=pki[crl_name],
        require_crl=True,
        audit_log_path=audit_log_path,
        max_concurrent=max_concurrent,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return node, server, thread, pki


def _stop_server(node: NativeNode, server: ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=10)
    assert not thread.is_alive()
    node.store.close()


def test_operator_group_worker_reveal_and_shared_get(tmp_path: Path):
    node, server, thread, pki = _start_server(tmp_path)
    try:
        assert isinstance(server, ThreadingHTTPServer)
        assert server.daemon_threads is True
        assert server.ssl_context.verify_mode == ssl.CERT_REQUIRED
        assert server.ssl_context.minimum_version == ssl.TLSVersion.TLSv1_2

        port = server.server_port
        op_ctx = _client_context(pki["ca"], pki["operator_cert"], pki["operator_key"])
        wk_ctx = _client_context(pki["ca"], pki["worker_cert"], pki["worker_key"])

        coord = "a" * 64
        status, body = _request(
            port, "POST", "/replica/group", context=op_ctx, payload=_group_payload(coord)
        )
        assert status == 200
        assert body["status"] == "collecting"

        # GET works for both operator and worker, without exposing worker secrets.
        for ctx in (op_ctx, wk_ctx):
            status, plan = _request(port, "GET", f"/replica/group/{coord}", context=ctx)
            assert status == 200
            assert plan["total_weight"] == "10"
            assert [s["share_weight"] for s in plan["slots"]] == ["5", "5"]
            for secret_key in ("reveal_nonce", "evidence", "worker_signature", "commitment"):
                assert secret_key not in plan
                for slot_entry in plan["slots"]:
                    assert secret_key not in slot_entry

        # Worker POST /replica/reveal passes auth (bad body yields 400 from dispatch).
        status, err = _request(port, "POST", "/replica/reveal", context=wk_ctx, payload={})
        assert status == 400
        assert "error" in err

        # Valid signed reveal succeeds for worker.
        digest = hashlib.sha256(b"evidence").hexdigest()
        digests = {
            "evidence_digest": digest,
            "checkpoint_sha256": "e" * 64,
            "result_digest": digest,
        }
        status, reveal_resp = _request(
            port,
            "POST",
            "/replica/reveal",
            context=wk_ctx,
            payload={
                "coordinate_digest": coord,
                "slot": 0,
                **digests,
                "worker_signature_hex": _reveal_signature(node, coord, 0, digests),
            },
        )
        assert status == 200
        assert reveal_resp["status"] == "revealed"

        # Operator cannot invoke worker reveal route.
        status, err = _request(port, "POST", "/replica/reveal", context=op_ctx, payload={})
        assert status == 403
        assert "worker" in err["error"].lower()
    finally:
        _stop_server(node, server, thread)


def test_worker_cannot_create_group_and_invalid_ous_rejected(tmp_path: Path):
    node, server, thread, pki = _start_server(tmp_path)
    try:
        port = server.server_port
        wk_ctx = _client_context(pki["ca"], pki["worker_cert"], pki["worker_key"])
        other_ctx = _client_context(pki["ca"], pki["other_cert"], pki["other_key"])
        no_ou_ctx = _client_context(pki["ca"], pki["no_ou_cert"], pki["no_ou_key"])
        multi_ctx = _client_context(pki["ca"], pki["multi_ou_cert"], pki["multi_ou_key"])

        coord = "b" * 64
        status, body = _request(
            port, "POST", "/replica/group", context=wk_ctx, payload=_group_payload(coord)
        )
        assert status == 403
        assert "operator" in body["error"].lower()

        # Verify no group was created by the rejected worker request.
        status, not_found = _request(port, "GET", f"/replica/group/{coord}", context=wk_ctx)
        assert status == 404
        assert "unknown replica group" in not_found["error"]

        # Unrecognized, missing, and multi-OU certificates are denied on all routes.
        for ctx in (other_ctx, no_ou_ctx, multi_ctx):
            assert _request(port, "POST", "/replica/group", context=ctx, payload={})[0] == 403
            assert _request(port, "POST", "/replica/reveal", context=ctx, payload={})[0] == 403
            assert _request(port, "GET", f"/replica/group/{coord}", context=ctx)[0] == 403
    finally:
        _stop_server(node, server, thread)


def test_mtls_rejects_no_client_cert_wrong_ca_and_plaintext(tmp_path: Path):
    node, server, thread, pki = _start_server(tmp_path)
    try:
        port = server.server_port
        # Sanity check: valid mTLS client completes handshake and reaches API.
        op_ctx = _client_context(pki["ca"], pki["operator_cert"], pki["operator_key"])
        assert _request(port, "GET", "/replica/group/" + "a" * 64, context=op_ctx)[0] == 404

        # Missing client cert fails at TLS handshake (not server-cert verification).
        no_cert_ctx = _client_context(pki["ca"])
        with pytest.raises((ssl.SSLError, OSError, http.client.HTTPException)) as no_cert_exc:
            _request(port, "GET", "/replica/group/" + "a" * 64, context=no_cert_ctx)
        assert not isinstance(no_cert_exc.value, ssl.SSLCertVerificationError)

        # Client cert signed by wrong CA fails at TLS handshake.
        wrong_ca_ctx = _client_context(
            pki["ca"], pki["wrong_client_cert"], pki["wrong_client_key"]
        )
        with pytest.raises((ssl.SSLError, OSError, http.client.HTTPException)) as wrong_ca_exc:
            _request(port, "GET", "/replica/group/" + "a" * 64, context=wrong_ca_ctx)
        assert not isinstance(wrong_ca_exc.value, ssl.SSLCertVerificationError)

        # Plaintext HTTP is never served.
        plain_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            with pytest.raises((OSError, http.client.HTTPException)):
                plain_conn.request("GET", "/replica/group/" + "a" * 64)
                plain_conn.getresponse()
        finally:
            plain_conn.close()
    finally:
        _stop_server(node, server, thread)


def test_oversized_and_malformed_bodies_rejected(tmp_path: Path):
    node, server, thread, pki = _start_server(tmp_path)
    try:
        port = server.server_port
        op_ctx = _client_context(pki["ca"], pki["operator_cert"], pki["operator_key"])
        wk_ctx = _client_context(pki["ca"], pki["worker_cert"], pki["worker_key"])

        # Content-Length exceeding 16 MiB is rejected immediately with 413 for both roles.
        for path, ctx in (("/replica/group", op_ctx), ("/replica/reveal", wk_ctx)):
            conn = http.client.HTTPSConnection("127.0.0.1", port, context=ctx, timeout=15)
            try:
                conn.putrequest("POST", path)
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Content-Length", str(MAX_BODY + 1))
                conn.endheaders()
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 413
                assert "too large" in body["error"].lower()
            finally:
                conn.close()

        # Malformed JSON and non-object JSON return 400.
        status, body = _request(
            port, "POST", "/replica/group", context=op_ctx, raw_body=b"{not-json"
        )
        assert status == 400
        status, body = _request(
            port, "POST", "/replica/group", context=op_ctx, raw_body=b"[1, 2, 3]"
        )
        assert status == 400

        # Server remains healthy and serves subsequent valid requests cleanly.
        status, body = _request(
            port, "POST", "/replica/group", context=op_ctx, payload=_group_payload("c" * 64)
        )
        assert status == 200
        assert body["status"] == "collecting"
    finally:
        _stop_server(node, server, thread)


def test_custom_ou_parameters_enforced(tmp_path: Path):
    pki = _make_pki(tmp_path)
    node = NativeNode(
        tmp_path / "node.db",
        network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
    )
    server = make_replica_server(
        node,
        "127.0.0.1",
        0,
        server_cert=pki["server_cert"],
        server_key=pki["server_key"],
        client_ca=pki["ca"],
        operator_ou="yuki-other-role",
        worker_ou=DEFAULT_WORKER_OU,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_port
        default_op_ctx = _client_context(pki["ca"], pki["operator_cert"], pki["operator_key"])
        custom_op_ctx = _client_context(pki["ca"], pki["other_cert"], pki["other_key"])

        assert (
            _request(
                port,
                "POST",
                "/replica/group",
                context=default_op_ctx,
                payload=_group_payload("d" * 64),
            )[0]
            == 403
        )
        assert (
            _request(
                port,
                "POST",
                "/replica/group",
                context=custom_op_ctx,
                payload=_group_payload("d" * 64),
            )[0]
            == 200
        )
    finally:
        _stop_server(node, server, thread)


def test_make_replica_server_validates_tls_and_ou_config(tmp_path: Path):
    pki = _make_pki(tmp_path)
    node = NativeNode(
        tmp_path / "node.db",
        network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
    )
    try:
        with pytest.raises(ValueError, match="distinct"):
            make_replica_server(
                node,
                "127.0.0.1",
                0,
                server_cert=pki["server_cert"],
                server_key=pki["server_key"],
                client_ca=pki["ca"],
                operator_ou="same-ou",
                worker_ou="same-ou",
            )
        with pytest.raises(ValueError, match="client_ca"):
            make_replica_server(
                node,
                "127.0.0.1",
                0,
                server_cert=pki["server_cert"],
                server_key=pki["server_key"],
                client_ca="",
            )
    finally:
        node.store.close()


def test_revoked_client_is_closed_without_serving_request(tmp_path: Path):
    node, server, thread, pki = _start_server(tmp_path, crl_name="revoked_crl")
    try:
        operator = x509.load_pem_x509_certificate(pki["operator_cert"].read_bytes())
        assert server.revoked_serials == {operator.serial_number}
        op_ctx = _client_context(pki["ca"], pki["operator_cert"], pki["operator_key"])
        coord = "e" * 64
        with pytest.raises((OSError, http.client.HTTPException)):
            _request(
                server.server_port, "POST", "/replica/group",
                context=op_ctx, payload=_group_payload(coord),
            )
        # A non-revoked peer can still query the API and confirm no group exists.
        wk_ctx = _client_context(pki["ca"], pki["worker_cert"], pki["worker_key"])
        status, body = _request(
            server.server_port, "GET", f"/replica/group/{coord}", context=wk_ctx
        )
        assert status == 404
        assert "unknown replica group" in body["error"]
    finally:
        _stop_server(node, server, thread)


@pytest.mark.parametrize(("crl_name", "message"), [
    ("wrong_issuer_crl", "issuer"),
    ("wrong_signature_crl", "signature"),
    ("expired_crl", "expired"),
    ("future_crl", "not yet valid"),
    (None, "crl_path is required"),
])
def test_invalid_crl_rejected_at_construction(tmp_path: Path, crl_name, message):
    pki = _make_pki(tmp_path)
    node = NativeNode(
        tmp_path / "node.db", network="yuki-testnet",
        producer_key=HybridKeyPair.generate(),
    )
    try:
        with pytest.raises(ValueError, match=message):
            server = make_replica_server(
                node, server_cert=pki["server_cert"], server_key=pki["server_key"],
                client_ca=pki["ca"],
                crl_path=pki[crl_name] if crl_name is not None else None,
                require_crl=True,
            )
            server.server_close()
    finally:
        node.store.close()


def test_crl_number_cannot_go_backwards(tmp_path: Path):
    node, server, thread, pki = _start_server(tmp_path)
    try:
        pki["write_crl"]("crl", number=2)
        os.utime(pki["crl"], ns=(time.time_ns() + 1_000_000, time.time_ns() + 1_000_000))
        assert server._refresh_crl() is True
        assert server.crl_number == 2
        pki["write_crl"]("crl", number=1)
        os.utime(pki["crl"], ns=(time.time_ns() + 2_000_000, time.time_ns() + 2_000_000))
        assert server._refresh_crl() is False
        assert server.crl_number == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
        node.store.close()


def test_client_ca_bundle_uses_one_crl_per_issuer(tmp_path: Path):
    pki = _make_pki(tmp_path)
    bundle = tmp_path / "ca-bundle.pem"
    bundle.write_bytes(pki["ca"].read_bytes() + pki["wrong_ca"].read_bytes())
    second = pki["write_crl"](
        "wrong-crl", issuer=pki["wrong_ca_cert"].subject,
        signer=pki["wrong_ca_key"], number=1)
    combined = tmp_path / "crl-bundle.pem"
    combined.write_bytes(pki["crl"].read_bytes() + second.read_bytes())
    node = NativeNode(tmp_path / "bundle-node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    server = None
    try:
        server = make_replica_server(
            node, "127.0.0.1", 0,
            server_cert=pki["server_cert"], server_key=pki["server_key"],
            client_ca=bundle, crl_path=combined, require_crl=True)
        assert len(server.revoked_by_issuer) == 2
    finally:
        if server is not None:
            server.server_close()
        node.store.close()


def test_delta_crl_is_rejected(tmp_path: Path):
    pki = _make_pki(tmp_path)
    delta = pki["write_crl"]("delta-crl", number=2, delta_base=1)
    node = NativeNode(tmp_path / "delta-node.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    try:
        with pytest.raises(ValueError, match="delta CRLs"):
            make_replica_server(
                node, "127.0.0.1", 0,
                server_cert=pki["server_cert"], server_key=pki["server_key"],
                client_ca=pki["ca"], crl_path=delta, require_crl=True)
    finally:
        node.store.close()


def test_bundle_revokes_only_the_matching_issuer(tmp_path: Path):
    pki = _make_pki(tmp_path)
    bundle = tmp_path / "ca-bundle.pem"
    bundle.write_bytes(pki["ca"].read_bytes() + pki["wrong_ca"].read_bytes())
    wrong = x509.load_pem_x509_certificate(pki["wrong_client_cert"].read_bytes())
    second = pki["write_crl"](
        "wrong-revoked-crl", issuer=pki["wrong_ca_cert"].subject,
        signer=pki["wrong_ca_key"], number=1, revoked=(wrong.serial_number,))
    combined = tmp_path / "crl-bundle.pem"
    combined.write_bytes(pki["crl"].read_bytes() + second.read_bytes())
    audit = tmp_path / "bundle-audit.jsonl"
    node = NativeNode(tmp_path / "bundle2.db", network="yuki-testnet",
                      producer_key=HybridKeyPair.generate())
    server = make_replica_server(
        node, "127.0.0.1", 0,
        server_cert=pki["server_cert"], server_key=pki["server_key"],
        client_ca=bundle, crl_path=combined, require_crl=True,
        audit_log_path=audit)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        ctx = _client_context(bundle, pki["wrong_client_cert"], pki["wrong_client_key"])
        with pytest.raises((OSError, http.client.HTTPException)):
            _request(server.server_port, "GET", "/replica/group/" + "e" * 64,
                     context=ctx)
        assert audit.is_file()
        assert "TLS" in audit.read_text(encoding="utf-8")
    finally:
        _stop_server(node, server, thread)


def test_assignment_route_is_reachable_through_mtls(tmp_path: Path):
    node, server, thread, pki = _start_server(tmp_path)
    try:
        op_ctx = _client_context(pki["ca"], pki["operator_cert"], pki["operator_key"])
        wk_ctx = _client_context(pki["ca"], pki["worker_cert"], pki["worker_key"])
        status, body = _request(
            server.server_port, "POST", "/replica/group/from-assignment",
            context=wk_ctx, payload={})
        assert status == 403
        status, body = _request(
            server.server_port, "POST", "/replica/group/from-assignment",
            context=op_ctx, payload={})
        assert status == 400
        assert "assignment_id" in body["error"]
    finally:
        _stop_server(node, server, thread)


def test_operator_post_paths_include_assignment_route():
    assert "/replica/group" in OPERATOR_POST_PATHS
    assert "/replica/group/from-assignment" in OPERATOR_POST_PATHS
    assert "/replica/beacon" in OPERATOR_POST_PATHS


# -- bounded transport: excess TLS connections close without a handshake ----


def test_replica_server_applies_bounded_transport_limits(tmp_path: Path):
    node, server, thread, pki = _start_server(tmp_path, max_concurrent=3)
    try:
        assert server.request_gate.max_concurrent == 3
        assert server.request_queue_size == DEFAULT_REQUEST_QUEUE_SIZE
        assert server.request_gate.in_flight == 0
    finally:
        _stop_server(node, server, thread)


def test_replica_server_defaults_to_the_shared_handler_cap(tmp_path: Path):
    node, server, thread, pki = _start_server(tmp_path)
    try:
        assert server.request_gate.max_concurrent == DEFAULT_MAX_CONCURRENT_REQUESTS
        assert server.request_gate.available == DEFAULT_MAX_CONCURRENT_REQUESTS
    finally:
        _stop_server(node, server, thread)


def test_overloaded_mtls_accept_loop_closes_excess_without_handshake(tmp_path: Path):
    """Regression: the accept thread must not run a TLS handshake for a 503.

    One un-handshaked connection fills the only slot.  A second raw TCP peer
    must be closed immediately by the accept loop; a plaintext ``sendall`` on
    the deferred-handshake SSLSocket would instead start the handshake and
    block the accept loop for its timeout.
    """
    node, server, thread, pki = _start_server(tmp_path, max_concurrent=1)
    stalled = None
    try:
        stalled = socket.create_connection(("127.0.0.1", server.server_port), timeout=10)
        deadline = time.monotonic() + 10
        while server.request_gate.in_flight < 1:
            assert time.monotonic() < deadline, "the stalled handshake was never admitted"
            time.sleep(0.01)
        started = time.monotonic()
        with socket.create_connection(
                ("127.0.0.1", server.server_port), timeout=10) as excess:
            excess.settimeout(10)
            received = b""
            while True:
                chunk = excess.recv(4096)
                if not chunk:
                    break
                received += chunk
        elapsed = time.monotonic() - started
        assert received == b"", received
        assert elapsed < 1.0, f"the accept loop stalled for {elapsed:.3f}s"
        # The rejection did not consume or leak a gate slot.
        assert server.request_gate.in_flight == 1
    finally:
        if stalled is not None:
            stalled.close()
        _stop_server(node, server, thread)
