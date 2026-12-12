"""Offline tests for the pinned-address HTTPS transport in :mod:`yuki.datafetch`.

No real network is used.  DNS is replaced by injected resolvers, the default
transport's connection factory and the higher-level ``pinned_transport`` seam
are replaced by recording fakes, and the TLS wiring test uses a fake raw socket
plus a fake SSL context so it can assert SNI/hostname arguments without a
handshake.
"""
from __future__ import annotations

import hashlib
import ssl

import pytest

from yuki import datafetch
from yuki.datafetch import (
    FetchError,
    SliceRef,
    UrlNotAllowed,
    fetch_slice,
)

PUBLIC_IP = "93.184.216.34"
PUBLIC_IP_2 = "93.184.216.35"
PRIVATE_IP = "10.1.2.3"
SOURCE_URL = "https://example.org/dataset.bin"
ALLOW_HOSTS = ("example.org",)
DATA = bytes(range(256)) * 4  # 1024 bytes
SLICE_SHA = hashlib.sha256(DATA).hexdigest()


def no_sleep(_seconds):
    return None


def public_resolver(_host, _port=443):
    return [PUBLIC_IP]


def must_not_resolve(_host, _port=443):
    raise AssertionError("resolver must not be called on a cache hit")


def make_ref(*, data=DATA, url=SOURCE_URL, start=0):
    return SliceRef(url, start, len(data), hashlib.sha256(data).hexdigest())


def ok_headers(body=DATA):
    return {
        "Content-Range": f"bytes 0-{len(body) - 1}/{len(body)}",
        "Content-Length": str(len(body)),
    }


class FakeHTTPResponse:
    """Minimal stand-in for ``http.client.HTTPResponse`` (a real stream)."""

    def __init__(self, body=b"", *, status=206, headers=None):
        self._body = bytes(body)
        self._offset = 0
        self.status = status
        self.headers = dict(headers or {})
        self.read_sizes = []
        self.closed = False

    def read(self, size=-1):
        self.read_sizes.append(size)
        if size is None or size < 0:
            data = self._body[self._offset:]
            self._offset = len(self._body)
            return data
        data = self._body[self._offset:self._offset + size]
        self._offset += len(data)
        return data

    def close(self):
        self.closed = True


class FakeClock:
    """Deterministic monotonic clock for total-deadline tests."""

    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds
        return self.now


class SlowDripResponse(FakeHTTPResponse):
    """206 response that delivers a few bytes per read on a fake slow clock."""

    DRIP_BYTES = 256
    DRIP_SECONDS = 30.0

    def __init__(self, clock):
        super().__init__(DATA, headers=ok_headers())
        self._clock = clock

    def read(self, size=-1):
        self._clock.advance(self.DRIP_SECONDS)
        if size is None or size < 0:
            amount = self.DRIP_BYTES
        else:
            amount = min(size, self.DRIP_BYTES)
        return super().read(amount)


def ok_response(body=DATA):
    return FakeHTTPResponse(body, headers=ok_headers(body))


def redirect_response(location, status=302):
    return FakeHTTPResponse(b"", status=status,
                            headers={"Location": location})


class FakeConnection:
    """Records the endpoint it was built for and the request it was given."""

    def __init__(self, hostname, address, *, port, timeout, response):
        self.hostname = hostname
        self.address = address
        self.port = port
        self.timeout = timeout
        self.response = response
        self.requests = []
        self.closed = False

    def request(self, method, path, headers=None):
        self.requests.append({
            "method": method,
            "path": path,
            "headers": dict(headers or {}),
        })

    def getresponse(self):
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response

    def close(self):
        self.closed = True


class FakeConnectionFactory:
    """Build recording connections from a queue of responses/exceptions."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.connections = []

    def __call__(self, hostname, address, *, port=443, timeout=30):
        if not self.outcomes:
            raise AssertionError(
                f"unexpected pinned connection to host {hostname!r} "
                f"address {address!r}")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        connection = FakeConnection(hostname, address, port=port,
                                    timeout=timeout, response=outcome)
        self.connections.append(connection)
        return connection

    @property
    def addresses(self):
        return [connection.address for connection in self.connections]


def pinned_transport(factory):
    """Real transport wired to a fake connection factory (offline seam)."""
    return datafetch._PinnedHTTPSTransport(connection_factory=factory)


def fetch_options(tmp_path, *, transport, resolver=public_resolver,
                  allow_hosts=ALLOW_HOSTS, **overrides):
    options = {
        "allow_hosts": allow_hosts,
        "cache_dir": tmp_path / "cache",
        "resolver": resolver,
        "pinned_transport": transport,
        "sleep": no_sleep,
    }
    options.update(overrides)
    return options


def cache_file(tmp_path):
    return tmp_path / "cache" / f"{SLICE_SHA}.bin"


def recording_resolver(addresses_for_host):
    """Return (calls, resolver) where addresses_for_host maps host -> IP(s)."""
    calls = []

    def resolve(host, port=443):
        calls.append((host, port))
        answer = addresses_for_host[host]
        if isinstance(answer, str):
            return [answer]
        return list(answer)

    return calls, resolve


class RecordingTransport:
    """Transport seam double that records the validated (host, address) pair."""

    def __init__(self, response=None):
        self.opens = []
        self._response = ok_response() if response is None else response

    def open(self, hostname, address, *, path, headers, timeout):
        self.opens.append({
            "hostname": hostname,
            "address": address,
            "path": path,
            "headers": dict(headers),
            "timeout": timeout,
        })
        return self._response


# ---------------------------------------------------------------------------
# 1. Default path wiring / DNS pinning
# ---------------------------------------------------------------------------


def test_default_path_uses_pinned_transport_not_urllib(tmp_path, monkeypatch):
    transport = RecordingTransport()
    monkeypatch.setattr(datafetch, "_PinnedHTTPSTransport",
                        lambda: transport)
    monkeypatch.setattr(datafetch, "_build_opener",
                        lambda *_a, **_k: pytest.fail("urllib opener used"))

    calls = []

    def resolver(host, port=443):
        calls.append((host, port))
        return [PUBLIC_IP]

    path = fetch_slice(make_ref(), allow_hosts=ALLOW_HOSTS,
                       cache_dir=tmp_path / "cache", resolver=resolver)

    assert path.read_bytes() == DATA
    assert calls == [("example.org", 443)]  # exactly one resolution
    assert len(transport.opens) == 1
    opened = transport.opens[0]
    assert opened["hostname"] == "example.org"
    assert opened["address"] == PUBLIC_IP
    assert opened["path"] == "/dataset.bin"
    assert opened["headers"]["Range"] == f"bytes=0-{len(DATA) - 1}"
    assert opened["headers"]["Accept-Encoding"] == "identity"
    assert opened["timeout"] == 30


def test_hostile_resolver_second_answer_is_never_used(tmp_path):
    calls = []

    def hostile_resolver(host, port=443):
        calls.append((host, port))
        # A rebinding resolver: first answer passes the policy, any second
        # lookup would return a private address.
        return [PUBLIC_IP] if len(calls) == 1 else [PRIVATE_IP]

    factory = FakeConnectionFactory(ok_response())
    path = fetch_slice(make_ref(), **fetch_options(
        tmp_path, transport=pinned_transport(factory),
        resolver=hostile_resolver))

    assert path.read_bytes() == DATA
    assert calls == [("example.org", 443)]  # no second lookup happened
    assert factory.addresses == [PUBLIC_IP]  # dialed the validated public IP
    assert PRIVATE_IP not in factory.addresses  # never contacted the private IP


def test_single_answer_mixing_public_and_private_is_rejected(tmp_path):
    factory = FakeConnectionFactory(ok_response())
    with pytest.raises(UrlNotAllowed):
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory),
            resolver=lambda _host, _port=443: [PUBLIC_IP, PRIVATE_IP]))
    assert factory.connections == []


def test_ipv4_mapped_ipv6_private_address_is_rejected(tmp_path):
    factory = FakeConnectionFactory(ok_response())
    with pytest.raises(UrlNotAllowed):
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory),
            resolver=lambda _host, _port=443: ["::ffff:10.1.2.3"]))
    assert factory.connections == []


# ---------------------------------------------------------------------------
# 2. TLS: connect to the IP, verify/SNI the hostname
# ---------------------------------------------------------------------------


class FakeRawSocket:
    """Captures request bytes and setopt calls instead of touching a network."""

    def __init__(self):
        self.sent = b""
        self.setsockopt_calls = []
        self.closed = False

    def setsockopt(self, level, option, value):
        self.setsockopt_calls.append((level, option, value))

    def sendall(self, data):
        self.sent += bytes(data)

    def close(self):
        self.closed = True


class FakeSSLContext:
    """Records the ``server_hostname`` TLS would be given."""

    def __init__(self):
        self.server_hostnames = []

    def wrap_socket(self, sock, server_hostname=None):
        self.server_hostnames.append(server_hostname)
        return sock


def test_pinned_connection_dials_validated_ip_with_hostname_sni():
    raw_socket = FakeRawSocket()
    context = FakeSSLContext()
    socket_calls = []

    def socket_factory(address, timeout=None, source_address=None):
        socket_calls.append((address, timeout, source_address))
        return raw_socket

    connection = datafetch._PinnedHTTPSConnection(
        "example.org", PUBLIC_IP, timeout=12, context=context,
        socket_factory=socket_factory)
    connection.connect()

    # The TCP connection goes to the pinned IP:port ...
    assert socket_calls == [((PUBLIC_IP, 443), 12, None)]
    # ... while TLS SNI / certificate hostname verification targets the host.
    assert context.server_hostnames == ["example.org"]
    assert PUBLIC_IP not in context.server_hostnames
    assert connection.host == "example.org"
    assert connection.port == 443
    assert connection.sock is raw_socket


def test_pinned_connection_uses_default_ca_verifying_context():
    connection = datafetch._PinnedHTTPSConnection(
        "example.org", PUBLIC_IP, timeout=5)
    context = connection._context
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


def test_pinned_connection_request_has_range_host_and_identity_headers():
    raw_socket = FakeRawSocket()
    connection = datafetch._PinnedHTTPSConnection(
        "example.org", PUBLIC_IP, timeout=5, context=FakeSSLContext(),
        socket_factory=lambda *_args: raw_socket)
    connection.connect()
    connection.request("GET", "/dataset.bin", headers={
        "Range": f"bytes=0-{len(DATA) - 1}",
        "Accept-Encoding": "identity",
        "User-Agent": "yuki-datafetch/0.1",
    })

    head = raw_socket.sent.split(b"\r\n\r\n", 1)[0]
    assert head.startswith(b"GET /dataset.bin HTTP/1.1\r\n")
    assert b"Host: example.org\r\n" in head
    assert b"Range: bytes=0-1023\r\n" in head
    assert b"Accept-Encoding: identity\r\n" in head
    # The pinned IP must not leak into the request headers (Host stays a name).
    assert PUBLIC_IP.encode() not in head


# ---------------------------------------------------------------------------
# 3. Manual redirect handling
# ---------------------------------------------------------------------------


def test_redirect_to_loopback_is_rejected_before_connect(tmp_path):
    factory = FakeConnectionFactory(
        redirect_response("http://127.0.0.1/internal.bin"), ok_response())
    calls = []

    def resolver(host, port=443):
        calls.append((host, port))
        return [PUBLIC_IP]

    with pytest.raises(UrlNotAllowed):
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory), resolver=resolver))

    assert len(factory.connections) == 1  # only the original request
    assert factory.addresses == [PUBLIC_IP]
    assert calls == [("example.org", 443)]  # loopback never even resolved
    assert not cache_file(tmp_path).exists()


def test_redirect_to_non_allowlisted_host_is_rejected_before_connect(tmp_path):
    factory = FakeConnectionFactory(
        redirect_response("https://evil.example.net/steal.bin"), ok_response())

    with pytest.raises(UrlNotAllowed):
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory)))

    assert len(factory.connections) == 1
    assert factory.addresses == [PUBLIC_IP]
    assert not cache_file(tmp_path).exists()


def test_redirect_to_allowlisted_host_is_revalidated_and_repinned(tmp_path):
    addresses = {"data.example.org": PUBLIC_IP,
                 "cdn.example.org": PUBLIC_IP_2}
    calls, resolver = recording_resolver(addresses)
    factory = FakeConnectionFactory(
        redirect_response("https://cdn.example.org/other.bin"), ok_response())
    ref = make_ref(url="https://data.example.org/dataset.bin")

    path = fetch_slice(ref, allow_hosts=(".example.org",),
                       cache_dir=tmp_path / "cache", resolver=resolver,
                       pinned_transport=pinned_transport(factory),
                       sleep=no_sleep)

    assert path.read_bytes() == DATA
    assert calls == [("data.example.org", 443), ("cdn.example.org", 443)]
    assert [(connection.hostname, connection.address)
            for connection in factory.connections] == [
        ("data.example.org", PUBLIC_IP),
        ("cdn.example.org", PUBLIC_IP_2),
    ]
    assert factory.connections[1].requests[0]["path"] == "/other.bin"
    assert all(connection.closed for connection in factory.connections)


def test_relative_redirect_is_resolved_against_the_current_url(tmp_path):
    calls, resolver = recording_resolver({"example.org": PUBLIC_IP})
    factory = FakeConnectionFactory(
        redirect_response("/other.bin"), ok_response())

    path = fetch_slice(make_ref(), **fetch_options(
        tmp_path, transport=pinned_transport(factory), resolver=resolver))

    assert path.read_bytes() == DATA
    assert [call[0] for call in calls] == ["example.org", "example.org"]
    assert factory.connections[1].requests[0]["path"] == "/other.bin"


def test_redirect_to_allowlisted_host_with_private_answer_is_rejected(tmp_path):
    addresses = {"data.example.org": PUBLIC_IP,
                 "cdn.example.org": PRIVATE_IP}
    calls, resolver = recording_resolver(addresses)
    factory = FakeConnectionFactory(
        redirect_response("https://cdn.example.org/other.bin"), ok_response())
    ref = make_ref(url="https://data.example.org/dataset.bin")

    with pytest.raises(UrlNotAllowed):
        fetch_slice(ref, allow_hosts=(".example.org",),
                    cache_dir=tmp_path / "cache", resolver=resolver,
                    pinned_transport=pinned_transport(factory),
                    sleep=no_sleep)

    # The redirect target is validated+pinned before any socket is opened.
    assert calls == [("data.example.org", 443), ("cdn.example.org", 443)]
    assert len(factory.connections) == 1
    assert factory.addresses == [PUBLIC_IP]
    assert not cache_file(tmp_path).exists()


def test_more_than_two_redirects_are_rejected(tmp_path):
    factory = FakeConnectionFactory(
        redirect_response("https://example.org/a.bin"),
        redirect_response("https://example.org/b.bin"),
        redirect_response("https://example.org/c.bin"),
        ok_response(),
    )

    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory)))

    assert "too many redirects" in str(info.value)
    assert len(factory.connections) == 3  # initial + two followed redirects
    assert not cache_file(tmp_path).exists()


# ---------------------------------------------------------------------------
# 4. Normal 206 success, header checks and cache reuse
# ---------------------------------------------------------------------------


def test_pinned_206_success_writes_verified_cache(tmp_path):
    factory = FakeConnectionFactory(ok_response())

    path = fetch_slice(make_ref(), **fetch_options(
        tmp_path, transport=pinned_transport(factory)))

    assert path == cache_file(tmp_path)
    assert path.read_bytes() == DATA
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]

    connection = factory.connections[0]
    assert (connection.hostname, connection.address) == ("example.org",
                                                         PUBLIC_IP)
    assert connection.port == 443
    assert connection.timeout == 30
    request = connection.requests[0]
    assert request["method"] == "GET"
    assert request["path"] == "/dataset.bin"
    assert request["headers"]["Range"] == f"bytes=0-{len(DATA) - 1}"
    assert request["headers"]["Accept-Encoding"] == "identity"
    assert request["headers"]["User-Agent"] == "yuki-datafetch/0.1"
    assert connection.closed


def test_pinned_cache_hit_avoids_dns_and_connection(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    seeded = cache_dir / f"{SLICE_SHA}.bin"
    seeded.write_bytes(DATA)

    class BoomTransport:
        def open(self, *_args, **_kwargs):
            raise AssertionError("a cache hit must not open a connection")

    path = fetch_slice(make_ref(), allow_hosts=ALLOW_HOSTS,
                       cache_dir=cache_dir, resolver=must_not_resolve,
                       pinned_transport=BoomTransport(), sleep=no_sleep)
    assert path == seeded
    assert path.read_bytes() == DATA


@pytest.mark.parametrize(
    "response",
    [
        FakeHTTPResponse(DATA, status=200, headers=ok_headers()),
        FakeHTTPResponse(DATA, headers={**ok_headers(),
                                        "Content-Encoding": "gzip"}),
        FakeHTTPResponse(DATA[:-1], headers=ok_headers()),  # short body
        FakeHTTPResponse(DATA + b"x", headers=ok_headers()),  # oversized body
        FakeHTTPResponse(DATA, headers={"Content-Range": "bytes 1-1024/1025"}),
        FakeHTTPResponse(DATA, headers={"Content-Length": str(len(DATA) - 1)}),
        # A 206 without any Content-Range is malformed and must be refused
        # before the body is read.
        FakeHTTPResponse(DATA, headers={"Content-Length": str(len(DATA))}),
    ],
    ids=["status-200", "gzip-encoding", "short-body", "oversized-body",
         "bad-content-range", "bad-content-length", "missing-content-range"],
)
def test_pinned_rejects_bad_range_responses_without_retry(tmp_path, response):
    sleeps = []
    factory = FakeConnectionFactory(response, ok_response())

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory),
            sleep=sleeps.append))

    assert len(factory.connections) == 1
    assert sleeps == []
    assert not cache_file(tmp_path).exists()


def test_pinned_body_read_is_capped_at_slice_length_plus_one(tmp_path):
    response = FakeHTTPResponse(DATA + b"x", headers=ok_headers())
    factory = FakeConnectionFactory(response)

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory)))

    assert response.read_sizes == [len(DATA) + 1]


# ---------------------------------------------------------------------------
# 5. Retry behaviour is unchanged on the pinned path
# ---------------------------------------------------------------------------


def test_pinned_retries_transient_connect_error_then_succeeds(tmp_path):
    sleeps = []
    calls = []

    def resolver(host, port=443):
        calls.append((host, port))
        return [PUBLIC_IP]

    factory = FakeConnectionFactory(ConnectionError("connection refused"),
                                    ok_response())
    path = fetch_slice(make_ref(), allow_hosts=ALLOW_HOSTS,
                       cache_dir=tmp_path / "cache", resolver=resolver,
                       pinned_transport=pinned_transport(factory),
                       retries=2, backoff=0.2, sleep=sleeps.append)

    assert path.read_bytes() == DATA
    assert sleeps == [0.2]
    assert len(factory.connections) == 1  # only the successful attempt dialed
    assert factory.addresses == [PUBLIC_IP]
    # The pin is reused across retries: no second DNS lookup.
    assert calls == [("example.org", 443)]


def test_pinned_retries_5xx_then_succeeds(tmp_path):
    sleeps = []
    factory = FakeConnectionFactory(FakeHTTPResponse(b"", status=503),
                                    ok_response())

    path = fetch_slice(make_ref(), **fetch_options(
        tmp_path, transport=pinned_transport(factory), retries=2,
        backoff=0.2, sleep=sleeps.append))

    assert path.read_bytes() == DATA
    assert sleeps == [0.2]
    assert len(factory.connections) == 2
    assert all(connection.closed for connection in factory.connections)


def test_pinned_exhausted_retries_raise_fetch_error(tmp_path):
    sleeps = []
    factory = FakeConnectionFactory(*[TimeoutError("timed out")] * 3)

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory), retries=2,
            backoff=0.1, sleep=sleeps.append))

    assert sleeps == [0.1, 0.2]
    assert not cache_file(tmp_path).exists()


def test_pinned_tls_verification_failure_is_not_retried(tmp_path):
    sleeps = []
    factory = FakeConnectionFactory(
        ssl.SSLCertVerificationError("hostname mismatch"), ok_response())

    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory), retries=2,
            backoff=0.2, sleep=sleeps.append))

    assert "TLS certificate verification failed" in str(info.value)
    assert len(factory.connections) == 0  # never got past the handshake
    assert sleeps == []  # certificate failures are never transient
    assert not cache_file(tmp_path).exists()


# ---------------------------------------------------------------------------
# 6. Backwards compatibility: opener injection and transport validation
# ---------------------------------------------------------------------------


class FakeOpener:
    """Legacy urllib-style opener double."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.timeouts = []

    @property
    def call_count(self):
        return len(self.requests)

    def open(self, request, timeout=None):
        self.requests.append(request)
        self.timeouts.append(timeout)
        if not self.responses:
            raise AssertionError("unexpected network request")
        outcome = self.responses.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_injected_opener_path_is_unchanged(tmp_path):
    opener = FakeOpener(ok_response())

    path = fetch_slice(make_ref(), allow_hosts=ALLOW_HOSTS,
                       cache_dir=tmp_path / "cache", opener=opener,
                       resolver=public_resolver,
                       pinned_transport=object(),  # ignored when opener given
                       sleep=no_sleep)

    assert path.read_bytes() == DATA
    assert opener.call_count == 1
    assert opener.timeouts == [30]
    assert opener.requests[0].get_header("Range") == f"bytes=0-{len(DATA) - 1}"


def test_pinned_transport_must_expose_open(tmp_path):
    with pytest.raises(FetchError):
        fetch_slice(make_ref(), allow_hosts=ALLOW_HOSTS,
                    cache_dir=tmp_path / "cache", resolver=must_not_resolve,
                    pinned_transport=object(), sleep=no_sleep)


# ---------------------------------------------------------------------------
# 7. Content-Range is mandatory and the total deadline applies on this path
# ---------------------------------------------------------------------------


def test_pinned_accepts_exact_content_range_for_offset_slice(tmp_path):
    body = DATA[512:]
    ref = make_ref(data=body, start=512)
    response = FakeHTTPResponse(
        body,
        headers={"Content-Range": f"bytes 512-{len(DATA) - 1}/{len(DATA)}"})
    factory = FakeConnectionFactory(response)

    path = fetch_slice(ref, **fetch_options(
        tmp_path, transport=pinned_transport(factory)))

    assert path.read_bytes() == body


def test_pinned_rejects_206_without_content_range(tmp_path):
    response = FakeHTTPResponse(DATA,
                                headers={"Content-Length": str(len(DATA))})
    factory = FakeConnectionFactory(response)

    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=pinned_transport(factory)))

    assert "Content-Range" in str(info.value)
    assert len(factory.connections) == 1
    assert response.read_sizes == []  # rejected before the body was read
    assert not cache_file(tmp_path).exists()


def test_pinned_rejects_cached_oversize_slice_without_reading(
        tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    seeded = cache_dir / f"{SLICE_SHA}.bin"
    seeded.write_bytes(DATA)

    class BoomTransport:
        def open(self, *_args, **_kwargs):
            raise AssertionError("an oversized slice must not reach the network")

    def fail_if_read(*_args, **_kwargs):
        raise AssertionError("an oversized cache entry must not be read")

    monkeypatch.setattr(datafetch, "_cache_is_valid", fail_if_read)
    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), allow_hosts=ALLOW_HOSTS, cache_dir=cache_dir,
                    max_bytes=len(DATA) - 1, resolver=must_not_resolve,
                    pinned_transport=BoomTransport(), sleep=no_sleep)

    assert "max_bytes" in str(info.value)
    assert seeded.read_bytes() == DATA


def test_pinned_slow_drip_aborts_at_total_deadline(tmp_path):
    clock = FakeClock()
    response = SlowDripResponse(clock)
    transport = RecordingTransport(response=response)
    sleeps = []

    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, transport=transport, clock=clock, total_timeout=60.0,
            sleep=sleeps.append))

    assert "deadline" in str(info.value)
    assert len(transport.opens) == 1  # the drained budget is not retried
    assert sleeps == []
    assert response.closed
    assert not cache_file(tmp_path).exists()


def test_pinned_deadline_caps_transport_request_timeout(tmp_path):
    clock = FakeClock()
    transport = RecordingTransport()

    path = fetch_slice(make_ref(), **fetch_options(
        tmp_path, transport=transport, clock=clock, timeout=30,
        total_timeout=10.0))

    assert path.read_bytes() == DATA
    assert transport.opens[0]["timeout"] == 10  # min(timeout, remaining budget)


class _Read1Body:
    """Inner body exposing ``read1`` like a real ``http.client`` response."""

    status = 206
    headers = ok_headers()

    def __init__(self):
        self.calls = []

    def read1(self, size=-1):
        self.calls.append(("read1", size))
        return b""

    def read(self, size=-1):
        self.calls.append(("read", size))
        return b""


def test_pinned_response_read1_delegates_to_underlying_response():
    inner = _Read1Body()
    response = datafetch._PinnedHTTPResponse(object(), inner)

    assert response.read1(9) == b""
    assert inner.calls == [("read1", 9)]
