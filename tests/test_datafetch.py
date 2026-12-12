"""Offline tests for :mod:`yuki.datafetch`.

Everything here runs without real network access: DNS resolution is injected
via the ``resolver`` hook (or ``socket.getaddrinfo`` is monkeypatched) and HTTP
is replaced by ``FakeOpener`` / ``FakeResponse`` doubles.
"""
from __future__ import annotations

import hashlib
import socket
import urllib.error
import urllib.request

import pytest

from yuki import datafetch
from yuki.datafetch import (
    MAX_SLICE_BYTES,
    FetchError,
    SliceMismatch,
    SliceRef,
    UrlNotAllowed,
    fetch_slice,
    validate_url,
)

PUBLIC_IP = "93.184.216.34"
SOURCE_URL = "https://example.org/dataset.bin"
ALLOW_HOSTS = ("example.org",)
DATA = bytes(range(256)) * 4  # 1024 bytes
SLICE_SHA = hashlib.sha256(DATA).hexdigest()


def no_sleep(_seconds):
    return None


def public_resolver(_host, _port=443):
    return [PUBLIC_IP]


def must_not_resolve(_host, _port=443):
    raise AssertionError("resolver must not be called")


def recording_resolver():
    calls = []

    def resolve(host, port=443):
        calls.append((host, port))
        return [PUBLIC_IP]

    return calls, resolve


def make_ref(*, data=DATA, url=SOURCE_URL, start=0):
    return SliceRef(url, start, len(data), hashlib.sha256(data).hexdigest())


def _ref_kwargs(**overrides):
    values = {
        "source_url": SOURCE_URL,
        "byte_start": 0,
        "byte_length": len(DATA),
        "slice_sha256": SLICE_SHA,
    }
    values.update(overrides)
    return values


class FakeResponse:
    """Minimal stand-in for an ``http.client.HTTPResponse`` (a real stream)."""

    def __init__(self, body, *, status=206, headers=None, url=None):
        self._body = body
        self._offset = 0
        self.status = status
        self.headers = dict(headers or {})
        self._url = url
        self.closed = False

    def read(self, size=-1):
        if size is None or size < 0:
            data = self._body[self._offset:]
            self._offset = len(self._body)
            return data
        data = self._body[self._offset:self._offset + size]
        self._offset += len(data)
        return data

    def geturl(self):
        return self._url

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


class SlowDripResponse(FakeResponse):
    """206 response that delivers a few bytes per read on a fake slow clock."""

    DRIP_BYTES = 256
    DRIP_SECONDS = 30.0

    def __init__(self, clock):
        super().__init__(
            DATA,
            headers={
                "Content-Range": f"bytes 0-{len(DATA) - 1}/{len(DATA)}",
                "Content-Length": str(len(DATA)),
            },
        )
        self._clock = clock

    def read(self, size=-1):
        self._clock.advance(self.DRIP_SECONDS)
        if size is None or size < 0:
            amount = self.DRIP_BYTES
        else:
            amount = min(size, self.DRIP_BYTES)
        return super().read(amount)


class NoArgReadResponse:
    """Test double that only implements ``read()``, like a hand-rolled fake."""

    status = 206
    headers = {
        "Content-Range": f"bytes 0-{len(DATA) - 1}/{len(DATA)}",
    }

    def read(self):
        return DATA

    def close(self):
        return None


class Read1SlowDripResponse:
    """Response double with ``read1`` (http.client-like) that drips slowly."""

    DRIP_BYTES = 256
    DRIP_SECONDS = 30.0

    status = 206
    headers = {
        "Content-Range": f"bytes 0-{len(DATA) - 1}/{len(DATA)}",
    }

    def __init__(self, clock):
        self._clock = clock
        self._offset = 0
        self.read1_calls = []
        self.closed = False

    def read1(self, size=-1):
        self.read1_calls.append(size)
        self._clock.advance(self.DRIP_SECONDS)
        if size is None or size < 0:
            amount = self.DRIP_BYTES
        else:
            amount = min(size, self.DRIP_BYTES)
        data = DATA[self._offset:self._offset + amount]
        self._offset += len(data)
        return data

    def read(self, size=-1):
        raise AssertionError("_read_body must prefer read1 when available")

    def close(self):
        self.closed = True


class FakeOpener:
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


def ok_response(body=DATA, *, url=None):
    return FakeResponse(
        body,
        headers={
            "Content-Range": f"bytes 0-{len(body) - 1}/{len(body)}",
            "Content-Length": str(len(body)),
        },
        url=url,
    )


def fetch_options(tmp_path, opener, **overrides):
    options = {
        "allow_hosts": ALLOW_HOSTS,
        "cache_dir": tmp_path / "cache",
        "opener": opener,
        "resolver": public_resolver,
        "sleep": no_sleep,
    }
    options.update(overrides)
    return options


def cache_file(tmp_path):
    return tmp_path / "cache" / f"{SLICE_SHA}.bin"


# ---------------------------------------------------------------------------
# 1. SliceRef validation
# ---------------------------------------------------------------------------


def test_slice_ref_accepts_valid_descriptor():
    ref = make_ref()
    assert ref.source_url == SOURCE_URL
    assert ref.byte_start == 0
    assert ref.byte_length == len(DATA)
    assert ref.slice_sha256 == SLICE_SHA


def test_slice_ref_accepts_query_and_max_length():
    ref = SliceRef("https://example.org/data.bin?signature=abc", 0,
                   MAX_SLICE_BYTES, "b" * 64)
    assert ref.byte_length == MAX_SLICE_BYTES


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_url": "http://example.org/dataset.bin"},
        {"source_url": "ftp://example.org/dataset.bin"},
        {"source_url": "example.org/dataset.bin"},
        {"source_url": "https://user:pw@example.org/dataset.bin"},
        {"source_url": "https://example.org/dataset.bin#fragment"},
        {"source_url": "https:///dataset.bin"},
        {"source_url": "https://example.org:notaport/dataset.bin"},
        {"source_url": None},
        {"slice_sha256": "A" * 64},
        {"slice_sha256": "0" * 63},
        {"slice_sha256": "g" * 64},
        {"slice_sha256": SLICE_SHA + "0"},
        {"byte_start": -1},
        {"byte_start": "0"},
        {"byte_length": 0},
        {"byte_length": MAX_SLICE_BYTES + 1},
        {"byte_length": 1.5},
    ],
)
def test_slice_ref_rejects_invalid_descriptor(overrides):
    with pytest.raises(ValueError):
        SliceRef(**_ref_kwargs(**overrides))


def test_exception_hierarchy():
    assert issubclass(FetchError, ValueError)
    assert issubclass(UrlNotAllowed, FetchError)
    assert issubclass(SliceMismatch, FetchError)


# ---------------------------------------------------------------------------
# 2. URL allowlist and address policy
# ---------------------------------------------------------------------------


def test_validate_url_allows_allowlisted_https():
    calls, resolver = recording_resolver()
    validate_url(SOURCE_URL, ALLOW_HOSTS, resolver=resolver)
    assert calls == [("example.org", 443)]


def test_validate_url_accepts_explicit_443_and_uppercase_host():
    validate_url("https://EXAMPLE.ORG:443/dataset.bin", ALLOW_HOSTS,
                 resolver=public_resolver)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org/dataset.bin",
        "ftp://example.org/dataset.bin",
        "example.org/dataset.bin",
        "https://user:pw@example.org/dataset.bin",
        "https://example.org/dataset.bin#fragment",
        "https://example.org:8443/dataset.bin",
        "https:///dataset.bin",
    ],
)
def test_validate_url_rejects_policy_violations(url):
    with pytest.raises(UrlNotAllowed):
        validate_url(url, ALLOW_HOSTS, resolver=public_resolver)


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/dataset.bin",
        "https://[::1]/dataset.bin",
        "https://93.184.216.34/dataset.bin",
    ],
)
def test_validate_url_rejects_ip_literals_even_if_allowlisted(url):
    with pytest.raises(UrlNotAllowed):
        validate_url(url, ("127.0.0.1", "::1", "93.184.216.34"),
                     resolver=public_resolver)


def test_validate_url_rejects_non_allowlisted_host_without_resolving():
    calls, resolver = recording_resolver()
    with pytest.raises(UrlNotAllowed):
        validate_url("https://evil.example.net/dataset.bin", ALLOW_HOSTS,
                     resolver=resolver)
    assert calls == []


def test_validate_url_suffix_allowlist_matches_subdomains():
    validate_url("https://cdn.example.org/dataset.bin", (".example.org",),
                 resolver=public_resolver)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/dataset.bin",  # bare apex needs its own entry
        "https://notexample.org/dataset.bin",
        "https://evil-example.org/dataset.bin",
        "https://example.org.evil.net/dataset.bin",
    ],
)
def test_validate_url_suffix_allowlist_rejects_lookalikes(url):
    with pytest.raises(UrlNotAllowed):
        validate_url(url, (".example.org",), resolver=public_resolver)


def test_validate_url_exact_entry_does_not_match_subdomains():
    with pytest.raises(UrlNotAllowed):
        validate_url("https://cdn.example.org/dataset.bin", ALLOW_HOSTS,
                     resolver=public_resolver)


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "127.10.0.1",
        "10.1.2.3",
        "172.16.5.5",
        "192.168.0.5",
        "169.254.10.10",
        "224.0.0.1",
        "0.0.0.0",
        "::1",
        "fe80::1",
        "ff02::1",
        "::ffff:127.0.0.1",
    ],
)
def test_validate_url_rejects_unsafe_resolved_addresses(address):
    with pytest.raises(UrlNotAllowed):
        validate_url(SOURCE_URL, ALLOW_HOSTS,
                     resolver=lambda _host, _port: [address])


def test_validate_url_rejects_when_any_resolved_address_is_unsafe():
    with pytest.raises(UrlNotAllowed):
        validate_url(SOURCE_URL, ALLOW_HOSTS,
                     resolver=lambda _host, _port: [PUBLIC_IP, "10.0.0.7"])


def test_validate_url_wraps_resolution_failure():
    def failing_resolver(_host, _port=443):
        raise socket.gaierror("no dns for you")

    with pytest.raises(FetchError):
        validate_url(SOURCE_URL, ALLOW_HOSTS, resolver=failing_resolver)


def test_validate_url_uses_getaddrinfo_by_default(monkeypatch):
    calls = []

    def fake_getaddrinfo(host, port):
        calls.append((host, port))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 (PUBLIC_IP, port))]

    monkeypatch.setattr(datafetch.socket, "getaddrinfo", fake_getaddrinfo)
    validate_url(SOURCE_URL, ALLOW_HOSTS)
    assert calls == [("example.org", 443)]


def test_validate_url_accepts_positional_resolver_for_tests():
    calls, resolver = recording_resolver()
    validate_url(SOURCE_URL, ALLOW_HOSTS, resolver)
    assert calls == [("example.org", 443)]


# ---------------------------------------------------------------------------
# 3. Successful fetch and cache reuse
# ---------------------------------------------------------------------------


def test_fetch_slice_writes_verified_cache(tmp_path):
    opener = FakeOpener(ok_response())
    path = fetch_slice(make_ref(), **fetch_options(tmp_path, opener))

    assert path == cache_file(tmp_path)
    assert path.read_bytes() == DATA
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]
    request = opener.requests[0]
    assert request.get_header("Range") == f"bytes=0-{len(DATA) - 1}"
    assert request.get_method() == "GET"
    assert opener.timeouts == [30]


def test_fetch_slice_requests_offset_range(tmp_path):
    body = DATA[512:]
    ref = make_ref(data=body, start=512)
    opener = FakeOpener(FakeResponse(
        body,
        headers={"Content-Range": f"bytes 512-{len(DATA) - 1}/{len(DATA)}"},
    ))
    path = fetch_slice(ref, **fetch_options(tmp_path, opener))

    assert opener.requests[0].get_header("Range") == f"bytes=512-{len(DATA) - 1}"
    assert path.read_bytes() == body


def test_fetch_slice_accepts_minimal_read_double(tmp_path):
    opener = FakeOpener(NoArgReadResponse())
    path = fetch_slice(make_ref(), **fetch_options(tmp_path, opener))
    assert path.read_bytes() == DATA


def test_fetch_slice_cache_hit_skips_network_and_url_validation(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    seeded = cache_dir / f"{SLICE_SHA}.bin"
    seeded.write_bytes(DATA)
    opener = FakeOpener()  # raises if a network request is attempted

    path = fetch_slice(
        make_ref(),
        allow_hosts=(),  # deliberately invalid: must not be consulted
        cache_dir=cache_dir,
        opener=opener,
        resolver=must_not_resolve,
        sleep=no_sleep,
    )
    assert path == seeded
    assert opener.call_count == 0


def test_fetch_slice_cache_hit_does_not_read_tampered_file(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / f"{SLICE_SHA}.bin").write_bytes(b"not the slice")
    opener = FakeOpener(ok_response())

    path = fetch_slice(make_ref(), **fetch_options(tmp_path, opener))
    assert path.read_bytes() == DATA
    assert opener.call_count == 1


# ---------------------------------------------------------------------------
# 4. Hash mismatch
# ---------------------------------------------------------------------------


def test_fetch_slice_hash_mismatch_raises_without_retry_or_cache(tmp_path):
    tampered = bytes([DATA[0] ^ 0xFF]) + DATA[1:]
    sleeps = []
    opener = FakeOpener(ok_response(tampered))

    with pytest.raises(SliceMismatch) as info:
        fetch_slice(make_ref(), **fetch_options(tmp_path, opener,
                                                sleep=sleeps.append))

    assert "SHA256 mismatch" in str(info.value)
    assert opener.call_count == 1
    assert sleeps == []
    assert not cache_file(tmp_path).exists()


# ---------------------------------------------------------------------------
# 5. Response validation, retries and non-retryable failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(DATA[:-1]),  # short body
        FakeResponse(DATA, status=200),  # range ignored
        FakeResponse(b"", status=404),  # client error
        FakeResponse(b"", status=403),
        FakeResponse(DATA, headers={"Content-Range": "bytes 1-1024/1025"}),
        FakeResponse(DATA, headers={"Content-Range": "chunks 0-1023/1024"}),
        FakeResponse(DATA, headers={"Content-Length": str(len(DATA) - 1)}),
    ],
)
def test_fetch_slice_rejects_bad_responses_without_retry(tmp_path, response):
    sleeps = []
    opener = FakeOpener(response, ok_response())

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), **fetch_options(tmp_path, opener,
                                                sleep=sleeps.append))

    assert opener.call_count == 1
    assert sleeps == []
    assert not cache_file(tmp_path).exists()


def test_fetch_slice_retries_5xx_then_succeeds(tmp_path):
    sleeps = []
    opener = FakeOpener(FakeResponse(b"", status=503), ok_response())

    path = fetch_slice(make_ref(), **fetch_options(
        tmp_path, opener, retries=3, backoff=0.2, sleep=sleeps.append))

    assert sleeps == [0.2]
    assert opener.call_count == 2
    assert path.read_bytes() == DATA


def test_fetch_slice_retries_429_urlerror_and_timeout(tmp_path):
    sleeps = []
    opener = FakeOpener(
        FakeResponse(b"", status=429),
        urllib.error.URLError("temporary failure"),
        TimeoutError("timed out"),
        ok_response(),
    )

    path = fetch_slice(make_ref(), **fetch_options(
        tmp_path, opener, retries=3, backoff=0.5, sleep=sleeps.append))

    assert sleeps == [0.5, 1.0, 2.0]
    assert opener.call_count == 4
    assert path.read_bytes() == DATA


def test_fetch_slice_retries_http_error_5xx(tmp_path):
    error = urllib.error.HTTPError(SOURCE_URL, 502, "bad gateway", {}, None)
    opener = FakeOpener(error, ok_response())

    path = fetch_slice(make_ref(), **fetch_options(tmp_path, opener))
    assert opener.call_count == 2
    assert path.read_bytes() == DATA


def test_fetch_slice_exhausted_retries_raise_fetch_error(tmp_path):
    sleeps = []
    opener = FakeOpener(*[FakeResponse(b"", status=500) for _ in range(3)])

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, opener, retries=2, backoff=0.1, sleep=sleeps.append))

    assert opener.call_count == 3  # one attempt plus two retries
    assert sleeps == [0.1, 0.2]
    assert not cache_file(tmp_path).exists()


def test_fetch_slice_does_not_retry_client_error(tmp_path):
    sleeps = []
    opener = FakeOpener(FakeResponse(b"", status=400), ok_response())

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), **fetch_options(tmp_path, opener,
                                                sleep=sleeps.append))

    assert opener.call_count == 1
    assert sleeps == []


def test_fetch_slice_does_not_retry_http_error_client_error(tmp_path):
    error = urllib.error.HTTPError(SOURCE_URL, 404, "not found", {}, None)
    sleeps = []
    opener = FakeOpener(error, ok_response())

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), **fetch_options(tmp_path, opener,
                                                sleep=sleeps.append))

    assert opener.call_count == 1
    assert sleeps == []


def test_fetch_slice_hash_mismatch_after_retryable_error_is_not_retried(tmp_path):
    tampered = bytes([DATA[0] ^ 0xFF]) + DATA[1:]
    sleeps = []
    opener = FakeOpener(FakeResponse(b"", status=500), ok_response(tampered))

    with pytest.raises(SliceMismatch):
        fetch_slice(make_ref(), **fetch_options(tmp_path, opener,
                                                sleep=sleeps.append))

    assert opener.call_count == 2
    assert sleeps == [0.2]


# ---------------------------------------------------------------------------
# 6. Cache tampering
# ---------------------------------------------------------------------------


def test_fetch_slice_refetches_tampered_cache(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    tampered = cache_dir / f"{SLICE_SHA}.bin"
    tampered.write_bytes(b"tampered cache content")
    opener = FakeOpener(ok_response())

    path = fetch_slice(make_ref(), **fetch_options(tmp_path, opener))

    assert path.read_bytes() == DATA
    assert opener.call_count == 1


def test_fetch_slice_discards_tampered_cache_when_refetch_fails(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    tampered = cache_dir / f"{SLICE_SHA}.bin"
    tampered.write_bytes(b"tampered cache content")
    opener = FakeOpener(FakeResponse(b"", status=500))

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), **fetch_options(tmp_path, opener, retries=0))

    assert not tampered.exists()


# ---------------------------------------------------------------------------
# 7. Oversized slices
# ---------------------------------------------------------------------------


def test_fetch_slice_rejects_oversized_slice_before_network(tmp_path):
    calls, resolver = recording_resolver()
    opener = FakeOpener()

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), allow_hosts=ALLOW_HOSTS,
                    cache_dir=tmp_path / "cache", max_bytes=len(DATA) - 1,
                    opener=opener, resolver=resolver, sleep=no_sleep)

    assert opener.call_count == 0
    assert calls == []
    assert not cache_file(tmp_path).exists()


def test_fetch_slice_allows_length_equal_to_max_bytes(tmp_path):
    opener = FakeOpener(ok_response())
    path = fetch_slice(make_ref(), **fetch_options(
        tmp_path, opener, max_bytes=len(DATA)))
    assert path.read_bytes() == DATA


def test_fetch_slice_rejects_cached_oversize_slice_without_reading(
        tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    seeded = cache_dir / f"{SLICE_SHA}.bin"
    seeded.write_bytes(DATA)

    def fail_if_read(*_args, **_kwargs):
        raise AssertionError("an oversized cache entry must not be read")

    monkeypatch.setattr(datafetch, "_cache_is_valid", fail_if_read)
    opener = FakeOpener()

    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), allow_hosts=ALLOW_HOSTS, cache_dir=cache_dir,
                    max_bytes=len(DATA) - 1, opener=opener,
                    resolver=must_not_resolve, sleep=no_sleep)

    assert "max_bytes" in str(info.value)
    assert opener.call_count == 0
    # The budget check happens before the cache path: the file is untouched.
    assert seeded.read_bytes() == DATA


# ---------------------------------------------------------------------------
# 8. Redirect targets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "final_url",
    [
        "https://evil.example.net/steal.bin",
        "http://example.org/downgraded.bin",
        "https://127.0.0.1/internal.bin",
        "https://example.org.evil.net/steal.bin",
    ],
)
def test_fetch_slice_rejects_unsafe_redirect_target(tmp_path, final_url):
    opener = FakeOpener(ok_response(url=final_url))

    with pytest.raises(UrlNotAllowed):
        fetch_slice(make_ref(), **fetch_options(tmp_path, opener))

    assert opener.call_count == 1
    assert not cache_file(tmp_path).exists()


def test_fetch_slice_allows_redirect_within_allowlist(tmp_path):
    opener = FakeOpener(ok_response(url="https://cdn.example.org/other.bin"))
    ref = make_ref(url="https://data.example.org/dataset.bin")

    path = fetch_slice(ref, **fetch_options(
        tmp_path, opener, allow_hosts=(".example.org",)))

    assert path.read_bytes() == DATA


class _UrlOnlyResponse:
    """Response double exposing urllib's ``.url`` attribute but no geturl()."""

    status = 206
    headers = {"Content-Range": f"bytes 0-{len(DATA) - 1}/{len(DATA)}"}

    def __init__(self, url):
        self.url = url
        self._offset = 0

    def read(self, size=-1):
        if size is None or size < 0:
            data = DATA[self._offset:]
            self._offset = len(DATA)
            return data
        data = DATA[self._offset:self._offset + size]
        self._offset += len(data)
        return data

    def close(self):
        return None


def test_fetch_slice_rejects_unsafe_redirect_via_url_attribute(tmp_path):
    opener = FakeOpener(_UrlOnlyResponse("https://evil.example.net/steal.bin"))

    with pytest.raises(UrlNotAllowed):
        fetch_slice(make_ref(), **fetch_options(tmp_path, opener))

    assert not cache_file(tmp_path).exists()


def test_builtin_redirect_handler_validates_before_following():
    handler = datafetch._ValidatingRedirectHandler((".example.org",),
                                                   public_resolver)
    request = urllib.request.Request("https://data.example.org/dataset.bin")

    with pytest.raises(UrlNotAllowed):
        handler.redirect_request(request, None, 302, "Found", {},
                                 "https://evil.example.net/dataset.bin")
    with pytest.raises(UrlNotAllowed):
        handler.redirect_request(request, None, 302, "Found", {},
                                 "http://data.example.org/dataset.bin")

    followed = handler.redirect_request(
        request, None, 302, "Found", {},
        "https://cdn.example.org/dataset.bin")
    assert followed.full_url == "https://cdn.example.org/dataset.bin"


def test_fetch_slice_rejects_disallowed_source_url_before_network(tmp_path):
    calls, resolver = recording_resolver()
    opener = FakeOpener()
    ref = make_ref(url="https://evil.example.net/dataset.bin")

    with pytest.raises(UrlNotAllowed):
        fetch_slice(ref, allow_hosts=ALLOW_HOSTS,
                    cache_dir=tmp_path / "cache", opener=opener,
                    resolver=resolver, sleep=no_sleep)

    assert opener.call_count == 0
    assert calls == []


# ---------------------------------------------------------------------------
# 9. Mandatory Content-Range on 206 responses
# ---------------------------------------------------------------------------


def test_fetch_slice_rejects_206_without_content_range(tmp_path):
    sleeps = []
    response = FakeResponse(DATA, headers={"Content-Length": str(len(DATA))})
    opener = FakeOpener(response, ok_response())

    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), **fetch_options(tmp_path, opener,
                                                sleep=sleeps.append))

    assert "Content-Range" in str(info.value)
    assert opener.call_count == 1
    assert sleeps == []
    assert not cache_file(tmp_path).exists()


def test_fetch_slice_accepts_exact_content_range(tmp_path):
    response = FakeResponse(
        DATA,
        headers={"Content-Range":
                 f"bytes 0-{len(DATA) - 1}/{len(DATA)}"})
    opener = FakeOpener(response)

    path = fetch_slice(make_ref(), **fetch_options(tmp_path, opener))

    assert path.read_bytes() == DATA
    assert opener.call_count == 1


def test_fetch_slice_accepts_content_range_with_unknown_total(tmp_path):
    response = FakeResponse(
        DATA,
        headers={"Content-Range": f"bytes 0-{len(DATA) - 1}/*"})
    opener = FakeOpener(response)

    path = fetch_slice(make_ref(), **fetch_options(tmp_path, opener))

    assert path.read_bytes() == DATA


# ---------------------------------------------------------------------------
# 10. Total wall-clock fetch deadline (slow drip)
# ---------------------------------------------------------------------------


def test_fetch_slice_slow_drip_aborts_at_total_deadline(tmp_path):
    clock = FakeClock()
    response = SlowDripResponse(clock)
    sleeps = []
    opener = FakeOpener(response, ok_response())

    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, opener, clock=clock, total_timeout=60.0,
            sleep=sleeps.append))

    assert "deadline" in str(info.value)
    assert opener.call_count == 1  # an exhausted budget is not retried
    assert sleeps == []
    assert response.closed
    assert not cache_file(tmp_path).exists()


def test_fetch_slice_slow_drip_aborts_via_read1(tmp_path):
    clock = FakeClock()
    response = Read1SlowDripResponse(clock)
    opener = FakeOpener(response)

    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, opener, clock=clock, total_timeout=60.0))

    assert "deadline" in str(info.value)
    assert opener.call_count == 1
    assert response.read1_calls  # incremental reads were used
    assert response.closed
    assert not cache_file(tmp_path).exists()


def test_fetch_slice_deadline_caps_request_timeout(tmp_path):
    clock = FakeClock()
    opener = FakeOpener(ok_response())

    path = fetch_slice(make_ref(), **fetch_options(
        tmp_path, opener, clock=clock, timeout=30, total_timeout=10.0))

    assert path.read_bytes() == DATA
    assert opener.timeouts == [10]  # min(timeout, remaining budget)


def test_fetch_slice_deadline_expiry_after_transient_error_stops_retries(
        tmp_path):
    clock = FakeClock()
    sleeps = []

    def sleeping_backoff(seconds):
        sleeps.append(seconds)
        clock.advance(seconds)

    opener = FakeOpener(urllib.error.URLError("temporary failure"))

    with pytest.raises(FetchError) as info:
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, opener, clock=clock, total_timeout=0.5,
            retries=3, backoff=1.0, sleep=sleeping_backoff))

    assert "deadline" in str(info.value)
    assert opener.call_count == 1  # the retry would start past the deadline
    assert sleeps == [1.0]
    assert not cache_file(tmp_path).exists()


@pytest.mark.parametrize("bad_total_timeout", [0, -1, 0.0, True, "60", None])
def test_fetch_slice_rejects_invalid_total_timeout(tmp_path, bad_total_timeout):
    opener = FakeOpener()

    with pytest.raises(FetchError):
        fetch_slice(make_ref(), **fetch_options(
            tmp_path, opener, total_timeout=bad_total_timeout))

    assert opener.call_count == 0
    assert not cache_file(tmp_path).exists()
