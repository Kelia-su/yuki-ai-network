"""Byte-range slice fetching for VPS-issued job bundles.

In the VPS-only job-bundle design the coordinator knows the public dataset URL
and the byte range of every job, but workers receive only a small
:class:`SliceRef` descriptor (URL, byte range, expected SHA256).  A worker
fetches exactly those bytes, verifies them locally and caches the result by
content hash, so the same slice is never downloaded twice and a lying dataset
mirror cannot influence a result without producing the advertised hash.

Security model
--------------
* HTTPS only; URL userinfo and fragments are rejected.
* The hostname must match the allowlist exactly, or match a leading-dot suffix
  entry (``.example.org`` allows ``cdn.example.org``, but not the bare apex and
  not ``evil-example.org``).
* Literal IP addresses are refused outright.  Every address returned by the
  resolver is checked with :mod:`ipaddress`: loopback, private, link-local,
  multicast, reserved, unspecified and otherwise non-global addresses are
  refused, and one bad address is enough to refuse the host.
* The validation/connect TOCTOU window (DNS rebinding) is closed by pinning.
  The default transport resolves the hostname exactly once, validates every
  returned address, then opens the TCP connection to the first validated
  address while TLS SNI and certificate hostname verification use the URL
  hostname.  There is no second DNS lookup between the policy check and the
  connect, so a resolver that changes answers cannot steer the socket to a
  private address.
* Redirects are followed manually, at most ``_MAX_REDIRECTS`` (2) hops.  Each
  redirect target is fully re-validated *and re-pinned* -- a fresh single
  resolution plus the same address policy -- before a connection to it is
  attempted, so cross-host redirects cannot escape the allowlist or the
  private-address ban.  Injecting a urllib ``opener`` keeps the legacy
  redirect-handler validation path.
* Range responses are hardened: HTTP 206 only, a mandatory ``Content-Range``
  naming exactly the requested ``start-end`` pair (with a consistent total),
  ``Content-Length`` when present, ``Content-Encoding: identity``, and exactly
  the requested number of bytes.  The body is read incrementally with a
  ``byte_length + 1`` cap, so both short and oversized bodies are refused before
  verification.
* Every fetch has a total wall-clock budget (``total_timeout``, 60 seconds by
  default).  It covers URL validation, redirects, retries/backoff and the body
  read; the monotonic clock is re-checked between incremental body reads, so a
  server that drips bytes just under the per-recv socket ``timeout`` is aborted
  with :class:`FetchError` instead of pinning a worker indefinitely.  Before the
  cache is consulted, ``byte_length`` is checked against ``max_bytes``, so an
  oversized slice cannot be served from a pre-seeded cache file.
* Downloaded bytes are verified against ``slice_sha256`` *before* any cache
  write.  Cache writes are atomic: a temporary file in the cache directory is
  written, flushed with ``fsync`` and moved into place with ``os.replace``.

Transport
---------
The default transport is a small ``http.client.HTTPSConnection`` subclass,
:class:`_PinnedHTTPSConnection`.  It dials the pinned address with
``socket.create_connection`` and leaves the inherited TLS wrapping unchanged, so
``server_hostname`` stays the URL hostname and the default (system CA) SSL
context verifies the certificate against it.  One HTTP/1.1 ``GET`` carrying
``Range`` and ``Accept-Encoding: identity`` is sent per hop; ``Host`` is derived
from the hostname, never from the pinned IP.  HTTP proxy environment variables
are deliberately ignored on this path: a proxy could bypass the URL allowlist
and the address policy.

Residual risks (documented)
---------------------------
* A hostile resolver still chooses *which* globally routable address a worker
  contacts; it can steer a worker towards an attacker-controlled public host.
  It cannot make the worker dial a private/loopback address, and it cannot
  substitute slice bytes because the SHA256 is verified before caching.
* TLS trusts the system CA store.  A locally installed malicious root CA can
  intercept worker traffic (it still cannot forge a slice hash, and a poisoned
  body fails ``SliceMismatch``).  Pin dataset host keys separately if local CA
  compromise is in the threat model.
* An injected ``opener`` is trusted test/integration machinery.  Only the final
  URL is re-validated on that path; intermediate redirect hops it followed are
  not observable, and a hostile opener can bypass every check.  The same
  applies to an injected ``pinned_transport``: it receives the validated
  hostname/address pair but may ignore it.
* The wall-clock deadline is checked between body reads (``read1`` bounds a real
  socket read to one ``recv``), so a stalled or very slow peer can overshoot the
  budget by about one socket ``timeout`` before the next check aborts the fetch.
  A custom response object that blocks inside a single ``read`` with no timeout
  can still exceed the budget; both production transports read through
  ``http.client.HTTPResponse``, which provides ``read1``.
* One validated address is pinned for the whole fetch (the first in resolver
  order) and retries reuse it.  That is the anti-rebinding property, but the
  previous urllib behaviour of falling back to other resolved addresses is
  gone: if the pinned address is unreachable while another answer would work,
  the fetch fails after its retries.
* The cache directory is trusted local state.  A local attacker who can write
  it can make a worker re-fetch data, but cached content is still verified
  against the advertised hash before it is returned.
"""
from __future__ import annotations

import hashlib
import http.client
import ipaddress
import os
import re
import socket
import ssl
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
import urllib.error
import urllib.request
from urllib.parse import SplitResult, urljoin, urlsplit

__all__ = [
    "FetchError",
    "UrlNotAllowed",
    "SliceMismatch",
    "SliceRef",
    "MAX_SLICE_BYTES",
    "fetch_slice",
    "validate_url",
]

#: Largest slice a worker will ever be asked to fetch (64 MiB).
MAX_SLICE_BYTES = 64 * 1024 * 1024

_DEFAULT_PORT = 443
_USER_AGENT = "yuki-datafetch/0.1"
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_CONTENT_RANGE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
#: Redirects followed manually by the pinned transport before giving up.
_MAX_REDIRECTS = 2
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
#: Size cap for one incremental body read.  Bounding each read lets the total
#: wall-clock deadline be re-checked between reads instead of only after a
#: server-dripped body has fully arrived.
_BODY_READ_CHUNK = 64 * 1024

# A resolver returns address strings, ``getaddrinfo``-style tuples, or address
# objects.  The default resolver is ``socket.getaddrinfo``.
Resolver = Callable[..., Iterable[object]]


class FetchError(ValueError):
    """A slice could not be fetched, verified or cached.

    Subclasses :class:`ValueError` to match the repository convention that
    domain errors are value errors; callers normally catch the more specific
    :class:`UrlNotAllowed` / :class:`SliceMismatch` subclasses.
    """


class UrlNotAllowed(FetchError):
    """The source URL (or a redirect target) violates the fetch policy."""


class SliceMismatch(FetchError):
    """Fetched or cached bytes do not match ``SliceRef.slice_sha256``."""


@dataclass(frozen=True)
class SliceRef:
    """One byte range of a public dataset, bound to its expected SHA256.

    Validation happens eagerly: an invalid descriptor never reaches the
    network layer.  ``source_url`` must be an ``https`` URL without userinfo or
    fragment, ``slice_sha256`` must be 64 lowercase hex characters,
    ``byte_start`` must be non-negative and ``byte_length`` must fit in
    ``(0, MAX_SLICE_BYTES]``.
    """

    source_url: str
    byte_start: int
    byte_length: int
    slice_sha256: str

    def __post_init__(self) -> None:
        _validate_slice_url(self.source_url)
        _require_int(self.byte_start, "byte_start")
        _require_int(self.byte_length, "byte_length")
        if self.byte_start < 0:
            raise FetchError("byte_start must be >= 0")
        if self.byte_length < 1:
            raise FetchError("byte_length must be > 0")
        if self.byte_length > MAX_SLICE_BYTES:
            raise FetchError(
                f"byte_length must be <= {MAX_SLICE_BYTES} bytes (MAX_SLICE_BYTES)"
            )
        if not isinstance(self.slice_sha256, str) or not _SHA256_HEX.fullmatch(
            self.slice_sha256
        ):
            raise FetchError("slice_sha256 must be 64 lowercase hexadecimal characters")


def validate_url(url: str, allow_hosts: Iterable[str] | None,
                 resolver: Resolver | None = None) -> None:
    """Validate *url* against the slice-fetch transport and host policy.

    Raises :class:`UrlNotAllowed` for scheme/host/port/userinfo/fragment
    violations and for addresses that are not globally routable, and
    :class:`FetchError` if the hostname cannot be resolved at all.  Every
    address the resolver returns is checked, so a single private answer is
    enough to refuse the host.

    Validation performs one resolution and does not connect.  The default
    fetch transport uses :func:`_validate_and_pin`, which returns the checked
    address so the connection is dialed to exactly the address that passed the
    policy (closing the DNS-rebinding window).

    A ``resolver`` callable may be supplied for offline tests; it is called as
    ``resolver(hostname, 443)`` and may return address strings,
    ``getaddrinfo`` tuples or :mod:`ipaddress` objects.
    """
    _validate_and_pin(url, allow_hosts, resolver=resolver)


def fetch_slice(ref: SliceRef, *, allow_hosts: Iterable[str] | None, cache_dir,
                max_bytes: int = MAX_SLICE_BYTES, retries: int = 3,
                backoff: float = 0.2, timeout: float = 30,
                total_timeout: float = 60.0,
                opener=None, resolver: Resolver | None = None,
                pinned_transport=None, sleep=time.sleep,
                clock=time.monotonic) -> Path:
    """Fetch, verify and cache one dataset slice; return the cache file path.

    The cache file is ``cache_dir/<slice_sha256>.bin``.  ``byte_length`` is
    checked against the caller's per-call ``max_bytes`` budget *before* the cache
    is consulted, so an oversized slice is refused even when a matching file is
    already cached.  A valid cached file is returned without any network access
    (no DNS, no HTTP).  A cached file whose content does not match the
    descriptor is treated as corrupt: it is removed and the slice is fetched
    again.

    Only transient failures are retried (``URLError``, timeouts, connection
    errors, HTTP ``429``/``5xx``), with exponential backoff between attempts
    (``backoff``, ``2*backoff``, ...) driven by the injected ``sleep``.
    ``retries`` is the number of *extra* attempts, so ``retries=0`` means one
    attempt.  A hash mismatch, a ``4xx`` response, a malformed/oversized
    response or a policy violation is never retried.

    ``total_timeout`` is the wall-clock budget for the whole call.  It starts
    after the cache check and covers URL validation, redirects, every retry and
    the body read.  Body reads are incremental and the monotonic clock (``clock``,
    defaulting to :func:`time.monotonic` and injected in the offline tests) is
    re-checked between reads, so a server that drips bytes slowly is aborted with
    :class:`FetchError` instead of holding the worker past the budget.  A fetch
    that exhausts the budget is not retried.

    The default transport is a pinned-address HTTPS connection.  The source
    hostname is resolved and validated exactly once before the first attempt;
    the HTTP connection is then dialed to that validated IP while TLS SNI and
    hostname verification use the URL host (closing the DNS-rebinding window).
    Redirects are followed manually, at most two, and every hop is validated
    and re-pinned from a fresh single resolution before it is contacted.

    ``opener`` is an optional legacy urllib-style test double with
    ``.open(request, timeout=...)``; when supplied it replaces the pinned
    transport for the whole fetch (its redirect handling is re-validated only
    through the response's final URL).  ``pinned_transport`` is an optional
    seam for the default path: an object whose
    ``open(hostname, address, *, path, headers, timeout)`` returns a
    response-like object (``status``, ``headers``, ``read(size)``,
    ``close()``); it receives the validated hostname and pinned address.
    ``resolver`` optionally replaces ``socket.getaddrinfo`` for hostname
    validation/pinning.  All three are injected in the offline tests.
    """
    _require_positive_int(max_bytes, "max_bytes")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise FetchError("retries must be a non-negative integer")
    if isinstance(backoff, bool) or not isinstance(backoff, (int, float)) or backoff < 0:
        raise FetchError("backoff must be a non-negative number")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise FetchError("timeout must be a positive number")
    if (isinstance(total_timeout, bool)
            or not isinstance(total_timeout, (int, float))
            or total_timeout <= 0):
        raise FetchError("total_timeout must be a positive number")

    # The per-call budget is checked before the cache is consulted: a cached
    # file must never bypass ``max_bytes`` (and its bytes must not even be read
    # for an oversized slice).
    if ref.byte_length > max_bytes:
        raise FetchError(
            f"slice length {ref.byte_length} exceeds max_bytes {max_bytes}"
        )

    cache_root = Path(cache_dir)
    cache_path = cache_root / f"{ref.slice_sha256}.bin"

    # A verified cache hit is the common path and must not touch the network.
    if _cache_is_valid(cache_path, ref):
        return cache_path
    if cache_path.exists():
        _discard_cache(cache_path)

    # One deadline for the whole call: DNS validation, redirects, retries and
    # the incremental body read all share the same wall-clock budget.
    deadline = clock() + total_timeout

    hosts = _allow_host_entries(allow_hosts)
    pinned = None
    transport = None
    if opener is None:
        if pinned_transport is not None and not callable(
                getattr(pinned_transport, "open", None)):
            raise FetchError(
                "pinned_transport must provide an open() method")
        # Resolve once and pin the checked address; the transport never
        # resolves the hostname again, which is what closes the TOCTOU window.
        pinned = _validate_and_pin(ref.source_url, hosts, resolver=resolver)
        if pinned_transport is None:
            transport = _PinnedHTTPSTransport()
        else:
            transport = pinned_transport
    else:
        # Legacy/injected opener: urllib resolves at connect time, so this is
        # only an early policy check on the URL.
        validate_url(ref.source_url, hosts, resolver=resolver)

    payload = _download_with_retries(
        ref, hosts=hosts, opener=opener, resolver=resolver, timeout=timeout,
        retries=retries, backoff=backoff, sleep=sleep, clock=clock,
        deadline=deadline, pinned=pinned, pinned_transport=transport)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != ref.slice_sha256:
        raise SliceMismatch(
            f"slice SHA256 mismatch for {ref.source_url}: "
            f"expected {ref.slice_sha256}, got {digest}"
        )
    _write_atomic(cache_path, payload)
    return cache_path


# ---------------------------------------------------------------------------
# URL and address policy
# ---------------------------------------------------------------------------


def _require_int(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FetchError(f"{name} must be an integer")


def _require_positive_int(value, name: str) -> None:
    _require_int(value, name)
    if value < 1:
        raise FetchError(f"{name} must be positive")


def _validate_slice_url(url: str) -> SplitResult:
    """Parse and structurally validate a slice source URL."""
    if not isinstance(url, str):
        raise FetchError("source_url must be a string")
    if not url:
        raise FetchError("source_url must not be empty")
    if any(ord(char) <= 0x20 or ord(char) == 0x7F for char in url):
        raise FetchError("source_url must not contain whitespace or control characters")
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise FetchError(f"source_url is not a valid URL: {exc}") from exc
    if parts.scheme != "https":
        raise FetchError("source_url must use the https scheme")
    if not parts.hostname:
        raise FetchError("source_url must include a hostname")
    if parts.username is not None or parts.password is not None:
        raise FetchError("source_url must not contain userinfo")
    if parts.fragment:
        raise FetchError("source_url must not contain a fragment")
    try:
        parts.port
    except ValueError as exc:
        raise FetchError("source_url contains an invalid port") from exc
    return parts


def _normalized_host(hostname: str) -> str:
    host = hostname.lower()
    if host.endswith("."):
        host = host[:-1]
    return host


def _allow_host_entries(allow_hosts: Iterable[str] | None) -> tuple[str, ...]:
    if allow_hosts is None:
        return ()
    if isinstance(allow_hosts, str):
        return (allow_hosts,)
    return tuple(allow_hosts)


def _host_allowed(hostname: str, entries: Iterable[str]) -> bool:
    for entry in entries:
        if not isinstance(entry, str):
            raise FetchError("allow_hosts entries must be strings")
        candidate = entry.strip().lower()
        if not candidate:
            continue
        if hostname == candidate:
            return True
        # A leading dot means "a subdomain of this domain": the dot prevents
        # matching a lookalike such as "notexample.org".  The bare apex is a
        # separate entry by design.
        if candidate.startswith(".") and hostname.endswith(candidate):
            return True
    return False


def _is_ip_literal(hostname: str) -> bool:
    candidate = hostname
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        return False
    return True


def _resolve_addresses(hostname: str,
                       resolver: Resolver | None = None) -> list[str]:
    if resolver is None:
        try:
            infos = socket.getaddrinfo(hostname, _DEFAULT_PORT)
        except OSError as exc:
            raise FetchError(
                f"could not resolve host {hostname!r}: {exc}"
            ) from exc
        return [_address_text(info) for info in infos]
    try:
        # Accept both resolver(host, port) and the shorter resolver(host) test
        # doubles; the TypeError fallback keeps the offline tests simple.
        try:
            raw = resolver(hostname, _DEFAULT_PORT)
        except TypeError:
            raw = resolver(hostname)
    except OSError as exc:
        raise FetchError(f"could not resolve host {hostname!r}: {exc}") from exc
    if isinstance(raw, str):
        raw = [raw]
    try:
        return [_address_text(item) for item in raw]
    except TypeError as exc:
        raise FetchError(
            f"resolver returned a non-iterable result for host {hostname!r}"
        ) from exc


def _sockaddr_address(sockaddr) -> str:
    if isinstance(sockaddr, (tuple, list)) and sockaddr:
        return str(sockaddr[0])
    raise FetchError(f"unexpected getaddrinfo entry {sockaddr!r}")


def _address_text(item) -> str:
    if isinstance(item, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        return str(item)
    if isinstance(item, str):
        return item
    if isinstance(item, (tuple, list)):
        if len(item) == 5 and isinstance(item[4], (tuple, list)):
            return _sockaddr_address(item[4])
        if item and isinstance(item[0], str):
            return item[0]
    raise FetchError(f"resolver returned an unsupported address entry {item!r}")


def _address_is_global(address: str) -> bool:
    """True only for globally routable unicast addresses."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False  # fail closed on anything the resolver could not express
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast
            or ip.is_reserved or ip.is_unspecified):
        return False
    # is_global is the catch-all for shared/CGNAT/documentation ranges that are
    # not covered by the named predicates (multicast is global, hence above).
    return ip.is_global


@dataclass(frozen=True)
class _PinnedAddress:
    """A validated hostname and the single address the transport may dial."""

    hostname: str
    address: str


def _validate_and_pin(url: str, allow_hosts: Iterable[str] | None,
                      resolver: Resolver | None = None) -> _PinnedAddress:
    """Validate *url* and choose the pinned address it may be fetched from.

    This is :func:`validate_url` plus the address selection the default
    transport needs.  The hostname is resolved exactly once, every returned
    address is checked with the same policy as :func:`validate_url`, and the
    first address in resolver order is pinned.  Callers must connect to the
    returned address instead of resolving the hostname again.
    """
    try:
        parts = _validate_slice_url(url)
    except FetchError as exc:  # malformed/rejected URL schemes and syntax
        raise UrlNotAllowed(str(exc)) from exc

    hostname = _normalized_host(parts.hostname or "")
    if not hostname:
        raise UrlNotAllowed("URL must include a hostname")

    entries = _allow_host_entries(allow_hosts)
    if not _host_allowed(hostname, entries):
        raise UrlNotAllowed(f"host {hostname!r} is not in the fetch allowlist")

    try:
        port = parts.port
    except ValueError as exc:  # defensive: _validate_slice_url already checked
        raise UrlNotAllowed("URL contains an invalid port") from exc
    if port is not None and port != _DEFAULT_PORT:
        raise UrlNotAllowed(f"only port 443 is allowed, got {port}")

    if _is_ip_literal(hostname):
        raise UrlNotAllowed(f"IP literal host {hostname!r} is not allowed")

    addresses = _resolve_addresses(hostname, resolver)
    if not addresses:
        raise FetchError(f"host {hostname!r} resolved to no addresses")
    for address in addresses:
        if not _address_is_global(address):
            raise UrlNotAllowed(
                f"host {hostname!r} resolves to non-public address {address!r}"
            )
    # Every answer passed the policy.  Pinning the first one is deterministic
    # for a given answer set, and retries reuse it instead of re-resolving.
    return _PinnedAddress(hostname=hostname, address=addresses[0])


# ---------------------------------------------------------------------------
# Pinned-address HTTPS transport
# ---------------------------------------------------------------------------


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection to a pre-validated IP, verified as *hostname*.

    ``http.client.HTTPSConnection.connect`` is reused; only the TCP connection
    factory is rebound to dial the pinned address.  The inherited TLS wrapping
    still receives ``server_hostname=self.host``, so SNI and certificate
    hostname verification use the hostname from the URL, not the IP literal.
    ``context=None`` keeps the stdlib default context (system CA store,
    hostname checking enabled) and its HTTP/1.1 ALPN setting.
    """

    def __init__(self, hostname: str, address: str, *, port: int = _DEFAULT_PORT,
                 timeout: float, context=None, socket_factory=None):
        super().__init__(hostname, port, timeout=timeout, context=context)
        self._pinned_address = address
        # Offline-test seam.  None means socket.create_connection, looked up at
        # call time so a test can inject a fake raw socket.
        self._socket_factory = socket_factory
        # HTTPConnection.__init__ binds this instance attribute to
        # socket.create_connection; rebinding it is the minimal hook that makes
        # the inherited connect() dial the pinned address.
        self._create_connection = self._connect_pinned

    def _connect_pinned(self, host_port, timeout=None, source_address=None):
        # host_port is the (hostname, port) pair HTTPConnection would resolve;
        # the hostname part is deliberately ignored in favour of the pin.
        factory = self._socket_factory
        if factory is None:
            factory = socket.create_connection
        return factory((self._pinned_address, self.port), timeout,
                       source_address)


class _PinnedHTTPResponse:
    """Response-like wrapper that also owns the pinned connection.

    Exposes just what the shared response validation needs (``status``,
    ``headers``, ``read``, ``read1``, ``close``); in particular it deliberately
    has no ``geturl``/``url`` attribute, because redirects are already resolved
    and validated by the pinned transport loop.
    """

    def __init__(self, connection, response):
        self._connection = connection
        self._response = response
        self.status = getattr(response, "status", None)
        self.headers = getattr(response, "headers", None)

    def read(self, size: int = -1):
        return self._response.read(size)

    def read1(self, size: int = -1):
        """One-recv incremental read, so the body deadline is re-checkable.

        ``http.client.HTTPResponse.read1`` performs at most one underlying
        socket read; falling back to ``read`` keeps minimal response doubles
        working.
        """
        read1 = getattr(self._response, "read1", None)
        if callable(read1):
            return read1(size)
        return self._response.read(size)

    def close(self) -> None:
        _close_quietly(self._response)
        _close_quietly(self._connection)


class _PinnedHTTPSTransport:
    """Default transport: one HTTP/1.1 GET per pinned (hostname, address) pair.

    The returned response keeps its connection open so the caller can stream
    the body with a hard size cap; ``close()`` closes both the response and the
    connection.  ``connection_factory`` is an offline-test seam with the same
    call signature as :class:`_PinnedHTTPSConnection`.
    """

    def __init__(self, connection_factory=None):
        self._connection_factory = connection_factory

    def open(self, hostname: str, address: str, *, path: str, headers,
             timeout: float, port: int = _DEFAULT_PORT):
        factory = self._connection_factory
        if factory is None:
            factory = _PinnedHTTPSConnection
        connection = factory(hostname, address, port=port, timeout=timeout)
        try:
            connection.request("GET", path, headers=dict(headers))
            response = connection.getresponse()
        except BaseException:
            _close_quietly(connection)
            raise
        return _PinnedHTTPResponse(connection, response)


# ---------------------------------------------------------------------------
# HTTP fetch
# ---------------------------------------------------------------------------


class _TransientFailure(FetchError):
    """Internal marker: the attempt may be retried."""


def _request_target(url: str) -> str:
    """Return the HTTP/1.1 origin-form request target (path plus query)."""
    parts = urlsplit(url)
    target = parts.path or "/"
    if parts.query:
        target = f"{target}?{parts.query}"
    return target


def _open_pinned(url: str, *, pinned: _PinnedAddress | None, headers,
                 hosts: tuple[str, ...], resolver, timeout: float,
                 transport, deadline: float | None = None,
                 clock=time.monotonic) -> _PinnedHTTPResponse:
    """Open *url* through the pinned transport, handling redirects manually.

    Every hop is validated and pinned (a fresh single resolution per hop)
    before a connection to it is attempted, including redirect targets given as
    relative ``Location`` values.  At most ``_MAX_REDIRECTS`` redirects are
    followed; the bodies of redirect responses are discarded.  Each hop's
    connect/request timeout is capped by the remaining total-fetch budget.
    """
    if transport is None:
        raise FetchError("pinned transport is not configured")
    target = pinned if pinned is not None else _validate_and_pin(
        url, hosts, resolver=resolver)
    current = url
    redirects = 0
    while True:
        hop_timeout = _bounded_timeout(deadline, clock, timeout)
        response = transport.open(
            target.hostname, target.address, path=_request_target(current),
            headers=headers, timeout=hop_timeout)
        try:
            status = _response_status(response)
        except BaseException:
            _close_quietly(response)
            raise
        if status not in _REDIRECT_STATUSES:
            return response
        location = _header_value(response, "Location")
        _close_quietly(response)
        if redirects >= _MAX_REDIRECTS:
            raise FetchError(
                f"too many redirects fetching {url} (max {_MAX_REDIRECTS})")
        if not location:
            raise FetchError(
                f"HTTP {status} redirect from {current} has no Location header")
        target_url = urljoin(current, location.strip())
        try:
            target = _validate_and_pin(target_url, hosts, resolver=resolver)
        except UrlNotAllowed as exc:
            raise UrlNotAllowed(
                f"redirect target {target_url!r} rejected: {exc}") from exc
        current = target_url
        redirects += 1


def _check_deadline(deadline: float | None, clock, detail: str) -> None:
    """Abort once the total wall-clock fetch budget has been used up.

    The deadline is non-retryable: retrying after the budget is spent would only
    extend the attack, so a plain :class:`FetchError` is raised.
    """
    if deadline is not None and clock() >= deadline:
        raise FetchError(f"total fetch deadline exceeded while {detail}")


def _bounded_timeout(deadline: float | None, clock, timeout: float) -> float:
    """Cap one connect/request operation by the remaining total budget."""
    if deadline is None:
        return timeout
    remaining = deadline - clock()
    if remaining <= 0:
        raise FetchError(
            "total fetch deadline exceeded while opening a connection")
    return min(timeout, remaining)


def _download_with_retries(ref: SliceRef, *, hosts: tuple[str, ...], opener,
                           resolver, timeout: float, retries: int,
                           backoff: float, sleep, clock,
                           deadline: float | None, pinned=None,
                           pinned_transport=None) -> bytes:
    attempts = retries + 1
    last_error: FetchError | None = None
    for attempt in range(attempts):
        _check_deadline(deadline, clock, "starting a fetch attempt")
        if attempt:
            sleep(backoff * (2 ** (attempt - 1)))
        try:
            return _fetch_once(
                ref, hosts=hosts, opener=opener, resolver=resolver,
                timeout=timeout, deadline=deadline, clock=clock,
                pinned=pinned, pinned_transport=pinned_transport)
        except _TransientFailure as exc:
            last_error = exc
    raise FetchError(
        f"fetching slice from {ref.source_url} failed after {attempts} "
        f"attempt(s): {last_error}"
    ) from last_error


def _fetch_once(ref: SliceRef, *, hosts: tuple[str, ...], opener, resolver,
                timeout: float, deadline: float | None = None,
                clock=time.monotonic,
                pinned: _PinnedAddress | None = None,
                pinned_transport=None) -> bytes:
    # Never let a single connect/request wait longer than the remaining budget.
    request_timeout = _bounded_timeout(deadline, clock, timeout)
    last_byte = ref.byte_start + ref.byte_length - 1
    headers = {
        "Range": f"bytes={ref.byte_start}-{last_byte}",
        # Range semantics are defined on the unencoded representation;
        # a transparently decoded body would not match the slice offsets.
        "Accept-Encoding": "identity",
        "User-Agent": _USER_AGENT,
    }
    if opener is None:
        try:
            response = _open_pinned(
                ref.source_url, pinned=pinned, headers=headers, hosts=hosts,
                resolver=resolver, timeout=request_timeout,
                transport=pinned_transport, deadline=deadline, clock=clock)
        except FetchError:
            raise
        except ssl.SSLCertVerificationError as exc:
            # A certificate/hostname verification failure is not a flaky
            # network condition: never retry it.
            raise FetchError(
                f"TLS certificate verification failed for {ref.source_url}: "
                f"{exc}") from exc
        except (TimeoutError, ConnectionError,
                http.client.HTTPException) as exc:
            raise _TransientFailure(
                f"network error fetching {ref.source_url}: {exc}") from exc
        except OSError as exc:
            raise _TransientFailure(
                f"network error fetching {ref.source_url}: {exc}") from exc
        except ValueError as exc:
            raise FetchError(
                f"could not fetch {ref.source_url}: {exc}") from exc
    else:
        request = urllib.request.Request(ref.source_url, headers=headers,
                                         method="GET")
        try:
            response = opener.open(request, timeout=request_timeout)
        except urllib.error.HTTPError as exc:
            code = getattr(exc, "code", None)
            _close_quietly(exc)
            if isinstance(code, int) and _is_transient_status(code):
                raise _TransientFailure(
                    f"HTTP {code} from {ref.source_url}") from exc
            raise FetchError(f"HTTP {code} from {ref.source_url}") from exc
        except urllib.error.URLError as exc:
            raise _TransientFailure(
                f"network error fetching {ref.source_url}: {exc.reason}") from exc
        except (TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            raise _TransientFailure(
                f"network error fetching {ref.source_url}: {exc}") from exc
        except OSError as exc:
            raise FetchError(
                f"could not fetch {ref.source_url}: {exc}") from exc

    try:
        final_url = _response_url(response)
        if final_url is not None and final_url != ref.source_url:
            # Redirects must land on an allowlisted host; the built-in opener
            # already validated each hop, this also covers injected openers.
            validate_url(final_url, hosts, resolver=resolver)
        status = _response_status(response)
        if status != 206:
            if _is_transient_status(status):
                raise _TransientFailure(
                    f"HTTP {status} from {ref.source_url}")
            raise FetchError(
                f"expected HTTP 206 for a range request, got {status} "
                f"from {ref.source_url}")
        _check_content_encoding(response)
        _check_content_range(response, ref)
        _check_content_length(response, ref)
        try:
            payload = _read_body(response, ref.byte_length, deadline=deadline,
                                 clock=clock)
        except (TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            raise _TransientFailure(
                f"error reading range body from {ref.source_url}: {exc}") from exc
        except OSError as exc:
            raise FetchError(
                f"error reading range body from {ref.source_url}: {exc}") from exc
        if not isinstance(payload, (bytes, bytearray)):
            raise FetchError(
                f"range response body is not bytes: {type(payload).__name__}")
        payload = bytes(payload)
        if len(payload) != ref.byte_length:
            raise FetchError(
                f"range body length mismatch from {ref.source_url}: "
                f"expected {ref.byte_length}, got {len(payload)}")
        return payload
    finally:
        _close_quietly(response)


def _is_transient_status(status: int) -> bool:
    return status == 429 or 500 <= status <= 599


def _response_url(response) -> str | None:
    getter = getattr(response, "geturl", None)
    if callable(getter):
        final = getter()
        if isinstance(final, str) and final:
            return final
    # urllib's http.client response has no geturl(); it exposes .url instead.
    fallback = getattr(response, "url", None)
    if isinstance(fallback, str) and fallback:
        return fallback
    return None


def _response_status(response) -> int:
    status = getattr(response, "status", None)
    if status is None:
        status = getattr(response, "code", None)
    if status is None:
        getter = getattr(response, "getcode", None)
        if callable(getter):
            status = getter()
    if status is None:
        raise FetchError("HTTP response has no status code")
    try:
        return int(status)
    except (TypeError, ValueError) as exc:
        raise FetchError(f"HTTP response has an invalid status: {status!r}") from exc


def _header_value(response, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        info = getattr(response, "info", None)
        if callable(info):
            headers = info()
    if headers is None:
        getheader = getattr(response, "getheader", None)
        if callable(getheader):
            value = getheader(name)
            if value is not None:
                return str(value)
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        value = getter(name)
        if value is None:
            value = getter(name.lower())
        if value is not None:
            return str(value)
    items = getattr(headers, "items", None)
    if callable(items):
        for key, value in items():
            if str(key).lower() == name.lower():
                return str(value)
    return None


def _check_content_encoding(response) -> None:
    """Reject encoded bodies: byte-range offsets refer to the raw bytes."""
    header = _header_value(response, "Content-Encoding")
    if header is None:
        return
    if header.strip().lower() != "identity":
        raise FetchError(
            f"unexpected Content-Encoding {header!r}; only identity is allowed "
            "for byte-range fetches")


def _check_content_range(response, ref: SliceRef) -> None:
    """Validate the mandatory ``Content-Range`` of a 206 response.

    The header must name exactly the requested ``start-end`` pair.  A 206
    without it is malformed: without the header the body could be any bytes of
    the representation, so it is refused before the body is read.
    """
    header = _header_value(response, "Content-Range")
    if header is None:
        raise FetchError(
            "HTTP 206 response is missing the Content-Range header")
    match = _CONTENT_RANGE.fullmatch(header.strip())
    if match is None:
        raise FetchError(f"invalid Content-Range header: {header!r}")
    start, end = int(match.group(1)), int(match.group(2))
    expected_end = ref.byte_start + ref.byte_length - 1
    if start != ref.byte_start or end != expected_end:
        raise FetchError(
            f"Content-Range {start}-{end} does not match requested range "
            f"{ref.byte_start}-{expected_end}")
    total = match.group(3)
    if total != "*" and int(total) <= end:
        raise FetchError(
            f"Content-Range total {total} is inconsistent with range end {end}")


def _check_content_length(response, ref: SliceRef) -> None:
    header = _header_value(response, "Content-Length")
    if header is None:
        return
    try:
        length = int(header.strip())
    except (TypeError, ValueError) as exc:
        raise FetchError(f"invalid Content-Length header: {header!r}") from exc
    if length != ref.byte_length:
        raise FetchError(
            f"Content-Length {length} does not match slice length "
            f"{ref.byte_length}")


def _read_body(response, expected: int, *, deadline: float | None = None,
               clock=time.monotonic) -> object:
    """Read at most ``expected + 1`` body bytes, enforcing the fetch deadline.

    The extra byte is a hard cap: a body longer than the requested range is
    refused before verification.  Reads are incremental and the monotonic
    ``deadline`` is re-checked before and after every read, so a server that
    drips bytes just under the per-recv socket timeout cannot hold a worker past
    its total budget.  Responses exposing ``read1`` (``http.client`` responses
    do) perform at most one underlying ``recv`` per chunk; minimal doubles
    without it -- and doubles whose ``read`` takes no size -- still work.
    """
    reader = getattr(response, "read", None)
    if not callable(reader):
        raise FetchError("HTTP response is not readable")
    read = getattr(response, "read1", None)
    if not callable(read):
        read = reader
    chunks: list[object] = []
    remaining = expected + 1
    while remaining > 0:
        _check_deadline(deadline, clock, "reading the range body")
        try:
            chunk = read(min(_BODY_READ_CHUNK, remaining))
        except TypeError:
            # Minimal test doubles expose read() with no size argument.
            chunks.append(reader())
            break
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    _check_deadline(deadline, clock, "reading the range body")
    if not chunks:
        return b""
    if len(chunks) == 1:
        return chunks[0]
    try:
        return b"".join(chunks)
    except TypeError as exc:
        raise FetchError("range response body is not bytes") from exc


def _close_quietly(response) -> None:
    closer = getattr(response, "close", None)
    if not callable(closer):
        return
    try:
        closer()
    except Exception:  # noqa: BLE001 - closing a writer must not mask errors
        pass


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect target before urllib follows it.

    Only the injected-opener path uses urllib; the default pinned transport
    handles and validates redirects itself.
    """

    def __init__(self, allow_hosts: tuple[str, ...], resolver):
        super().__init__()
        self._allow_hosts = allow_hosts
        self._resolver = resolver

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl, self._allow_hosts, resolver=self._resolver)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_opener(allow_hosts: tuple[str, ...], resolver):
    """Build the legacy urllib opener (proxy-free) for injected-opener callers.

    The default fetch path no longer uses urllib: see the pinned transport
    above, which closes the DNS-rebinding window urllib leaves open.
    """
    # Never honor ambient HTTP(S)_PROXY values: a proxy would bypass the URL
    # allowlist and IP checks and could connect to internal targets.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _ValidatingRedirectHandler(allow_hosts, resolver))


# ---------------------------------------------------------------------------
# Verification and atomic cache writes
# ---------------------------------------------------------------------------


def _cache_is_valid(path: Path, ref: SliceRef) -> bool:
    try:
        if not path.is_file():
            return False
        if path.stat().st_size != ref.byte_length:
            return False
        data = path.read_bytes()
    except OSError:
        return False
    return hashlib.sha256(data).hexdigest() == ref.slice_sha256


def _discard_cache(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise FetchError(
            f"cached slice {path} is invalid and could not be removed: {exc}"
        ) from exc


def _write_atomic(path: Path, payload: bytes) -> None:
    directory = path.parent
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise FetchError(
            f"could not create slice cache directory {directory}: {exc}"
        ) from exc
    try:
        handle_fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(directory))
    except OSError as exc:
        raise FetchError(
            f"could not create temporary cache file in {directory}: {exc}"
        ) from exc
    temp_path: Path | None = Path(temp_name)
    try:
        with os.fdopen(handle_fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
        _fsync_directory(directory)
    except OSError as exc:
        raise FetchError(f"could not cache slice at {path}: {exc}") from exc
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass


def _fsync_directory(directory: Path) -> None:
    """Best-effort directory fsync so a crash cannot lose the rename."""
    if not hasattr(os, "O_DIRECTORY"):
        return  # Windows: directories cannot be opened for fsync.
    try:
        dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)
