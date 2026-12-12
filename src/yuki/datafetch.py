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
* Redirects are followed only after the target URL has been validated.  With
  the built-in opener this happens inside a redirect handler before the next
  request is issued; with an injected opener the final URL is checked after
  the response arrives (``geturl()``, or urllib's ``url`` attribute).
* Downloaded bytes are verified against ``slice_sha256`` *before* any cache
  write.  Cache writes are atomic: a temporary file in the cache directory is
  written, flushed with ``fsync`` and moved into place with ``os.replace``.

Residual risks (documented, deliberately not solved here)
---------------------------------------------------------
* DNS rebinding: :func:`validate_url` resolves the hostname, and urllib
  resolves it again when it opens the connection.  A malicious resolver can
  answer differently on the two lookups (public address for the check, private
  address for the connect).  Closing that TOCTOU window requires pinning the
  checked address and connecting to it with an overridden ``Host`` header and
  TLS SNI, i.e. a custom HTTP transport.  This module deliberately stays on
  stdlib urllib: run workers behind a trusted resolver and an egress filter.
* Proxy environment variables are honoured by urllib's default opener.  A
  proxy can connect anywhere even though the URL passed validation, so do not
  route worker traffic through an untrusted proxy.
* An injected ``opener`` is trusted test/integration machinery.  Only the
  final URL is re-validated; intermediate redirect hops it may have followed
  are not observable, and a hostile opener can bypass every check.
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
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
import urllib.error
import urllib.request
from urllib.parse import SplitResult, urlsplit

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

    A ``resolver`` callable may be supplied for offline tests; it is called as
    ``resolver(hostname, 443)`` and may return address strings,
    ``getaddrinfo`` tuples or :mod:`ipaddress` objects.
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


def fetch_slice(ref: SliceRef, *, allow_hosts: Iterable[str] | None, cache_dir,
                max_bytes: int = MAX_SLICE_BYTES, retries: int = 3,
                backoff: float = 0.2, timeout: float = 30,
                opener=None, resolver: Resolver | None = None,
                sleep=time.sleep) -> Path:
    """Fetch, verify and cache one dataset slice; return the cache file path.

    The cache file is ``cache_dir/<slice_sha256>.bin``.  A valid cached file is
    returned without any network access (no DNS, no HTTP).  A cached file whose
    content does not match the descriptor is treated as corrupt: it is removed
    and the slice is fetched again.

    Only transient failures are retried (``URLError``, timeouts, connection
    errors, HTTP ``429``/``5xx``), with exponential backoff between attempts
    (``backoff``, ``2*backoff``, ...) driven by the injected ``sleep``.
    ``retries`` is the number of *extra* attempts, so ``retries=0`` means one
    attempt.  A hash mismatch, a ``4xx`` response, a malformed/oversized
    response or a policy violation is never retried.

    ``opener`` is an optional test double with ``.open(request, timeout=...)``;
    ``resolver`` optionally replaces ``socket.getaddrinfo`` for hostname
    validation.  Both are injected in the offline tests.
    """
    _require_positive_int(max_bytes, "max_bytes")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise FetchError("retries must be a non-negative integer")
    if isinstance(backoff, bool) or not isinstance(backoff, (int, float)) or backoff < 0:
        raise FetchError("backoff must be a non-negative number")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise FetchError("timeout must be a positive number")

    cache_root = Path(cache_dir)
    cache_path = cache_root / f"{ref.slice_sha256}.bin"

    # A verified cache hit is the common path and must not touch the network.
    if _cache_is_valid(cache_path, ref):
        return cache_path
    if cache_path.exists():
        _discard_cache(cache_path)

    # Cheap local rejection before validation (which resolves DNS) and before
    # any request: a worker never downloads more than its per-call budget.
    if ref.byte_length > max_bytes:
        raise FetchError(
            f"slice length {ref.byte_length} exceeds max_bytes {max_bytes}"
        )

    hosts = _allow_host_entries(allow_hosts)
    validate_url(ref.source_url, hosts, resolver=resolver)

    payload = _download_with_retries(
        ref, hosts=hosts, opener=opener, resolver=resolver, timeout=timeout,
        retries=retries, backoff=backoff, sleep=sleep)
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


# ---------------------------------------------------------------------------
# HTTP fetch
# ---------------------------------------------------------------------------


class _TransientFailure(FetchError):
    """Internal marker: the attempt may be retried."""


def _download_with_retries(ref: SliceRef, *, hosts: tuple[str, ...], opener,
                           resolver, timeout: float, retries: int,
                           backoff: float, sleep) -> bytes:
    attempts = retries + 1
    last_error: FetchError | None = None
    for attempt in range(attempts):
        if attempt:
            sleep(backoff * (2 ** (attempt - 1)))
        try:
            return _fetch_once(
                ref, hosts=hosts, opener=opener, resolver=resolver,
                timeout=timeout)
        except _TransientFailure as exc:
            last_error = exc
    raise FetchError(
        f"fetching slice from {ref.source_url} failed after {attempts} "
        f"attempt(s): {last_error}"
    ) from last_error


def _fetch_once(ref: SliceRef, *, hosts: tuple[str, ...], opener, resolver,
                timeout: float) -> bytes:
    last_byte = ref.byte_start + ref.byte_length - 1
    request = urllib.request.Request(
        ref.source_url,
        headers={
            "Range": f"bytes={ref.byte_start}-{last_byte}",
            # Range semantics are defined on the unencoded representation;
            # a transparently decoded body would not match the slice offsets.
            "Accept-Encoding": "identity",
            "User-Agent": _USER_AGENT,
        },
        method="GET",
    )
    if opener is None:
        opener = _build_opener(hosts, resolver)

    try:
        response = opener.open(request, timeout=timeout)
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
        _check_content_range(response, ref)
        _check_content_length(response, ref)
        try:
            payload = _read_body(response, ref.byte_length)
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


def _check_content_range(response, ref: SliceRef) -> None:
    header = _header_value(response, "Content-Range")
    if header is None:
        return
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


def _read_body(response, expected: int) -> object:
    reader = getattr(response, "read", None)
    if not callable(reader):
        raise FetchError("HTTP response is not readable")
    try:
        return reader(expected + 1)
    except TypeError:
        # Minimal test doubles expose read() with no size argument.
        return reader()


def _close_quietly(response) -> None:
    closer = getattr(response, "close", None)
    if not callable(closer):
        return
    try:
        closer()
    except Exception:  # noqa: BLE001 - closing a writer must not mask errors
        pass


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect target before urllib follows it."""

    def __init__(self, allow_hosts: tuple[str, ...], resolver):
        super().__init__()
        self._allow_hosts = allow_hosts
        self._resolver = resolver

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl, self._allow_hosts, resolver=self._resolver)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_opener(allow_hosts: tuple[str, ...], resolver):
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
