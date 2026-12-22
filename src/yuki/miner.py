"""Console front-end for the local Yuki text-training worker.

This is a *training* miner, not a hash miner.  It discovers one fixed text-work
assignment from ``GET /mining/job``, asks ``text_dispatch.worker_once`` to train
and submit it, and displays durable receipts.  Work units are training targets,
not hashes, and no hashrate is invented.

Scope of this first version:

* Assignments select the training device. CPU thread settings apply to
  PyTorch and the BLAS/OpenMP environment; they are not merely displayed.
* Training requires PyTorch; there is no standalone EXE.
* The wallet backup is decrypted locally.  Passwords are read from an
  environment variable or a prompt and are never stored in config or output.
* ``--dry-run`` validates settings and the public back-up header only; it does
  not decrypt the seed, prompt for a password or contact the network.
* ``worker_once`` does not expose training-only timing, so displayed speed is
  end-to-end targets/second for accepted jobs (including download, audit and
  retries), not a fabricated training-loop number.
* ``--max-seconds`` is cooperative: it clamps HTTP timeouts to the remaining
    deadline and stops between calls, but it cannot abort an in-progress
  training call inside ``worker_once``.  No hard-deadline claim is made.
* Operational counters and the permanent-rejection cache live in an atomic
  ``miner-state.json`` under the work directory.  Receipts remain the final
  truth for accepted work, including after a restart.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import re
import signal
import ssl
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPSHandler, Request, build_opener, urlopen

from .crypto.address import ADDRESS_BYTES, AddressError, parse_address
from .crypto.backup import decrypt_backup, inspect_backup
from .crypto.wallet import Wallet
from .fileio import atomic_replace, read_text

MINING_JOB_PATH = "/mining/job"
AUDIT_JOB_PATH = "/text-audit-job"
AUDIT_PAYLOAD_PREFIX = "/text-audit-payload/"
AUDIT_VERDICT_PATH = "/text-audit-verdict"
AUDIT_PAYLOAD_BODY_CAP = 8 * 1024 * 1024
AUDIT_TIMEOUT = 300.0
MAX_JOB_BODY = 1024 * 1024
MAX_BACKUP_BYTES = 1024 * 1024
MAX_RESULT_REQUEST_BYTES = 128 * 1024 * 1024
WORKER_TIMEOUT = 300.0
JOB_TIMEOUT = 15.0
RETRY_CAP_SECONDS = 60.0
MAX_LIMITED_RETRIES = 3
STATE_FILE = "miner-state.json"
STATE_VERSION = 1
if os.name == "nt":
    DEFAULT_WORKDIR = Path("D:/YukiRuntime/miner")
else:
    DEFAULT_WORKDIR = Path.home() / ".yuki" / "miner"
DEFAULT_STATUS_INTERVAL = 30.0
DEFAULT_RETRY_PAUSE = 5.0
# Audit-all is the current default; explicit --threads still requests more.
DEFAULT_THREADS = 1
# Intensity gears: how many training steps to request per task (like XMRig --threads).
# Level 1=eco(16), 2=normal(32), 3=heavy(64), 4=max(128). Default 2.
DEFAULT_INTENSITY = 2
INTENSITY_STEPS = {1: 16, 2: 32, 3: 64, 4: 128}
INTENSITY_LABELS = {1: "eco", 2: "normal", 3: "heavy", 4: "max"}
DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_URI_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


CONFIG_FIELDS = frozenset({
    "url", "wallet", "password_env", "user", "threads", "key_version",
    "allow_lan", "cafile", "lan_token_file", "max_seconds", "max_jobs",
    "status_interval", "retry_pause", "workdir", "intensity", "audit_interval",
    "audit_async",
})
_SECRET_MARKERS = ("password", "passphrase", "secret", "seed", "private", "mnemonic", "credential")


class MinerError(ValueError):
    """A safe, printable miner error (never contains a password or seed)."""


class ProtocolError(MinerError):
    """The controller returned something outside the documented contract."""


class MinerStop(KeyboardInterrupt):
    """A handled SIGINT/SIGTERM/SIGBREAK request for a final summary."""

    def __init__(self, signame: str):
        super().__init__(signame)
        self.signame = signame

    def __str__(self):
        return f"signal {self.signame}"


def apply_thread_environment(threads: int) -> None:
    """Set BLAS/OpenMP limits before importing dispatch/numpy/torch."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)


def _workdir_from_value(value: str) -> Path:
    raw = str(value).strip()
    if not raw:
        raise MinerError("workdir must be a non-empty absolute local path")
    if _URI_RE.match(raw) or "://" in raw:
        raise MinerError("workdir must be a local path, not a URI")
    if raw.startswith(("\\\\", "//")):
        raise MinerError("workdir must not be a UNC/network path")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise MinerError("workdir must be an absolute local path")
    return path


def _nonnegative_int(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _install_signal_handlers():
    """Install graceful stop handlers; return the previous handlers for restore."""
    previous = {}

    def handler(signum, _frame):
        try:
            signame = signal.Signals(signum).name
        except ValueError:
            signame = str(signum)
        raise MinerStop(signame)

    names = ["SIGINT", "SIGTERM"]
    if os.name == "nt":
        names.append("SIGBREAK")
    for name in names:
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        try:
            previous[signum] = signal.getsignal(signum)
            signal.signal(signum, handler)
        except (OSError, RuntimeError, ValueError):
            previous.pop(signum, None)
    return previous


def _restore_signal_handlers(previous) -> None:
    for signum, handler in previous.items():
        try:
            signal.signal(signum, handler)
        except (OSError, RuntimeError, ValueError):
            pass



@dataclass(frozen=True)
class MinerConfig:
    url: str
    wallet: Path
    password_env: str | None
    user: str | None
    threads: int
    key_version: int
    allow_lan: bool
    cafile: Path | None
    lan_token_file: Path | None
    max_seconds: float | None
    max_jobs: int | None
    status_interval: float
    retry_pause: float
    workdir: Path
    intensity: int
    audit_interval: int = 3
    audit_async: bool = True


@dataclass(frozen=True)
class BackendInfo:
    device: str
    torch_version: str
    threads: int
    interop_threads: int


@dataclass(frozen=True)
class MiningJob:
    assignment_digest: str
    work_units: int


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _check_config_types(data: dict) -> None:
    """Reject unknown fields and wrong JSON/CLI types before merging."""
    for name, value in data.items():
        if name not in CONFIG_FIELDS:
            lowered = name.lower()
            if any(marker in lowered for marker in _SECRET_MARKERS):
                raise MinerError(
                    f"config field {name!r} looks secret-bearing; passwords and seeds "
                    "are never stored in a miner config")
            raise MinerError(f"unknown config field: {name}")
        if name in {"url", "wallet", "workdir"}:
            if not isinstance(value, str) or not value.strip():
                raise MinerError(f"{name} must be a non-empty string")
        elif name == "password_env":
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise MinerError("password_env must be a non-empty variable name or null")
                if "=" in value:
                    raise MinerError("password_env must be a variable name, not an assignment")
        elif name == "user":
            if value is not None and not isinstance(value, str):
                raise MinerError("user must be a wallet address string or null")
        elif name == "allow_lan":
            if not isinstance(value, bool):
                raise MinerError("allow_lan must be a JSON boolean")
        elif name == "lan_token_file":
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise MinerError("lan_token_file must be a path string or null")
        elif name in {"threads", "key_version", "intensity", "audit_interval"}:
            if not _is_int(value):
                raise MinerError(f"{name} must be an integer")
        elif name == "audit_async":
            if not isinstance(value, bool):
                raise MinerError("audit_async must be a JSON boolean")
        elif name == "max_jobs":
            if value is not None and not _is_int(value):
                raise MinerError("max_jobs must be an integer or null")
        elif name in {"max_seconds", "status_interval", "retry_pause"}:
            if value is None and name == "max_seconds":
                continue
            if not _is_number(value):
                raise MinerError(f"{name} must be a finite number")


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise MinerError(f"duplicate config field: {key}")
        result[key] = value
    return result


def load_config_file(path: Path) -> dict:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise MinerError(f"cannot read config file {path}: {exc}") from None
    if len(raw) > MAX_BACKUP_BYTES:
        raise MinerError("config file is implausibly large")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MinerError(f"config file is not UTF-8: {exc}") from None
    try:
        data = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise MinerError(f"config file is not valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise MinerError("config file must contain a JSON object")
    _check_config_types(data)
    return data


def build_config(values: dict) -> MinerConfig:
    """Validate merged values (defaults < file < command line)."""
    _check_config_types(values)
    url = values["url"].strip()
    wallet = Path(values["wallet"])
    allow_lan = values["allow_lan"]
    threads = values["threads"]
    key_version = values["key_version"]
    if not 1 <= threads <= 1024:
        raise MinerError("threads must be between 1 and 1024")
    if not 1 <= key_version <= 1024:
        raise MinerError("key_version must be between 1 and 1024")
    intensity = int(values.get("intensity", DEFAULT_INTENSITY))
    if intensity not in INTENSITY_STEPS:
        raise MinerError(f"intensity must be 1, 2, 3, or 4 "
                         f"(eco={INTENSITY_STEPS[1]}, normal={INTENSITY_STEPS[2]}, "
                         f"heavy={INTENSITY_STEPS[3]}, max={INTENSITY_STEPS[4]} steps)")
    max_seconds = values["max_seconds"]
    if max_seconds is not None and max_seconds <= 0:
        raise MinerError("max_seconds must be positive")
    max_jobs = values["max_jobs"]
    if max_jobs is not None and max_jobs <= 0:
        raise MinerError("max_jobs must be positive")
    status_interval = values["status_interval"]
    if status_interval <= 0:
        raise MinerError("status_interval must be positive")
    retry_pause = values["retry_pause"]
    if retry_pause <= 0:
        raise MinerError("retry_pause must be positive")
    user = values["user"]
    if user is not None:
        try:
            address = parse_address(user)
        except AddressError as exc:
            raise MinerError(f"invalid user address: {exc}") from None
        if len(address) != ADDRESS_BYTES:
            raise MinerError("invalid user address length")
        user = address.hex()
    workdir = _workdir_from_value(values["workdir"])
    return MinerConfig(
        url=url, wallet=wallet, password_env=values["password_env"], user=user,
        threads=threads, key_version=key_version, allow_lan=allow_lan,
        cafile=Path(values["cafile"]) if values.get("cafile") else None,
        lan_token_file=Path(values["lan_token_file"]) if values.get("lan_token_file") else None,
        max_seconds=max_seconds, max_jobs=max_jobs,
        status_interval=float(status_interval), retry_pause=float(retry_pause),
        workdir=workdir, intensity=intensity,
        audit_interval=int(values.get("audit_interval", 3)),
        audit_async=bool(values.get("audit_async", True)),
    )


_DEFAULT_VALUES = {
    "url": None, "wallet": None, "password_env": None, "user": None,
    "threads": DEFAULT_THREADS, "key_version": 1, "allow_lan": False,
    "cafile": None, "lan_token_file": None,
    "max_seconds": None, "max_jobs": None,
    "status_interval": DEFAULT_STATUS_INTERVAL, "retry_pause": DEFAULT_RETRY_PAUSE,
    "workdir": str(DEFAULT_WORKDIR), "intensity": DEFAULT_INTENSITY,
    "audit_interval": 3,
    "audit_async": True,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m yuki.miner",
        description="PyTorch text-training miner (not a hash miner)",
    )
    parser.add_argument("-o", "--url", help="loopback (or explicitly allowed RFC1918) controller URL")
    parser.add_argument("--wallet", help="encrypted local wallet backup")
    parser.add_argument("--password-env", help="environment variable holding the wallet password")
    parser.add_argument("-u", "--user", help="expected wallet address (64 hex digits, optional yki1 prefix)")
    parser.add_argument("--workdir", help="absolute local directory for durable jobs and receipts")
    parser.add_argument("-t", "--threads", type=int, help=f"CPU threads (default {DEFAULT_THREADS})")
    parser.add_argument(
        "--intensity", type=int, metavar="1-4",
        help=f"task size gear: 1=eco({INTENSITY_STEPS[1]} steps) "
             f"2=normal({INTENSITY_STEPS[2]}) "
             f"3=heavy({INTENSITY_STEPS[3]}) "
             f"4=max({INTENSITY_STEPS[4]}) (default {DEFAULT_INTENSITY})"
    )
    parser.add_argument("--key-version", type=int, help="wallet signing key version (default 1)")
    parser.add_argument("--allow-lan", action="store_true", default=None,
                        help="allow an explicit RFC1918 IPv4 controller")
    parser.add_argument("--cafile", type=Path, default=None,
                        help="CA/self-signed certificate to trust for an https controller")
    parser.add_argument("--lan-token-file", type=Path, default=None,
                        help="file holding the shared X-Yuki-Lan-Token value for a "
                             "coordinator started in LAN mode")
    parser.add_argument("--max-seconds", type=float, help="stop after this many seconds")
    parser.add_argument("--max-jobs", type=int, help="stop after this many accepted jobs")
    parser.add_argument("--status-interval", type=float,
                        help=f"status line interval in seconds (default {DEFAULT_STATUS_INTERVAL:g})")
    parser.add_argument("--retry-pause", type=float,
                        help=f"base reconnect/backoff seconds (default {DEFAULT_RETRY_PAUSE:g})")
    parser.add_argument("-c", "--config", help="strict JSON config; command-line values win")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate config and public wallet metadata only")
    return parser


def parse_config(argv=None) -> tuple[MinerConfig, argparse.Namespace]:
    args = _parser().parse_args(argv)
    values = dict(_DEFAULT_VALUES)
    if args.config:
        values.update(load_config_file(Path(args.config)))
    for name in CONFIG_FIELDS:
        value = getattr(args, name, None)
        if value is not None:
            values[name] = str(value) if isinstance(value, Path) else value
    return build_config(values), args


def load_dispatch():
    """Resolve the controller API lazily so config parsing works offline."""
    try:
        from . import text_dispatch
    except ImportError as exc:  # pragma: no cover - broken installation
        raise MinerError(f"cannot import the text dispatch interface: {exc}") from None
    missing = [name for name in
               ("worker_once", "mining_message", "MINING_CONTEXT", "validate_endpoint")
               if not hasattr(text_dispatch, name)]
    if missing:
        raise MinerError(
            "mining interface is not available in this checkout (missing "
            + ", ".join(missing) + ")")
    return text_dispatch


def resolve_endpoint(config: MinerConfig, dispatcher=None) -> str:
    dispatcher = dispatcher or load_dispatch()
    try:
        base = dispatcher.validate_endpoint(config.url, allow_lan=config.allow_lan)
    except (ValueError, TypeError) as exc:
        raise MinerError(f"endpoint rejected: {exc}") from None
    if not isinstance(base, str) or not base.strip():
        raise MinerError("endpoint validator returned an empty URL")
    return base.rstrip("/")


def _backup_bytes(path: Path) -> bytes:
    path = Path(path)
    try:
        stat = path.stat()
    except OSError as exc:
        raise MinerError(f"cannot read wallet backup {path}: {exc}") from None
    if not stat.st_size:
        raise MinerError("wallet backup is empty")
    if stat.st_size > MAX_BACKUP_BYTES:
        raise MinerError("wallet backup is implausibly large")
    try:
        blob = path.read_bytes()
    except OSError as exc:
        raise MinerError(f"cannot read wallet backup {path}: {exc}") from None
    if len(blob) > MAX_BACKUP_BYTES:
        raise MinerError("wallet backup is implausibly large")
    return blob


def read_wallet_metadata(path: Path) -> dict:
    """Read only the unverified public header; never derive or decrypt the seed."""
    blob = _backup_bytes(path)
    try:
        header = inspect_backup(blob)
    except (ValueError, TypeError) as exc:
        raise MinerError(f"invalid wallet backup: {exc}") from None
    for name in ("account", "network"):
        if not isinstance(header.get(name), str):
            raise MinerError(f"wallet backup header has no string {name}")
    if not header["network"]:
        raise MinerError("wallet backup header has an empty network")
    if not isinstance(header.get("kdf"), dict) or not isinstance(header.get("cipher"), dict):
        raise MinerError("wallet backup header has no KDF/cipher metadata")
    return header


def load_wallet(path: Path, password: str, key_version: int) -> Wallet:
    """Decrypt the backup locally and construct the existing Wallet type."""
    blob = _backup_bytes(path)
    try:
        header = inspect_backup(blob)
        account = header["account"]
        network = header["network"]
        if not isinstance(account, str) or not account:
            raise MinerError("wallet backup has no account label")
        if not isinstance(network, str) or not network:
            raise MinerError("wallet backup has no network label")
        seed = decrypt_backup(blob, password)
        return Wallet(seed, account=account, network=network)
    except MinerError:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise MinerError(f"cannot open wallet backup: {exc}") from None


def _read_password(config: MinerConfig) -> str:
    if config.password_env:
        password = os.environ.get(config.password_env)
        if password is None:
            raise MinerError(f"password environment variable {config.password_env} is not set")
        if not password:
            raise MinerError(f"password environment variable {config.password_env} is empty")
        return password
    from getpass import getpass
    try:
        password = getpass("Wallet password: ")
    except EOFError:
        raise MinerError("password entry cancelled") from None
    if not password:
        raise MinerError("wallet password is required")
    return password


def configure_cpu_backend(threads: int) -> BackendInfo:
    """Apply the requested thread count to the real CPU backend."""
    apply_thread_environment(threads)
    try:
        import torch
    except ImportError:
        raise MinerError(
            "Training requires PyTorch >= 2.2; install a compatible CUDA build from "
            "https://pytorch.org/get-started/locally/ (CPU only for local drills)") from None
    try:
        torch.set_num_threads(threads)
    except (AttributeError, RuntimeError, ValueError) as exc:
        raise MinerError(f"could not set PyTorch CPU threads: {exc}") from None
    try:
        torch.set_num_interop_threads(threads)
    except (AttributeError, RuntimeError):
        # Inter-op threads can only be set before parallel work starts.  Report
        # the actual value below rather than claiming the requested one.
        pass
    actual = threads
    getter = getattr(torch, "get_num_threads", None)
    if callable(getter):
        try:
            actual = int(getter())
        except (TypeError, ValueError):
            pass
    if actual != threads:
        raise MinerError(f"PyTorch reported {actual} CPU threads after requesting {threads}")
    interop = threads
    getter = getattr(torch, "get_num_interop_threads", None)
    if callable(getter):
        try:
            interop = int(getter())
        except (TypeError, ValueError):
            pass
    version = str(getattr(torch, "__version__", "unknown"))
    return BackendInfo("cpu", version, actual, interop)


class WorkdirLock:
    """Non-blocking OS file lock: two miners cannot share one work directory."""

    def __init__(self, workdir: Path):
        self.workdir = Path(workdir)
        self.path = self.workdir / "miner.lock"
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            raise MinerError("workdir lock is already held by this object")
        try:
            self.workdir.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise MinerError(f"cannot create/use workdir {self.workdir}: {exc}") from None
        try:
            if os.name == "nt":
                import msvcrt
                # Windows byte-range locking needs a region in the file.
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise MinerError(f"workdir is already in use by another miner: {self.workdir}") from None
        self._fd = fd
        try:
            os.ftruncate(fd, 0)
            os.write(fd, f"pid={os.getpid()}\n".encode("ascii"))
        except OSError:
            pass

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()


class JobClient:
    """Signed discovery call.  It only reads the public job descriptor."""

    def __init__(self, dispatcher, wallet, key_version: int, *, timeout: float = 15.0,
                 now=time.time, opener=None, lan_token=None, intensity: int = DEFAULT_INTENSITY):
        self.dispatcher = dispatcher
        self.wallet = wallet
        self.key_version = key_version
        self.intensity = intensity if intensity in INTENSITY_STEPS else DEFAULT_INTENSITY
        self.timeout = timeout
        self.now = now
        self.opener = opener
        self.lan_token = lan_token

    def fetch(self, base: str, timeout: float | None = None) -> dict:
        effective_timeout = self.timeout if timeout is None else timeout
        if effective_timeout <= 0:
            raise TimeoutError("deadline reached before the job request")
        account = self.wallet.address()
        stamp = int(self.now())
        try:
            message = self.dispatcher.mining_message(MINING_JOB_PATH, account, stamp)
            signature = self.wallet.key_pair(self.key_version).sign(
                message, ctx=self.dispatcher.MINING_CONTEXT)
        except (AttributeError, ValueError, TypeError) as exc:
            raise MinerError(f"cannot sign the job request: {exc}") from None
        headers = {
            "X-Yuki-Account": account.hex(),
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": signature.to_bytes().hex(),
            "X-Yuki-Intensity": str(self.intensity),
        }
        if self.lan_token is not None:
            token_header = getattr(self.dispatcher, "LAN_TOKEN_HEADER", None)
            if token_header:
                headers[token_header] = self.lan_token
        request = Request(base + MINING_JOB_PATH, headers=headers, method="GET")
        opener = self.opener or urlopen
        with opener(request, timeout=effective_timeout) as response:
            data = response.read(MAX_JOB_BODY + 1)
        if len(data) > MAX_JOB_BODY:
            raise ProtocolError("job response exceeds the size limit")
        try:
            payload = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ProtocolError("job response is not valid JSON") from None
        if not isinstance(payload, dict):
            raise ProtocolError("job response must be a JSON object")
        return payload


def parse_job(payload: dict) -> MiningJob | None:
    if "job" not in payload:
        raise ProtocolError("job response is missing the 'job' field")
    data = payload["job"]
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ProtocolError("'job' must be an object or null")
    digest = data.get("assignment_digest")
    if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
        raise ProtocolError("job assignment_digest must be 64 lowercase hex characters")
    units = data.get("work_units")
    if not _is_int(units) or units < 0:
        raise ProtocolError("job work_units must be a non-negative integer")
    return MiningJob(digest, units)


def receipt_weight(receipt: dict, assignment_digest: str) -> Decimal:
    if not isinstance(receipt, dict):
        raise ProtocolError("worker receipt must be an object")
    # pending_review is a valid accepted status: the work is in the pool and
    # will be promoted once a matching auditor confirms it.  Rejecting it here
    # causes the miner to retry the submission as if it had not been accepted,
    # leading to a "different result occupies this coordinate" conflict and
    # stopping the job loop.
    if receipt.get("status") not in ("audited_pass", "pending_review"):
        raise ProtocolError("worker receipt is not audited_pass")
    returned_digest = receipt.get("assignment_digest")
    if returned_digest is not None and returned_digest != assignment_digest:
        raise ProtocolError("worker receipt belongs to a different assignment")
    weight = receipt.get("weight")
    if not isinstance(weight, str):
        raise ProtocolError("worker receipt weight must be a string")
    try:
        amount = Decimal(weight)
    except (InvalidOperation, ValueError):
        raise ProtocolError("worker receipt weight is not a decimal") from None
    if not amount.is_finite() or amount < 0:
        raise ProtocolError("worker receipt weight must be finite and non-negative")
    if not isinstance(receipt.get("work_id"), str) or not receipt["work_id"]:
        raise ProtocolError("worker receipt has no work_id")
    for name in ("evidence_digest", "checkpoint_sha256"):
        value = receipt.get(name)
        if not isinstance(value, str) or not DIGEST_RE.fullmatch(value):
            raise ProtocolError(f"worker receipt {name} must be 64 lowercase hex characters")
    return amount


def _bounded_delay(base: float, attempt: int) -> float:
    """Exponential backoff with a hard, finite ceiling."""
    cap = max(RETRY_CAP_SECONDS, base)
    exponent = min(max(attempt, 0), 16)
    return min(base * (2 ** exponent), cap)


def _classify_error(exc: Exception) -> str:
    """Return network, reject (audit), limited (integrity/auth) or fatal.

    A plain DispatchError/ValueError is not a permanent audit rejection: it may
    be a corrupt download, a clock-skew authorization failure or a malformed
    response.  Only HTTP 400/409 from the result submission is treated as an
    explicit service rejection.
    """
    if isinstance(exc, HTTPError):
        url = str(getattr(exc, "url", "")).split("?", 1)[0]
        if exc.code in {400, 409} and url.endswith("/text-result"):
            return "reject"
        if exc.code in {400, 409}:
            return "limited"  # task/input authorization or clock skew
        if exc.code in {408, 425, 429} or exc.code >= 500:
            return "network"
        return "limited"
    names = {cls.__name__ for cls in type(exc).__mro__}
    if "DispatchConflict" in names:
        return "fatal"  # local output directory disagrees with this assignment
    if "DispatchError" in names:
        return "limited"
    if isinstance(exc, (URLError, TimeoutError, ConnectionError, OSError)):
        return "network"
    if isinstance(exc, ProtocolError):
        return "limited"
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return "limited"
    if isinstance(exc, MinerError):
        return "fatal"
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return "limited"
    return "fatal"


def _short_error(exc: BaseException) -> str:
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text[:240]


def _short_digest(digest: str) -> str:
    return digest[:12] + "..."


def _format_uptime(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


class MinerSession:
    """Bounded job loop.  Network failures retry; only explicit rejections count."""

    def __init__(self, config: MinerConfig, wallet, base: str, dispatcher, *,
                 job_client=None, backend: BackendInfo | None = None,
                 clock=time.monotonic, sleep=time.sleep, console=None):
        self.config = config
        self.wallet = wallet
        self.base = base
        self.dispatcher = dispatcher
        # Resolve lan_token from file if provided
        self._lan_token = None
        if config.lan_token_file is not None:
            try:
                self._lan_token = dispatcher.read_lan_token(config.lan_token_file)
            except (AttributeError, Exception) as exc:
                raise MinerError(f"cannot read lan_token_file: {exc}") from None
        self.job_client = job_client or JobClient(
            dispatcher, wallet, config.key_version, lan_token=self._lan_token,
            intensity=config.intensity)
        if config.cafile is not None and getattr(self.job_client, "opener", None) is None:
            # The job request is the miner's own HTTP call, separate from
            # worker_once, so it needs the same explicit trust for https.
            context = ssl.create_default_context(cafile=str(config.cafile))
            self.job_client.opener = build_opener(HTTPSHandler(context=context)).open
        self.backend = backend or BackendInfo("cpu", "unknown", config.threads, config.threads)
        self.last_training_device = "unknown"
        self.clock = clock
        self.sleep = sleep
        self.console = console or (lambda line: print(line, flush=True))
        self.accepted = 0
        self.rejected = 0
        self.retries = 0
        self.network_errors = 0
        self.idempotent_retries = 0
        self.idle_polls = 0
        self.total_weight = Decimal(0)
        self.total_accepted = 0
        self.total_targets = Decimal(0)
        self.total_network_errors = 0
        self.total_rejected = 0
        self.total_idempotent_retries = 0
        self.total_idle_polls = 0
        self.end_to_end_seconds = 0.0
        self.completed: dict[str, dict] = {}
        self._rejected_jobs: set[str] = set()
        self._notified_skips: set[str] = set()
        self._pending_jobs: list[str] = []
        self._current: MiningJob | None = None
        self._idle_attempts = 0
        self._job_attempts = 0
        self._started = 0.0
        self._deadline: float | None = None
        self._last_status = 0.0
        self._state_warning = False
        # Background audit thread state
        self._audit_thread: threading.Thread | None = None
        self._load_state()
        self._load_receipts()
        self._load_pending()

    def _state_path(self) -> Path:
        return self.config.workdir / STATE_FILE

    def _load_state(self) -> None:
        path = self._state_path()
        try:
            data = json.loads(read_text(path))
        except (OSError, ValueError, TypeError):
            return
        if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
            return
        self.total_network_errors = _nonnegative_int(data.get("network_errors"))
        self.total_idempotent_retries = _nonnegative_int(data.get("idempotent_retries"))
        self.total_idle_polls = _nonnegative_int(data.get("idle_polls"))
        rejected = data.get("rejected_digests")
        if isinstance(rejected, list):
            self._rejected_jobs = {
                digest for digest in rejected
                if isinstance(digest, str) and DIGEST_RE.fullmatch(digest)
            }
        self.total_rejected = len(self._rejected_jobs)

    def _load_receipts(self) -> None:
        try:
            with os.scandir(self.config.workdir) as iterator:
                entries = list(iterator)
        except OSError:
            return
        targets = Decimal(0)
        for entry in entries:
            name = entry.name
            if not DIGEST_RE.fullmatch(name) or not entry.is_dir(follow_symlinks=False):
                continue
            path = Path(entry.path) / "receipt.json"
            try:
                receipt = json.loads(path.read_text("utf-8"))
                amount = receipt_weight(receipt, name)
            except (OSError, ValueError, TypeError):
                continue
            self.completed[name] = receipt
            targets += amount
        # Receipts are the durable truth.  A stale/larger accepted count in
        # miner-state.json is deliberately ignored.
        self.total_accepted = len(self.completed)
        self.total_targets = targets
        for digest in list(self._rejected_jobs):
            if digest in self.completed:
                self._rejected_jobs.discard(digest)
        self.total_rejected = len(self._rejected_jobs)
        # Rewrite stale accepted/targets fields from the receipt-derived truth.
        self._save_state()

    def _load_pending(self) -> None:
        """Find saved signed results that have no receipt, for idempotent resend.

        Only the directory name is trusted for the assignment digest.  Any path
        or digest written inside result-request.json is validated against that
        name and is never used as a filesystem path.
        """
        self._pending_jobs = []
        try:
            with os.scandir(self.config.workdir) as iterator:
                entries = list(iterator)
        except OSError:
            return
        for entry in entries:
            name = entry.name
            if (not DIGEST_RE.fullmatch(name) or name in self.completed
                    or name in self._rejected_jobs
                    or not entry.is_dir(follow_symlinks=False)):
                continue
            request_path = Path(entry.path) / "result-request.json"
            try:
                if not request_path.is_file():
                    continue
                if request_path.stat().st_size > MAX_RESULT_REQUEST_BYTES:
                    continue
                payload = json.loads(request_path.read_text("utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            if not isinstance(payload, dict) or payload.get("assignment_digest") != name:
                continue
            if not all(isinstance(payload.get(key), str) and payload[key]
                       for key in ("evidence", "checkpoint", "signature")):
                continue
            self._pending_jobs.append(name)
        self._pending_jobs.sort()

    def _recover_pending(self) -> None:
        if not self._pending_jobs:
            return
        self.console(f"[recover] {len(self._pending_jobs)} saved result(s) without receipt")
        for digest in list(self._pending_jobs):
            if self._deadline_reached() or self._max_jobs_reached():
                break
            if digest in self.completed or digest in self._rejected_jobs:
                continue
            job = MiningJob(digest, 0)
            self._current = job
            self.console(f"[recover] {_short_digest(digest)} resending saved result")
            try:
                self._run_job(job)
            finally:
                self._current = None
            self._maybe_status(force=True)
        # Re-scan receipts after recovery so a newly written receipt is counted
        # once and any duplicate is collapsed by the digest-keyed map.
        self._load_receipts()

    def _save_state(self) -> None:
        payload = {
            "version": STATE_VERSION,
            "accepted_unique": len(self.completed),
            "targets": str(self.total_targets),
            "network_errors": self.total_network_errors,
            "rejected_unique": len(self._rejected_jobs),
            "rejected_digests": sorted(self._rejected_jobs),
            "idempotent_retries": self.total_idempotent_retries,
            "idle_polls": self.total_idle_polls,
        }
        temporary = None
        try:
            self.config.workdir.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=".miner-state.", dir=self.config.workdir)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            atomic_replace(temporary, self._state_path())
            temporary = None
        except (OSError, TypeError, ValueError) as exc:
            if not self._state_warning:
                self._state_warning = True
                self.console(f"[warn] cannot persist miner state: {_short_error(exc)}")
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def _record_network_error(self) -> None:
        self.network_errors += 1
        self.total_network_errors += 1
        self._save_state()

    def _record_idempotent_retry(self) -> None:
        self.idempotent_retries += 1
        self.total_idempotent_retries += 1
        self._save_state()

    def _record_idle_poll(self) -> None:
        self.idle_polls += 1
        self.total_idle_polls += 1
        self._save_state()

    def _record_rejection(self, digest: str) -> None:
        if digest not in self._rejected_jobs:
            self._rejected_jobs.add(digest)
            self.rejected += 1
        self.total_rejected = len(self._rejected_jobs)
        self._save_state()

    def _remaining(self) -> float | None:
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - self.clock())

    def _job_timeout(self) -> float:
        remaining = self._remaining()
        return JOB_TIMEOUT if remaining is None else min(JOB_TIMEOUT, remaining)

    def _worker_timeout(self) -> float:
        remaining = self._remaining()
        return WORKER_TIMEOUT if remaining is None else min(WORKER_TIMEOUT, remaining)


    def _deadline_reached(self) -> bool:
        return self._deadline is not None and self.clock() >= self._deadline

    def _max_jobs_reached(self) -> bool:
        return self.config.max_jobs is not None and self.accepted >= self.config.max_jobs

    def _sleep_for(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self._deadline is not None:
            remaining = self._deadline - self.clock()
            if remaining <= 0:
                return
            seconds = min(seconds, remaining)
        self.sleep(seconds)
        self._maybe_status()

    def _sleep_backoff(self, attempt: int) -> None:
        self._sleep_for(_bounded_delay(self.config.retry_pause, attempt))

    def _rate_text(self) -> str:
        if self.total_weight <= 0 or self.end_to_end_seconds <= 0:
            return "n/a"
        return f"{float(self.total_weight) / self.end_to_end_seconds:.2f} targets/s (end-to-end)"

    def _record_training_device(self, device: str) -> None:
        self.last_training_device = device

    def _status_text(self) -> str:
        parts = [
            f"uptime={_format_uptime(self.clock() - self._started)}",
            f"last_training_device={self.last_training_device}",
            f"threads={self.backend.threads}",
            f"accepted={self.accepted}",
            f"rejected={self.rejected}",
            f"retries={self.retries}",
            f"network_errors={self.network_errors}",
            f"total_accepted={self.total_accepted}",
            f"targets={self.total_weight}",
            f"rate={self._rate_text()}",
        ]
        if self._current is not None:
            parts.append(f"job={_short_digest(self._current.assignment_digest)}")
        return "[status] " + " ".join(parts)

    def _maybe_status(self, force: bool = False) -> None:
        now = self.clock()
        if force or now - self._last_status >= self.config.status_interval:
            self._last_status = now
            self.console(self._status_text())

    def _print_banner(self) -> None:
        self.console("Yuki training miner (not a hash miner)")
        self.console(
            f"endpoint={self.base} account={self.wallet.address().hex()} "
            f"key_version={self.config.key_version}")
        self.console(
            f"device=assignment-dependent torch={self.backend.torch_version} "
            f"threads={self.backend.threads} interop={self.backend.interop_threads} "
            f"intensity={self.config.intensity}({INTENSITY_LABELS[self.config.intensity]}/"
            f"{INTENSITY_STEPS[self.config.intensity]}steps)")
        self.console(
            f"workdir={self.config.workdir} allow_lan={str(self.config.allow_lan).lower()} "
            f"retry_pause={self.config.retry_pause:g}s status_interval={self.config.status_interval:g}s")
        limits = []
        if self.config.max_seconds is not None:
            limits.append(f"max_seconds={self.config.max_seconds:g}")
        if self.config.max_jobs is not None:
            limits.append(f"max_jobs={self.config.max_jobs}")
        self.console("limits=" + (", ".join(limits) if limits else "none (Ctrl+C to stop)"))
        if self.completed:
            self.console(
                f"resume=found {len(self.completed)} accepted receipt(s), "
                f"{self.total_targets} total target(s) in workdir")
        if self._pending_jobs:
            self.console(f"recovery=pending saved result(s) without receipt: {len(self._pending_jobs)}")
        self.console(
            "max_seconds is cooperative: individual HTTP timeouts are seeded from the "
            "remaining deadline, but an in-flight training call cannot be aborted; "
            "final elapsed is reported.")
        self.console(
            "Speed is work-units/second for accepted jobs including download, audit and retry; "
            "training-only timing is not exposed. Work units are training targets, not hashes.")

    def _notice_skip(self, job: MiningJob, reason: str) -> None:
        if job.assignment_digest in self._notified_skips:
            return
        self._notified_skips.add(job.assignment_digest)
        self.console(f"[skip] job {_short_digest(job.assignment_digest)} {reason}; not re-executed")

    def _run_job(self, job: MiningJob) -> None:
        started_at = self.clock()
        attempt = 0
        limited = 0
        while not self._deadline_reached():
            timeout = self._worker_timeout()
            if timeout <= 0:
                return
            try:
                extra = {} if self.config.cafile is None else {"cafile": self.config.cafile}
                if self._lan_token is not None:
                    extra["lan_token"] = self._lan_token
                receipt = self.dispatcher.worker_once(
                    self.base, job.assignment_digest, self.wallet,
                    self.config.workdir / job.assignment_digest,
                    timeout=timeout, key_version=self.config.key_version,
                    allow_lan=self.config.allow_lan, on_trained=self._record_training_device, **extra)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                kind = _classify_error(exc)
                if kind == "fatal":
                    raise MinerError(f"worker failed: {_short_error(exc)}") from None
                if kind == "reject":
                    self._record_rejection(job.assignment_digest)
                    self.console(
                        f"[rejected] {_short_digest(job.assignment_digest)} "
                        f"{_short_error(exc)}")
                    return
                self.retries += 1
                if kind == "network":
                    self._record_network_error()
                    self._record_idempotent_retry()
                    self.console(
                        f"[retry] {_short_digest(job.assignment_digest)} "
                        f"attempt={attempt + 1} network: {_short_error(exc)}")
                else:
                    limited += 1
                    self._record_idempotent_retry()
                    if limited >= MAX_LIMITED_RETRIES:
                        raise MinerError(
                            f"worker retry limit reached after {limited} attempts "
                            f"({_short_error(exc)}); not counted as an audit rejection") from None
                    self.console(
                        f"[retry] {_short_digest(job.assignment_digest)} "
                        f"attempt={attempt + 1} integrity/auth: {_short_error(exc)}")
                self._sleep_backoff(attempt)
                attempt += 1
                continue
            try:
                weight = receipt_weight(receipt, job.assignment_digest)
            except ProtocolError as exc:
                limited += 1
                self.retries += 1
                self._record_idempotent_retry()
                if limited >= MAX_LIMITED_RETRIES:
                    raise MinerError(
                        f"worker returned an invalid receipt after {limited} attempts: {exc}; "
                        "not counted as an audit rejection") from None
                self.console(f"[retry] invalid receipt: {exc}")
                self._sleep_backoff(attempt)
                attempt += 1
                continue
            if job.assignment_digest in self.completed:
                self.console(
                    f"[accepted] {_short_digest(job.assignment_digest)} already recorded; "
                    "not counted twice")
                return
            elapsed = max(0.0, self.clock() - started_at)
            self.completed[job.assignment_digest] = receipt
            self.accepted += 1
            self.total_weight += weight
            self.total_accepted = len(self.completed)
            self.total_targets += weight
            self.end_to_end_seconds += elapsed
            self._save_state()
            self.console(
                f"[accepted] {_short_digest(job.assignment_digest)} "
                f"work_id={receipt['work_id']} targets={weight} "
                f"elapsed={elapsed:.2f}s rate={self._rate_text()}")
            return

    def _maybe_peer_audit(self) -> None:
        """After every audit_interval accepted jobs, attempt one peer audit.

        When audit_async=True (default) the audit runs in a background daemon
        thread so training can continue immediately.  At most one audit thread
        runs at a time; a new one is not started while the previous is still
        running.  Audit failures never interrupt training: they are logged and
        dropped.
        """
        interval = self.config.audit_interval
        if interval <= 0 or self.accepted == 0 or self.accepted % interval != 0:
            return
        if self.config.audit_async:
            # Skip if a previous audit thread is still running.
            if self._audit_thread is not None and self._audit_thread.is_alive():
                self.console("[audit] previous audit still running, skipping this slot")
                return
            self._audit_thread = threading.Thread(
                target=self._run_audit_once,
                name="peer-audit",
                daemon=True,
            )
            self._audit_thread.start()
        else:
            self._run_audit_once()

    def _run_audit_once(self) -> None:
        """Execute one peer-audit attempt and log the outcome."""
        try:
            extra = {} if self.config.cafile is None else {"cafile": self.config.cafile}
            if self._lan_token is not None:
                extra["lan_token"] = self._lan_token
            result = audit_once(
                self.base, self.wallet, self.config.workdir / "peer-audits",
                timeout=AUDIT_TIMEOUT, key_version=self.config.key_version,
                allow_lan=self.config.allow_lan, **extra)
        except KeyboardInterrupt:
            return
        except Exception as exc:  # noqa: BLE001
            self.console(f"[audit] attempt failed: {_short_error(exc)}")
            return
        if result is None:
            self.console("[audit] no eligible work to audit right now")
            return
        self.console(
            f"[audit] work_id={result['work_id']} passed={result['passed']} "
            f"credited={result['credited']} elapsed={result['elapsed']:.2f}s")

    def run(self) -> int:
        self._started = self.clock()
        self._deadline = (self._started + self.config.max_seconds
                          if self.config.max_seconds is not None else None)
        self._last_status = self._started
        self._print_banner()
        limited = 0
        try:
            self._recover_pending()
            while True:
                if self._deadline_reached() or self._max_jobs_reached():
                    break
                timeout = self._job_timeout()
                if timeout <= 0:
                    break
                try:
                    payload = self.job_client.fetch(self.base, timeout=timeout)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    kind = _classify_error(exc)
                    if kind == "fatal":
                        raise MinerError(f"job request failed: {_short_error(exc)}") from None
                    self.retries += 1
                    if kind == "network":
                        self._record_network_error()
                        self.console(f"[retry] job request network: {_short_error(exc)}")
                    else:
                        # A GET /mining/job 400/409 is an authorization or
                        # clock/protocol failure, not an audited work rejection.
                        limited += 1
                        if limited >= MAX_LIMITED_RETRIES:
                            raise MinerError(
                                f"job request failed after {limited} authorization/protocol "
                                f"attempts ({_short_error(exc)}); not an audit rejection") from None
                        self.console(f"[retry] job request auth/protocol: {_short_error(exc)}")
                    self._sleep_backoff(self._job_attempts)
                    self._job_attempts += 1
                    continue
                self._job_attempts = 0
                limited = 0
                try:
                    job = parse_job(payload)
                except ProtocolError as exc:
                    limited += 1
                    self.retries += 1
                    if limited >= MAX_LIMITED_RETRIES:
                        raise MinerError(
                            f"controller returned an invalid job after {limited} attempts: {exc}; "
                            "not an audit rejection") from None
                    self.console(f"[retry] invalid job response: {exc}")
                    self._sleep_backoff(self._job_attempts)
                    self._job_attempts += 1
                    continue
                if job is None:
                    self._idle_attempts += 1
                    self._record_idle_poll()
                    self._maybe_status()
                    self._sleep_for(_bounded_delay(self.config.retry_pause,
                                                   self._idle_attempts - 1))
                    continue
                self._idle_attempts = 0
                if job.assignment_digest in self.completed:
                    # Coordinator rollback detection: if the signed result
                    # payload is still on disk the work may have been
                    # re-served after a chain rollback.  Attempt an
                    # idempotent re-send rather than skipping forever.
                    request_path = (
                        self.config.workdir / job.assignment_digest
                        / "result-request.json"
                    )
                    if request_path.is_file():
                        self.console(
                            f"[rollback?] {_short_digest(job.assignment_digest)} "
                            "completed locally but re-offered; re-sending saved result"
                        )
                        # Evict the stale receipt so _run_job can record a
                        # fresh acceptance or rejection.  Delete the file so
                        # it isn't reloaded from disk on the next startup.
                        receipt_path = (
                            self.config.workdir / job.assignment_digest
                            / "receipt.json"
                        )
                        try:
                            receipt_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        del self.completed[job.assignment_digest]
                        # Fall through to the normal job execution path below.
                    else:
                        self._notice_skip(job, "is already completed")
                        self._sleep_for(self.config.retry_pause)
                        continue
                if job.assignment_digest in self._rejected_jobs:
                    self._notice_skip(job, "was already rejected")
                    self._sleep_for(self.config.retry_pause)
                    continue
                self._current = job
                self.console(
                    f"[job] {_short_digest(job.assignment_digest)} targets={job.work_units} starting")
                try:
                    self._run_job(job)
                finally:
                    self._current = None
                self._maybe_status(force=True)
                self._maybe_peer_audit()
            return 0
        except KeyboardInterrupt as exc:
            reason = str(exc) or "Ctrl+C"
            self.console(f"[stop] {reason}; stopping without requesting a new job")
            return 130
        finally:
            # Wait up to 5 s for a background audit to finish cleanly before
            # printing the summary; avoids a dangling thread writing to the
            # console after the summary line.
            if self._audit_thread is not None and self._audit_thread.is_alive():
                self._audit_thread.join(timeout=5.0)
            self._print_summary()

    def _print_summary(self) -> None:
        elapsed = self.clock() - self._started
        self.console(
            f"[summary] uptime={_format_uptime(elapsed)} actual_elapsed={elapsed:.2f}s "
            f"accepted={self.accepted} rejected={self.rejected} retries={self.retries} "
            f"network_errors={self.network_errors} targets={self.total_weight} "
            f"rate={self._rate_text()}")
        self.console(
            f"[stats] session accepted={self.accepted} targets={self.total_weight} "
            f"rejected={self.rejected} network_errors={self.network_errors} "
            f"idempotent_retries={self.idempotent_retries} idle_polls={self.idle_polls}")
        self.console(
            f"[stats] total accepted={self.total_accepted} targets={self.total_targets} "
            f"rejected={self.total_rejected} network_errors={self.total_network_errors} "
            f"idempotent_retries={self.total_idempotent_retries} "
            f"idle_polls={self.total_idle_polls}")
        if self.completed:
            self.console(f"[summary] receipt(s) retained in {self.config.workdir}")


def audit_once(url, wallet, work_dir, *, timeout=AUDIT_TIMEOUT, key_version=1,
               allow_lan=False, cafile=None, lan_token=None):
    """Fetch one peer-audit task, replay it, and submit a verdict.

    Returns {"work_id": str, "passed": bool, "credited": bool, "elapsed": float}
    or raises DispatchError / MinerError on failure.
    """
    dispatcher = load_dispatch()
    url = dispatcher.validate_endpoint(url, allow_lan=allow_lan)
    base = url.rstrip("/")
    tls_context = None
    if cafile is not None:
        import ssl as _ssl
        tls_context = _ssl.create_default_context(cafile=str(cafile))

    def _signed_get(path):
        stamp = int(time.time())
        sig = wallet.key_pair(key_version).sign(
            dispatcher.mining_message(path, wallet.address(), stamp),
            ctx=dispatcher.MINING_CONTEXT)
        hdrs = {
            "X-Yuki-Account": wallet.address().hex(),
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": sig.to_bytes().hex(),
        }
        if lan_token is not None:
            tok_hdr = getattr(dispatcher, "LAN_TOKEN_HEADER", None)
            if tok_hdr:
                hdrs[tok_hdr] = lan_token
        req = Request(base + path, headers=hdrs, method="GET")
        with urlopen(req, timeout=timeout, context=tls_context) as resp:
            data = resp.read(AUDIT_PAYLOAD_BODY_CAP + 1)
        if len(data) > AUDIT_PAYLOAD_BODY_CAP:
            raise ProtocolError("audit response body exceeds limit")
        return json.loads(data)

    t0 = time.time()
    # 1. Fetch audit job assignment
    job_resp = _signed_get(AUDIT_JOB_PATH)
    job = job_resp.get("job")
    if job is None:
        return None  # coordinator has no eligible work right now
    work_id = str(job["work_id"])

    # 2. Fetch evidence + assignment_digest
    payload_resp = _signed_get(AUDIT_PAYLOAD_PREFIX + work_id)
    assignment_digest = str(payload_resp["assignment_digest"])
    import base64 as _b64
    evidence_bytes = _b64.b64decode(payload_resp["evidence_b64"], validate=True)

    # Verify evidence digest matches result_digest from the job response.
    # Without this check a malicious coordinator could return forged evidence
    # that causes the auditor to replay a different delta and submit a wrong
    # verdict, consuming their audit quota credit.
    import hashlib as _hl
    actual_digest = _hl.sha256(evidence_bytes).hexdigest()
    expected_digest = str(job.get("result_digest", ""))
    if expected_digest and actual_digest != expected_digest:
        raise ProtocolError(
            f"audit-payload evidence digest mismatch: "
            f"got {actual_digest[:16]}… expected {expected_digest[:16]}…"
        )

    # Decode the worker checkpoint from the payload.  audit_worker_result
    # requires result_checkpoint_path; a missing checkpoint_b64 means the
    # coordinator cannot support this peer-audit flow.
    if "checkpoint_b64" not in payload_resp:
        checkpoint_error = payload_resp.get("checkpoint_error", "field absent")
        raise ProtocolError(
            f"audit payload missing worker checkpoint: {checkpoint_error}")
    checkpoint_bytes_audit = _b64.b64decode(payload_resp["checkpoint_b64"],
                                            validate=True)
    expected_cp_sha = str(payload_resp.get("checkpoint_sha256", ""))
    actual_cp_sha = _hl.sha256(checkpoint_bytes_audit).hexdigest()
    if expected_cp_sha and actual_cp_sha != expected_cp_sha:
        raise ProtocolError(
            f"audit-payload checkpoint digest mismatch: "
            f"got {actual_cp_sha[:16]}… expected {expected_cp_sha[:16]}…")

    def _signed_audit_read_json(path):
        """GET with AUDIT_READ_CONTEXT headers; returns parsed JSON."""
        stamp = int(time.time())
        sig = wallet.key_pair(key_version).sign(
            dispatcher.audit_read_message(path, wallet.address(), stamp, work_id),
            ctx=dispatcher.AUDIT_READ_CONTEXT)
        hdrs = {
            "X-Yuki-Account": wallet.address().hex(),
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": sig.to_bytes().hex(),
            "X-Yuki-Audit-Work": work_id,
        }
        if lan_token is not None:
            tok_hdr = getattr(dispatcher, "LAN_TOKEN_HEADER", None)
            if tok_hdr:
                hdrs[tok_hdr] = lan_token
        req = Request(base + path, headers=hdrs, method="GET")
        with urlopen(req, timeout=timeout, context=tls_context) as resp:
            data = resp.read(AUDIT_PAYLOAD_BODY_CAP + 1)
        if len(data) > AUDIT_PAYLOAD_BODY_CAP:
            raise ProtocolError("audit task response body exceeds limit")
        return json.loads(data)

    def _signed_audit_read_raw(path):
        """GET with AUDIT_READ_CONTEXT headers; returns raw bytes."""
        stamp = int(time.time())
        sig = wallet.key_pair(key_version).sign(
            dispatcher.audit_read_message(path, wallet.address(), stamp, work_id),
            ctx=dispatcher.AUDIT_READ_CONTEXT)
        hdrs = {
            "X-Yuki-Account": wallet.address().hex(),
            "X-Yuki-Time": str(stamp),
            "X-Yuki-Signature": sig.to_bytes().hex(),
            "X-Yuki-Audit-Work": work_id,
        }
        if lan_token is not None:
            tok_hdr = getattr(dispatcher, "LAN_TOKEN_HEADER", None)
            if tok_hdr:
                hdrs[tok_hdr] = lan_token
        req2 = Request(base + path, headers=hdrs, method="GET")
        with urlopen(req2, timeout=timeout, context=tls_context) as resp:
            raw = resp.read(MAX_RESULT_REQUEST_BYTES + 1)
        if len(raw) > MAX_RESULT_REQUEST_BYTES:
            raise ProtocolError("input file exceeds size limit")
        return raw

    # 3. Fetch task descriptor using peer-audit signed read headers
    task_resp = _signed_audit_read_json("/text-task/" + assignment_digest)
    assignment = dispatcher.assignment_from_dict(task_resp["assignment"])

    # 4. Download baseline and corpus using peer-audit signed read headers
    work_dir = Path(work_dir) / ("peer-audit-" + work_id)
    work_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = work_dir / "baseline.pt"
    corpus_path = work_dir / "corpus.txt"
    for sha, path in (
        (assignment.baseline_file_sha256, baseline_path),
        (assignment.corpus_sha256, corpus_path),
    ):
        if not path.exists():
            raw = _signed_audit_read_raw("/text-input/" + sha)
            dispatcher.atomic_blob(path, raw)

    # Write the worker checkpoint so audit_worker_result can verify it
    checkpoint_path_audit = work_dir / "worker-checkpoint.pt"
    dispatcher.atomic_blob(checkpoint_path_audit, checkpoint_bytes_audit)

    # 5. Run replay using text_work
    from . import text_work as _tw
    auditor_dir = work_dir / "auditor"
    auditor_dir.mkdir(parents=True, exist_ok=True)
    result = _tw.audit_worker_result(
        assignment,
        evidence_bytes=evidence_bytes,
        verify_share=False,
        baseline_path=baseline_path,
        corpus_path=corpus_path,
        auditor_dir=auditor_dir,
        result_checkpoint_path=checkpoint_path_audit,
        referee=True,
    )

    # 6. Submit verdict — signature binds work_id + outcome + assignment + timestamp
    stamp = int(time.time())
    sig = wallet.key_pair(key_version).sign(
        dispatcher.audit_verdict_message(work_id, result.passed, stamp,
                                          assignment_digest=assignment_digest),
        ctx=dispatcher.AUDIT_VERDICT_CONTEXT)
    verdict_hdrs = {
        "Content-Type": "application/json",
        "X-Yuki-Account": wallet.address().hex(),
        "X-Yuki-Time": str(stamp),
        "X-Yuki-Signature": sig.to_bytes().hex(),
    }
    if lan_token is not None:
        tok_hdr = getattr(dispatcher, "LAN_TOKEN_HEADER", None)
        if tok_hdr:
            verdict_hdrs[tok_hdr] = lan_token
    # assignment_digest must appear in both the signature (above) and the body
    # so the server can reconstruct the exact signed message.  Omitting it from
    # the body causes a sig-mismatch 401 because the server uses the body field
    # when rebuilding audit_verdict_message for verification.
    verdict_body = json.dumps({"work_id": work_id, "pass": result.passed,
                               "assignment_digest": assignment_digest}).encode()
    req3 = Request(base + AUDIT_VERDICT_PATH, data=verdict_body, headers=verdict_hdrs)
    with urlopen(req3, timeout=timeout, context=tls_context) as resp:
        verdict_resp = json.loads(resp.read(4096))

    elapsed = time.time() - t0
    return {
        "work_id": work_id,
        "passed": result.passed,
        "credited": bool(verdict_resp.get("credited", False)),
        "elapsed": elapsed,
    }


def dry_run_summary(config: MinerConfig, base: str, metadata: dict) -> str:
    """Public metadata only: no seed, no password, no address derivation."""
    kdf = metadata["kdf"]
    cipher = metadata["cipher"]
    account = metadata.get("account") or "(empty; a real run will reject it)"
    lines = [
        "Yuki miner dry run: configuration and public wallet metadata only",
        f"endpoint={base} allow_lan={str(config.allow_lan).lower()}",
        f"wallet={config.wallet}",
        f"wallet_header(not decrypted) account={account} network={metadata['network']} "
        f"kdf={kdf.get('name', '?')} m={kdf.get('memory_kib', '?')} "
        f"t={kdf.get('iterations', '?')} p={kdf.get('parallelism', '?')} "
        f"cipher={cipher.get('name', '?')}",
        f"threads={config.threads} key_version={config.key_version} "
        f"retry_pause={config.retry_pause:g}s status_interval={config.status_interval:g}s",
        f"workdir={config.workdir}",
    ]
    if config.user:
        lines.append(
            f"user={config.user} (public header only; not cryptographically verified without decrypting)")
    else:
        lines.append("user=(not supplied; a real run uses the wallet account)")
    if config.password_env:
        lines.append(
            f"password_source=environment {config.password_env} (value not read in dry run)")
    else:
        lines.append("password_source=interactive prompt (not requested in dry run)")
    lines.append("result=config and public header look usable; no decryption or network I/O performed")
    return "\n".join(lines)


def main(argv=None) -> int:
    previous_handlers = _install_signal_handlers()
    try:
        config, args = parse_config(argv)
        # Must precede text_dispatch/numpy/torch imports so native libraries
        # observe the requested thread limits at initialization time.
        apply_thread_environment(config.threads)
        dispatcher = load_dispatch()
        base = resolve_endpoint(config, dispatcher)
        metadata = read_wallet_metadata(config.wallet)
        if args.dry_run:
            print(dry_run_summary(config, base, metadata), flush=True)
            return 0
        password = _read_password(config)
        try:
            wallet = load_wallet(config.wallet, password, config.key_version)
        finally:
            password = None
        if config.user and wallet.address().hex() != config.user:
            raise MinerError("wallet account address does not match --user")
        backend = configure_cpu_backend(config.threads)
        with WorkdirLock(config.workdir):
            session = MinerSession(config, wallet, base, dispatcher, backend=backend)
            return session.run()
    except KeyboardInterrupt as exc:
        print(f"[stop] {str(exc) or 'interrupted'}", file=sys.stderr, flush=True)
        return 130
    except (MinerError, OSError, ValueError, KeyError) as exc:
        print(f"miner error: {_short_error(exc)}", file=sys.stderr, flush=True)
        return 1
    finally:
        _restore_signal_handlers(previous_handlers)


if __name__ == "__main__":
    raise SystemExit(main())
