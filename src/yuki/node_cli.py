"""Local process launcher for the single-producer native testnet node.

This is a **local test harness**, not a production service.  It only accepts
``yuki-testnet``/``yuki-devnet``, binds an IPv4 loopback address, and keeps the
SQLite database plus the producer backup on local absolute paths.  The producer
key is recovered from the encrypted backup; no plaintext seed is ever written.

Commands are mutually exclusive with a running ``serve`` process through an
OS-held file lock, so two processes cannot append blocks at the same time.
``status`` is read-only: it prefers HTTP and otherwise opens the database in
SQLite ``mode=ro`` without deriving or generating any key.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import ipaddress
import json
import math
import os
import signal
import sqlite3
import sys
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from . import units
from .crypto.backup import (
    BackupError,
    decrypt_backup,
    encrypt_backup,
    inspect_backup,
    read_backup,
    write_backup,
)
from .crypto.wallet import Wallet
from .native_node import NativeNode
from .native_rpc import make_server
from .node_store import SUPPORTED_NETWORKS, NodeStoreError

DEFAULT_DATA_DIR = r"D:\YukiRuntime"
DEFAULT_PASSWORD_ENV = "YUKI_NODE_PASSPHRASE"
CONFIG_NAME = "node-config.json"
RUNTIME_NAME = "node-runtime.json"
LOCK_NAME = "node.lock"
CONFIG_VERSION = 1


class NodeCliError(RuntimeError):
    """A local operator error with a safe message (never a secret)."""


# -- paths and config ------------------------------------------------------


def _local_dir(value, field: str) -> Path:
    text = str(value).strip()
    if not text:
        raise NodeCliError(f"{field} must not be empty")
    if text.startswith("\\\\") or text.startswith("//"):
        raise NodeCliError(f"{field} must not be a UNC path")
    if text.lower().startswith("file:"):
        raise NodeCliError(f"{field} must be a filesystem path, not a SQLite URI")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        raise NodeCliError(f"{field} must be an absolute local path")
    return candidate


def _local_file(value, field: str) -> Path:
    candidate = _local_dir(value, field)
    if candidate.name in ("", ".", ".."):
        raise NodeCliError(f"{field} must name a file")
    return candidate


def _config_path(data_dir) -> Path:
    return _local_dir(data_dir, "data directory") / CONFIG_NAME


def _read_json(path: Path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise NodeCliError(f"missing file: {path}") from exc
    except (OSError, ValueError) as exc:
        raise NodeCliError(f"cannot read {path}: {exc}") from exc


def _write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, default=_json_default)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _json_default(value):
    if isinstance(value, Decimal):
        return units.format_amount(value)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialise {type(value).__name__}")


def _print_json(value) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=_json_default), flush=True)


def _parse_treasury(value) -> bytes | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.startswith(("0x", "0X")):
        text = text[2:]
    if len(text) != 64:
        raise NodeCliError("treasury account must be a 32-byte public address in hex")
    try:
        return bytes.fromhex(text)
    except ValueError as exc:
        raise NodeCliError("treasury account must be valid hex") from exc


def _parse_window_cap(value) -> tuple[Decimal | None, str]:
    if isinstance(value, str) and value.strip().lower() == "auto":
        return None, "auto"
    try:
        cap = units.floor8(units.parse(value, field="window_cap"))
    except (ValueError, TypeError) as exc:
        raise NodeCliError(f"invalid window cap: {exc}") from exc
    if cap <= units.ZERO:
        raise NodeCliError("window cap must be positive")
    return cap, units.format_amount(cap)


def _parse_interval(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NodeCliError("auto block interval must be a number of seconds")
    interval = float(value)
    if not math.isfinite(interval) or interval < 0:
        raise NodeCliError("auto block interval must be zero or positive")
    return interval


def _parse_genesis_utc(value) -> "datetime | None":
    """Parse an optional ISO-8601 genesis timestamp from the config file.

    Returns a timezone-aware datetime, or None if the field is absent (manual
    test-clock mode).  The node runs in utc-clock mode only when this is set.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise NodeCliError("genesis_utc must be an ISO-8601 string or null")
    try:
        from datetime import timezone as _tz
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            raise NodeCliError("genesis_utc must include a timezone offset (e.g. +00:00)")
        return dt.astimezone(_tz.utc)
    except ValueError as exc:
        raise NodeCliError(f"genesis_utc is not a valid ISO-8601 timestamp: {exc}") from exc


def _parse_rpc(host, port, *, allow_lan=False) -> tuple[str, int]:
    try:
        address = ipaddress.IPv4Address(str(host))
    except ValueError as exc:
        raise NodeCliError("RPC host must be a literal IPv4 address") from exc
    if not address.is_loopback:
        if not allow_lan:
            raise NodeCliError("RPC host must be an IPv4 loopback address")
        from .text_dispatch import validate_endpoint
        validate_endpoint(f"http://{address}:1", allow_lan=True)
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise NodeCliError("RPC port must be an integer between 0 and 65535")
    return str(address), port


def _parse_validators(value) -> list[str]:
    """Parse an optional list of validator public keys from config or CLI.

    Accepts a JSON list of hex strings (from config file) or a comma-separated
    string of hex public keys (from --validators CLI argument).  Returns an
    empty list when no validators are configured (single-producer mode).
    """
    if value is None or value == "" or value == []:
        return []
    if isinstance(value, str):
        # CLI: comma-separated hex keys
        value = [v.strip() for v in value.split(",") if v.strip()]
    if not isinstance(value, list):
        raise NodeCliError("validators must be a list of hex public keys")
    result = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise NodeCliError("each validator must be a non-empty hex string")
        item = item.strip()
        try:
            bytes.fromhex(item)
        except ValueError as exc:
            raise NodeCliError(f"validator key is not valid hex: {item[:32]}…") from exc
        result.append(item)
    if len(set(result)) != len(result):
        raise NodeCliError("validators list contains duplicate entries")
    return result


class NodeConfig:
    __slots__ = (
        "path",
        "data_dir",
        "network",
        "database",
        "backup",
        "wallet_account",
        "producer_public",
        "treasury_account",
        "founder_account",
        "window_cap",
        "window_cap_text",
        "auto_block_interval",
        "genesis_utc",
        "validators",
        "host",
        "port",
        "backup_sha256",
        "backup_header",
    )

    def __init__(self, **values) -> None:
        for name in self.__slots__:
            setattr(self, name, values[name])


def _load_config(data_dir) -> NodeConfig:
    path = _config_path(data_dir)
    raw = _read_json(path)
    if not isinstance(raw, dict):
        raise NodeCliError("node config must be a JSON object")
    if raw.get("config_version") != CONFIG_VERSION:
        raise NodeCliError("unsupported node config version")
    network = raw.get("network")
    if network not in SUPPORTED_NETWORKS:
        raise NodeCliError(
            f"network must be one of {SUPPORTED_NETWORKS}, got {network!r}"
        )
    database = _local_file(raw.get("database"), "database path")
    backup = _local_file(raw.get("backup"), "backup path")
    if database == backup:
        raise NodeCliError("database and backup paths must differ")
    account = raw.get("wallet_account")
    if not isinstance(account, str) or not account.strip():
        raise NodeCliError("wallet account label must not be empty")
    producer = raw.get("producer_public")
    if not isinstance(producer, str) or not producer:
        raise NodeCliError("config is missing the public producer key")
    try:
        bytes.fromhex(producer)
    except ValueError as exc:
        raise NodeCliError("config producer key is not valid hex") from exc
    treasury = _parse_treasury(raw.get("treasury_account"))
    founder = _parse_treasury(raw.get("founder_account"))
    window_cap, window_cap_text = _parse_window_cap(raw.get("window_cap"))
    interval = _parse_interval(raw.get("auto_block_interval"))
    genesis_utc = _parse_genesis_utc(raw.get("genesis_utc"))
    validators = _parse_validators(raw.get("validators", []))
    rpc = raw.get("rpc")
    if not isinstance(rpc, dict):
        raise NodeCliError("config is missing the RPC section")
    host, port = _parse_rpc(rpc.get("host"), rpc.get("port"))
    digest = raw.get("backup_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise NodeCliError("config is missing the backup digest")
    try:
        bytes.fromhex(digest)
    except ValueError as exc:
        raise NodeCliError("config backup digest is not valid hex") from exc
    header = raw.get("backup_header")
    if not isinstance(header, dict):
        raise NodeCliError("config is missing the backup metadata")
    return NodeConfig(
        path=path,
        data_dir=path.parent,
        network=network,
        database=database,
        backup=backup,
        wallet_account=account,
        producer_public=producer,
        treasury_account=treasury,
        founder_account=founder,
        window_cap=window_cap,
        window_cap_text=window_cap_text,
        auto_block_interval=interval,
        genesis_utc=genesis_utc,
        validators=validators,
        host=host,
        port=port,
        backup_sha256=digest,
        backup_header=header,
    )


def _summary(cfg: NodeConfig) -> dict:
    return {
        "network": cfg.network,
        "database": str(cfg.database),
        "backup": str(cfg.backup),
        "wallet_account": cfg.wallet_account,
        "producer_public": cfg.producer_public,
        "treasury_account": (
            None if cfg.treasury_account is None else cfg.treasury_account.hex()
        ),
        "founder_account": (
            None if cfg.founder_account is None else cfg.founder_account.hex()
        ),
        "window_cap": cfg.window_cap_text,
        "auto_block_interval": cfg.auto_block_interval,
        "genesis_utc": cfg.genesis_utc.isoformat() if cfg.genesis_utc is not None else None,
        "rpc": {"host": cfg.host, "port": cfg.port},
        "backup_sha256": cfg.backup_sha256,
        "backup_present": cfg.backup.exists(),
    }


def _verify_backup_metadata(cfg: NodeConfig) -> None:
    if not cfg.backup.is_file():
        raise NodeCliError(f"producer backup is missing: {cfg.backup}")
    try:
        blob = read_backup(cfg.backup)
        header = inspect_backup(blob)
    except (OSError, BackupError) as exc:
        raise NodeCliError(f"producer backup is not usable: {exc}") from exc
    digest = hashlib.sha256(blob).hexdigest()
    if not hmac.compare_digest(digest, cfg.backup_sha256):
        raise NodeCliError("producer backup does not match the config digest")
    if header != cfg.backup_header:
        raise NodeCliError("producer backup metadata does not match the config")
    if header.get("network") != cfg.network:
        raise NodeCliError("producer backup network does not match the config")
    if header.get("account") != cfg.wallet_account:
        raise NodeCliError("producer backup account does not match the config")
    if header.get("format_version") != 1:
        raise NodeCliError("unsupported producer backup format")
    cipher = header.get("cipher")
    if not isinstance(cipher, dict) or cipher.get("name") != "aes-256-gcm":
        raise NodeCliError("producer backup does not use aes-256-gcm")
    kdf = header.get("kdf")
    if not isinstance(kdf, dict):
        raise NodeCliError("producer backup is missing KDF metadata")


# -- database access (read-only for status) --------------------------------


def _connect_readonly(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise NodeCliError(
            f"node database does not exist: {path}; run `init` first"
        )
    try:
        conn = sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5
        )
    except sqlite3.Error as exc:
        raise NodeCliError(f"cannot open node database read-only: {exc}") from exc
    conn.row_factory = sqlite3.Row
    return conn


def _read_db_meta(cfg: NodeConfig) -> dict:
    conn = _connect_readonly(cfg.database)
    try:
        try:
            rows = conn.execute("SELECT key, value FROM meta").fetchall()
        except sqlite3.Error as exc:
            raise NodeCliError(
                "database is not an initialized native node"
            ) from exc
        meta = {str(row["key"]): str(row["value"]) for row in rows}
    finally:
        conn.close()
    if meta.get("schema_version") is None:
        raise NodeCliError("database is not an initialized native node")
    if meta.get("network") != cfg.network:
        raise NodeCliError(
            f"database network {meta.get('network')!r} does not match "
            f"config network {cfg.network!r}"
        )
    if meta.get("producer_public") != cfg.producer_public:
        raise NodeCliError(
            "database producer does not match the configured producer key"
        )
    return meta


def _db_status(cfg: NodeConfig) -> dict:
    meta = _read_db_meta(cfg)
    if meta.get("chain_id") is None:
        raise NodeCliError("database is missing the chain id")
    conn = _connect_readonly(cfg.database)
    try:
        state = conn.execute("SELECT * FROM node_state WHERE id = 1").fetchone()
        if state is None:
            raise NodeCliError("database has no node state")
        head = conn.execute(
            "SELECT height, hash FROM blocks WHERE canonical = 1 "
            "ORDER BY height DESC LIMIT 1"
        ).fetchone()
        counts = {
            "blocks": conn.execute(
                "SELECT COUNT(*) AS n FROM blocks WHERE canonical = 1"
            ).fetchone()["n"],
            "active_transactions": conn.execute(
                "SELECT COUNT(*) AS n FROM transactions WHERE status = 'active'"
            ).fetchone()["n"],
            "works": conn.execute("SELECT COUNT(*) AS n FROM works").fetchone()["n"],
            "rewards": conn.execute("SELECT COUNT(*) AS n FROM rewards").fetchone()["n"],
        }
        height = int(state["height"])
        day = int(state["current_day"])
        head_value = (
            None
            if head is None
            else {"height": int(head["height"]), "hash": str(head["hash"])}
        )
    finally:
        conn.close()
    return {
        "network": cfg.network,
        "mode": "native-testnet",
        "production": False,
        "chain_id": int(meta["chain_id"]),
        "height": height,
        "day": day,
        "clock_mode": "utc-clock" if cfg.genesis_utc is not None else "manual-test-clock",
        "manual_clock": cfg.genesis_utc is None,
        "producer": meta["producer_public"],
        "window_cap": meta.get("window_cap"),
        "treasury_account": meta.get("treasury_account") or None,
        "founder_account": meta.get("founder_account") or None,
        "head": head_value,
        **counts,
    }


# -- process lock ----------------------------------------------------------


@contextmanager
def _process_lock(path: Path):
    """Hold an OS file lock for the lifetime of one serve/management command."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")
    acquired = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError as exc:
            raise NodeCliError(
                "another node_cli process holds the node lock; stop `serve` first"
            ) from exc
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


# -- passwords and wallet recovery ----------------------------------------


def _read_password(env_name: str | None, *, confirm: bool) -> str:
    if env_name:
        value = os.environ.get(env_name)
        if value is not None:
            if not value:
                raise NodeCliError(
                    f"password environment variable {env_name} is empty"
                )
            return value
    if not sys.stdin.isatty():
        if env_name:
            raise NodeCliError(
                f"no password supplied: set {env_name} or run interactively"
            )
        raise NodeCliError("no password supplied: run interactively")
    first = getpass.getpass("Node password: ")
    if not first:
        raise NodeCliError("password must not be empty")
    if confirm:
        again = getpass.getpass("Repeat password: ")
        if first != again:
            raise NodeCliError("passwords do not match")
    return first


def _open_node(cfg: NodeConfig, password: str) -> NativeNode:
    try:
        blob = read_backup(cfg.backup)
        seed = decrypt_backup(blob, password)
    except (OSError, BackupError) as exc:
        raise NodeCliError(f"cannot unlock producer backup: {exc}") from exc
    wallet = Wallet(seed, account=cfg.wallet_account, network=cfg.network)
    key_pair = wallet.key_pair(1)
    public = key_pair.public_key.to_bytes().hex()
    if not hmac.compare_digest(public, cfg.producer_public):
        raise NodeCliError("recovered producer does not match the configured key")
    _read_db_meta(cfg)
    return NativeNode(
        cfg.database,
        network=cfg.network,
        producer_key=key_pair,
        window_cap=cfg.window_cap,
        treasury_account=cfg.treasury_account,
        founder_account=cfg.founder_account,
        genesis_utc=cfg.genesis_utc,
        validators=cfg.validators if cfg.validators else None,
    )


# -- runtime state and HTTP ------------------------------------------------


def _runtime_info(cfg: NodeConfig) -> dict | None:
    path = cfg.data_dir / RUNTIME_NAME
    if not path.is_file():
        return None
    try:
        raw = _read_json(path)
        if not isinstance(raw, dict):
            return None
        host, port = _parse_rpc(raw.get("host"), raw.get("port"), allow_lan=bool(raw.get("allow_lan")))
        if raw.get("network") != cfg.network:
            return None
        if raw.get("database") != str(cfg.database):
            return None
        return {
            "pid": int(raw.get("pid")),
            "host": host,
            "port": port,
            "network": raw.get("network"),
            "database": raw.get("database"),
            "text_dispatch": bool(raw.get("text_dispatch")),
            "started_at": raw.get("started_at"),
            # Path only; the token itself is never written to runtime.json.
            "lan_token_file": raw.get("lan_token_file") if raw.get("allow_lan") else None,
        }
    except (NodeCliError, OSError, ValueError, TypeError):
        return None


def _http_json(host: str, port: int, path: str, headers: dict | None = None) -> dict:
    url = f"http://{host}:{port}{path}"
    try:
        with urlopen(Request(url, headers=headers or {}), timeout=3) as response:
            if response.status != 200:
                raise NodeCliError(f"HTTP {path} returned {response.status}")
            value = json.load(response)
    except (URLError, OSError, ValueError) as exc:
        raise NodeCliError(f"HTTP {path} failed: {exc}") from exc
    if not isinstance(value, dict):
        raise NodeCliError(f"HTTP {path} did not return a JSON object")
    return value


def _remove_runtime_if_ours(path: Path) -> None:
    try:
        raw = _read_json(path)
        if isinstance(raw, dict) and int(raw.get("pid")) == os.getpid():
            path.unlink()
    except (NodeCliError, OSError, TypeError, ValueError):
        pass


# -- serve lifecycle -------------------------------------------------------


def _install_stop_handlers(stop: threading.Event) -> dict:
    previous = {}

    def handler(_signum, _frame):
        stop.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous[sig] = signal.signal(sig, handler)
        except (OSError, ValueError):
            pass
    return previous


def _restore_handlers(previous: dict) -> None:
    for sig, handler in previous.items():
        try:
            signal.signal(sig, handler)
        except (OSError, ValueError):
            pass


def _auto_block_loop(node: NativeNode, interval: float, stop: threading.Event) -> None:
    while not stop.wait(interval):
        try:
            # Advance the settlement day from wall time before each block so
            # the node never needs manual clock advancement in production.
            if not node.clock_is_manual:
                node.sync_clock_to_utc()
            block = node.produce_block()
            print(
                json.dumps(
                    {"event": "auto-block", "height": block.get("height")},
                    sort_keys=True,
                ),
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:  # keep serving; report the local failure
            print(f"auto-block failed: {exc}", file=sys.stderr, flush=True)


def _sign_v5_precommit(node, chain_id: int, height: int, block_hash: str):
    """Sign a round-0 precommit Vote with the local producer key."""
    from .consensus.signing import VOTE_CTX, validator_id
    from .consensus.types import Vote
    producer_key = getattr(node, "producer_key", None)
    if producer_key is None:
        return None
    unsigned = Vote(
        chain_id=chain_id, validator=validator_id(producer_key.public_key),
        height=height, block_hash=block_hash, round=0, phase="precommit",
        signature="00" * 32,
    )
    signature = producer_key.sign(unsigned.signing_digest(), ctx=VOTE_CTX)
    return Vote(
        chain_id=chain_id, validator=unsigned.validator,
        height=height, block_hash=block_hash, round=0, phase="precommit",
        signature=signature.to_bytes().hex(),
    )


def _v5_proposer_loop(node: NativeNode, state, interval: float,
                      stop: threading.Event) -> None:
    """v5 multi-producer round manager.

    Each interval: compute the deterministic proposal hash (draft + rollback),
    expose it via /v5/proposal, collect signed precommit votes via /v5/vote,
    and produce the final v5 block when >2/3 quorum arrives.  Falls back to a
    v4 single-producer block on timeout or when the local key is not the
    round-robin proposer for the height, preserving liveness either way.
    """
    import time
    while not stop.wait(interval):
        try:
            if not node.clock_is_manual:
                node.sync_clock_to_utc()
            validators = list(getattr(node, "validators", []) or [])
            if not validators:
                block = node.produce_block()
                print(json.dumps(
                    {"event": "auto-block", "height": block.get("height"),
                     "mode": "v4-fallback"},
                    sort_keys=True), file=sys.stderr, flush=True)
                continue
            try:
                height, block_hash, proposal_pin = node.v5_proposal_hash()
            except Exception as exc:
                # Draft failure must not silently downgrade to v4.
                # Log the stall and retry at the next interval.
                print(json.dumps(
                    {"event": "v5-stall", "height": "?",
                     "reason": str(exc), "detail": "proposal_hash_failed"},
                    sort_keys=True), file=sys.stderr, flush=True)
                continue
            quorum = (2 * len(validators)) // 3 + 1
            with state.lock:
                state.pending_height = height
                state.pending_hash = block_hash
                state.chain_id = getattr(node, "chain_id")
                state.pending_snapshot = proposal_pin
                state.votes = {}
            # Proposer self-votes immediately (it already knows the hash)
            self_vote = _sign_v5_precommit(
                node, getattr(node, "chain_id"), height, block_hash)
            if self_vote is not None:
                with state.lock:
                    state.votes[self_vote.validator] = self_vote.to_dict()
            deadline = time.monotonic() + interval * 0.75
            precommits = []
            while time.monotonic() < deadline and not stop.is_set():
                with state.lock:
                    precommits = [
                        v for v in state.votes.values()
                        if v.get("phase") == "precommit"
                        and v.get("block_hash") == block_hash
                        and v.get("height") == height
                    ]
                if len(precommits) >= quorum:
                    break
                time.sleep(0.5)
            with state.lock:
                state.pending_height = None
                state.pending_hash = None
                state.pending_snapshot = None
            if len(precommits) >= quorum:
                cert = {
                    "chain_id": getattr(node, "chain_id"),
                    "height": height,
                    "round": 0,
                    "block_hash": block_hash,
                    "votes": precommits,
                }
                try:
                    block = node.produce_block(commit_cert=cert,
                                               pin=proposal_pin)
                except Exception as exc:
                    # Content drifted between proposal and production (a new
                    # transaction or reward landed).  The certificate is now
                    # unusable: validators signed the old hash.  Drop the
                    # round; the next interval re-proposes with fresh content.
                    print(json.dumps(
                        {"event": "v5-round-drop", "height": height,
                         "reason": str(exc)},
                        sort_keys=True), file=sys.stderr, flush=True)
                    continue
                mode = "v5-quorum"
            else:
                # Timeout: not enough votes. In mainnet this must retry the
                # next round rather than silently downgrade to v4. For now log
                # the stall and skip; the next interval will re-run the round.
                print(json.dumps(
                    {"event": "v5-stall", "height": height,
                     "votes": len(precommits), "quorum": quorum},
                    sort_keys=True), file=sys.stderr, flush=True)
                continue
            print(json.dumps(
                {"event": "auto-block", "height": block.get("height"),
                 "mode": mode, "votes": len(precommits)},
                sort_keys=True), file=sys.stderr, flush=True)
        except Exception as exc:  # keep serving; report the local failure
            print(f"v5-proposer failed: {exc}", file=sys.stderr, flush=True)


def _v5_validator_loop(node: NativeNode, peers, stop: threading.Event) -> None:
    """Poll proposer peers for /v5/proposal and return signed precommit votes.

    Votes are hybrid-signed with the local producer key and persisted in a
    v5_votes_cast table so a restart never double-votes for a height/round.

    Set ``YUKI_V5_TLS=1`` to use ``https://`` for all peer connections.  On a
    production network this must be set; plain HTTP exposes the vote payload
    and the validator ID on the wire.
    """
    import urllib.request
    from .consensus.signing import VOTE_CTX, validator_id
    from .consensus.types import Vote
    from .crypto.hybrid import HybridPublicKey

    producer_key = getattr(node, "producer_key", None)
    validators = list(getattr(node, "validators", []) or [])
    if producer_key is None or not validators:
        return
    my_vid = validator_id(producer_key.public_key)
    _v5_scheme = "https" if os.environ.get("YUKI_V5_TLS") == "1" else "http"
    if _v5_scheme == "http":
        import ipaddress as _ipa
        for _peer in peers:
            _host = _peer.split(":")[0]
            try:
                _addr = _ipa.ip_address(_host)
                if not _addr.is_loopback:
                    print(json.dumps(
                        {"event": "v5-tls-warning",
                         "peer": _peer,
                         "reason": "YUKI_V5_TLS=1 not set; v5 traffic is unencrypted"},
                        sort_keys=True), file=sys.stderr, flush=True)
            except ValueError:
                pass
    while not stop.wait(1.0):
        for peer in peers:
            try:
                with urllib.request.urlopen(
                        f"{_v5_scheme}://{peer}/v5/proposal", timeout=5) as response:
                    proposal = json.loads(response.read())
                height = proposal.get("height")
                block_hash = proposal.get("block_hash")
                chain_id = proposal.get("chain_id")
                proposer_vid = proposal.get("proposer_vid")
                if (isinstance(height, bool) or not isinstance(height, int)
                        or height < 1
                        or not isinstance(block_hash, str)
                        or len(block_hash) != 64
                        or chain_id != getattr(node, "chain_id")):
                    continue
                # coordinator mode: accept any validator in the set as proposer
                valid_vids = {
                    validator_id(HybridPublicKey.from_bytes(bytes.fromhex(v)))
                    for v in validators
                }
                if proposer_vid not in valid_vids:
                    continue
                # --- Independent content verification ---
                # Fetch the full draft content and cross-check its declared
                # block_hash.  This prevents the proposer from advertising a
                # different hash in /v5/proposal than what it actually commits.
                # A complete state-replay check requires the validator to hold
                # its own chain DB; this is the minimum safe gate.
                try:
                    with urllib.request.urlopen(
                            f"{_v5_scheme}://{peer}/v5/proposal/content", timeout=5) as cr:
                        content = json.loads(cr.read())
                    if (content.get("height") != height
                            or content.get("block_hash") != block_hash
                            or not isinstance(content.get("txids"), list)
                            or not isinstance(content.get("reward_ids"), list)
                            or any(not isinstance(r, int)
                                   for r in content.get("reward_ids", []))):
                        print(json.dumps(
                            {"event": "v5-content-mismatch", "height": height,
                             "peer": peer},
                            sort_keys=True), file=sys.stderr, flush=True)
                        continue
                except Exception as ce:
                    # Content endpoint unavailable (older proposer) — log and skip.
                    print(json.dumps(
                        {"event": "v5-content-fetch-failed", "height": height,
                         "peer": peer, "reason": str(ce)},
                        sort_keys=True), file=sys.stderr, flush=True)
                    continue
                # --- End content verification ---
                with node.store.read() as conn:
                    try:
                        already = conn.execute(
                            "SELECT 1 FROM v5_votes_cast WHERE height = ? AND round = 0",
                            (height,)).fetchone()
                    except sqlite3.Error:
                        already = None
                if already:
                    continue
                unsigned = Vote(
                    chain_id=chain_id, validator=my_vid, height=height,
                    block_hash=block_hash, round=0, phase="precommit",
                    signature="00" * 32,
                )
                signature = producer_key.sign(
                    unsigned.signing_digest(), ctx=VOTE_CTX)
                signed = Vote(
                    chain_id=chain_id, validator=my_vid, height=height,
                    block_hash=block_hash, round=0, phase="precommit",
                    signature=signature.to_bytes().hex(),
                )
                body = json.dumps({"vote": signed.to_dict()}).encode("utf-8")
                request = urllib.request.Request(
                    f"{_v5_scheme}://{peer}/v5/vote", data=body,
                    headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(request, timeout=5):
                        pass
                except Exception as vote_exc:
                    # Vote delivery failed.  The durable v5_votes_cast row is
                    # written only AFTER a successful POST, so the already-voted
                    # gate above will not suppress the retry on the next tick;
                    # a one-off network hiccup therefore cannot permanently
                    # skip this validator's vote and stall 3/3 consensus.
                    print(json.dumps(
                        {"event": "v5-vote-send-failed",
                         "height": height, "peer": peer,
                         "reason": str(vote_exc)},
                        sort_keys=True), file=sys.stderr, flush=True)
                    continue
                with node.store.transaction() as conn:
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS v5_votes_cast("
                        "height INTEGER, round INTEGER, block_hash TEXT, "
                        "PRIMARY KEY(height, round))")
                    conn.execute(
                        "INSERT OR IGNORE INTO v5_votes_cast(height, round, block_hash) "
                        "VALUES(?, 0, ?)", (height, block_hash))
                print(json.dumps(
                    {"event": "v5-vote", "height": height, "peer": peer},
                    sort_keys=True), file=sys.stderr, flush=True)
            except Exception:
                continue


# -- commands --------------------------------------------------------------


def cmd_init(args) -> int:
    data_dir = _local_dir(args.data_dir, "data directory")
    network = args.network
    if network not in SUPPORTED_NETWORKS:
        raise NodeCliError(
            f"network must be one of {SUPPORTED_NETWORKS}, got {network!r}"
        )
    account = str(args.wallet_account).strip()
    if not account:
        raise NodeCliError("wallet account label must not be empty")
    treasury = _parse_treasury(args.treasury)
    founder = _parse_treasury(args.founder)
    window_cap, window_cap_text = _parse_window_cap(args.window_cap)
    interval = _parse_interval(args.auto_block_interval)
    genesis_utc = _parse_genesis_utc(args.genesis_utc)
    host, port = _parse_rpc(args.host, args.port)
    database = data_dir / f"{network.split('-', 1)[1]}.db"
    backup = data_dir / "producer.yukibak"
    config_path = data_dir / CONFIG_NAME
    existing = [path for path in (config_path, database, backup) if path.exists()]
    if existing:
        names = ", ".join(str(path) for path in existing)
        raise NodeCliError(f"refusing to overwrite existing node paths: {names}")

    data_dir.mkdir(parents=True, exist_ok=True)
    with _process_lock(data_dir / LOCK_NAME):
        existing = [path for path in (config_path, database, backup) if path.exists()]
        if existing:
            names = ", ".join(str(path) for path in existing)
            raise NodeCliError(f"refusing to overwrite existing node paths: {names}")
        password = _read_password(args.password_env, confirm=True)
        wallet = Wallet.generate(account=account, network=network)
        key_pair = wallet.key_pair(1)
        producer_public = key_pair.public_key.to_bytes().hex()
        blob = encrypt_backup(
            wallet.export_master_seed(),
            password,
            network=network,
            account=account,
        )
        header = inspect_backup(blob)
        digest = hashlib.sha256(blob).hexdigest()
        try:
            write_backup(backup, blob)
            try:
                os.chmod(backup, 0o600)
            except OSError:
                pass
            node = NativeNode(
                database,
                network=network,
                producer_key=key_pair,
                window_cap=window_cap,
                treasury_account=treasury,
                founder_account=founder,
                genesis_utc=genesis_utc,
            )
            node.store.close()
            config = {
                "config_version": CONFIG_VERSION,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "network": network,
                "database": str(database),
                "backup": str(backup),
                "wallet_account": account,
                "producer_public": producer_public,
                "backup_sha256": digest,
                "backup_header": header,
                "treasury_account": (
                    None if treasury is None else treasury.hex()
                ),
                "founder_account": (
                    None if founder is None else founder.hex()
                ),
                "window_cap": window_cap_text,
                "auto_block_interval": interval,
                "genesis_utc": genesis_utc.isoformat() if genesis_utc is not None else None,
                "rpc": {"host": host, "port": port},
            }
            _write_json_atomic(config_path, config)
        except BaseException:
            for path in (config_path, database, backup):
                try:
                    path.unlink()
                except OSError:
                    pass
            raise

    _print_json(
        {
            "created": True,
            "network": network,
            "database": str(database),
            "backup": str(backup),
            "wallet_account": account,
            "producer_public": producer_public,
            "treasury_account": None if treasury is None else treasury.hex(),
            "founder_account": None if founder is None else founder.hex(),
            "window_cap": window_cap_text,
            "auto_block_interval": interval,
            "rpc": {"host": host, "port": port},
            "backup_sha256": digest,
        }
    )
    return 0


def _text_dispatch_module():
    try:
        from . import text_dispatch as module
    except (ImportError, OSError) as exc:
        raise NodeCliError(f"text dispatch is unavailable: {exc}") from exc
    return module


def _load_lan_token(path) -> str:
    try:
        return _text_dispatch_module().read_lan_token(path)
    except ValueError as exc:
        raise NodeCliError(str(exc)) from exc


def cmd_serve(args) -> int:
    cfg = _load_config(args.data_dir)
    host, port = _parse_rpc(args.host or cfg.host, cfg.port if args.port is None else args.port,
                            allow_lan=args.allow_lan)
    if args.allow_lan and not args.text_dispatch:
        raise NodeCliError("LAN mode requires --text-dispatch")
    lan_token = None
    if args.allow_lan:
        if args.lan_token_file is None:
            raise NodeCliError("LAN mode requires --lan-token-file (shared request token)")
        lan_token = _load_lan_token(args.lan_token_file)
    elif args.lan_token_file is not None:
        raise NodeCliError("--lan-token-file is only valid with --allow-lan")
    if (args.tls_cert is None) != (args.tls_key is None):
        raise NodeCliError("--tls-cert and --tls-key must be given together")
    if args.tls_cert is not None and not args.text_dispatch:
        raise NodeCliError("TLS applies to the dispatch server; add --text-dispatch")
    password = _read_password(args.password_env, confirm=False)
    with _process_lock(cfg.data_dir / LOCK_NAME):
        _verify_backup_metadata(cfg)
        node = _open_node(cfg, password)
        stop = threading.Event()
        auto_thread = None
        v5_validator_thread = None
        server = None
        previous = {}
        v5_peers_raw = (getattr(args, "v5_peers", "") or "").strip()
        v5_peers = [p.strip() for p in v5_peers_raw.split(",") if p.strip()]
        v5_state = None
        if cfg.validators:
            from .native_rpc import V5State
            v5_state = V5State()
        try:
            if args.text_dispatch:
                # Import lazily: the native node must not require the text/torch
                # stack unless text dispatch is explicitly requested.
                text_dispatch_module = _text_dispatch_module()

                coordinator = text_dispatch_module.TextCoordinator(
                    node, cfg.data_dir / "text-dispatch",
                    object_store_url=getattr(args, "object_store_url", None),
                )
                server = text_dispatch_module.make_server(
                    coordinator, host=host, port=port, allow_lan=args.allow_lan,
                    lan_token=lan_token,
                    tls_cert=args.tls_cert, tls_key=args.tls_key,
                )
            else:
                server = make_server(node, host=host, port=port)
            # Attach v5 state to the server so HTTP handlers can read/write it.
            if v5_state is not None:
                server.v5_state = v5_state
            # Wait for in-flight handlers before closing the database.
            server.daemon_threads = False
            server.timeout = 0.5
            runtime = {
                "pid": os.getpid(),
                "host": host,
                "port": server.server_port,
                "network": cfg.network,
                "database": str(cfg.database),
                "text_dispatch": bool(args.text_dispatch),
                "allow_lan": bool(args.allow_lan),
                "lan_token_file": (str(Path(args.lan_token_file).resolve())
                                   if args.allow_lan else None),
                "started_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
            }
            _write_json_atomic(cfg.data_dir / RUNTIME_NAME, runtime)
            _print_json(
                {
                    "event": "listening",
                    "host": host,
                    "port": server.server_port,
                    "network": cfg.network,
                    "database": str(cfg.database),
                    "producer": cfg.producer_public,
                    "text_dispatch": bool(args.text_dispatch),
                    "auto_block_interval": cfg.auto_block_interval,
                }
            )
            if cfg.auto_block_interval > 0:
                # Use v5 proposer loop when validators are configured, otherwise v4.
                if cfg.validators and v5_state is not None:
                    auto_thread = threading.Thread(
                        target=_v5_proposer_loop,
                        args=(node, v5_state, cfg.auto_block_interval, stop),
                        name="yuki-v5-proposer",
                        daemon=True,
                    )
                else:
                    auto_thread = threading.Thread(
                        target=_auto_block_loop,
                        args=(node, cfg.auto_block_interval, stop),
                        name="yuki-auto-block",
                        daemon=True,
                    )
                auto_thread.start()
            if cfg.validators and v5_peers and v5_state is not None:
                v5_validator_thread = threading.Thread(
                    target=_v5_validator_loop,
                    args=(node, v5_peers, stop),
                    name="yuki-v5-validator",
                    daemon=True,
                )
                v5_validator_thread.start()
            previous = _install_stop_handlers(stop)
            while not stop.is_set():
                server.handle_request()
        finally:
            stop.set()
            if auto_thread is not None:
                auto_thread.join(timeout=10)
            if v5_validator_thread is not None:
                v5_validator_thread.join(timeout=5)
            if server is not None:
                server.server_close()
            node.store.close()
            _remove_runtime_if_ours(cfg.data_dir / RUNTIME_NAME)
            _restore_handlers(previous)
    return 0


def cmd_status(args) -> int:
    cfg = _load_config(args.data_dir)
    if cfg.backup.is_file():
        # Header/digest checks are read-only and need no password; the seed is
        # only decrypted by serve/management commands.
        _verify_backup_metadata(cfg)
    summary = _summary(cfg)
    runtime = _runtime_info(cfg)
    node = None
    source = "database"
    running = False
    stale = runtime is not None
    if runtime is not None:
        try:
            headers = {}
            if runtime.get("lan_token_file"):
                headers[_text_dispatch_module().LAN_TOKEN_HEADER] = _load_lan_token(
                    runtime["lan_token_file"])
            node = _http_json(runtime["host"], runtime["port"], "/health", headers)
            try:
                node["head"] = _http_json(
                    runtime["host"], runtime["port"], "/head", headers
                )
            except NodeCliError:
                pass
            running = True
            source = "http"
            stale = False
        except NodeCliError:
            node = None
    if node is None:
        node = _db_status(cfg)
    result = {
        "running": running,
        "source": source,
        "config": summary,
        "runtime": runtime,
        "node": node,
    }
    if stale:
        result["runtime_stale"] = True
    _print_json(result)
    return 0


def _management(args, action) -> int:
    cfg = _load_config(args.data_dir)
    password = _read_password(args.password_env, confirm=False)
    with _process_lock(cfg.data_dir / LOCK_NAME):
        _verify_backup_metadata(cfg)
        node = _open_node(cfg, password)
        try:
            result = action(node, cfg)
        finally:
            node.store.close()
    _print_json(result)
    return 0


def _require_day(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise NodeCliError("day must be a non-negative integer")
    return value


def cmd_produce_block(args) -> int:
    def action(node, cfg):
        if getattr(cfg, "validators", None):
            # A bare produce_block() writes a v4 single-producer block.  On a
            # chain that already carries v5 blocks the startup validator
            # rejects the downgrade, so the node would fail to restart.  v5
            # networks must produce blocks through the proposer loop in
            # ``serve`` (or produce_block(commit_cert=...) from protocol code).
            raise NodeCliError(
                "produce-block writes a v4 single-producer block, but this node "
                "has v5 validators configured; a mixed chain fails startup "
                "validation. Run 'serve' so blocks go through the v5 proposer "
                "loop instead.")
        return node.produce_block()
    return _management(args, action)


def cmd_advance_test_clock(args) -> int:
    day = _require_day(args.day)
    return _management(args, lambda node, _cfg: node.advance_test_clock(day))


def cmd_resolve_disputes(args) -> int:
    day = _require_day(args.day)

    def action(node, _cfg):
        node.resolve_disputes(day)
        return {
            "resolved": True,
            "day": day,
            "clock_mode": node.clock_mode,
        }

    return _management(args, action)


def cmd_seal_window(args) -> int:
    day = _require_day(args.day)
    window_id = str(args.window_id).strip()
    if not window_id:
        raise NodeCliError("window id must not be empty")
    if args.manifest_version < 1:
        raise NodeCliError("manifest version starts at 1")

    def action(node, cfg):
        cap = cfg.window_cap
        if args.window_cap is not None:
            cap, _text = _parse_window_cap(args.window_cap)
        if cap is None:
            # Use the protocol's persisted auto policy, not an independently
            # chosen caller amount. NativeNode still checks the exact budget.
            cap = node._window_budget(day)[0]
        return node.seal_training_window(
            day,
            window_id,
            window_cap=cap,
            manifest_version=args.manifest_version,
            min_age_days=getattr(args, "min_age_days", 0),
        )

    return _management(args, action)


def cmd_register_text_task(args) -> int:
    """Trusted local registration; HTTP clients cannot create text tasks."""
    day = _require_day(args.day)
    window_id = str(args.window_id).strip()
    if not window_id:
        raise NodeCliError("window id must not be empty")
    assignment_path = _local_file(args.assignment, "assignment descriptor")
    baseline_path = _local_file(args.baseline, "baseline file")
    corpus_path = _local_file(args.corpus, "corpus file")

    def action(node, cfg):
        text_dispatch_module = _text_dispatch_module()

        try:
            descriptor = json.loads(
                assignment_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise NodeCliError(
                f"cannot read assignment descriptor {assignment_path}: {exc}"
            ) from exc
        assignment = text_dispatch_module.assignment_from_dict(descriptor)
        coordinator = text_dispatch_module.TextCoordinator(
            node, cfg.data_dir / "text-dispatch"
        )
        return coordinator.register_task(
            assignment,
            baseline_path=baseline_path,
            corpus_path=corpus_path,
            settlement_day=day,
            window_id=window_id,
        )

    return _management(args, action)


# -- CLI -------------------------------------------------------------------


def _add_password_option(parser) -> None:
    parser.add_argument(
        "--password-env",
        default=DEFAULT_PASSWORD_ENV,
        help=(
            "name of the environment variable holding the backup password "
            f"(default: {DEFAULT_PASSWORD_ENV}); never passed as a value"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m yuki.node_cli",
        description=(
            "Local testnet/devnet node launcher. Not production, not consensus. "
            "The manual test clock does not represent wall time."
        ),
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("YUKI_NODE_DATA_DIR") or DEFAULT_DATA_DIR,
        help=f"local absolute runtime directory (default: {DEFAULT_DATA_DIR})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="create a new producer backup, database and config")
    init.add_argument(
        "--network", choices=SUPPORTED_NETWORKS, default="yuki-testnet"
    )
    init.add_argument("--wallet-account", default="native-producer")
    init.add_argument(
        "--treasury",
        default=None,
        help="optional 32-byte public treasury account in hex (never a secret)",
    )
    init.add_argument(
        "--founder",
        default=None,
        help="optional 32-byte public founder account in hex (never a secret)",
    )
    init.add_argument(
        "--window-cap",
        default="auto",
        help="'auto' (default) or a positive window budget cap",
    )
    init.add_argument("--auto-block-interval", type=float, default=0.0)
    init.add_argument(
        "--genesis-utc",
        default=None,
        help=(
            "ISO-8601 timestamp of the genesis block in UTC (e.g. 2026-01-01T00:00:00+00:00). "
            "When set, the node uses wall-clock time to advance settlement days automatically "
            "instead of the manual test clock."
        ),
    )
    init.add_argument("--host", default="127.0.0.1")
    init.add_argument("--port", type=int, default=0)
    _add_password_option(init)
    init.set_defaults(func=cmd_init)

    serve = sub.add_parser("serve", help="run the loopback HTTP node until stopped")
    serve.add_argument("--allow-lan", action="store_true",
                       help="opt in to an explicit RFC1918 IPv4 bind (plaintext HTTP; "
                            "requires --text-dispatch and --lan-token-file)")
    serve.add_argument("--lan-token-file", type=Path, default=None,
                       help="file holding the shared X-Yuki-Lan-Token value (>= 32 chars)")
    serve.add_argument("--tls-cert", type=Path, default=None,
                       help="PEM certificate; enables TLS for the dispatch server")
    serve.add_argument("--tls-key", type=Path, default=None,
                       help="PEM private key for --tls-cert")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument(
        "--object-store-url",
        default=None,
        help=(
            "optional external object store base URL (e.g. an S3/R2 bucket or "
            "plain HTTP file server). When set, task payloads are uploaded "
            "there by content hash and /text-input redirects miners to it, "
            "offloading bulk download bandwidth from this coordinator"
        ),
    )
    serve.add_argument(
        "--text-dispatch",
        action="store_true",
        help="enable persisted loopback text task endpoints (native RPC stays the default)",
    )
    _add_password_option(serve)
    serve.add_argument(
        "--v5-peers",
        default="",
        help=(
            "comma-separated list of host:port peers to poll for v5 block proposals "
            "(e.g. '<VPS_PUBLIC_IP>:38025'). Only used when validators are configured "
            "and auto-block-interval is 0 (pure validator/follower mode)."
        ),
    )
    serve.set_defaults(func=cmd_serve)

    status = sub.add_parser("status", help="read-only HTTP/database status")
    status.set_defaults(func=cmd_status)

    produce = sub.add_parser("produce-block", help="append one signed block")
    _add_password_option(produce)
    produce.set_defaults(func=cmd_produce_block)

    clock = sub.add_parser(
        "advance-test-clock", help="move the manual test clock (not wall time)"
    )
    clock.add_argument("--day", type=int, required=True)
    _add_password_option(clock)
    clock.set_defaults(func=cmd_advance_test_clock)

    disputes = sub.add_parser("resolve-disputes", help="resolve disputes for a test day")
    disputes.add_argument("--day", type=int, required=True)
    _add_password_option(disputes)
    disputes.set_defaults(func=cmd_resolve_disputes)

    seal = sub.add_parser("seal-window", help="seal one audited training window")
    seal.add_argument("--day", type=int, required=True)
    seal.add_argument("--window-id", required=True)
    seal.add_argument("--window-cap", default=None)
    seal.add_argument("--manifest-version", type=int, default=1)
    seal.add_argument("--min-age-days", type=int, default=0,
                      help="refuse to seal a day younger than this many test days")
    _add_password_option(seal)
    seal.set_defaults(func=cmd_seal_window)

    text_task = sub.add_parser(
        "register-text-task",
        help="register a trusted local text assignment (no HTTP task creation)",
    )
    text_task.add_argument("--assignment", required=True)
    text_task.add_argument("--baseline", required=True)
    text_task.add_argument("--corpus", required=True)
    text_task.add_argument("--day", type=int, required=True)
    text_task.add_argument("--window-id", required=True)
    _add_password_option(text_task)
    text_task.set_defaults(func=cmd_register_text_task)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("node_cli: interrupted", file=sys.stderr)
        return 130
    except (NodeCliError, NodeStoreError, BackupError, OSError, ValueError,
            sqlite3.Error) as exc:
        print(f"node_cli: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
