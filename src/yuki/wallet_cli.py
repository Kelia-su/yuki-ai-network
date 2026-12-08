"""Wallet CLI: keystore, registry state file, signed transfers.

The wallet is deliberately local and explicit: a keystore file (Argon2id +
AES-256-GCM) and a JSON chain-state file that plays the role of chain state.
The password is read from a prompt unless ``--password`` is given, which exists
for scripted tests and is documented as unsafe.

Nothing here is a custody solution. Whoever holds the recovery code holds the
keys, and the state file is a local simulation, not a chain.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

from . import canonical, units
from .accounts import AccountRegistry, TransferEnvelope, registration_message
from .crypto import Argon2Params
from .crypto.address import format_address, parse_address
from .crypto.bip39 import phrase_to_seed, seed_to_phrase
from .recovery import open_keystore, parse_recovery_code, recovery_code, save_keystore


def _password(args: argparse.Namespace) -> str:
    if args.password:
        print("warning: --password on the command line is visible in process lists", file=sys.stderr)
        return args.password
    first = getpass.getpass("keystore password: ")
    if not first:
        raise SystemExit("password must not be empty")
    return first


def _load_state(path: Path) -> AccountRegistry:
    if path.exists():
        return AccountRegistry.import_state(json.loads(path.read_text(encoding="utf-8")))
    return AccountRegistry()


def _save_state(registry: AccountRegistry, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(registry.export_state(), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _fast_params(args: argparse.Namespace) -> Argon2Params | None:
    return Argon2Params.test_profile() if getattr(args, "fast_kdf", False) else None


def cmd_create(args: argparse.Namespace) -> int:
    keystore = Path(args.keystore)
    if keystore.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite {keystore} (use --force)")
    seed = os.urandom(32)
    wallet = save_keystore(
        keystore, seed, _password(args), account=args.name, params=_fast_params(args)
    )
    registry = _load_state(Path(args.state))
    key_pair = wallet.key_pair(1)
    message = registration_message(
        key_pair.public_key,
        network=registry.network,
        suite=registry.suite,
        activation_height=registry.height,
    )
    registry.register(key_pair.public_key, key_pair.sign(message, ctx=canonical.MLDSA_CTX_POP))
    _save_state(registry, Path(args.state))

    print(f"account      {args.name}")
    print(f"address      {wallet.address(1).hex()}")
    print(f"keystore     {keystore}")
    print(f"state        {args.state}")
    print("recovery code (write it down; it is not stored in plaintext anywhere):")
    print(f"  {recovery_code(seed)}")
    print("mnemonic, 24 words (same seed; write it down and keep it offline):")
    print(f"  {seed_to_phrase(seed)}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    wallet = open_keystore(Path(args.keystore), _password(args))
    registry = _load_state(Path(args.state))
    address = wallet.address(1)
    if not registry.exists(address):
        print(f"address {format_address(address)} is not in {args.state}")
        return 1
    account = registry.account(address)
    print(f"account      {wallet.account}")
    print(f"address      {account.formatted}")
    print(f"key version  {account.key_version}")
    print(f"nonce        {account.next_nonce}")
    print(f"balance      {units.format_amount(account.balance)} YUKI")
    return 0


def cmd_send(args: argparse.Namespace) -> int:
    wallet = open_keystore(Path(args.keystore), _password(args))
    registry = _load_state(Path(args.state))
    sender = wallet.address(1)
    if not registry.exists(sender):
        print(f"address {format_address(sender)} is not registered in {args.state}", file=sys.stderr)
        return 1
    account = registry.account(sender)
    recipient = parse_address(args.to)
    if not registry.exists(recipient):
        print(f"recipient {args.to} is not registered", file=sys.stderr)
        return 1

    envelope = TransferEnvelope(
        sender=sender,
        recipient=recipient,
        amount=Decimal(args.amount),
        fee=Decimal(args.fee),
        nonce=account.next_nonce,
        expiry_height=registry.height + args.ttl_blocks,
        key_version=account.key_version,
        chain_id=registry.chain_id,
    )
    signature = wallet.key_pair(account.key_version).sign(
        envelope.signing_message(), ctx=envelope.signing_ctx()
    )
    receipt = registry.transfer(envelope, signature)
    _save_state(registry, Path(args.state))
    print(f"sent         {units.format_amount(receipt.amount)} YUKI (+{units.format_amount(receipt.fee)} fee)")
    print(f"to           {args.to}")
    print(f"nonce        {receipt.nonce}")
    print(f"balance      {units.format_amount(registry.account(sender).balance)} YUKI")
    return 0


def cmd_export_mnemonic(args: argparse.Namespace) -> int:
    """Print the 24-word mnemonic for an existing keystore (after the password)."""
    wallet = open_keystore(Path(args.keystore), _password(args))
    phrase = seed_to_phrase(wallet.export_master_seed())
    print("Anyone who reads this phrase can spend the account. Write it down offline;",
          file=sys.stderr)
    print("do not paste it into a terminal you do not control.", file=sys.stderr)
    print(phrase)
    return 0


def _read_mnemonic_file(path: Path) -> str:
    """Read a phrase file regardless of the editor's encoding (UTF-8 or BOM'd UTF-16)."""
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16")
    text = raw.decode("utf-8-sig")
    if "\x00" in text:
        raise SystemExit("mnemonic file contains NUL bytes; save it as UTF-8 or UTF-16")
    return text


def cmd_restore_mnemonic(args: argparse.Namespace) -> int:
    """Rebuild a keystore from a mnemonic file (not from the command line)."""
    keystore = Path(args.keystore)
    if keystore.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite {keystore} (use --force)")
    phrase = _read_mnemonic_file(Path(args.mnemonic_file))
    seed = phrase_to_seed(phrase)
    wallet = save_keystore(
        keystore, seed, _password(args), account=args.name, params=_fast_params(args))
    print(f"restored     {keystore}")
    print(f"address      {wallet.address(1).hex()}")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    seed = parse_recovery_code(args.code)
    wallet = save_keystore(
        Path(args.keystore), seed, _password(args), account=args.name, params=_fast_params(args)
    )
    print(f"restored     {args.keystore}")
    print(f"address      {wallet.address(1).hex()}")
    return 0


def cmd_rotate(args: argparse.Namespace) -> int:
    """Rotate to the next key version; the account identifier stays stable."""
    from .accounts import RotationEnvelope, rotation_possession_message

    wallet = open_keystore(Path(args.keystore), _password(args))
    registry = _load_state(Path(args.state))
    address = wallet.address(1)
    if not registry.exists(address):
        print(f"address {format_address(address)} is not registered", file=sys.stderr)
        return 1
    account = registry.account(address)
    old_version = account.key_version
    new_version = old_version + 1
    activation_height = registry.height + args.activation_delay

    new_public_key = wallet.public_key(new_version)
    envelope = RotationEnvelope(
        sender=address,
        new_public_key=new_public_key,
        old_key_version=old_version,
        new_key_version=new_version,
        activation_height=activation_height,
        nonce=account.next_nonce,
        expiry_height=registry.height + args.ttl_blocks,
        chain_id=registry.chain_id,
    )
    authorization = wallet.key_pair(old_version).sign(
        envelope.signing_message(), ctx=envelope.signing_ctx()
    )
    possession = wallet.key_pair(new_version).sign(
        rotation_possession_message(
            address,
            new_public_key,
            network=registry.network,
            new_key_version=new_version,
            activation_height=activation_height,
        ),
        ctx=canonical.MLDSA_CTX_ROTATION,
    )
    registry.rotate(envelope, authorization, possession)
    if registry.account(address).key_version == new_version:
        registry.advance_to(activation_height)
    _save_state(registry, Path(args.state))

    updated = registry.account(address)
    print(f"rotated      key v{old_version} -> v{new_version}")
    print(f"address      {updated.formatted}   (unchanged)")
    print(f"activation   block {activation_height} (height {registry.height})")
    print(f"active now   {'yes' if updated.key_version == new_version else 'no (pending)'}")
    print(f"history      {[record.key_version for record in updated.key_history]}")
    return 0


def _history_path(state: Path) -> Path:
    return state.with_suffix(state.suffix + ".history.jsonl")


def _record_hash(record: dict) -> str:
    import hashlib

    payload = {key: value for key, value in record.items() if key != "hash"}
    return hashlib.sha256(
        canonical.tagged(b"YUKI/v0.7/wallet-history", canonical.canonical_json(payload))
    ).hexdigest()


def _append_history(state: Path, record: dict) -> None:
    """Append a hash-chained record: each entry commits to the previous one."""
    import hashlib

    path = _history_path(state)
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = hashlib.sha256(b"genesis").hexdigest()
    if path.exists() and path.stat().st_size:
        last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
        prev = last["hash"]
    entry = {**record, "prev": prev}
    entry["hash"] = _record_hash(entry)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def verify_history(path: Path) -> tuple[bool, int, str]:
    """Recompute the chain.  Detects edits, deletions and reordering."""
    import hashlib

    if not path.exists():
        return True, 0, "no history"
    prev = hashlib.sha256(b"genesis").hexdigest()
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            return False, index, "record is not valid JSON"
        if record.get("prev") != prev:
            return False, index, "previous-hash mismatch (record inserted, removed or reordered)"
        if record.get("hash") != _record_hash(record):
            return False, index, "record hash mismatch (record edited)"
        prev = record["hash"]
    return True, len(lines), "ok"


def _txid(envelope: TransferEnvelope, signature) -> str:
    import hashlib

    return hashlib.sha256(
        canonical.tagged(
            b"YUKI/v0.7/wallet-tx", envelope.to_bytes() + signature.to_bytes()
        )
    ).hexdigest()


def cmd_sign(args: argparse.Namespace) -> int:
    """Offline step: produce a signed transaction file, touch nothing else."""
    wallet = open_keystore(Path(args.keystore), _password(args))
    registry = _load_state(Path(args.state))
    sender = wallet.address(1)
    if not registry.exists(sender):
        print(f"address {format_address(sender)} is not registered", file=sys.stderr)
        return 1
    account = registry.account(sender)
    envelope = TransferEnvelope(
        sender=sender,
        recipient=parse_address(args.to),
        amount=Decimal(args.amount),
        fee=Decimal(args.fee),
        nonce=account.next_nonce,
        expiry_height=registry.height + args.ttl_blocks,
        key_version=account.key_version,
        chain_id=registry.chain_id,
    )
    signature = wallet.key_pair(account.key_version).sign(
        envelope.signing_message(), ctx=envelope.signing_ctx()
    )
    payload = {
        "format": "yuki-signed-tx-v1",
        "chain_id": registry.chain_id,
        "sender": sender.hex(),
        "recipient": args.to,
        "amount": units.format_amount(envelope.amount),
        "fee": units.format_amount(envelope.fee),
        "nonce": envelope.nonce,
        "key_version": envelope.key_version,
        "expiry_height": envelope.expiry_height,
        "envelope": envelope.to_bytes().hex(),
        "signature": signature.to_bytes().hex(),
        "txid": _txid(envelope, signature),
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"signed       {units.format_amount(envelope.amount)} YUKI -> {args.to}")
    print(f"nonce        {envelope.nonce} (state untouched)")
    print(f"txid         {payload['txid'][:32]}...")
    print(f"written      {args.out}")
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    """Online step: apply a previously signed transaction file."""
    from .crypto.hybrid import HybridSignature

    registry = _load_state(Path(args.state))
    data = json.loads(Path(args.tx).read_text(encoding="utf-8"))
    if data.get("format") != "yuki-signed-tx-v1":
        print(f"unsupported transaction format: {data.get('format')!r}", file=sys.stderr)
        return 1
    envelope = TransferEnvelope.from_bytes(bytes.fromhex(data["envelope"]))
    signature = HybridSignature.from_bytes(bytes.fromhex(data["signature"]))
    receipt = registry.transfer(envelope, signature)
    _save_state(registry, Path(args.state))
    _append_history(
        Path(args.state),
        {
            "type": "transfer",
            "sender": envelope.sender.hex(),
            "recipient": envelope.recipient.hex(),
            "amount": units.format_amount(receipt.amount),
            "fee": units.format_amount(receipt.fee),
            "nonce": receipt.nonce,
            "txid": data.get("txid", ""),
            "source": "offline",
        },
    )
    print(f"submitted    {units.format_amount(receipt.amount)} YUKI (+{units.format_amount(receipt.fee)} fee)")
    print(f"nonce        {receipt.nonce}")
    print(f"txid         {data.get('txid', '')[:32]}...")
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    path = _history_path(Path(args.state))
    if getattr(args, "verify", False):
        ok, count, reason = verify_history(path)
        print(f"history chain: {'OK' if ok else 'BROKEN'} ({count} record(s), {reason})")
        return 0 if ok else 1
    if not path.exists():
        print(f"no transaction history at {path}")
        return 0
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[-args.limit :]
    print(f"{'nonce':>6}  {'amount':>14}  {'fee':>10}  counterparty / type")
    for row in rows:
        if row.get("type") == "rotate":
            print(f"{row.get('nonce', 0):>6}  {'-':>14}  {'-':>10}  rotate v{row.get('from_version')}->v{row.get('to_version')}")
            continue
        other = row.get("recipient") if row.get("sender") else "?"
        direction = "out" if row.get("source") else "in"
        print(
            f"{row.get('nonce', 0):>6}  {row.get('amount', '0'):>14}  {row.get('fee', '0'):>10}  "
            f"{direction} {other} ({row.get('type')}, {row.get('source', 'online')})"
        )
    print(f"\n{len(rows)} record(s) from {path}")
    return 0


def cmd_fund(args: argparse.Namespace) -> int:
    """Test-only faucet: the local state file has no chain to earn YUKI from."""
    registry = _load_state(Path(args.state))
    address = parse_address(args.address)
    registry.mint(address, Decimal(args.amount))
    _save_state(registry, Path(args.state))
    print(f"funded       {args.address} with {args.amount} simulated YUKI (no value)")
    return 0


def register(subparsers) -> None:
    wallet = subparsers.add_parser("wallet", help="local wallet: keystore, transfers, recovery")
    wallet_sub = wallet.add_subparsers(dest="wallet_command", required=True)

    def common(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--keystore", required=True)
        parser.add_argument("--state", default="wallet-state.json")
        parser.add_argument("--password", help="unsafe outside tests; omit to be prompted")
        parser.add_argument("--fast-kdf", action="store_true", help="test-profile Argon2id (insecure)")

    create = wallet_sub.add_parser("create", help="create a keystore and register the account")
    common(create)
    create.add_argument("--name", default="default")
    create.add_argument("--force", action="store_true")
    create.set_defaults(func=cmd_create)

    info = wallet_sub.add_parser("info", help="show address, nonce and balance")
    common(info)
    info.set_defaults(func=cmd_info)

    send = wallet_sub.add_parser("send", help="sign and apply a transfer")
    common(send)
    send.add_argument("--to", required=True)
    send.add_argument("--amount", required=True)
    send.add_argument("--fee", default="0")
    send.add_argument("--ttl-blocks", type=int, default=100_000)
    send.set_defaults(func=cmd_send)

    restore = wallet_sub.add_parser("restore", help="rebuild a keystore from a recovery code")
    common(restore)
    restore.add_argument("--code", required=True)
    restore.add_argument("--name", default="default")
    restore.set_defaults(func=cmd_restore)

    export_mnemonic = wallet_sub.add_parser(
        "export-mnemonic", help="print the 24-word mnemonic for a keystore")
    common(export_mnemonic)
    export_mnemonic.set_defaults(func=cmd_export_mnemonic)

    restore_mnemonic = wallet_sub.add_parser(
        "restore-mnemonic", help="rebuild a keystore from a mnemonic file")
    common(restore_mnemonic)
    restore_mnemonic.add_argument("--mnemonic-file", required=True,
                                  help="file containing the 24 words")
    restore_mnemonic.add_argument("--name", default="default")
    restore_mnemonic.add_argument("--force", action="store_true")
    restore_mnemonic.set_defaults(func=cmd_restore_mnemonic)

    rotate = wallet_sub.add_parser("rotate", help="rotate to the next key version, address unchanged")
    common(rotate)
    rotate.add_argument("--activation-delay", type=int, default=0, help="blocks until the new key activates")
    rotate.add_argument("--ttl-blocks", type=int, default=100000)
    rotate.set_defaults(func=cmd_rotate)

    sign = wallet_sub.add_parser("sign", help="create a signed transaction offline")
    common(sign)
    sign.add_argument("--to", required=True)
    sign.add_argument("--amount", required=True)
    sign.add_argument("--fee", default="0")
    sign.add_argument("--ttl-blocks", type=int, default=100000)
    sign.add_argument("--out", required=True)
    sign.set_defaults(func=cmd_sign)

    submit = wallet_sub.add_parser("submit", help="apply a signed transaction file")
    submit.add_argument("--state", default="wallet-state.json")
    submit.add_argument("--tx", required=True)
    submit.set_defaults(func=cmd_submit)

    history = wallet_sub.add_parser("history", help="print the local transaction log")
    history.add_argument("--state", default="wallet-state.json")
    history.add_argument("--limit", type=int, default=0)
    history.add_argument("--verify", action="store_true", help="check the hash chain")
    history.set_defaults(func=cmd_history)

    fund = wallet_sub.add_parser("fund", help="test faucet for the local state file")
    fund.add_argument("--state", default="wallet-state.json")
    fund.add_argument("--address", required=True)
    fund.add_argument("--amount", required=True)
    fund.set_defaults(func=cmd_fund)
