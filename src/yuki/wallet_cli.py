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

    rotate = wallet_sub.add_parser("rotate", help="rotate to the next key version, address unchanged")
    common(rotate)
    rotate.add_argument("--activation-delay", type=int, default=0, help="blocks until the new key activates")
    rotate.add_argument("--ttl-blocks", type=int, default=100000)
    rotate.set_defaults(func=cmd_rotate)

    fund = wallet_sub.add_parser("fund", help="test faucet for the local state file")
    fund.add_argument("--state", default="wallet-state.json")
    fund.add_argument("--address", required=True)
    fund.add_argument("--amount", required=True)
    fund.set_defaults(func=cmd_fund)
