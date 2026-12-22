"""Miner wallet creation and offline backup verification CLI.

Creates an Argon2id-encrypted ``.yukibak`` backup file for use with
``yuki-miner``.  This module is exposed as the ``yuki-wallet`` console script
so miners can create their wallet after a plain ``pip install`` without needing
a local clone of the repository.

Usage::

    yuki-wallet --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
    yuki-wallet --out wallet.yukibak --account mynode --network yuki-testnet
    yuki-wallet --verify wallet.yukibak
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _private_opener(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def main(argv=None) -> int:
    """Entry point for the ``yuki-wallet`` console script."""
    parser = argparse.ArgumentParser(
        prog="yuki-wallet",
        description="Create or verify an encrypted Yuki miner wallet (.yukibak) offline.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--out", type=Path,
        help="Output path for the .yukibak file",
    )
    mode.add_argument(
        "--verify", type=Path, metavar="BACKUP",
        help="Unlock an existing backup and display its address without modifying it",
    )
    parser.add_argument(
        "--account",
        help="Account label embedded in the wallet (default: miner)",
    )
    parser.add_argument(
        "--network",
        choices=("yuki-testnet", "yuki-devnet"),
        help="Network identifier (default: yuki-testnet)",
    )
    parser.add_argument(
        "--password-env", default=None,
        help="Name of an environment variable that holds the wallet password",
    )
    args = parser.parse_args(argv)

    if args.verify is not None and (args.account is not None or args.network is not None):
        parser.error("--account and --network are only valid with --out")
    if args.out is not None and args.out.exists():
        print(f"error: {args.out} already exists; choose a different --out path", file=sys.stderr)
        return 1

    # Read password from environment or interactive prompt.
    if args.password_env:
        password = os.environ.get(args.password_env, "")
        if not password:
            print(
                f"error: environment variable {args.password_env!r} is not set "
                "or is empty",
                file=sys.stderr,
            )
            return 1
    else:
        from getpass import getpass
        try:
            password = getpass("Wallet password: ")
            if args.out is not None and password != getpass("Confirm password: "):
                print("error: passwords do not match", file=sys.stderr)
                return 1
        except EOFError:
            print("error: password entry cancelled", file=sys.stderr)
            return 1

    if not password:
        print("error: password must not be empty", file=sys.stderr)
        return 1

    from .crypto.address import format_address

    if args.verify is not None:
        from .miner import load_wallet

        try:
            wallet = load_wallet(args.verify, password, key_version=1)
            addr_hex = format_address(wallet.address(1))
        except (ValueError, TypeError, AttributeError, OverflowError):
            print(f"error: cannot verify {args.verify}; check the file and password", file=sys.stderr)
            return 1
        print(f"Backup verified: {args.verify}")
    else:
        from .crypto.wallet import Wallet

        account = args.account if args.account is not None else "miner"
        wallet = Wallet.generate(account=account, network=args.network or "yuki-testnet")
        addr_hex = format_address(wallet.address(1))
        if not _save_wallet(args.out, wallet, password):
            return 1
        print(f"Wallet created: {args.out}")

    print(f"Account label:  {wallet.account}")
    print(f"Network:        {wallet.network}")
    print(f"Address:        {addr_hex}")
    if args.out is not None:
        print("Keep your wallet file and password safe — there is no recovery.")
    return 0


def _save_wallet(out: Path, wallet, password: str) -> bool:
    from .crypto.backup import encrypt_backup

    blob = encrypt_backup(
        wallet.export_master_seed(),
        password,
        network=wallet.network,
        account=wallet.account,
    )

    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "xb", opener=_private_opener) as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        print(f"error: {out} already exists; choose a different --out path", file=sys.stderr)
        return False
    except OSError as exc:
        print(f"error: cannot save {out}: {exc.strerror}; the backup may be incomplete",
              file=sys.stderr)
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
