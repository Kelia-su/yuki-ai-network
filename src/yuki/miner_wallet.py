"""Miner wallet creation CLI.

Creates an Argon2id-encrypted ``.yukibak`` backup file for use with
``yuki-miner``.  This module is exposed as the ``yuki-wallet`` console script
so miners can create their wallet after a plain ``pip install`` without needing
a local clone of the repository.

Usage::

    yuki-wallet --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
    yuki-wallet --out wallet.yukibak --account mynode --network yuki-testnet
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path


def main(argv=None) -> int:
    """Entry point for the ``yuki-wallet`` console script."""
    parser = argparse.ArgumentParser(
        prog="yuki-wallet",
        description="Create an Argon2id-encrypted Yuki miner wallet (.yukibak).",
    )
    parser.add_argument(
        "--out", required=True, type=Path,
        help="Output path for the .yukibak file",
    )
    parser.add_argument(
        "--account", default="miner",
        help="Account label embedded in the wallet (default: miner)",
    )
    parser.add_argument(
        "--network", default="yuki-testnet",
        choices=("yuki-testnet", "yuki-devnet"),
        help="Network identifier (default: yuki-testnet)",
    )
    parser.add_argument(
        "--password-env", default=None,
        help="Name of an environment variable that holds the wallet password",
    )
    args = parser.parse_args(argv)

    out: Path = args.out
    if out.exists():
        print(f"error: {out} already exists; remove it first", file=sys.stderr)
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
        password = getpass("Wallet password: ")
        confirm = getpass("Confirm password: ")
        if password != confirm:
            print("error: passwords do not match", file=sys.stderr)
            return 1

    if not password:
        print("error: password must not be empty", file=sys.stderr)
        return 1

    from .crypto.wallet import Wallet
    from .crypto.backup import encrypt_backup
    from .crypto.address import address_commitment, format_address

    wallet = Wallet.generate(account=args.account, network=args.network)
    blob = encrypt_backup(
        wallet.export_master_seed(),
        password,
        network=args.network,
        account=args.account,
    )

    out.parent.mkdir(parents=True, exist_ok=True)

    # On POSIX: create with mode 0o600 atomically (O_CREAT|O_EXCL) so the
    # file is never world-readable even for a moment.  On Windows os.open()
    # does not enforce POSIX permissions; fall back to write + chmod.
    try:
        if platform.system() != "Windows":
            fd = os.open(str(out), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(fd, blob)
            finally:
                os.close(fd)
        else:
            out.write_bytes(blob)
            try:
                os.chmod(out, 0o600)
            except OSError:
                pass
    except FileExistsError:
        print(f"error: {out} already exists; remove it first", file=sys.stderr)
        return 1

    addr_hex = format_address(
        address_commitment(wallet.key_pair(1).public_key, network=args.network)
    )
    print(f"Wallet created: {out}")
    print(f"Account label:  {args.account}")
    print(f"Network:        {args.network}")
    print(f"Address (hex):  {addr_hex}")
    print("Keep your wallet file and password safe — there is no recovery.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
