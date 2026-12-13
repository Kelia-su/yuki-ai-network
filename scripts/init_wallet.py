#!/usr/bin/env python3
"""Yuki tYuki Testnet — wallet creation helper.

Creates an Argon2id-encrypted wallet backup file and prints the account address.

Usage:
    python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
    python scripts/init_wallet.py --out wallet.yukibak --account mynode --network yuki-testnet
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yuki.crypto.wallet import Wallet
from yuki.crypto.backup import encrypt_backup


def main(argv=None):
    parser = argparse.ArgumentParser(description="Create an encrypted Yuki wallet backup.")
    parser.add_argument("--out", required=True, type=Path, help="Output .yukibak file path")
    parser.add_argument("--account", default="miner", help="Account label (default: miner)")
    parser.add_argument("--network", default="yuki-testnet",
                        choices=("yuki-testnet", "yuki-devnet"),
                        help="Network identifier (default: yuki-testnet)")
    parser.add_argument("--password-env", default=None,
                        help="Environment variable holding the wallet password")
    args = parser.parse_args(argv)

    out = args.out
    if out.exists():
        print(f"error: {out} already exists; remove it first", file=sys.stderr)
        return 1

    if args.password_env:
        password = os.environ.get(args.password_env, "")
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

    wallet = Wallet.generate(account=args.account, network=args.network)
    blob = encrypt_backup(
        wallet.export_master_seed(),
        password,
        network=args.network,
        account=args.account,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    # On POSIX, create with mode 0o600 atomically (O_CREAT|O_EXCL) to avoid a
    # window between write_bytes() and os.chmod() where the file is world-readable.
    # On Windows os.open() does not enforce POSIX permissions, so fall back to the
    # simple write + chmod approach.
    try:
        import platform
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

    from yuki.crypto.address import address_commitment, format_address
    addr_hex = format_address(address_commitment(wallet.key_pair(1).public_key, network=args.network))

    print(f"Wallet created: {out}")
    print(f"Account label:  {args.account}")
    print(f"Network:        {args.network}")
    print(f"Address (hex):  {addr_hex}")
    print("Keep your wallet file and password safe — there is no recovery.")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
