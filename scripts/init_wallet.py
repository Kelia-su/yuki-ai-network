#!/usr/bin/env python3
"""Yuki tYuki Testnet — wallet creation helper.

Thin wrapper around ``yuki.miner_wallet``.  The canonical implementation
lives in the package so it is available after ``pip install``; this script
remains for operator runbooks that call it from a repository checkout.

Usage:
    python scripts/init_wallet.py --out wallet.yukibak --password-env YUKI_WALLET_PASSWORD
    python scripts/init_wallet.py --out wallet.yukibak --account mynode --network yuki-testnet
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yuki.miner_wallet import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main() or 0)
