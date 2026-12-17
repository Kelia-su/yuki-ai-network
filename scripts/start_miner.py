#!/usr/bin/env python3
"""Yuki tYuki Testnet — miner entry point.

Convenience launcher: sets up the Python path and delegates to
yuki.miner.main() with all command-line arguments passed through.

Usage:
    python scripts/start_miner.py --url http://COORDINATOR:PORT \\
        --wallet wallet.yukibak --password-env YUKI_WALLET_PASSWORD \\
        --workdir ./work --allow-lan --lan-token-file lan_token.txt
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# UTF-8 output: set PYTHONUTF8=1 (Windows) or use python -X utf8 to avoid
# GBK encoding errors in log output on Chinese-locale Windows systems.
os.environ.setdefault("PYTHONUTF8", "1")

# Add src/ to path so the package is importable without installation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yuki.miner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main() or 0)
