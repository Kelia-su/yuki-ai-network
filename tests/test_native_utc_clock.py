from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from yuki.crypto.hybrid import HybridKeyPair
from yuki.native_node import NativeNode, NativeNodeError


def _node(tmp_path, genesis_utc=None):
    return NativeNode(
        tmp_path / "utc.db", network="yuki-testnet",
        producer_key=HybridKeyPair.generate(), genesis_utc=genesis_utc)


def test_utc_clock_advances_by_whole_days_and_never_rewinds(tmp_path):
    genesis = datetime(2026, 12, 1, tzinfo=timezone.utc)
    node = _node(tmp_path, genesis)
    try:
        later = node.sync_clock_to_utc(genesis + timedelta(days=2, hours=5))
        assert later["day"] == 2
        assert later["clock_mode"] == "utc-clock"
        earlier = node.sync_clock_to_utc(genesis + timedelta(days=1))
        assert earlier["day"] == 2
        later = node.sync_clock_to_utc(genesis + timedelta(days=3, hours=1))
        assert later["day"] == 3
    finally:
        node.store.close()


def test_utc_clock_requires_aware_time_and_genesis(tmp_path):
    node = _node(tmp_path)
    try:
        with pytest.raises(NativeNodeError, match="genesis_utc"):
            node.sync_clock_to_utc()
    finally:
        node.store.close()
    aware = _node(tmp_path / "aware", datetime(2026, 1, 1, tzinfo=timezone.utc))
    try:
        with pytest.raises(NativeNodeError, match="timezone-aware"):
            aware.sync_clock_to_utc(datetime(2026, 1, 2))
    finally:
        aware.store.close()
