from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("opentimestamps")

from scripts.verify_anchor import inspect

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release" / "yuki-genesis-0.1-research"


def test_existing_release_anchor_is_not_a_bitcoin_attestation():
    result = inspect(RELEASE / "release.sha256", RELEASE / "release.sha256.ots")
    assert result["digest_matches"] is True
    assert result["file_sha256"] == (
        "0e31e66d9d172eff9756e59147fa066ccbfc2d5f112b1a8301a3cd07d2796a01")
    # The file in the tree is a non-standard/custom proof blob: the parser sees
    # an unknown attestation, not a BitcoinBlockHeaderAttestation.
    assert result["bitcoin_heights"] == []
    assert result["unknown_attestations"] >= 1
