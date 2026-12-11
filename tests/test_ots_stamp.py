from __future__ import annotations

import hashlib

import pytest

pytest.importorskip("opentimestamps")

from opentimestamps.core.serialize import BytesDeserializationContext
from opentimestamps.core.notary import PendingAttestation
from opentimestamps.core.timestamp import Timestamp

from scripts.ots_stamp import build_pending, serialize


class FakeCalendar:
    def __init__(self, url):
        self.url = url

    def submit(self, digest, timeout=None):
        timestamp = Timestamp(digest)
        timestamp.attestations.add(
            PendingAttestation("https://calendar.invalid"))
        return timestamp


def test_pending_proof_round_trips_and_binds_digest():
    digest = hashlib.sha256(b"yuki release").digest()
    timestamp, accepted = build_pending(
        digest, ["https://calendar.invalid"], calendar_factory=FakeCalendar)
    assert accepted == ["https://calendar.invalid"]
    proof = serialize(timestamp)
    parsed = Timestamp.deserialize(
        BytesDeserializationContext(proof), digest)
    assert parsed.msg == digest


def test_no_accepted_calendar_is_an_error():
    digest = hashlib.sha256(b"yuki release").digest()
    with pytest.raises(RuntimeError, match="no calendar"):
        build_pending(digest, [], calendar_factory=FakeCalendar)
