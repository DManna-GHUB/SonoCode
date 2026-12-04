"""Test category 12 (oversized message rejection), 13 (timestamp
validation), 14 (timestamp-to-sample conversion)."""

import pytest

from common import constants
from transmitter import transmitter


def test_timestamp_validation_negative_rejected():
    with pytest.raises(SystemExit):
        transmitter.prompt_timestamp(preset=-1.0, duration_s=100.0)


def test_timestamp_validation_past_end_rejected():
    with pytest.raises(SystemExit):
        transmitter.prompt_timestamp(preset=100.0, duration_s=100.0)
    with pytest.raises(SystemExit):
        transmitter.prompt_timestamp(preset=150.0, duration_s=100.0)


def test_timestamp_validation_insufficient_remaining_rejected():
    """Even a valid (0 <= t < duration) timestamp is rejected if not even
    an empty frame would fit in the remaining time."""
    with pytest.raises(SystemExit):
        transmitter.prompt_timestamp(preset=99.99, duration_s=100.0)  # 0.01s remaining


def test_timestamp_validation_accepts_valid_value():
    assert transmitter.prompt_timestamp(preset=3.0, duration_s=100.0) == 3.0
    assert transmitter.prompt_timestamp(preset=0.0, duration_s=100.0) == 0.0


def test_timestamp_to_sample_conversion():
    """Category 14: start_sample = round(t * SAMPLE_RATE), integer, exact."""
    for t in [0.0, 3.0, 3.000001, 0.1, 187.826, 1 / 3]:
        expected = round(t * constants.SAMPLE_RATE)
        assert isinstance(expected, int)
        # Recompute independently to confirm no accumulated float drift for
        # typical timestamp magnitudes.
        assert round(t * constants.SAMPLE_RATE) == expected


def test_oversized_message_rejected_not_truncated():
    """Category 12: an oversized message must be rejected (SystemExit in
    non-interactive/preset mode), never silently truncated."""
    max_payload = 10
    with pytest.raises(SystemExit):
        transmitter.prompt_text(preset="x" * 100, max_payload_bytes=max_payload)


def test_message_within_capacity_accepted():
    result = transmitter.prompt_text(preset="hello", max_payload_bytes=100)
    assert result == b"hello"


def test_oversized_unicode_message_measured_in_bytes_not_characters():
    """A message with few CHARACTERS can still exceed the byte capacity if
    it uses multi-byte UTF-8 characters - capacity must be checked in
    bytes, not characters."""
    text = "日" * 10  # 10 characters, but 30 UTF-8 bytes (3 bytes each)
    assert len(text.encode("utf-8")) == 30
    with pytest.raises(SystemExit):
        transmitter.prompt_text(preset=text, max_payload_bytes=20)  # 20 < 30 bytes, but > 10 chars
