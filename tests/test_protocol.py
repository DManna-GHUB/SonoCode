"""Test category 3 (frame serialization) and 11 (payload-capacity
calculation)."""

import pytest

from common import constants, protocol


def test_header_build_parse_round_trip():
    for payload_length in [0, 1, 42, 255, 65535]:
        for interleaving in [True, False]:
            header = protocol.build_header(payload_length, interleaving)
            assert len(header) == protocol.HEADER_TOTAL_SIZE
            info = protocol.parse_header(header)
            assert info.crc_ok
            assert info.payload_length == payload_length
            assert info.interleaving_enabled is interleaving
            assert info.version == protocol.PROTOCOL_VERSION


def test_header_rejects_out_of_range_payload_length():
    with pytest.raises(ValueError):
        protocol.build_header(protocol.MAX_PAYLOAD_LENGTH + 1, True)
    with pytest.raises(ValueError):
        protocol.build_header(-1, True)


def test_header_crc_detects_corruption():
    header = protocol.build_header(10, True)
    corrupted = bytearray(header)
    corrupted[0] ^= 0x01  # flip a bit in VERSION
    info = protocol.parse_header(bytes(corrupted))
    assert info.crc_ok is False


def test_payload_crc_round_trip_and_corruption_detection():
    payload = b"arbitrary payload bytes \x00\x01\xff"
    with_crc = protocol.append_payload_crc(payload)
    assert len(with_crc) == len(payload) + protocol.PAYLOAD_CRC_SIZE
    result = protocol.verify_payload_crc(with_crc)
    assert result.crc_ok
    assert result.payload == payload

    corrupted = bytearray(with_crc)
    corrupted[0] ^= 0xFF
    bad_result = protocol.verify_payload_crc(bytes(corrupted))
    assert bad_result.crc_ok is False


def test_sync_word_structure():
    assert len(protocol.SYNC_WORD_BITS) == protocol.SYNC_WORD_SYMBOL_COUNT * constants.BITS_PER_SYMBOL
    assert protocol.SYNC_WORD_SYMBOL_COUNT == protocol.PREAMBLE_SYMBOL_COUNT + protocol.SYNC_SYMBOL_COUNT
    assert all(c in "01" for c in protocol.SYNC_WORD_BITS)


def test_frame_symbol_count_monotonic_in_payload_length():
    prev = protocol.frame_symbol_count(0)
    for n in range(1, 200):
        current = protocol.frame_symbol_count(n)
        assert current >= prev
        prev = current


@pytest.mark.parametrize("interleaving_enabled", [True, False])
def test_max_payload_bytes_fits_exactly(interleaving_enabled):
    """Category 11: the computed max_payload_bytes for a given duration
    must be the largest value whose frame actually fits, verified against
    the same frame_symbol_count formula (not a separate/duplicated one)."""
    for available_s in [10.6, 15.0, 30.0, 60.0, 120.0, 211.382]:
        n = protocol.max_payload_bytes(available_s, interleaving_enabled)
        available_symbols = protocol.available_symbols_for_duration(available_s)
        assert protocol.frame_symbol_count(n, interleaving_enabled) <= available_symbols
        if n < protocol.MAX_PAYLOAD_LENGTH:
            assert protocol.frame_symbol_count(n + 1, interleaving_enabled) > available_symbols


def test_max_payload_bytes_zero_when_insufficient_duration():
    assert protocol.max_payload_bytes(0.0) == 0
    assert protocol.max_payload_bytes(0.5) == 0


def test_max_payload_bytes_never_exceeds_protocol_max():
    n = protocol.max_payload_bytes(1_000_000.0)  # absurdly long duration
    assert n == protocol.MAX_PAYLOAD_LENGTH


def test_available_symbols_for_duration_floors():
    assert protocol.available_symbols_for_duration(0.0) == 0
    assert protocol.available_symbols_for_duration(0.099) == 0
    assert protocol.available_symbols_for_duration(0.1) == 1
    assert protocol.available_symbols_for_duration(0.25) == 2
    assert protocol.available_symbols_for_duration(1.0) == 10
