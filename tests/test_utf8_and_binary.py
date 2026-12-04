"""Test category 1 (UTF-8 round trip), 2 (Unicode), 19 (arbitrary binary
payload) - at the framing/protocol level (no audio involved)."""

import pytest

from common import protocol
from transmitter import fec, framing, interleaver


def _decode_frame_bits(bits: str):
    """Mirror of receiver/receiver.py's decode pipeline, but operating
    directly on a bit string (no demodulation) - used to unit-test framing
    in isolation from the physical layer."""
    header_bits_len = protocol.header_block_bits()
    header_interleaved = bits[:header_bits_len]
    header_encoded = interleaver.deinterleave(header_interleaved, protocol.header_encoded_bits(), protocol.DEFAULT_INTERLEAVER_DEPTH)
    header_decode = fec.decode(header_encoded)
    header_bytes = fec.bits_to_bytes(header_decode.data_bits)
    header_info = protocol.parse_header(header_bytes)
    assert header_info.crc_ok

    payload_start = header_bits_len
    payload_bits_len = protocol.payload_block_bits(header_info.payload_length, header_info.interleaving_enabled)
    payload_interleaved = bits[payload_start : payload_start + payload_bits_len]
    if header_info.interleaving_enabled:
        payload_encoded = interleaver.deinterleave(
            payload_interleaved, protocol.payload_encoded_bits(header_info.payload_length), protocol.DEFAULT_INTERLEAVER_DEPTH
        )
    else:
        payload_encoded = payload_interleaved
    payload_decode = fec.decode(payload_encoded)
    payload_with_crc = fec.bits_to_bytes(payload_decode.data_bits)
    crc_result = protocol.verify_payload_crc(payload_with_crc)
    assert crc_result.crc_ok
    return crc_result.payload


@pytest.mark.parametrize("text", [
    "Hello from my Audio Encryptor!",
    "",
    "a",
    "The quick brown fox jumps over the lazy dog.",
])
def test_utf8_round_trip(text):
    """Category 1: text -> UTF-8 bytes -> frame -> ... -> bytes -> text."""
    payload = text.encode("utf-8")
    built = framing.build_frame(payload)
    # frame body without the SYNC_WORD prefix (build_frame prepends it; the
    # decode helper above starts right at HEADER_BLOCK).
    body_bits = built.bits[len(protocol.SYNC_WORD_BITS):]
    recovered = _decode_frame_bits(body_bits)
    assert recovered == payload
    assert recovered.decode("utf-8") == text


@pytest.mark.parametrize("text", [
    "नमस्ते",  # Hindi
    "বাংলা",  # Bengali
    "日本語",  # Japanese
    "🚀🎉😀",  # emoji (surrogate-pair-requiring in UTF-16, fine in UTF-8)
    "Héllo Wörld Ñ",  # Latin-1 supplement
    "Hello नमस्ते বাংলা 日本語 🚀",
])
def test_unicode_round_trip(text):
    """Category 2: Unicode text (multi-byte-per-character) survives the
    full frame round trip exactly, and byte count != character count."""
    payload = text.encode("utf-8")
    assert len(payload) >= len(text)  # multi-byte encoding, never fewer bytes than characters
    built = framing.build_frame(payload)
    body_bits = built.bits[len(protocol.SYNC_WORD_BITS):]
    recovered = _decode_frame_bits(body_bits)
    assert recovered.decode("utf-8") == text


@pytest.mark.parametrize("payload", [
    b"",
    b"\x00\x01\x02\x03\xff\xfe\xfd",
    bytes(range(256)),
    bytes([0xFF] * 100),
    os_urandom := __import__("os").urandom(500),
])
def test_arbitrary_binary_payload(payload):
    """Category 19: the frame protocol is binary-safe - it must round-trip
    ANY byte sequence, not just valid UTF-8 text."""
    built = framing.build_frame(payload)
    body_bits = built.bits[len(protocol.SYNC_WORD_BITS):]
    recovered = _decode_frame_bits(body_bits)
    assert recovered == payload


def test_frame_rejects_payload_exceeding_max_length():
    with pytest.raises(ValueError):
        framing.build_frame(b"x" * (protocol.MAX_PAYLOAD_LENGTH + 1))
