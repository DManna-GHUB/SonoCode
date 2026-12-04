"""Error-handling scenarios (section 17): no frame, bad header, FEC
failure, CRC failure. Each must be reported distinctly and must never
present corrupted/unverified data as valid."""

import numpy as np
import pytest

from common import constants, protocol
from receiver.fsk_demodulator import ReceiverConfig
from receiver.receiver import decode_recording
from transmitter import framing, fsk_modulator


def _config() -> ReceiverConfig:
    return ReceiverConfig(
        sample_rate=constants.SAMPLE_RATE,
        symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0,
        carriers_hz=constants.CARRIERS_HZ,
    )


def _build_waveform(payload: bytes, interleaving_enabled: bool = True, corrupt_bits: dict | None = None) -> np.ndarray:
    """Build a raw (no-music) frame waveform, optionally flipping specific
    bit positions in the full transmit bit string before modulation
    (simulating channel corruption of those exact bits)."""
    built = framing.build_frame(payload, interleaving_enabled=interleaving_enabled)
    bits = list(built.bits)
    for pos in (corrupt_bits or {}):
        bits[pos] = "1" if bits[pos] == "0" else "0"
    bits = "".join(bits)
    waveform, _infos = fsk_modulator.modulate_bits(bits, fsk_amplitude=0.25)
    return waveform


def test_no_frame_detected_on_silence():
    """No FSK content at all -> 'No valid frame detected.'"""
    mono = np.zeros(constants.SAMPLE_RATE * 3, dtype=np.float64)  # 3s of silence
    outcome = decode_recording(mono, _config(), None, 3.0)
    assert outcome.frame_found is False


def test_no_frame_detected_on_random_noise():
    rng = np.random.default_rng(42)
    mono = rng.uniform(-0.1, 0.1, size=constants.SAMPLE_RATE * 3)
    outcome = decode_recording(mono, _config(), None, 3.0)
    assert outcome.frame_found is False


def test_bad_header_detected():
    """Heavily corrupting the HEADER_BLOCK region must result in
    header_valid=False ('Header: FAIL' / 'Frame invalid'), never a
    fabricated payload_length/decoded message."""
    payload = b"test payload"
    header_start_bit = len(protocol.SYNC_WORD_BITS)
    header_len = protocol.header_block_bits()
    # Flip every 3rd bit across the whole header block - enough to defeat
    # both the interleaver's block-alignment assumptions and FEC's
    # single-bit-per-block correction capacity.
    corrupt_positions = {header_start_bit + i for i in range(0, header_len, 3)}
    waveform = _build_waveform(payload, corrupt_bits=corrupt_positions)

    outcome = decode_recording(waveform, _config(), None, 3.0)
    assert outcome.frame_found  # SYNC_WORD itself is untouched, so it's still found
    assert outcome.header_valid is False
    assert outcome.payload_length is None  # never fabricated past a bad header


def test_fec_failure_on_truncated_payload():
    """If the recording is cut short partway through the payload block
    (e.g. a truncated acoustic recording), the receiver must report FEC
    failure rather than crash or fabricate a message."""
    payload = b"a payload long enough to span multiple FEC/interleaver blocks for this test"
    built = framing.build_frame(payload)
    waveform, _infos = fsk_modulator.modulate_bits(built.bits, fsk_amplitude=0.25)

    header_start_sample = len(protocol.SYNC_WORD_BITS) // 2 * constants.SAMPLES_PER_SYMBOL
    header_symbols = protocol.header_block_bits() // 2
    # Cut off partway through the payload block (a few symbols in).
    cut_sample = header_start_sample + (header_symbols + 3) * constants.SAMPLES_PER_SYMBOL
    truncated = waveform[:cut_sample]

    outcome = decode_recording(truncated, _config(), None, 3.0)
    assert outcome.frame_found
    assert outcome.header_valid is True
    assert outcome.fec_status == "FAIL"
    assert outcome.crc_status is None  # never reached/reported


def test_crc_failure_reported_message_not_trusted():
    """A 2-bit error within a single (non-interleaved) FEC block survives
    FEC decoding (Hamming(7,4) cannot detect/correct 2-bit errors - it
    mis-corrects silently) but MUST be caught by the payload CRC32, and
    the (wrong) payload must never be presented as valid text."""
    payload = b"CRC failure test payload"
    header_start_bit = len(protocol.SYNC_WORD_BITS)
    header_len = protocol.header_block_bits()
    payload_start_bit = header_start_bit + header_len
    # interleaving disabled -> payload bits are the raw FEC codeword
    # stream directly, so flipping 2 bits within positions [0,7) corrupts
    # exactly one Hamming(7,4) block by 2 bits.
    corrupt_positions = {payload_start_bit + 0, payload_start_bit + 1}
    waveform = _build_waveform(payload, interleaving_enabled=False, corrupt_bits=corrupt_positions)

    outcome = decode_recording(waveform, _config(), None, 3.0)
    assert outcome.frame_found
    assert outcome.header_valid is True
    assert outcome.fec_status == "PASS"  # Hamming(7,4) "corrected" (silently, incorrectly) - no exception
    assert outcome.crc_status == "FAIL"  # but CRC32 catches the resulting wrong payload
    assert outcome.decoded_text is None
    assert outcome.decoded_bytes is None


def test_valid_frame_still_decodes_correctly_as_control():
    """Control case: an UNCORRUPTED frame must still decode cleanly (i.e.
    the corruption tests above are actually testing corruption, not a
    broken pipeline)."""
    payload = b"control case, no corruption"
    waveform = _build_waveform(payload)
    outcome = decode_recording(waveform, _config(), None, 3.0)
    assert outcome.frame_found
    assert outcome.header_valid
    assert outcome.fec_status == "PASS"
    assert outcome.crc_status == "PASS"
    assert outcome.decoded_bytes == payload
