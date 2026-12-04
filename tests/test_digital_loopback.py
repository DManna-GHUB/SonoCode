"""Section 18 requirement: a complete SOFTWARE-ONLY digital loopback.

    text -> UTF-8 -> frame -> CRC -> FEC -> interleave -> 4-FSK
         -> demodulator -> deinterleave -> FEC -> frame -> CRC -> UTF-8
         -> original text

asserting original == recovered, with NO music/acoustic channel involved
(pure physical-layer digital signal, i.e. the FSK-only waveform)."""

import pytest

from common import constants, protocol
from receiver.fsk_demodulator import (
    ReceiverConfig,
    build_symbol_results,
    carrier_bits_map,
    compute_raw_power_table,
)
from receiver import deinterleaver, fec_decoder
from transmitter import framing, fsk_modulator


def _digital_loopback(text: str, interleaving_enabled: bool = True) -> str:
    payload = text.encode("utf-8")
    built = framing.build_frame(payload, interleaving_enabled=interleaving_enabled)

    waveform, _infos = fsk_modulator.modulate_bits(built.bits, fsk_amplitude=0.25)

    config = ReceiverConfig(
        sample_rate=constants.SAMPLE_RATE,
        symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0,
        carriers_hz=constants.CARRIERS_HZ,
    )
    entries, _matrix = compute_raw_power_table(waveform, config)
    carriers_bits = carrier_bits_map(config.carriers_hz)
    results = build_symbol_results(entries, carriers_bits, None, ambiguous_threshold_db=3.0)
    demodulated_bits = "".join(r.detected_bits for r in results)

    assert demodulated_bits == built.bits, "Noiseless digital demodulation must exactly recover the modulated bits."

    body = demodulated_bits[len(protocol.SYNC_WORD_BITS):]
    header_bits_len = protocol.header_block_bits()
    header_encoded = deinterleaver.deinterleave(body[:header_bits_len], protocol.header_encoded_bits(), protocol.DEFAULT_INTERLEAVER_DEPTH)
    header_decode = fec_decoder.decode(header_encoded)
    header_info = protocol.parse_header(fec_decoder.bits_to_bytes(header_decode.data_bits))
    assert header_info.crc_ok

    payload_bits_len = protocol.payload_block_bits(header_info.payload_length, header_info.interleaving_enabled)
    payload_interleaved = body[header_bits_len : header_bits_len + payload_bits_len]
    if header_info.interleaving_enabled:
        payload_encoded = deinterleaver.deinterleave(
            payload_interleaved, protocol.payload_encoded_bits(header_info.payload_length), protocol.DEFAULT_INTERLEAVER_DEPTH
        )
    else:
        payload_encoded = payload_interleaved
    payload_decode = fec_decoder.decode(payload_encoded)
    payload_with_crc = fec_decoder.bits_to_bytes(payload_decode.data_bits)
    crc_result = protocol.verify_payload_crc(payload_with_crc)
    assert crc_result.crc_ok

    return crc_result.payload.decode("utf-8")


@pytest.mark.parametrize("text", [
    "Hello from my Audio Encryptor!",
    "",
    "Unicode: नमस्ते বাংলা 日本語 🚀",
    "A" * 200,
])
@pytest.mark.parametrize("interleaving_enabled", [True, False])
def test_complete_software_only_digital_loopback(text, interleaving_enabled):
    recovered = _digital_loopback(text, interleaving_enabled)
    assert recovered == text, f"original != recovered for text={text!r} (interleaving={interleaving_enabled})"
