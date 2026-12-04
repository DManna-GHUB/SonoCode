"""Section 20 (acoustic regression): verify the existing, validated
physical layer still works exactly as before (R1/R2/R3 = 12/12 symbols),
using REAL acoustic recordings - not re-asserting the claim, actually
re-measuring it against the current code.

Also verifies the NEW protocol-aware receiver.py does NOT produce a false
positive on these old-format recordings (they contain the legacy 12-symbol
--known-sequence test tone, not a real PREAMBLE+SYNC+HEADER+PAYLOAD
frame, so 'No valid frame detected' is the CORRECT, expected result - not
a regression).
"""

import pytest

from common import constants
from receiver.fsk_demodulator import (
    DEFAULT_KNOWN_SEQUENCE,
    ReceiverConfig,
    attach_expected_sequence,
    build_symbol_results,
    carrier_bits_map,
    compute_raw_power_table,
    load_wav,
    parse_symbol_sequence,
    select_channel,
    synchronize,
    validate_recording,
)
from receiver.receiver import decode_recording

_SYNC_KWARGS = dict(
    band_low_hz=17_500.0, band_high_hz=20_000.0, block_ms=5.0, threshold_db=6.0,
    min_active_ms=300.0, search_margin_symbols=0.5, score_window_symbols=20,
    sync_confidence_threshold_db=6.0,
)


def _known_sequence_accuracy(path: str, equalize: bool):
    config = ReceiverConfig(sample_rate=constants.SAMPLE_RATE, symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0, carriers_hz=constants.CARRIERS_HZ)
    data, sr = load_wav(path)
    validate_recording(data, sr, config.sample_rate, config.samples_per_symbol)
    mono, _note = select_channel(data, "average")

    sync = synchronize(mono, config, **_SYNC_KWARGS)
    expected_symbols = parse_symbol_sequence(DEFAULT_KNOWN_SEQUENCE)
    decode_span = len(expected_symbols) * config.samples_per_symbol
    decode_mono = mono[sync.detected_start_sample : sync.detected_start_sample + decode_span]

    entries, _matrix = compute_raw_power_table(decode_mono, config)
    carriers_bits = carrier_bits_map(config.carriers_hz)

    correction_factor = None
    if equalize:
        from receiver.fsk_demodulator import compute_equalization_corrections, load_calibration, normalize_calibration
        calibration_db = load_calibration(None)
        relative_db = normalize_calibration(calibration_db)
        _correction_db, correction_factor, _clamped = compute_equalization_corrections(relative_db, 15.0)

    results = build_symbol_results(entries, carriers_bits, correction_factor, ambiguous_threshold_db=3.0)
    results = attach_expected_sequence(results, expected_symbols, carriers_bits)
    correct = sum(1 for r in results if r.passed)
    return correct, len(expected_symbols)


@pytest.mark.parametrize("recording_name", ["test_r1.wav", "test_r2.wav", "test_r3.wav"])
@pytest.mark.parametrize("equalize", [False, True])
def test_known_recording_symbol_accuracy_unchanged(acoustic_recordings, recording_name, equalize):
    if recording_name not in acoustic_recordings:
        pytest.skip(f"{recording_name} not present.")
    correct, total = _known_sequence_accuracy(acoustic_recordings[recording_name], equalize)
    assert correct == total, (
        f"{recording_name} (equalize={equalize}): physical-layer symbol accuracy regressed to "
        f"{correct}/{total} (expected {total}/{total}, matching the pre-existing validated baseline)."
    )


@pytest.mark.parametrize("recording_name", ["test_r1.wav", "test_r2.wav", "test_r3.wav"])
def test_new_receiver_does_not_false_positive_on_legacy_recordings(acoustic_recordings, recording_name):
    """The old R1/R2/R3 recordings contain the legacy known-sequence test
    tone, not a real frame - the new automatic receiver must correctly
    report no frame, not a spurious/garbage decode."""
    if recording_name not in acoustic_recordings:
        pytest.skip(f"{recording_name} not present.")
    config = ReceiverConfig(sample_rate=constants.SAMPLE_RATE, symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0, carriers_hz=constants.CARRIERS_HZ)
    data, sr = load_wav(acoustic_recordings[recording_name])
    validate_recording(data, sr, config.sample_rate, config.samples_per_symbol)
    mono, _note = select_channel(data, "average")
    outcome = decode_recording(mono, config, None, 3.0)
    # Either no frame is found, or (very unlikely) one is found but fails
    # CRC/FEC/header - what must NEVER happen is a CRC-PASS decoded message.
    assert outcome.crc_status != "PASS"
