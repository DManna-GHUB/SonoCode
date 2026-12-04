"""Sanity-check that the centralized common/constants.py values agree with
the independently-derived calibration in receiver/fsk_demodulator.py, so
the two can never silently drift apart (see constants.py docstring)."""

from common import constants
from receiver import fsk_demodulator


def test_carriers_match_demodulator_defaults():
    assert constants.CARRIERS_HZ == fsk_demodulator.DEFAULT_CARRIERS_HZ


def test_equalization_matches_calibration_derived_correction():
    relative_db = fsk_demodulator.normalize_calibration(fsk_demodulator.DEFAULT_CALIBRATION_DB)
    correction_db, _factor, was_clamped = fsk_demodulator.compute_equalization_corrections(
        relative_db, constants.MAX_EQUALIZATION_DB
    )
    for freq, expected_boost in constants.EQUALIZATION.items():
        assert not was_clamped[float(freq)], f"{freq} Hz correction is clamped; EQUALIZATION dict would be misleading."
        assert abs(correction_db[float(freq)] - expected_boost) < 1e-6, (
            f"{freq} Hz: constants.EQUALIZATION={expected_boost} dB but calibration-derived "
            f"correction={correction_db[float(freq)]} dB - these must match exactly."
        )


def test_max_equalization_matches():
    assert constants.MAX_EQUALIZATION_DB == fsk_demodulator.DEFAULT_MAX_EQUALIZATION_DB


def test_sample_rate_and_symbol_duration_match_transmitter():
    from transmitter import fsk_transmitter

    assert constants.SAMPLE_RATE == fsk_transmitter.DEFAULT_SAMPLE_RATE
    assert constants.SYMBOL_DURATION * 1000.0 == fsk_transmitter.DEFAULT_SYMBOL_DURATION_MS
    assert constants.CARRIERS_HZ == fsk_transmitter.DEFAULT_CARRIERS_HZ
