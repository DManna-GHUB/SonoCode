"""
Centralized physical-layer configuration for Audio Encryptor OVA.

This module is the SINGLE SOURCE OF TRUTH for the validated 4-FSK physical
layer's numeric configuration. Every other module (transmitter, receiver,
tests, diagnostics) imports these values instead of re-declaring them, so
the configuration is never scattered or duplicated.

The five values below (``SAMPLE_RATE``, ``SYMBOL_DURATION``, ``CARRIERS``,
``EQUALIZATION``, ``MAX_EQUALIZATION_DB``) are given EXACTLY as specified
and must not be changed casually:

    SAMPLE_RATE = 96000
    SYMBOL_DURATION = 0.100
    CARRIERS = {0b00: 18000, 0b01: 18500, 0b10: 19000, 0b11: 19500}
    EQUALIZATION = {18000: 3.8, 18500: 0.0, 19000: 1.1, 19500: 8.6}
    MAX_EQUALIZATION_DB = 15.0

Provenance of EQUALIZATION: these are the ALREADY-VALIDATED per-carrier
power-domain boosts (dB), derived in ``receiver/fsk_demodulator.py`` from
the latest measured calibration pass (``DEFAULT_CALIBRATION_DB``) via
``normalize_calibration()`` + ``compute_equalization_corrections()``:
    18000 Hz: measured -67.2 dB, relative -3.8 dB -> requested/applied +3.8 dB
    18500 Hz: measured -63.4 dB, relative  0.0 dB -> requested/applied +0.0 dB
    19000 Hz: measured -64.5 dB, relative -1.1 dB -> requested/applied +1.1 dB
    19500 Hz: measured -72.0 dB, relative -8.6 dB -> requested/applied +8.6 dB
All four are below the MAX_EQUALIZATION_DB=15.0 ceiling, so none are
clamped in the current calibration pass. ``tests/test_constants.py``
cross-checks that these two independently-expressed sources (this module's
literal EQUALIZATION dict vs. fsk_demodulator's calibration-derived
correction) still agree, so they cannot silently drift apart.
"""

from __future__ import annotations

from typing import Dict, Tuple

# --------------------------------------------------------------------------
# The five required centralized constants (given verbatim)
# --------------------------------------------------------------------------

SAMPLE_RATE: int = 96000
SYMBOL_DURATION: float = 0.100  # seconds

CARRIERS: Dict[int, int] = {
    0b00: 18000,
    0b01: 18500,
    0b10: 19000,
    0b11: 19500,
}

EQUALIZATION: Dict[int, float] = {
    18000: 3.8,
    18500: 0.0,
    19000: 1.1,
    19500: 8.6,
}

MAX_EQUALIZATION_DB: float = 15.0

# --------------------------------------------------------------------------
# Derived quantities (never hand-duplicated elsewhere; always computed from
# the five constants above)
# --------------------------------------------------------------------------

BITS_PER_SYMBOL: int = 2  # 4-FSK -> 2^2 = 4 symbols
SAMPLES_PER_SYMBOL: int = round(SYMBOL_DURATION * SAMPLE_RATE)  # 9,600
SYMBOL_RATE_HZ: float = 1.0 / SYMBOL_DURATION  # 10 symbols/s
RAW_BITRATE_BPS: float = SYMBOL_RATE_HZ * BITS_PER_SYMBOL  # 20 bits/s

# Carriers in ascending-frequency order == ascending bit-pattern order
# (00, 01, 10, 11), matching both fsk_transmitter.py's
# ``carrier_frequency(bits)`` (index = int(bits, 2)) and
# fsk_demodulator.py's ``carrier_bits_map`` (sorted ascending) conventions.
CARRIERS_HZ: Tuple[float, float, float, float] = tuple(
    float(CARRIERS[b]) for b in sorted(CARRIERS)
)  # (18000.0, 18500.0, 19000.0, 19500.0)

BITS_FOR_CARRIER: Dict[float, str] = {
    float(freq): format(bits, "02b") for bits, freq in CARRIERS.items()
}
CARRIER_FOR_BITS: Dict[str, float] = {bits: freq for freq, bits in BITS_FOR_CARRIER.items()}


def validate() -> None:
    """Sanity-check the constants at import time (cheap, always run)."""
    assert SAMPLE_RATE > 0
    assert SYMBOL_DURATION > 0
    assert len(CARRIERS) == 4
    assert sorted(CARRIERS) == [0b00, 0b01, 0b10, 0b11]
    assert set(EQUALIZATION) == set(CARRIERS.values())
    assert MAX_EQUALIZATION_DB > 0
    for boost in EQUALIZATION.values():
        assert 0.0 <= boost <= MAX_EQUALIZATION_DB + 1e-9, (
            f"EQUALIZATION boost {boost} dB exceeds MAX_EQUALIZATION_DB={MAX_EQUALIZATION_DB} dB"
        )
    assert abs(SAMPLES_PER_SYMBOL - SYMBOL_DURATION * SAMPLE_RATE) < 1e-6, (
        "SYMBOL_DURATION * SAMPLE_RATE is not (close to) an integer sample count."
    )


validate()
