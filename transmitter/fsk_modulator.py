#!/usr/bin/env python3
"""
Bit-string -> 4-FSK waveform adapter for Audio Encryptor OVA.

This module is intentionally THIN: it does not re-implement the
oscillator, symbol timing, or waveform generation. It reuses the
VALIDATED physical layer in ``transmitter/fsk_transmitter.py`` (
``FSKConfig``, ``generate_fsk_waveform``, ``PhaseAccumulator``) exactly as
it already exists, and only adds the small amount of glue needed to go
from a flat protocol bit-string (produced by ``framing.py``) to a mono
waveform array using the frozen carrier set in ``common/constants.py``.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from common import constants
from transmitter.fsk_transmitter import (
    FSKConfig,
    SymbolInfo,
    generate_fsk_waveform,
)


def bits_to_symbols(bits: str) -> List[str]:
    """Chunk a flat bit string into 2-bit symbol strings ('00'..'11')."""
    if len(bits) % constants.BITS_PER_SYMBOL != 0:
        raise ValueError(
            f"bits_to_symbols: bit string length {len(bits)} is not a multiple of "
            f"BITS_PER_SYMBOL={constants.BITS_PER_SYMBOL}."
        )
    n = constants.BITS_PER_SYMBOL
    return [bits[i : i + n] for i in range(0, len(bits), n)]


def build_modulator_config(fsk_amplitude: float) -> FSKConfig:
    """Build an ``FSKConfig`` using the FROZEN physical-layer carriers from
    ``common/constants.py`` (18000/18500/19000/19500 Hz), via the existing
    ``carrier_frequencies_override_hz`` mechanism - no new carrier-selection
    logic is introduced here."""
    config = FSKConfig(
        sample_rate=constants.SAMPLE_RATE,
        symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0,
        base_frequency_hz=constants.CARRIERS_HZ[0],
        carrier_spacing_hz=constants.CARRIERS_HZ[1] - constants.CARRIERS_HZ[0],
        fsk_amplitude=fsk_amplitude,
        carrier_frequencies_override_hz=constants.CARRIERS_HZ,
    )
    config.validate()
    return config


def modulate_bits(bits: str, fsk_amplitude: float) -> Tuple[np.ndarray, List[SymbolInfo]]:
    """Bit string -> (mono waveform, per-symbol timing/frequency info),
    using the validated physical-layer generator unchanged."""
    symbols = bits_to_symbols(bits)
    config = build_modulator_config(fsk_amplitude)
    return generate_fsk_waveform(symbols, config)


def waveform_duration_s(bits: str) -> float:
    """Exact duration (seconds) the modulated waveform for ``bits`` will
    occupy, using integer sample-count arithmetic (no accumulated
    floating-point timing error)."""
    num_symbols = len(bits) // constants.BITS_PER_SYMBOL
    return num_symbols * constants.SAMPLES_PER_SYMBOL / constants.SAMPLE_RATE
