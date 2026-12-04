"""Test category 15 (digital 4-FSK loopback): bits -> waveform ->
demodulate -> bits, using the validated physical layer directly (no
framing/FEC/interleaving involved - that is tested separately)."""

import random

import numpy as np
import pytest

from common import constants
from receiver.fsk_demodulator import (
    ReceiverConfig,
    build_symbol_results,
    carrier_bits_map,
    compute_raw_power_table,
)
from transmitter import fsk_modulator


def _random_bit_string(num_symbols: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("00011011") for _ in range(num_symbols))[: num_symbols * 2]


def _random_symbols_bits(num_symbols: int, seed: int) -> str:
    rng = random.Random(seed)
    symbols = [rng.choice(["00", "01", "10", "11"]) for _ in range(num_symbols)]
    return "".join(symbols)


@pytest.mark.parametrize("num_symbols", [1, 4, 12, 60])
def test_digital_fsk_loopback(num_symbols):
    bits = _random_symbols_bits(num_symbols, seed=num_symbols)
    waveform, _infos = fsk_modulator.modulate_bits(bits, fsk_amplitude=0.25)
    assert waveform.shape[0] == num_symbols * constants.SAMPLES_PER_SYMBOL

    config = ReceiverConfig(
        sample_rate=constants.SAMPLE_RATE,
        symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0,
        carriers_hz=constants.CARRIERS_HZ,
    )
    entries, _matrix = compute_raw_power_table(waveform, config)
    carriers_bits = carrier_bits_map(config.carriers_hz)
    results = build_symbol_results(entries, carriers_bits, None, ambiguous_threshold_db=3.0)
    detected_bits = "".join(r.detected_bits for r in results)
    assert detected_bits == bits


def test_waveform_duration_exact_integer_samples():
    bits = "00011011" * 5  # 20 symbols
    waveform, _infos = fsk_modulator.modulate_bits(bits, fsk_amplitude=0.25)
    assert waveform.shape[0] == 20 * constants.SAMPLES_PER_SYMBOL
    assert fsk_modulator.waveform_duration_s(bits) == pytest.approx(20 * constants.SYMBOL_DURATION)


def test_modulate_bits_rejects_odd_length():
    with pytest.raises(ValueError):
        fsk_modulator.modulate_bits("101", fsk_amplitude=0.25)
