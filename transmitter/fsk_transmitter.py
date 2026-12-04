#!/usr/bin/env python3
"""
4-FSK physical-layer laboratory test transmitter (Audio Encryptor OVA).

This module generates a deterministic, phase-continuous 4-FSK test waveform
at 96 kHz for acoustic modem hardware validation:

    HP Omen 16 (TX PC) -> Audiocular DAC Spark -> Speaker
                        --- 30 cm air gap ---
                        Maono PM421 (RX microphone)

Symbol mapping (CURRENT default carriers as of 2026-09-25; uniform 500 Hz
spacing - full carrier set moved down to 18.0-19.5 kHz, retiring the
previous 18.5/19.0/19.5/20.5 kHz set entirely):
    00 -> 18000 Hz
    01 -> 18500 Hz
    10 -> 19000 Hz
    11 -> 19500 Hz

Symbol duration: 100 ms  ->  9,600 samples/symbol at 96 kHz  ->  10 symbols/s
2 bits/symbol -> 20 raw bits/s (no coding, no framing).

SCOPE - THIS IS STRICTLY THE FIRST PHYSICAL-LAYER WAVEFORM GENERATOR.
The following are intentionally NOT implemented here and must not be added
without a deliberate follow-up task:
    CRC32, MD5, SHA-256, encryption, FEC, Reed-Solomon, convolutional coding,
    interleaving, packet framing, preamble, synchronization, demodulation,
    AGC, adaptive carrier selection, bitrate optimization.

DSP notes:
    * All timing is derived from integer sample counts, never accumulated
      floating-point seconds.
    * The oscillator carries phase continuously across symbol boundaries
      (a lightweight CPFSK-style approach) to avoid amplitude discontinuities
      ("clicks") at symbol transitions. No pulse shaping is applied.
    * Gains (FSK amplitude, music gain, master gain) are applied exactly as
      requested - never silently normalized, attenuated, or changed. If the
      resulting waveform would clip, generation fails with a clear error
      instead of silently rescaling.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

# --------------------------------------------------------------------------
# Defaults (match the physical-layer spec exactly)
# --------------------------------------------------------------------------

DEFAULT_SAMPLE_RATE: int = 96_000
DEFAULT_SYMBOL_DURATION_MS: float = 100.0
# LEGACY uniform-spacing formula inputs (base_frequency_hz + index*spacing).
# No longer the default carrier source (see DEFAULT_CARRIERS_HZ below) -
# kept only so --carrier-hz-list "" (explicit empty override) can still
# fall back to the uniform-spacing behavior if ever needed. Updated to
# match the current carrier set (18000/18500/19000/19500 Hz) so the
# legacy fallback path never silently reverts to a retired carrier set.
DEFAULT_BASE_FREQUENCY_HZ: float = 18_000.0
DEFAULT_CARRIER_SPACING_HZ: float = 500.0
# CURRENT default carrier set as of 2026-09-25: the entire carrier set
# moved down to 18.0-19.5 kHz (18000/18500/19000/19500 Hz, uniform 500 Hz
# spacing), completely retiring the previous 18.5/19.0/19.5/20.5 kHz set -
# 20500 Hz (and 20000 Hz before it) no longer appears anywhere in the
# active configuration. This is applied automatically whenever
# --carrier-hz-list is not given; pass --carrier-hz-list "" explicitly to
# fall back to the --base-frequency/--carrier-spacing formula instead
# (which now also produces this same carrier set, see above).
DEFAULT_CARRIERS_HZ: Tuple[float, float, float, float] = (18_000.0, 18_500.0, 19_000.0, 19_500.0)
DEFAULT_FSK_AMPLITUDE: float = 0.25
DEFAULT_MUSIC_GAIN: float = 1.0
DEFAULT_MASTER_GAIN: float = 1.0
DEFAULT_TEST_SEQUENCE: str = "00 01 10 11 00 10 11 01 11 00 01 10"
DEFAULT_FSK_ONLY_OUTPUT: str = "test_4fsk_only.wav"
DEFAULT_MUSIC_OUTPUT: str = "test_4fsk_music.wav"
DEFAULT_SUBTYPE: str = "PCM_24"

# Music+FSK output timing (only used when --music is given; the FSK-only
# output is unaffected and is simply the FSK sequence's natural duration,
# len(symbols) * samples_per_symbol / sample_rate - ~1.2s for the default
# 12-symbol sequence).
DEFAULT_TOTAL_DURATION_S: float = 10.0
DEFAULT_FSK_START_TIME_S: float = 3.0

BITS_PER_SYMBOL: int = 2  # 4-FSK => 2^2 = 4 distinct symbols
SYMBOL_ALPHABET: Tuple[str, str, str, str] = ("00", "01", "10", "11")

CLIP_EPSILON: float = 1e-9
DURATION_EPSILON: float = 1e-6


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FSKConfig:
    """Immutable configuration for the 4-FSK waveform generator.

    All frequency/timing quantities are derived deterministically from
    these fields; nothing here is inferred or silently adjusted.
    """

    sample_rate: int
    symbol_duration_ms: float
    base_frequency_hz: float
    carrier_spacing_hz: float
    fsk_amplitude: float
    # Explicit 4-frequency override (see --carrier-hz-list / parse_carrier_hz_list).
    # When set, this REPLACES the base_frequency_hz/carrier_spacing_hz
    # arithmetic entirely - the 4 given frequencies are sorted ascending and
    # assigned to bits '00','01','10','11' in that order (same convention as
    # the receiver's carrier_bits_map: index = int(bits, 2)). This allows
    # non-uniformly-spaced carriers (not currently needed - the active set
    # is uniform - but supported for future flexibility). At the FSKConfig
    # level the field default is None (pure legacy base+spacing
    # arithmetic); the CLI layer (parse_carrier_hz_list) is what actually
    # applies the current default of DEFAULT_CARRIERS_HZ
    # (18000/18500/19000/19500 Hz) whenever --carrier-hz-list is omitted,
    # so callers constructing FSKConfig directly (not via the CLI) still
    # get the base+spacing behavior
    # unless they explicitly pass this field.
    carrier_frequencies_override_hz: Optional[Tuple[float, float, float, float]] = None

    @property
    def samples_per_symbol_exact(self) -> float:
        """Exact (unrounded) number of samples per symbol."""
        return self.symbol_duration_ms / 1000.0 * self.sample_rate

    @property
    def samples_per_symbol(self) -> int:
        """Integer number of samples per symbol (rounded)."""
        return int(round(self.samples_per_symbol_exact))

    def is_exact_symbol_duration(self) -> bool:
        """True if symbol_duration_ms maps to an exact integer sample count."""
        return abs(self.samples_per_symbol_exact - self.samples_per_symbol) <= DURATION_EPSILON

    @property
    def symbol_rate_hz(self) -> float:
        """Symbols per second."""
        return self.sample_rate / self.samples_per_symbol

    @property
    def raw_bitrate_bps(self) -> float:
        """Uncoded raw bitrate in bits/second (no FEC/framing)."""
        return self.symbol_rate_hz * BITS_PER_SYMBOL

    @property
    def nyquist_hz(self) -> float:
        return self.sample_rate / 2.0

    def carrier_frequency(self, bits: str) -> float:
        """Map a 2-bit symbol string ('00'..'11') to its carrier frequency."""
        if bits not in SYMBOL_ALPHABET:
            raise ValueError(f"Invalid 2-bit symbol {bits!r}; must be one of {SYMBOL_ALPHABET}.")
        index = int(bits, 2)
        if self.carrier_frequencies_override_hz is not None:
            ordered = sorted(self.carrier_frequencies_override_hz)
            return ordered[index]
        return self.base_frequency_hz + index * self.carrier_spacing_hz

    def all_carrier_frequencies(self) -> Dict[str, float]:
        """Return the {bits: frequency_hz} map for all 4 symbols."""
        return {bits: self.carrier_frequency(bits) for bits in SYMBOL_ALPHABET}

    def validate(self) -> None:
        """Raise ValueError with a clear message if the configuration is unsafe."""
        if self.sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {self.sample_rate}.")
        if self.symbol_duration_ms <= 0:
            raise ValueError(f"Symbol duration must be positive, got {self.symbol_duration_ms} ms.")
        if self.samples_per_symbol <= 0:
            raise ValueError(
                f"Computed samples/symbol is {self.samples_per_symbol} (<=0) for "
                f"symbol_duration_ms={self.symbol_duration_ms}, sample_rate={self.sample_rate}."
            )
        if not (0.0 < self.fsk_amplitude <= 1.0):
            raise ValueError(
                f"--fsk-amplitude must be in (0, 1], got {self.fsk_amplitude}. "
                "Amplitudes outside this range guarantee clipping or produce silence."
            )
        for bits, freq in self.all_carrier_frequencies().items():
            if freq <= 0:
                raise ValueError(f"Carrier frequency for symbol {bits} is non-positive: {freq} Hz.")
            if freq >= self.nyquist_hz:
                raise ValueError(
                    f"Carrier frequency for symbol {bits} ({freq} Hz) is at/above the Nyquist "
                    f"frequency ({self.nyquist_hz} Hz) for sample_rate={self.sample_rate}. "
                    "Lower --base-frequency/--carrier-spacing or raise --sample-rate."
                )


@dataclass(frozen=True)
class SymbolInfo:
    """Timing/frequency record for one transmitted symbol."""

    index: int
    bits: str
    frequency_hz: float
    start_sample: int
    end_sample: int  # inclusive index of the last sample belonging to this symbol
    start_time_s: float
    end_time_s: float


@dataclass(frozen=True)
class LevelReport:
    """Peak-level / clipping report for a generated waveform."""

    max_abs: float
    peak_dbfs: float
    clipped: bool


# --------------------------------------------------------------------------
# Sequence parsing
# --------------------------------------------------------------------------


def parse_symbol_sequence(sequence_str: str) -> List[str]:
    """Parse a human-readable bit sequence into a list of 2-bit symbol strings.

    Accepts either space-separated 2-bit groups (e.g. "00 01 10 11") or a
    contiguous bit string of even length (e.g. "000110 11...").
    """
    cleaned = "".join(sequence_str.split())
    if len(cleaned) == 0:
        raise ValueError("Symbol sequence is empty.")
    if len(cleaned) % 2 != 0:
        raise ValueError(f"Symbol sequence has odd length ({len(cleaned)}); 4-FSK needs 2 bits/symbol.")
    if any(c not in "01" for c in cleaned):
        raise ValueError(f"Symbol sequence contains non-binary characters: {cleaned!r}")
    return [cleaned[i : i + 2] for i in range(0, len(cleaned), 2)]


# --------------------------------------------------------------------------
# Phase-continuous oscillator
# --------------------------------------------------------------------------


class PhaseAccumulator:
    """Generates sine segments while carrying phase continuously across
    frequency changes.

    This avoids the amplitude discontinuity ("click") that would occur if
    each symbol restarted at phase = 0. No amplitude pulse-shaping is
    applied here; only phase continuity of the underlying carrier.
    """

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.phase_rad: float = 0.0

    def generate_segment(self, frequency_hz: float, num_samples: int, amplitude: float) -> np.ndarray:
        """Generate `num_samples` of a sine wave at `frequency_hz`, continuing
        from the internally tracked phase, and advance the phase for the
        next call.
        """
        n = np.arange(num_samples, dtype=np.float64)
        angular_freq = 2.0 * np.pi * frequency_hz / self.sample_rate
        instantaneous_phase = self.phase_rad + angular_freq * n
        segment = amplitude * np.sin(instantaneous_phase)
        # Advance phase to exactly where the next sample would land, wrapped
        # into [0, 2*pi) purely for numerical hygiene (does not affect the
        # generated waveform's continuity).
        self.phase_rad = float((instantaneous_phase[-1] + angular_freq) % (2.0 * np.pi))
        return segment


def generate_fsk_waveform(
    symbols: Sequence[str], config: FSKConfig
) -> Tuple[np.ndarray, List[SymbolInfo]]:
    """Generate the mono, phase-continuous 4-FSK waveform for a symbol sequence.

    Returns:
        (waveform, symbol_infos) where waveform is a 1-D float64 array of
        length len(symbols) * config.samples_per_symbol.
    """
    config.validate()
    samples_per_symbol = config.samples_per_symbol
    oscillator = PhaseAccumulator(config.sample_rate)

    segments: List[np.ndarray] = []
    symbol_infos: List[SymbolInfo] = []

    for index, bits in enumerate(symbols):
        frequency_hz = config.carrier_frequency(bits)
        start_sample = index * samples_per_symbol
        end_sample = start_sample + samples_per_symbol - 1
        segment = oscillator.generate_segment(frequency_hz, samples_per_symbol, config.fsk_amplitude)
        segments.append(segment)
        symbol_infos.append(
            SymbolInfo(
                index=index,
                bits=bits,
                frequency_hz=frequency_hz,
                start_sample=start_sample,
                end_sample=end_sample,
                start_time_s=start_sample / config.sample_rate,
                end_time_s=(end_sample + 1) / config.sample_rate,
            )
        )

    waveform = np.concatenate(segments) if segments else np.zeros(0, dtype=np.float64)
    return waveform, symbol_infos


# --------------------------------------------------------------------------
# Level / sanity checks
# --------------------------------------------------------------------------


def assert_finite(waveform: np.ndarray, label: str) -> None:
    """Reject any waveform containing NaN or Inf samples."""
    if waveform.size == 0:
        return
    bad_mask = ~np.isfinite(waveform)
    if np.any(bad_mask):
        count = int(np.sum(bad_mask))
        raise ValueError(f"{label} contains {count} NaN/Inf sample(s); refusing to proceed.")


def compute_level_report(waveform: np.ndarray) -> LevelReport:
    """Compute peak absolute level, peak dBFS, and clipping status."""
    if waveform.size == 0:
        return LevelReport(max_abs=0.0, peak_dbfs=float("-inf"), clipped=False)
    max_abs = float(np.max(np.abs(waveform)))
    peak_dbfs = 20.0 * math.log10(max_abs) if max_abs > 0.0 else float("-inf")
    clipped = max_abs > (1.0 + CLIP_EPSILON)
    return LevelReport(max_abs=max_abs, peak_dbfs=peak_dbfs, clipped=clipped)


# --------------------------------------------------------------------------
# Music loading / resampling / mixing
# --------------------------------------------------------------------------


def load_music(path: str, target_sample_rate: int) -> Tuple[np.ndarray, int]:
    """Load a WAV/FLAC music file as float64 samples shaped (frames, channels).

    If the file's native sample rate differs from `target_sample_rate`, it is
    explicitly resampled (polyphase filtering) and a message is printed - this
    is never done silently.

    Returns:
        (samples, original_sample_rate)
    """
    try:
        data, original_sr = sf.read(path, always_2d=True, dtype="float64")
    except Exception as exc:  # soundfile raises various backend-specific errors
        raise ValueError(f"Failed to read music file {path!r}: {exc}") from exc

    if original_sr != target_sample_rate:
        print(
            f"[music] Resampling music from {original_sr} Hz to {target_sample_rate} Hz "
            "(polyphase filtering, scipy.signal.resample_poly)."
        )
        data = resample_to_rate(data, original_sr, target_sample_rate)

    return data, original_sr


def resample_to_rate(data: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
    """Resample (frames, channels) audio from original_sr to target_sr using
    rational polyphase resampling (scipy.signal.resample_poly)."""
    g = math.gcd(int(original_sr), int(target_sr))
    up = target_sr // g
    down = original_sr // g
    return resample_poly(data, up, down, axis=0)


def prepare_stereo(data: np.ndarray) -> np.ndarray:
    """Force audio into exactly 2 channels: duplicate mono, pass through
    stereo, and reject anything else with a clear error (no silent
    downmixing of multichannel material)."""
    channels = data.shape[1]
    if channels == 1:
        return np.repeat(data, 2, axis=1)
    if channels == 2:
        return data
    raise ValueError(
        f"Music file has {channels} channels; only mono or stereo input is supported. "
        "Downmix it externally before using it here."
    )


def fit_length_to(
    data: np.ndarray, target_length: int, label: str, target_description: str = "the FSK test sequence"
) -> np.ndarray:
    """Trim or zero-pad `data` (frames, channels) to exactly `target_length`
    frames, printing an explicit message describing what was done.
    `target_description` is only used for the printed message (e.g. "the
    requested total duration") so callers can describe what the target
    length actually represents."""
    current_length = data.shape[0]
    if current_length == target_length:
        return data
    if current_length > target_length:
        print(
            f"[{label}] Music ({current_length} samples) is longer than {target_description} "
            f"({target_length} samples); trimming to match."
        )
        return data[:target_length]
    pad = target_length - current_length
    print(
        f"[{label}] Music ({current_length} samples) is shorter than {target_description} "
        f"({target_length} samples); zero-padding {pad} sample(s) of silence."
    )
    channels = data.shape[1]
    padding = np.zeros((pad, channels), dtype=data.dtype)
    return np.vstack([data, padding])


# --------------------------------------------------------------------------
# WAV writing
# --------------------------------------------------------------------------


def write_wav_file(path: str, data: np.ndarray, sample_rate: int, subtype: str) -> None:
    """Write float64 stereo/mono samples to a WAV file with an explicit subtype."""
    sf.write(path, data, sample_rate, subtype=subtype)


# --------------------------------------------------------------------------
# Verification / analysis (FFT / STFT)
# --------------------------------------------------------------------------


def verify_symbols_exact_fft(
    waveform: np.ndarray,
    config: FSKConfig,
    symbol_infos: Sequence[SymbolInfo],
    tolerance_hz: float = 50.0,
) -> bool:
    """Automatic self-check: for each symbol interval, take an exact-length
    windowed FFT of that interval and confirm the dominant frequency matches
    the expected carrier within `tolerance_hz`.

    This runs against the ground-truth mono FSK waveform (not a music mix).
    Raises nothing; returns True iff every symbol passes.
    """
    print("-" * 78)
    print("AUTOMATIC VERIFICATION (per-symbol exact FFT against FSK-only waveform)")
    print(f"{'Sym':>3} | {'Bits':>4} | {'Expected(Hz)':>12} | {'Detected(Hz)':>12} | {'Diff(Hz)':>8} | Result")
    all_ok = True
    for info in symbol_infos:
        segment = waveform[info.start_sample : info.end_sample + 1]
        window = np.hanning(len(segment))
        spectrum = np.fft.rfft(segment * window)
        freqs = np.fft.rfftfreq(len(segment), d=1.0 / config.sample_rate)
        peak_idx = int(np.argmax(np.abs(spectrum)))
        detected_freq = float(freqs[peak_idx])
        diff = abs(detected_freq - info.frequency_hz)
        ok = diff <= tolerance_hz
        all_ok = all_ok and ok
        print(
            f"{info.index:>3} | {info.bits:>4} | {info.frequency_hz:12.1f} | "
            f"{detected_freq:12.1f} | {diff:8.1f} | {'PASS' if ok else 'FAIL'}"
        )
    print(f"Overall automatic verification: {'PASS' if all_ok else 'FAIL'}")
    print("-" * 78)
    return all_ok


def verify_with_stft(
    waveform: np.ndarray,
    sample_rate: int,
    symbol_infos: Sequence[SymbolInfo],
    tolerance_hz: float = 100.0,
    nperseg: int = 2048,
    band_hz: Optional[Tuple[float, float]] = None,
) -> List[Tuple[SymbolInfo, float, float, bool]]:
    """Optional deeper analysis mode: compute an STFT of the (possibly
    music-mixed) waveform and, for each expected symbol interval, average
    the magnitude spectrum over the STFT frames falling inside that
    interval to find the dominant frequency.

    If `band_hz` is given, the dominant-frequency search is restricted to
    that (low, high) range. This mirrors the band-pass filtering a real
    receiver would apply, and prevents strong out-of-band music energy
    (e.g. bass) from being mistaken for the FSK carrier.

    Useful for inspecting an already-written WAV file (--analyze) where
    background music may be present.
    """
    if waveform.size < nperseg:
        nperseg = max(8, waveform.size)
    freqs, times, Zxx = stft(waveform, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=nperseg // 2)
    magnitude = np.abs(Zxx)

    if band_hz is not None:
        band_mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
        if not np.any(band_mask):
            raise ValueError(f"Carrier band {band_hz} Hz has no STFT bins; increase nperseg or check band.")
    else:
        band_mask = np.ones_like(freqs, dtype=bool)
    band_indices = np.nonzero(band_mask)[0]

    results: List[Tuple[SymbolInfo, float, float, bool]] = []
    for info in symbol_infos:
        mask = (times >= info.start_time_s) & (times < info.end_time_s)
        if not np.any(mask):
            closest = int(np.argmin(np.abs(times - (info.start_time_s + info.end_time_s) / 2.0)))
            mask = np.zeros_like(times, dtype=bool)
            mask[closest] = True
        avg_spectrum = magnitude[:, mask].mean(axis=1)
        local_peak_idx = int(np.argmax(avg_spectrum[band_indices]))
        peak_idx = int(band_indices[local_peak_idx])
        detected_freq = float(freqs[peak_idx])
        diff = abs(detected_freq - info.frequency_hz)
        ok = diff <= tolerance_hz
        results.append((info, detected_freq, diff, ok))
    return results


def get_carrier_band_hz(config: FSKConfig, guard_hz: Optional[float] = None) -> Tuple[float, float]:
    """Return the (low, high) frequency band spanning all 4 carriers, with a
    guard margin on each side (default: half the carrier spacing; if
    carriers are non-uniformly spaced via --carrier-hz-list, half the
    SMALLEST gap between adjacent carriers is used instead)."""
    freqs = list(config.all_carrier_frequencies().values())
    if guard_hz is not None:
        guard = guard_hz
    elif config.carrier_frequencies_override_hz is not None:
        ordered = sorted(freqs)
        gaps = [b - a for a, b in zip(ordered, ordered[1:])]
        guard = (min(gaps) / 2.0) if gaps else (config.carrier_spacing_hz / 2.0)
    else:
        guard = config.carrier_spacing_hz / 2.0
    return (min(freqs) - guard, max(freqs) + guard)


# --------------------------------------------------------------------------
# Diagnostics printing
# --------------------------------------------------------------------------


def print_config_diagnostics(config: FSKConfig, symbols: Sequence[str]) -> None:
    """Print the required configuration diagnostics block."""
    carriers = config.all_carrier_frequencies()
    total_duration_s = len(symbols) * config.samples_per_symbol / config.sample_rate

    print("=" * 78)
    print("4-FSK PHYSICAL-LAYER TEST TRANSMITTER - CONFIGURATION")
    print("=" * 78)
    print(f"Sample rate         : {config.sample_rate} Hz")
    print(
        "Carrier frequencies : "
        + ", ".join(f"{bits}={carriers[bits]:.1f}Hz" for bits in SYMBOL_ALPHABET)
    )
    if config.carrier_frequencies_override_hz is not None:
        ordered_override = sorted(config.carrier_frequencies_override_hz)
        gaps = [b - a for a, b in zip(ordered_override, ordered_override[1:])]
        if gaps and all(abs(g - gaps[0]) < 1e-9 for g in gaps):
            print(f"Carrier spacing     : {gaps[0]} Hz (uniform; default carrier list or --carrier-hz-list)")
        else:
            print(f"Carrier spacing     : non-uniform {tuple(gaps)} Hz (default carrier list or --carrier-hz-list)")
    else:
        print(f"Carrier spacing     : {config.carrier_spacing_hz} Hz")
    print(f"Nyquist frequency   : {config.nyquist_hz} Hz")
    print(f"Symbol duration     : {config.symbol_duration_ms} ms")
    print(f"Samples/symbol      : {config.samples_per_symbol}" + (
        "" if config.is_exact_symbol_duration()
        else f"  (WARNING: exact value is {config.samples_per_symbol_exact}, rounded)"
    ))
    print(f"Symbol rate         : {config.symbol_rate_hz} symbols/s")
    print(f"Bits/symbol         : {BITS_PER_SYMBOL}")
    print(f"Raw bitrate         : {config.raw_bitrate_bps} bits/s")
    print(f"FSK amplitude       : {config.fsk_amplitude}")
    print(f"Number of symbols   : {len(symbols)}")
    print(f"Total duration      : {total_duration_s:.6f} s")
    print("=" * 78)


def print_gain_diagnostics(music_gain: float, master_gain: float) -> None:
    print(f"Music gain          : {music_gain}")
    print(f"Master gain         : {master_gain}")


def print_symbol_table(symbol_infos: Sequence[SymbolInfo]) -> None:
    """Print the required Symbol | Bits | Frequency | Start sample | End sample table."""
    print(f"{'Symbol':>6} | {'Bits':>4} | {'Frequency':>10} | {'Start sample':>12} | {'End sample':>10}")
    for info in symbol_infos:
        print(
            f"{info.index:>6} | {info.bits:>4} | {info.frequency_hz:9.1f}Hz | "
            f"{info.start_sample:>12} | {info.end_sample:>10}"
        )


def print_level_report(label: str, report: LevelReport) -> None:
    peak_str = "-inf" if math.isinf(report.peak_dbfs) else f"{report.peak_dbfs:.3f}"
    print(f"[{label}] Maximum absolute sample : {report.max_abs:.6f}")
    print(f"[{label}] Peak dBFS               : {peak_str} dBFS")
    print(f"[{label}] Clipping status         : {'CLIPPED' if report.clipped else 'OK (no clipping)'}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_carrier_hz_list(raw: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    """Parse a comma-separated 4-frequency override string (e.g.
    '18000,18500,19000,19500') into a 4-tuple.

    Three cases:
      - raw is None (flag not given at all): returns the current default
        DEFAULT_CARRIERS_HZ (18000/18500/19000/19500 Hz) - this is now the
        normal, no-flags-needed behavior.
      - raw == "" (flag given but explicitly empty): returns None, which
        tells the caller to fall back to the legacy uniform-spacing
        --base-frequency/--carrier-spacing formula instead.
      - raw is a non-empty comma-separated string: parsed as an explicit
        4-frequency override (any 4 values, uniform or not).
    """
    if raw is None:
        return DEFAULT_CARRIERS_HZ
    if raw.strip() == "":
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    if len(parts) != 4:
        raise ValueError(f"--carrier-hz-list must contain exactly 4 comma-separated frequencies, got {len(parts)}: {raw!r}")
    try:
        freqs = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"--carrier-hz-list contains a non-numeric value: {raw!r}") from exc
    return freqs  # type: ignore[return-value]


def build_config_from_args(args: argparse.Namespace) -> FSKConfig:
    config = FSKConfig(
        sample_rate=args.sample_rate,
        symbol_duration_ms=args.symbol_duration_ms,
        base_frequency_hz=args.base_frequency,
        carrier_spacing_hz=args.carrier_spacing,
        fsk_amplitude=args.fsk_amplitude,
        carrier_frequencies_override_hz=parse_carrier_hz_list(args.carrier_hz_list),
    )
    config.validate()
    return config


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a deterministic 4-FSK physical-layer test waveform "
            "(96 kHz lab test) with optional music mixing, and optionally "
            "verify an existing WAV file's carriers via FFT/STFT."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--music", type=str, default=None, help="Path to a WAV/FLAC music file to mix with the FSK signal.")
    parser.add_argument("--output", type=str, default=DEFAULT_MUSIC_OUTPUT, help="Output path for the music+FSK WAV (only written if --music is given).")
    parser.add_argument("--fsk-output", type=str, default=DEFAULT_FSK_ONLY_OUTPUT, help="Output path for the FSK-only WAV.")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Target sample rate in Hz.")
    parser.add_argument("--symbol-duration-ms", type=float, default=DEFAULT_SYMBOL_DURATION_MS, help="Symbol duration in milliseconds.")
    parser.add_argument("--fsk-amplitude", type=float, default=DEFAULT_FSK_AMPLITUDE, help="Peak amplitude of the FSK sine carrier, in (0, 1].")
    parser.add_argument("--music-gain", type=float, default=DEFAULT_MUSIC_GAIN, help="Linear gain applied to the music signal before mixing.")
    parser.add_argument("--master-gain", type=float, default=DEFAULT_MASTER_GAIN, help="Linear gain applied to the final output waveform(s).")
    parser.add_argument(
        "--total-duration-s", type=float, default=DEFAULT_TOTAL_DURATION_S,
        help="Total duration (seconds) of the Music+FSK output file (only used if --music is given). "
        "The music track is trimmed/padded to exactly this length. The FSK-only output is unaffected.",
    )
    parser.add_argument(
        "--fsk-start-time-s", type=float, default=DEFAULT_FSK_START_TIME_S,
        help="Time offset (seconds) at which the FSK burst begins within the Music+FSK output (only used "
        "if --music is given). Before this time and after the burst ends, the output is pure music "
        "with no FSK tone present.",
    )
    parser.add_argument("--sequence", type=str, default=DEFAULT_TEST_SEQUENCE, help="Test bit sequence as 2-bit symbols (space-separated or contiguous).")
    parser.add_argument("--base-frequency", type=float, default=DEFAULT_BASE_FREQUENCY_HZ, help="Carrier frequency for symbol '00', in Hz.")
    parser.add_argument("--carrier-spacing", type=float, default=DEFAULT_CARRIER_SPACING_HZ, help="Frequency spacing between adjacent symbol carriers, in Hz.")
    parser.add_argument(
        "--carrier-hz-list", type=str, default=None,
        help="Comma-separated list of exactly 4 explicit carrier frequencies (Hz), e.g. "
        "'18000,18500,19000,19500'. The 4 frequencies are sorted ascending and assigned to bits "
        "00,01,10,11 in that order, allowing non-uniform spacing. Default (flag omitted): the "
        f"PERMANENT default carrier set {DEFAULT_CARRIERS_HZ} is used automatically. Pass an "
        "explicit empty string (--carrier-hz-list \"\") to fall back to the legacy "
        "--base-frequency/--carrier-spacing uniform-spacing formula instead.",
    )
    parser.add_argument("--subtype", type=str, default=DEFAULT_SUBTYPE, choices=["PCM_16", "PCM_24", "PCM_32", "FLOAT"], help="WAV sample format to write.")
    parser.add_argument("--verify-tolerance-hz", type=float, default=50.0, help="Tolerance (Hz) for automatic post-generation FFT verification.")
    parser.add_argument("--no-verify", action="store_true", help="Skip automatic post-generation FFT verification.")
    parser.add_argument("--analyze", type=str, default=None, help="Path to an existing WAV file to analyze (STFT-based) instead of generating anything.")
    parser.add_argument("--analyze-tolerance-hz", type=float, default=150.0, help="Tolerance (Hz) for --analyze STFT-based verification.")

    args = parser.parse_args(argv)
    return args


def run_analyze_mode(args: argparse.Namespace) -> None:
    """Standalone verification/analysis mode: inspect an existing WAV file
    and confirm the expected carrier occurs during the expected symbol
    interval, using STFT."""
    print(f"Analyzing existing WAV file: {args.analyze}")
    try:
        data, sample_rate = sf.read(args.analyze, always_2d=True, dtype="float64")
    except Exception as exc:
        raise ValueError(f"Failed to read {args.analyze!r}: {exc}") from exc

    assert_finite(data, f"Analyzed file {args.analyze}")

    if sample_rate != args.sample_rate:
        print(
            f"NOTE: file sample rate ({sample_rate} Hz) differs from --sample-rate "
            f"({args.sample_rate} Hz); analysis will use the file's actual rate."
        )

    config = FSKConfig(
        sample_rate=sample_rate,
        symbol_duration_ms=args.symbol_duration_ms,
        base_frequency_hz=args.base_frequency,
        carrier_spacing_hz=args.carrier_spacing,
        fsk_amplitude=args.fsk_amplitude,
        carrier_frequencies_override_hz=parse_carrier_hz_list(args.carrier_hz_list),
    )
    config.validate()

    symbols = parse_symbol_sequence(args.sequence)
    samples_per_symbol = config.samples_per_symbol
    mono = data.mean(axis=1)  # analysis only; does not affect any generation path

    expected_total = len(symbols) * samples_per_symbol
    if mono.shape[0] < expected_total:
        print(
            f"WARNING: file has {mono.shape[0]} samples, fewer than the "
            f"{expected_total} expected for {len(symbols)} symbols. "
            "Analysis will only cover the available samples."
        )

    symbol_infos: List[SymbolInfo] = []
    for index, bits in enumerate(symbols):
        start_sample = index * samples_per_symbol
        end_sample = start_sample + samples_per_symbol - 1
        if start_sample >= mono.shape[0]:
            break
        symbol_infos.append(
            SymbolInfo(
                index=index,
                bits=bits,
                frequency_hz=config.carrier_frequency(bits),
                start_sample=start_sample,
                end_sample=min(end_sample, mono.shape[0] - 1),
                start_time_s=start_sample / sample_rate,
                end_time_s=(min(end_sample, mono.shape[0] - 1) + 1) / sample_rate,
            )
        )

    band_hz = get_carrier_band_hz(config)
    print(
        f"NOTE: dominant-frequency search is restricted to the carrier band "
        f"[{band_hz[0]:.1f}, {band_hz[1]:.1f}] Hz to avoid false matches from "
        "out-of-band music energy (e.g. bass/mid content)."
    )
    results = verify_with_stft(
        mono, sample_rate, symbol_infos, tolerance_hz=args.analyze_tolerance_hz, band_hz=band_hz
    )

    print("-" * 78)
    print("STFT-BASED VERIFICATION (--analyze mode)")
    print(f"{'Sym':>3} | {'Bits':>4} | {'Expected(Hz)':>12} | {'Detected(Hz)':>12} | {'Diff(Hz)':>8} | Result")
    all_ok = True
    for info, detected_freq, diff, ok in results:
        all_ok = all_ok and ok
        print(
            f"{info.index:>3} | {info.bits:>4} | {info.frequency_hz:12.1f} | "
            f"{detected_freq:12.1f} | {diff:8.1f} | {'PASS' if ok else 'FAIL'}"
        )
    print(f"Overall analysis result: {'PASS' if all_ok else 'FAIL'}")
    print("-" * 78)


def run(args: argparse.Namespace) -> None:
    if args.analyze:
        run_analyze_mode(args)
        return

    config = build_config_from_args(args)
    symbols = parse_symbol_sequence(args.sequence)

    print_config_diagnostics(config, symbols)
    print_gain_diagnostics(args.music_gain, args.master_gain)
    print()

    fsk_mono, symbol_infos = generate_fsk_waveform(symbols, config)
    assert_finite(fsk_mono, "FSK waveform")

    print_symbol_table(symbol_infos)
    print()

    if not args.no_verify:
        ok = verify_symbols_exact_fft(fsk_mono, config, symbol_infos, tolerance_hz=args.verify_tolerance_hz)
        if not ok:
            raise RuntimeError(
                "Automatic FSK verification FAILED: a generated carrier does not match "
                "its expected symbol frequency. This indicates a generator bug; refusing "
                "to write output files."
            )

    # ---- FSK-only output (mono duplicated to stereo) ----
    fsk_stereo = np.column_stack([fsk_mono, fsk_mono])
    fsk_stereo_out = fsk_stereo * args.master_gain
    assert_finite(fsk_stereo_out, "FSK-only output (post master-gain)")
    fsk_report = compute_level_report(fsk_stereo_out)
    print_level_report("FSK-only", fsk_report)
    if fsk_report.clipped:
        raise RuntimeError(
            f"FSK-only output would clip (peak={fsk_report.max_abs:.6f} > 1.0). "
            "Reduce --fsk-amplitude and/or --master-gain and re-run."
        )
    write_wav_file(args.fsk_output, fsk_stereo_out, config.sample_rate, args.subtype)
    print(f"Wrote FSK-only WAV -> {args.fsk_output}")
    print()

    # ---- Music+FSK output (only if --music supplied) ----
    if args.music:
        if args.total_duration_s <= 0:
            raise ValueError(f"--total-duration-s must be positive, got {args.total_duration_s}.")
        if args.fsk_start_time_s < 0:
            raise ValueError(f"--fsk-start-time-s must be >= 0, got {args.fsk_start_time_s}.")

        total_samples = int(round(args.total_duration_s * config.sample_rate))
        fsk_start_sample = int(round(args.fsk_start_time_s * config.sample_rate))
        fsk_length = fsk_mono.shape[0]
        fsk_end_sample = fsk_start_sample + fsk_length  # exclusive

        if fsk_end_sample > total_samples:
            raise ValueError(
                f"--total-duration-s ({args.total_duration_s}s = {total_samples} samples) is too short "
                f"to contain the FSK block starting at --fsk-start-time-s ({args.fsk_start_time_s}s = "
                f"{fsk_start_sample} samples) with duration {fsk_length / config.sample_rate:.6f}s "
                f"({fsk_length} samples); the block would end at "
                f"{fsk_end_sample / config.sample_rate:.6f}s ({fsk_end_sample} samples), which exceeds "
                f"the requested total duration. Increase --total-duration-s and/or decrease "
                "--fsk-start-time-s, or shorten --sequence."
            )

        music_data, original_sr = load_music(args.music, config.sample_rate)
        music_data = prepare_stereo(music_data)
        music_data = fit_length_to(
            music_data, total_samples, label="music+fsk",
            target_description=f"the requested total duration (--total-duration-s {args.total_duration_s}s)",
        )

        # Place the FSK burst into an all-zero canvas spanning the FULL
        # output length, so the FSK tone is present ONLY inside its burst
        # window [fsk_start_sample, fsk_end_sample) - everywhere else in
        # the output is pure music with no FSK tone at all.
        fsk_canvas = np.zeros((total_samples, 2), dtype=np.float64)
        fsk_canvas[fsk_start_sample:fsk_end_sample, 0] = fsk_mono
        fsk_canvas[fsk_start_sample:fsk_end_sample, 1] = fsk_mono

        mixed = (music_data * args.music_gain) + fsk_canvas
        mixed = mixed * args.master_gain

        assert_finite(mixed, "Music+FSK output")
        mix_report = compute_level_report(mixed)
        print_level_report("Music+FSK", mix_report)
        print(
            f"[music+fsk] Total output duration : {args.total_duration_s:.6f}s ({total_samples} samples)"
        )
        print(
            f"[music+fsk] FSK burst window       : {args.fsk_start_time_s:.6f}s - "
            f"{fsk_end_sample / config.sample_rate:.6f}s (samples {fsk_start_sample}-{fsk_end_sample - 1})"
        )
        if mix_report.clipped:
            raise RuntimeError(
                f"Music+FSK output would clip (peak={mix_report.max_abs:.6f} > 1.0). "
                "Reduce --music-gain, --fsk-amplitude, and/or --master-gain and re-run."
            )
        write_wav_file(args.output, mixed, config.sample_rate, args.subtype)
        print(
            f"Wrote Music+FSK WAV -> {args.output} (original music sample rate was {original_sr} Hz; "
            f"total duration {args.total_duration_s:.3f}s, FSK burst starts at {args.fsk_start_time_s:.3f}s)"
        )
    else:
        print("No --music supplied; skipping Music+FSK output generation.")


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    try:
        run(args)
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
