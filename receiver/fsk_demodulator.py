#!/usr/bin/env python3
"""
4-FSK offline physical-layer demodulator (Audio Encryptor OVA).

This module reads a WAV recording (digitally generated, or eventually an
actual acoustic capture from the Maono PM421 microphone) and recovers the
4-FSK symbols produced by ``transmitter/fsk_transmitter.py``.

Physical-layer parameters (must match the transmitter exactly):
    Sample rate      : 96,000 Hz
    Symbol duration   : 100 ms  ->  9,600 samples/symbol
    Carriers          : 18000, 18500, 19000, 19500 Hz (uniform 500 Hz spacing;
                        CURRENT as of 2026-09-25: entire carrier set moved
                        down, retiring the previous 18.5/19.0/19.5/20.5 kHz
                        set entirely, see DEFAULT_CALIBRATION_DB comment)
    Mapping           : 18000->00, 18500->01, 19000->10, 19500->11

SCOPE - THIS IS STRICTLY A BASELINE PHYSICAL-LAYER SYMBOL DETECTOR.
The following are intentionally NOT implemented here:
    CRC32, MD5, SHA-256, encryption, FEC, Reed-Solomon, convolutional coding,
    interleaving, packet framing, preamble/synchronization recovery,
    adaptive modulation, machine learning, live microphone capture,
    WASAPI exclusive-mode audio I/O.

Design notes:
    * Detection is performed symbol-by-symbol (never a single global FFT of
      the whole recording), using a Goertzel-style narrowband resonator to
      measure the energy at each of the 4 candidate carrier frequencies.
    * A Hann window is applied to each symbol's samples before the Goertzel
      evaluation to reduce spectral leakage.
    * The detector never assumes equal carrier amplitude; the winning
      carrier is chosen by relative power comparison among the 4
      candidates, not by any fixed absolute threshold. Optional
      per-carrier equalization can be enabled with --equalize, and both
      raw and equalized energies are always reported when it is used.
    * Symbol timing: a COARSE TIMING SYNCHRONIZATION stage runs before the
      per-symbol Goertzel detector. It (1) band-pass filters the recording
      to the known FSK band, (2) measures short-time energy to find a
      sustained above-baseline region, and (3) refines the exact sample
      offset by scoring carrier-dominance/confidence over a window of
      symbols at every offset within a symbol period. The refined offset
      is then simply used to slice the mono signal before it is handed,
      unmodified, to the existing per-symbol Goertzel detector - the core
      detector itself is unchanged. Pass --no-sync to restore the old
      "assume sample 0 is symbol 0" behavior. Synchronization never uses
      --sequence/--known-sequence; that is verification-only, applied
      after demodulation.

Roadmap (not implemented here): capture.py -> synchronization (this file)
-> demodulation (this file) -> FEC -> CRC -> payload decoding.
"""

from __future__ import annotations

import argparse
import csv as csv_module
import json
import math
import sys
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, lfilter, sosfiltfilt

# --------------------------------------------------------------------------
# Defaults (must match transmitter/fsk_transmitter.py exactly)
# --------------------------------------------------------------------------

DEFAULT_SAMPLE_RATE: int = 96_000
DEFAULT_SYMBOL_DURATION_MS: float = 100.0
DEFAULT_CARRIERS_HZ: Tuple[float, float, float, float] = (18_000.0, 18_500.0, 19_000.0, 19_500.0)
DEFAULT_KNOWN_SEQUENCE: str = "00 01 10 11 00 10 11 01 11 00 01 10"
DEFAULT_AMBIGUOUS_THRESHOLD_DB: float = 3.0
DEFAULT_CHANNEL_MODE: str = "average"

# Timing synchronization defaults
# 500 Hz below the lowest carrier / 500 Hz above the highest carrier,
# matching the original safety margin used when the set was 18.5-20.5 kHz.
DEFAULT_SYNC_BAND_LOW_HZ: float = 17_500.0
DEFAULT_SYNC_BAND_HIGH_HZ: float = 20_000.0
DEFAULT_SYNC_BLOCK_MS: float = 5.0
DEFAULT_SYNC_THRESHOLD_DB: float = 6.0
DEFAULT_SYNC_MIN_ACTIVE_MS: float = 300.0
DEFAULT_SYNC_SEARCH_MARGIN_SYMBOLS: float = 0.5
DEFAULT_SYNC_SCORE_SYMBOLS: int = 20
DEFAULT_SYNC_CONFIDENCE_THRESHOLD_DB: float = 6.0
DEFAULT_SYNC_ACTIVE_FRACTION_FALLBACK: float = 0.95
# Confidence values are capped at this ceiling *only* for synchronization
# scoring (never for the reported per-symbol confidence). For a noiseless
# digitally generated signal, the "second highest" carrier power is pure
# floating-point rounding noise (~1e-10), so confidence_db swings wildly
# and meaninglessly between 100-150 dB depending on the exact sample
# offset - none of that variation is real signal information. Capping
# avoids the fine-offset search chasing that numerical noise instead of
# genuine carrier dominance (real acoustic recordings essentially never
# exceed this ceiling anyway, since a real noise floor is always present).
DEFAULT_SYNC_CONFIDENCE_CAP_DB: float = 60.0

# Fine-timing-optimization coarse-to-fine search resolutions, in samples:
# Stage 1 scans every 100 samples across the whole search range; Stage 2
# refines +/-100 samples around the Stage 1 winner in 10-sample steps;
# Stage 3 refines +/-10 samples around the Stage 2 winner sample-by-sample
# (exhaustive locally). This avoids scoring every one of the ~9600-14400
# candidate offsets at full resolution while still reaching an exact
# integer-sample answer.
DEFAULT_TIMING_STAGE_RESOLUTIONS: Tuple[int, int, int] = (100, 10, 1)

# --------------------------------------------------------------------------
# Channel equalization calibration (optional; see --equalize)
# --------------------------------------------------------------------------
# Measured from a controlled single-tone acoustic measurement over the same
# general speaker/microphone path as the acoustic regression recording.
# These are RELATIVE RECEIVED SPECTRAL LEVELS under that specific
# calibration setup - NOT absolute SPL, and NOT guaranteed to exactly
# characterize every future recording (measurement uncertainty is
# approximately +/-0.3 to +/-0.5 dB, and real acoustic conditions such as
# speaker/mic placement, room reflections, and temperature can drift
# between the calibration run and any given recording). Keys are carrier
# frequencies in Hz, values are measured dB (arbitrary reference).
#
# CURRENT carrier set (2026-09-25): 18000/18500/19000/19500 Hz. 20500 Hz
# is retired from the active modem and is not a calibration key.
#
# CALIBRATION HISTORY (most recent measurement pass wins; earlier rows are
# kept only as a record of prior attempts, and are NOT used by the code -
# only the values in the DEFAULT_CALIBRATION_DB dict below are live):
#   1. Original 18.5-20.0 kHz measurement: -48.0 / -45.3 / -53.5 / -56.4 dB
#   2. 20500 Hz placeholder / later 18.5-20.5 kHz pass: -63.4 / -64.5 /
#      -72.0 / -70.0 dB (superseded when the set moved to 18.0-19.5 kHz).
#   3. LATEST measurement pass (current): the four ACTIVE carriers under
#      the current acoustic test setup (uncertainty ~+/-0.5 to +/-1.0 dB):
#          18000 Hz = -67.2 dB
#          18500 Hz = -63.4 dB
#          19000 Hz = -64.5 dB
#          19500 Hz = -72.0 dB
#      18500 Hz is the strongest (least negative) measured value, so it is
#      the 0 dB reference (normalize_calibration() picks this automatically
#      - not hardcoded). Relative levels (recomputed, not hardcoded):
#      18000 Hz = -67.2-(-63.4) = -3.8 dB, 18500 Hz = 0.0 dB,
#      19000 Hz = -64.5-(-63.4) = -1.1 dB,
#      19500 Hz = -72.0-(-63.4) = -8.6 dB. Requested boosts
#      (+3.8 / +0.0 / +1.1 / +8.6 dB) are all under the 15 dB ceiling.
DEFAULT_CALIBRATION_DB: Dict[float, float] = {
    18000.0: -67.2,
    18500.0: -63.4,
    19000.0: -64.5,
    19500.0: -72.0,
}

# Safety ceiling (dB, power domain) on how large an equalization BOOST may
# be applied, regardless of what the calibration data implies. This exists
# because the calibration measurements above have real uncertainty and the
# acoustic channel can drift, so blindly trusting an arbitrarily large
# correction could do more harm than good. With the CURRENT (latest-pass)
# calibration, the largest REQUESTED boost is only ~8.6 dB (19500 Hz
# relative to the 18500 Hz reference) - comfortably under this 15 dB
# ceiling, so no carrier is clamped with the current measurements (this
# was not always true for earlier calibration passes - see the history
# above - which is exactly why this ceiling exists). Any
# correction that would exceed this ceiling is clamped, and clamping is
# always reported (never silent) - see compute_equalization_corrections.
DEFAULT_MAX_EQUALIZATION_DB: float = 15.0

_POWER_EPS: float = 1e-30


# --------------------------------------------------------------------------
# Configuration / data records
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReceiverConfig:
    """Immutable physical-layer configuration used by the demodulator."""

    sample_rate: int
    symbol_duration_ms: float
    carriers_hz: Tuple[float, ...]

    @property
    def samples_per_symbol(self) -> int:
        return int(round(self.symbol_duration_ms / 1000.0 * self.sample_rate))

    def validate(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {self.sample_rate}.")
        if self.symbol_duration_ms <= 0:
            raise ValueError(f"Symbol duration must be positive, got {self.symbol_duration_ms} ms.")
        if self.samples_per_symbol <= 0:
            raise ValueError("Computed samples/symbol is <= 0; check --sample-rate/--symbol-duration-ms.")
        if len(self.carriers_hz) < 2:
            raise ValueError("At least 2 candidate carrier frequencies are required.")
        nyquist = self.sample_rate / 2.0
        for freq in self.carriers_hz:
            if freq <= 0 or freq >= nyquist:
                raise ValueError(
                    f"Carrier frequency {freq} Hz is invalid for sample_rate={self.sample_rate} "
                    f"(must be in (0, {nyquist}))."
                )


@dataclass(frozen=True)
class SymbolResult:
    """Detection result for a single 100 ms symbol interval.

    `winner_freq`/`detected_bits`/`confidence_db` are the DECISION values
    actually used for the symbol (equalized when --equalize is active,
    raw otherwise) - this preserves existing behavior for all downstream
    code (known-sequence comparison, summary table, etc.) regardless of
    equalization mode. `raw_*`/`eq_*` fields are ALWAYS both populated
    (eq_* only when equalization is active) so raw and equalized results
    can be compared side by side for debugging (see requirement to never
    hide the raw measurements).
    """

    index: int
    start_sample: int
    end_sample: int  # inclusive
    raw_powers: Dict[float, float]
    eq_powers: Optional[Dict[float, float]]
    winner_freq: float
    detected_bits: str
    confidence_db: float
    ambiguous: bool
    raw_winner_freq: float = 0.0
    raw_confidence_db: float = 0.0
    eq_winner_freq: Optional[float] = None
    eq_confidence_db: Optional[float] = None
    expected_freq: Optional[float] = None
    expected_bits: Optional[str] = None
    passed: Optional[bool] = None


@dataclass(frozen=True)
class SyncResult:
    """Result of the coarse+fine timing synchronization stage.

    `detected_start_sample` is the final sample index (absolute, into the
    original mono signal) that the refined search believes is the start of
    symbol 0. `coarse_*` fields describe the band-energy-based region used
    as the search seed; `score`/`median_confidence_db`/`high_confidence_fraction`
    describe *why* `detected_start_sample` was chosen over other candidate
    offsets (see `refine_timing_offset` for the scoring formula).
    """

    detected_start_sample: int
    coarse_start_sample: int
    coarse_end_sample: int
    score: float
    median_confidence_db: float
    high_confidence_fraction: float
    symbols_scored: int
    confidence_threshold_db: float
    fallback_reason: Optional[str]
    block_duration_s: float
    block_times_s: np.ndarray
    block_energy: np.ndarray
    baseline_energy: float
    threshold_energy: float
    # Rich diagnostics from the fine-timing-optimization stage (see
    # `optimize_fine_timing`/`FineTimingResult` below). None only when
    # timing synchronization is skipped entirely (--no-sync).
    fine_timing: Optional["FineTimingResult"] = None


# --------------------------------------------------------------------------
# Symbol sequence parsing (self-contained; mirrors the transmitter's parser)
# --------------------------------------------------------------------------


def parse_symbol_sequence(sequence_str: str) -> List[str]:
    """Parse a space-separated or contiguous bit string into 2-bit symbols."""
    cleaned = "".join(sequence_str.split())
    if len(cleaned) == 0:
        raise ValueError("Symbol sequence is empty.")
    if len(cleaned) % 2 != 0:
        raise ValueError(f"Symbol sequence has odd length ({len(cleaned)}); 4-FSK needs 2 bits/symbol.")
    if any(c not in "01" for c in cleaned):
        raise ValueError(f"Symbol sequence contains non-binary characters: {cleaned!r}")
    return [cleaned[i : i + 2] for i in range(0, len(cleaned), 2)]


def carrier_bits_map(carriers_hz: Sequence[float]) -> Dict[float, str]:
    """Assign bit patterns to carriers by ascending frequency (matches the
    transmitter's index = int(bits, 2) convention)."""
    ordered = sorted(carriers_hz)
    n_bits = max(1, math.ceil(math.log2(len(ordered))))
    return {freq: format(i, f"0{n_bits}b") for i, freq in enumerate(ordered)}


# --------------------------------------------------------------------------
# Goertzel-style narrowband power detector
# --------------------------------------------------------------------------


def goertzel_power(samples: np.ndarray, target_freq: float, sample_rate: float) -> float:
    """Compute the (unnormalized) power of `samples` at `target_freq` using
    the Goertzel algorithm, implemented as a 2nd-order IIR recurrence via
    scipy.signal.lfilter for speed.

    This is mathematically the squared magnitude of the single-frequency
    DFT-style correlation term:
        X(k) = sum_n samples[n] * exp(-1j * 2*pi*k*n/N),   k = target_freq*N/sample_rate
    Goertzel computes the same quantity via the recurrence
        s[n] = x[n] + coeff*s[n-1] - s[n-2],   coeff = 2*cos(2*pi*k/N)
    which is a stable IIR filter with a=[1, -coeff, 1], b=[1].
    The formula is valid for any real k (not just integer bins), so it also
    works as a general narrowband resonator when the target frequency does
    not fall exactly on a DFT bin (e.g. due to modest frequency drift).

    Returns an unnormalized power value; only meaningful for *relative*
    comparisons between carriers evaluated over the same segment length.
    """
    n_samples = len(samples)
    if n_samples == 0:
        return 0.0
    bin_index = target_freq * n_samples / sample_rate
    omega = 2.0 * np.pi * bin_index / n_samples
    cos_omega = float(np.cos(omega))
    sin_omega = float(np.sin(omega))
    coeff = 2.0 * cos_omega

    s = lfilter([1.0], [1.0, -coeff, 1.0], samples)
    s_prev = s[-1]
    s_prev2 = s[-2] if n_samples >= 2 else 0.0

    real = s_prev - s_prev2 * cos_omega
    imag = s_prev2 * sin_omega
    return float(real * real + imag * imag)


def compute_carrier_powers(
    segment: np.ndarray, carriers_hz: Sequence[float], sample_rate: int, window: np.ndarray
) -> Dict[float, float]:
    """Apply the window and compute Goertzel power at every candidate carrier
    for one symbol's worth of samples."""
    windowed = segment * window
    return {freq: goertzel_power(windowed, freq, sample_rate) for freq in carriers_hz}


def compute_confidence_db(top_power: float, second_power: float) -> float:
    """Confidence metric: 10*log10(winner_power / second_highest_power).

    This is a *power* ratio (not amplitude), expressed in dB. Larger values
    mean the winning carrier is much stronger than the runner-up (a
    confident decision); values near 0 dB mean the top two candidates are
    nearly tied (an ambiguous decision).
    """
    return 10.0 * math.log10((top_power + _POWER_EPS) / (second_power + _POWER_EPS))


# --------------------------------------------------------------------------
# WAV loading / validation / channel selection
# --------------------------------------------------------------------------


def load_wav(path: str) -> Tuple[np.ndarray, int]:
    """Load a WAV file as float64 samples shaped (frames, channels)."""
    try:
        data, sample_rate = sf.read(path, always_2d=True, dtype="float64")
    except Exception as exc:
        raise ValueError(f"Failed to read WAV file {path!r}: {exc}") from exc
    return data, sample_rate


def validate_recording(data: np.ndarray, sample_rate: int, expected_sample_rate: int, samples_per_symbol: int) -> None:
    """Validate sample rate, channel count, finiteness, and minimum duration."""
    if not np.all(np.isfinite(data)):
        bad = int(np.sum(~np.isfinite(data)))
        raise ValueError(f"Recording contains {bad} NaN/Inf sample(s); refusing to demodulate.")
    if sample_rate != expected_sample_rate:
        raise ValueError(
            f"Recording sample rate is {sample_rate} Hz but the physical-layer parameters assume "
            f"{expected_sample_rate} Hz. Re-record/resample at {expected_sample_rate} Hz, or pass "
            f"--sample-rate {sample_rate} explicitly if that rate is intentional (bin alignment will "
            "be recalculated accordingly)."
        )
    channels = data.shape[1]
    if channels not in (1, 2):
        raise ValueError(f"Unsupported channel count: {channels}. Only mono or stereo recordings are supported.")
    if data.shape[0] < samples_per_symbol:
        raise ValueError(
            f"Recording has only {data.shape[0]} samples; at least {samples_per_symbol} "
            "(one full symbol) are required."
        )


def select_channel(data: np.ndarray, mode: str) -> Tuple[np.ndarray, str]:
    """Reduce (frames, channels) audio to a single mono channel for
    demodulation, explicitly reporting which channel(s) were used (never
    silently discarding a channel)."""
    channels = data.shape[1]
    if channels == 1:
        return data[:, 0].copy(), "Input is mono; using the single channel directly."
    if mode == "left":
        return data[:, 0].copy(), "Stereo input; using LEFT channel only (--channel-mode left)."
    if mode == "right":
        return data[:, 1].copy(), "Stereo input; using RIGHT channel only (--channel-mode right)."
    if mode == "average":
        return data.mean(axis=1), "Stereo input; using AVERAGE of L/R channels (--channel-mode average, default)."
    raise ValueError(f"Unknown --channel-mode {mode!r}; expected 'average', 'left', or 'right'.")


# --------------------------------------------------------------------------
# Timing synchronization (coarse band-energy detection + fine offset search)
#
# Pipeline (kept as clearly separate steps, per the module design):
#   1. audio loading            -> load_wav / select_channel (above)
#   2. preprocessing/band-pass  -> compute_band_energy_envelope
#   3. coarse detection          -> detect_coarse_region
#   4. offset refinement         -> refine_timing_offset
#   5. existing FSK demodulation -> compute_raw_power_table (unchanged, below)
#   6. verification/diagnostics  -> build_symbol_results / attach_expected_sequence (below)
# --------------------------------------------------------------------------


def compute_band_energy_envelope(
    mono: np.ndarray, sample_rate: int, band_low_hz: float, band_high_hz: float, block_ms: float
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Band-pass filter `mono` to the known FSK band and compute short-time
    (block) energy, i.e. a coarse envelope of "is there FSK-band energy
    here" over time.

    A 4th-order Butterworth band-pass (zero-phase, via sosfiltfilt) isolates
    17.5-20.0 kHz by default - a safe margin around the 4 known carriers
    (18.0-19.5 kHz) without being so wide that it admits much broadband
    music/noise energy.

    Returns:
        (block_energy, block_times_s, block_len_samples)
    """
    nyquist = sample_rate / 2.0
    if band_high_hz >= nyquist:
        raise ValueError(f"--sync-band-high ({band_high_hz} Hz) must be below Nyquist ({nyquist} Hz).")
    sos = butter(4, [band_low_hz, band_high_hz], btype="bandpass", fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sos, mono)

    block_len = max(1, int(round(sample_rate * block_ms / 1000.0)))
    num_blocks = len(filtered) // block_len
    if num_blocks == 0:
        raise ValueError("Recording is too short to compute a synchronization energy envelope.")
    trimmed = filtered[: num_blocks * block_len].reshape(num_blocks, block_len)
    block_energy = np.mean(trimmed**2, axis=1)
    block_times_s = (np.arange(num_blocks) * block_len) / sample_rate
    return block_energy, block_times_s, block_len


def _find_true_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return a list of (start_index, end_index_inclusive) for contiguous
    True runs in a boolean array."""
    runs: List[Tuple[int, int]] = []
    in_run = False
    run_start = 0
    for i, value in enumerate(mask):
        if value and not in_run:
            in_run = True
            run_start = i
        elif not value and in_run:
            in_run = False
            runs.append((run_start, i - 1))
    if in_run:
        runs.append((run_start, len(mask) - 1))
    return runs


def detect_coarse_region(
    block_energy: np.ndarray,
    block_times_s: np.ndarray,
    block_len_samples: int,
    block_ms: float,
    threshold_db: float,
    min_active_ms: float,
) -> Tuple[int, int, float, float, Optional[str]]:
    """Locate the strongest sustained above-baseline region in the band
    energy envelope.

    Baseline is the *median* block energy (robust to the desired signal
    occupying a minority of the recording). A block is "active" if its
    energy exceeds `baseline * 10**(threshold_db/10)`. Only runs of active
    blocks lasting at least `min_active_ms` are accepted (rejects brief
    noise spikes); among accepted runs, the one with the greatest total
    energy is selected.

    Fallback: if no baseline-relative region can be found (e.g. because the
    whole recording is uniformly "active", as with the clean digitally
    generated test files that contain no leading/trailing silence), the
    entire recording is treated as the candidate region and a reason string
    is returned so callers can report why.

    Returns:
        (coarse_start_sample, coarse_end_sample, baseline_energy, threshold_energy, fallback_reason)
    """
    baseline = float(np.median(block_energy))
    baseline_safe = baseline if baseline > _POWER_EPS else _POWER_EPS
    threshold = baseline_safe * (10.0 ** (threshold_db / 10.0))

    active_mask = block_energy > threshold
    active_fraction = float(np.mean(active_mask))

    min_run_blocks = max(1, int(round(min_active_ms / block_ms)))
    runs = [r for r in _find_true_runs(active_mask) if (r[1] - r[0] + 1) >= min_run_blocks]

    if not runs or active_fraction >= DEFAULT_SYNC_ACTIVE_FRACTION_FALLBACK:
        reason = (
            "no sustained above-baseline region found relative to the median block energy "
            f"(active fraction={active_fraction:.2f}); assuming the recording itself starts at/near "
            "the transmission (typical for clean digitally generated test files with no leading silence)."
        )
        return 0, len(block_energy) * block_len_samples - 1, baseline, threshold, reason

    best_run = max(runs, key=lambda r: float(np.sum(block_energy[r[0] : r[1] + 1])))
    start_sample = best_run[0] * block_len_samples
    end_sample = (best_run[1] + 1) * block_len_samples - 1
    return start_sample, end_sample, baseline, threshold, None


def build_sliding_carrier_power(
    segment: np.ndarray, carriers_hz: Sequence[float], sample_rate: int, samples_per_symbol: int
) -> Dict[float, np.ndarray]:
    """Compute, for every possible symbol-window start position within
    `segment`, the windowed Goertzel power at each candidate carrier - i.e.
    the same quantity `compute_carrier_powers` would give for a single
    fixed window, but evaluated at *every* sample offset simultaneously.

    This is the "efficient equivalent method" for testing all offsets
    0..samples_per_symbol-1 (and more): a sliding matched-filter
    correlation against a windowed complex exponential, computed via
    FFT-based convolution (scipy.signal.fftconvolve), which is far cheaper
    than re-running Goertzel independently for every offset.

    For a fixed frequency f and window w[k] (k=0..N-1):
        y[n] = sum_k w[k] * segment[n+k] * exp(-1j*2*pi*f*k/sample_rate)
        power[n] = |y[n]|**2
    which is exactly the Goertzel power of segment[n : n+N] with that window.

    Returns:
        {freq: power_array} where power_array[n] corresponds to a symbol
        window starting at local index n within `segment`
        (n = 0 .. len(segment) - samples_per_symbol).
    """
    n = samples_per_symbol
    window = np.hanning(n)
    k = np.arange(n)
    segment_c = segment.astype(np.complex128)

    powers: Dict[float, np.ndarray] = {}
    for freq in carriers_hz:
        kernel = window * np.exp(-1j * 2.0 * np.pi * freq * k / sample_rate)
        # Cross-correlation sum_k segment[n+k]*kernel[k] == convolve(segment, kernel[::-1])[n+N-1]
        conv = fftconvolve(segment_c, kernel[::-1], mode="valid")
        powers[freq] = np.abs(conv) ** 2
    return powers


@dataclass(frozen=True)
class TimingCandidate:
    """One scored candidate symbol-0 start offset evaluated by the fine
    timing optimizer (see `optimize_fine_timing`)."""

    offset_samples: int  # relative to the search origin (coarse_start - margin)
    absolute_start_sample: int  # absolute sample index into the original mono signal
    score: float
    median_confidence_db: float
    mean_confidence_db: float
    high_confidence_fraction: float
    ambiguous_symbol_count: int
    symbols_scored: int


@dataclass(frozen=True)
class FineTimingResult:
    """Full result of the FINE TIMING OPTIMIZATION stage: the winning
    offset plus enough bookkeeping to explain/plot/export *why* it won.

    This stage runs strictly AFTER coarse synchronization
    (`detect_coarse_region`) and strictly BEFORE symbol segmentation /
    Goertzel demodulation. It never inspects --sequence/--known-sequence.
    """

    coarse_start_sample: int
    search_origin_sample: int
    search_range_samples: int
    stage_resolutions: Tuple[int, ...]
    best: TimingCandidate
    confidence_threshold_db: float
    ambiguous_threshold_db: float
    # Every candidate evaluated across all stages (deduplicated by offset,
    # sorted ascending), kept for --timing-csv / --timing-plot.
    all_candidates: Tuple[TimingCandidate, ...]


def score_timing_candidate(
    power_arrays: Dict[float, np.ndarray],
    local_start_idx: int,
    carriers_hz: Sequence[float],
    n: int,
    max_local_start: int,
    score_window_symbols: int,
    confidence_cap_db: float,
    sync_confidence_threshold_db: float,
    ambiguous_threshold_db: float,
) -> Optional[Tuple[float, float, float, float, int, int]]:
    """Compute the timing-quality score for one candidate symbol-0 start,
    using ONLY signal-derived quantities (carrier power / confidence /
    ambiguity) - never the known/expected bit sequence.

    For up to `score_window_symbols` consecutive, complete symbol windows
    starting at `local_start_idx` (fewer near the end of the available
    data), this:
        1. Ranks the precomputed per-carrier powers (winner vs. runner-up).
        2. Computes confidence_db = 10*log10(winner_power/runner_up_power)
           (the SAME metric the main detector reports), capped at
           `confidence_cap_db`. The cap exists because a noiseless
           synthetic signal's runner-up power is pure floating-point
           rounding noise, which would otherwise make confidence swing
           meaninglessly by tens of dB between adjacent sample offsets and
           dominate the score with numerical artifacts rather than real
           carrier separation (see DEFAULT_SYNC_CONFIDENCE_CAP_DB docstring).
        3. Aggregates with ROBUST statistics (median, not mean, as the
           primary driver) so a single extremely confident symbol cannot by
           itself make a badly-misaligned offset look good.

    Returns (score, median_conf, mean_conf, high_confidence_fraction,
    ambiguous_count, symbols_scored), or None if zero complete symbols are
    available for this candidate (e.g. right at the end of the recording).
    """
    confidences: List[float] = []
    for j in range(score_window_symbols):
        local_idx = local_start_idx + j * n
        if local_idx > max_local_start:
            break
        powers_here = sorted((power_arrays[f][local_idx] for f in carriers_hz), reverse=True)
        second = powers_here[1] if len(powers_here) > 1 else 0.0
        confidences.append(min(compute_confidence_db(powers_here[0], second), confidence_cap_db))

    finite_confidences = [c for c in confidences if math.isfinite(c)]
    if not finite_confidences:
        return None

    median_conf = float(np.median(finite_confidences))
    mean_conf = float(np.mean(finite_confidences))
    high_fraction = sum(1 for c in finite_confidences if c >= sync_confidence_threshold_db) / len(finite_confidences)
    ambiguous_count = sum(1 for c in finite_confidences if c < ambiguous_threshold_db)

    # Timing-quality score: median confidence (robust to one outlier symbol)
    # scaled by the fraction of symbols that clear the "high confidence"
    # bar. A correctly aligned offset should have MOST symbols both
    # confident AND unambiguous; an offset that straddles two real symbols
    # degrades many symbols at once, which this formula penalizes twice
    # (lower median AND lower fraction) - deliberately not just "total
    # energy", which a misaligned window can still have plenty of.
    score = median_conf * high_fraction

    return score, median_conf, mean_conf, high_fraction, ambiguous_count, len(finite_confidences)


def _evaluate_timing_candidates(
    power_arrays: Dict[float, np.ndarray],
    region_lo: int,
    offsets: Sequence[int],
    carriers_hz: Sequence[float],
    n: int,
    max_local_start: int,
    score_window_symbols: int,
    confidence_cap_db: float,
    sync_confidence_threshold_db: float,
    ambiguous_threshold_db: float,
) -> List[TimingCandidate]:
    """Score a batch of candidate offsets (relative to `region_lo`'s owning
    search origin) against precomputed sliding carrier power arrays (no new
    FFT/Goertzel work is performed here - only cheap sorting/statistics)."""
    results: List[TimingCandidate] = []
    for offset in offsets:
        local_idx = (region_lo + offset) - region_lo  # == offset; kept explicit for clarity
        if local_idx < 0 or local_idx > max_local_start:
            continue
        scored = score_timing_candidate(
            power_arrays, local_idx, carriers_hz, n, max_local_start,
            score_window_symbols, confidence_cap_db, sync_confidence_threshold_db, ambiguous_threshold_db,
        )
        if scored is None:
            continue
        score, median_conf, mean_conf, high_fraction, ambiguous_count, n_scored = scored
        results.append(
            TimingCandidate(
                offset_samples=offset,
                absolute_start_sample=region_lo + offset,
                score=score,
                median_confidence_db=median_conf,
                mean_confidence_db=mean_conf,
                high_confidence_fraction=high_fraction,
                ambiguous_symbol_count=ambiguous_count,
                symbols_scored=n_scored,
            )
        )
    return results


def _best_candidate(candidates: Sequence[TimingCandidate], tie_tolerance_relative: float = 1e-3) -> TimingCandidate:
    """Pick the best-scoring candidate, breaking near-ties in favor of the
    SMALLEST offset (the first one encountered when iterating in ascending
    offset order) - the most conservative/parsimonious choice, and the same
    tie-breaking policy used throughout this module's synchronization code."""
    ordered = sorted(candidates, key=lambda c: c.offset_samples)
    best = ordered[0]
    for cand in ordered[1:]:
        required_improvement = max(abs(best.score) * tie_tolerance_relative, 1e-9)
        if cand.score > best.score + required_improvement:
            best = cand
    return best


def optimize_fine_timing(
    mono: np.ndarray,
    config: ReceiverConfig,
    coarse_start_sample: int,
    search_margin_symbols: float,
    score_window_symbols: int,
    sync_confidence_threshold_db: float,
    ambiguous_threshold_db: float,
    confidence_cap_db: float = DEFAULT_SYNC_CONFIDENCE_CAP_DB,
    stage_resolutions: Tuple[int, ...] = DEFAULT_TIMING_STAGE_RESOLUTIONS,
) -> FineTimingResult:
    """FINE TIMING OPTIMIZATION stage: given the approximate coarse start
    from band-energy detection, find the exact integer sample offset that
    best aligns symbol 0 - WITHOUT ever consulting the known/expected bit
    sequence (only carrier-power-derived confidence/ambiguity statistics).

    Search space: at least one full symbol period (samples_per_symbol =
    9600 by default), widened backwards by `search_margin_symbols` to
    tolerate the coarse stage's block-quantization slack (the true start
    can fall slightly before the detected coarse block boundary).

    Efficient coarse-to-fine strategy (avoids scoring all ~9600-14400
    candidates at full resolution):
        Stage 1: every `stage_resolutions[0]` samples (default 100) across
                 the ENTIRE search range -> coarse best.
        Stage 2: every `stage_resolutions[1]` samples (default 10) within
                 +/- stage_resolutions[0] of the Stage 1 best -> refined best.
        Stage 3: every `stage_resolutions[2]` sample (default 1, i.e.
                 exhaustive) within +/- stage_resolutions[1] of the Stage 2
                 best -> final integer-sample best.
    Each stage reuses the SAME precomputed sliding-Goertzel power arrays
    (`build_sliding_carrier_power`, one FFT-based convolution per carrier
    for the whole search region) - no FFT/Goertzel work is repeated per
    candidate or per stage; only cheap sorting/statistics are recomputed.

    This 3-stage grid is a "different efficient strategy" than scoring
    every single sample offset, but is still exhaustive within each
    successively narrower window, so it will not silently skip the true
    optimum as long as the score landscape is unimodal near it (true for
    real FSK symbol boundaries, since misalignment degrades confidence
    monotonically as the window drifts across a boundary).
    """
    n = config.samples_per_symbol
    margin_samples = int(round(search_margin_symbols * n))
    search_origin = max(0, coarse_start_sample - margin_samples)
    search_range_samples = margin_samples + n  # always >= n, satisfying "search >= one full symbol period"

    region_lo = search_origin
    region_hi = min(len(mono), search_origin + (search_range_samples - 1) + score_window_symbols * n)
    segment = mono[region_lo:region_hi]
    if len(segment) < n:
        raise ValueError(
            "Not enough samples after the coarse synchronization region to run fine timing optimization "
            f"(need at least {n} samples, have {len(segment)}). Try a shorter --sync-min-active-ms "
            "or check the recording."
        )

    power_arrays = build_sliding_carrier_power(segment, config.carriers_hz, config.sample_rate, n)
    max_local_start = len(segment) - n
    # Offsets are clamped so every candidate has a fully in-bounds symbol window.
    max_offset = min(search_range_samples - 1, max_local_start)

    def eval_offsets(offsets: Sequence[int]) -> List[TimingCandidate]:
        clamped = sorted({max(0, min(max_offset, o)) for o in offsets})
        return _evaluate_timing_candidates(
            power_arrays, region_lo, clamped, config.carriers_hz, n, max_local_start,
            score_window_symbols, confidence_cap_db, sync_confidence_threshold_db, ambiguous_threshold_db,
        )

    step1, step2, step3 = stage_resolutions

    # Stage 1: coarse grid across the full search range (plus the exact
    # right-hand boundary, so the last candidate is never silently skipped).
    stage1_offsets = list(range(0, max_offset + 1, step1))
    if stage1_offsets[-1] != max_offset:
        stage1_offsets.append(max_offset)
    stage1_candidates = eval_offsets(stage1_offsets)
    if not stage1_candidates:
        raise ValueError("Fine timing optimization failed: no candidate offset could be scored in Stage 1.")
    stage1_best = _best_candidate(stage1_candidates)

    # Stage 2: refine +/- one Stage-1 step, at Stage-2 resolution.
    stage2_offsets = list(range(stage1_best.offset_samples - step1, stage1_best.offset_samples + step1 + 1, step2))
    stage2_candidates = eval_offsets(stage2_offsets)
    stage2_best = _best_candidate(stage2_candidates) if stage2_candidates else stage1_best

    # Stage 3: refine +/- one Stage-2 step, sample-by-sample (exhaustive locally).
    stage3_offsets = list(range(stage2_best.offset_samples - step2, stage2_best.offset_samples + step2 + 1, step3))
    stage3_candidates = eval_offsets(stage3_offsets)
    stage3_best = _best_candidate(stage3_candidates) if stage3_candidates else stage2_best

    all_by_offset: Dict[int, TimingCandidate] = {}
    for cand in (*stage1_candidates, *stage2_candidates, *stage3_candidates):
        all_by_offset[cand.offset_samples] = cand
    all_candidates = tuple(all_by_offset[k] for k in sorted(all_by_offset))

    return FineTimingResult(
        coarse_start_sample=coarse_start_sample,
        search_origin_sample=search_origin,
        search_range_samples=search_range_samples,
        stage_resolutions=stage_resolutions,
        best=stage3_best,
        confidence_threshold_db=sync_confidence_threshold_db,
        ambiguous_threshold_db=ambiguous_threshold_db,
        all_candidates=all_candidates,
    )


def synchronize(
    mono: np.ndarray,
    config: ReceiverConfig,
    band_low_hz: float,
    band_high_hz: float,
    block_ms: float,
    threshold_db: float,
    min_active_ms: float,
    search_margin_symbols: float,
    score_window_symbols: int,
    sync_confidence_threshold_db: float,
    ambiguous_threshold_db: float = DEFAULT_AMBIGUOUS_THRESHOLD_DB,
    confidence_cap_db: float = DEFAULT_SYNC_CONFIDENCE_CAP_DB,
    stage_resolutions: Tuple[int, ...] = DEFAULT_TIMING_STAGE_RESOLUTIONS,
) -> SyncResult:
    """Run the full pipeline - COARSE SYNCHRONIZATION (band-energy region
    detection) followed by FINE TIMING OPTIMIZATION (coarse-to-fine offset
    search) - and return a `SyncResult` describing the detected start and
    why it was chosen. Neither stage looks at any known/expected bit
    sequence; that is verification-only and happens after demodulation."""
    block_energy, block_times_s, block_len_samples = compute_band_energy_envelope(
        mono, config.sample_rate, band_low_hz, band_high_hz, block_ms
    )
    coarse_start, coarse_end, baseline, threshold, fallback_reason = detect_coarse_region(
        block_energy, block_times_s, block_len_samples, block_ms, threshold_db, min_active_ms
    )
    fine = optimize_fine_timing(
        mono, config, coarse_start, search_margin_symbols, score_window_symbols,
        sync_confidence_threshold_db, ambiguous_threshold_db, confidence_cap_db, stage_resolutions,
    )
    best = fine.best
    return SyncResult(
        detected_start_sample=best.absolute_start_sample,
        coarse_start_sample=coarse_start,
        coarse_end_sample=coarse_end,
        score=best.score,
        median_confidence_db=best.median_confidence_db,
        high_confidence_fraction=best.high_confidence_fraction,
        symbols_scored=best.symbols_scored,
        confidence_threshold_db=sync_confidence_threshold_db,
        fallback_reason=fallback_reason,
        block_duration_s=block_ms / 1000.0,
        block_times_s=block_times_s,
        block_energy=block_energy,
        baseline_energy=baseline,
        threshold_energy=threshold,
        fine_timing=fine,
    )


def print_sync_report(sync: SyncResult, sample_rate: int) -> None:
    """Print the required TIMING SYNCHRONIZATION diagnostic block."""
    print("=" * 60)
    print("TIMING SYNCHRONIZATION")
    print("=" * 60)
    if sync.fallback_reason:
        print(f"NOTE: {sync.fallback_reason}")
    print(f"Coarse region (band energy)  : {sync.coarse_start_sample} - {sync.coarse_end_sample} samples "
          f"({sync.coarse_start_sample / sample_rate:.6f}s - {sync.coarse_end_sample / sample_rate:.6f}s)")
    print(f"Detected transmission start : {sync.detected_start_sample} samples")
    print(f"Detected start time         : {sync.detected_start_sample / sample_rate:.6f} s")
    print(f"Timing offset               : {sync.detected_start_sample} samples")
    print(f"Synchronization score       : {sync.score:.3f} (median_confidence_dB x high_confidence_fraction)")
    print(f"Estimated transmission end  : {sync.coarse_end_sample} samples ({sync.coarse_end_sample / sample_rate:.6f} s)")
    print(f"Confidence                  : {sync.high_confidence_fraction * 100.0:.1f}% of {sync.symbols_scored} "
          f"scored symbols >= {sync.confidence_threshold_db:.1f} dB (median confidence "
          f"{sync.median_confidence_db:.2f} dB)")
    print("=" * 60)


def maybe_plot_sync(path: str, sync: SyncResult, sample_rate: int) -> None:
    """Optional diagnostic plot: band-energy envelope vs. time with the
    detected transmission start/baseline/threshold marked. matplotlib is
    only imported here, so it stays an optional dependency."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is not installed; run '.\\.venv\\Scripts\\python.exe -m pip install matplotlib' "
            "to use --plot-sync, or omit --plot-sync."
        ) from exc

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sync.block_times_s, sync.block_energy, label="Band energy (17.5-20 kHz)", color="tab:blue")
    ax.axhline(sync.baseline_energy, color="tab:gray", linestyle=":", label="Baseline (median)")
    ax.axhline(sync.threshold_energy, color="tab:orange", linestyle="--", label="Active threshold")
    ax.axvline(sync.detected_start_sample / sample_rate, color="tab:red", linestyle="-", label="Detected start")
    ax.axvline(sync.coarse_end_sample / sample_rate, color="tab:green", linestyle="--", label="Estimated end")
    ax.set_yscale("log")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Band energy (arbitrary units, log scale)")
    ax.set_title("Coarse timing synchronization: FSK-band energy vs. time")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote synchronization diagnostic plot -> {path}")


def print_fine_timing_report(fine: FineTimingResult, sample_rate: int) -> None:
    """Print the FINE TIMING OPTIMIZATION diagnostic block (only shown with
    --timing-diagnostics). Reports the coarse-to-fine search itself, kept
    strictly separate from the coarse band-energy report above and from the
    demodulation/known-sequence sections that follow."""
    best = fine.best
    step1, step2, step3 = fine.stage_resolutions
    print()
    print("=" * 60)
    print("FINE TIMING OPTIMIZATION")
    print("=" * 60)
    print()
    print("Coarse start:")
    print(f"{fine.coarse_start_sample} samples ({fine.coarse_start_sample / sample_rate:.6f} s)")
    print()
    print("Search range:")
    print(
        f"{fine.search_origin_sample} - {fine.search_origin_sample + fine.search_range_samples - 1} samples "
        f"({fine.search_range_samples} candidate offsets)"
    )
    print()
    print("Stage 1 resolution:")
    print(f"{step1} samples/step (full search range)")
    print()
    print("Stage 2 resolution:")
    print(f"{step2} samples/step (+/-{step1} samples around Stage 1 best)")
    print()
    print("Stage 3 resolution:")
    print(f"{step3} sample/step (+/-{step2} samples around Stage 2 best; exhaustive)")
    print()
    print("Best fine offset:")
    print(f"{best.offset_samples} samples (relative to search origin {fine.search_origin_sample})")
    print()
    print("Final synchronized start:")
    print(f"{best.absolute_start_sample} samples ({best.absolute_start_sample / sample_rate:.6f} s)")
    print()
    print("Timing score:")
    print(f"{best.score:.3f} (median_confidence_dB x high_confidence_fraction)")
    print()
    print("Median confidence:")
    print(f"{best.median_confidence_db:.2f} dB (mean {best.mean_confidence_db:.2f} dB)")
    print()
    print("Ambiguous symbols:")
    print(f"{best.ambiguous_symbol_count}/{best.symbols_scored} (< {fine.ambiguous_threshold_db:.1f} dB)")
    print()
    print("=" * 60)


def write_timing_csv(path: str, fine: FineTimingResult, sample_rate: int) -> None:
    """Write every candidate offset evaluated by the fine timing optimizer
    (across all 3 search stages) to CSV, per --timing-csv."""
    fieldnames = [
        "offset_samples", "absolute_start_sample", "start_time_s", "timing_score",
        "median_confidence_db", "mean_confidence_db", "ambiguous_symbol_count", "symbols_scored",
    ]
    with open(path, "w", newline="") as fh:
        writer = csv_module.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for cand in fine.all_candidates:
            writer.writerow(
                {
                    "offset_samples": cand.offset_samples,
                    "absolute_start_sample": cand.absolute_start_sample,
                    "start_time_s": cand.absolute_start_sample / sample_rate,
                    "timing_score": cand.score,
                    "median_confidence_db": cand.median_confidence_db,
                    "mean_confidence_db": cand.mean_confidence_db,
                    "ambiguous_symbol_count": cand.ambiguous_symbol_count,
                    "symbols_scored": cand.symbols_scored,
                }
            )
    print(f"\nWrote fine timing optimization CSV -> {path}")


def maybe_plot_timing(path: str, fine: FineTimingResult) -> None:
    """Optional diagnostic plot: timing-quality score vs. candidate offset,
    with the selected offset clearly marked. matplotlib is only imported
    here, so it stays an optional dependency (per --timing-plot)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is not installed; run '.\\.venv\\Scripts\\python.exe -m pip install matplotlib' "
            "to use --timing-plot, or omit --timing-plot."
        ) from exc

    offsets = [c.offset_samples for c in fine.all_candidates]
    scores = [c.score for c in fine.all_candidates]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(offsets, scores, marker="o", linestyle="none", markersize=3, color="tab:blue", label="Evaluated candidates")
    ax.axvline(fine.best.offset_samples, color="tab:red", linestyle="-", label="Selected offset")
    ax.scatter([fine.best.offset_samples], [fine.best.score], color="tab:red", zorder=5, s=40)
    ax.set_xlabel("Timing offset (samples, relative to search origin)")
    ax.set_ylabel("Timing quality score (median confidence dB x high-confidence fraction)")
    ax.set_title("Fine timing optimization: score vs. candidate offset")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote fine timing optimization plot -> {path}")


# --------------------------------------------------------------------------
# Core demodulation
# --------------------------------------------------------------------------


def compute_raw_power_table(
    mono: np.ndarray, config: ReceiverConfig, quiet: bool = False
) -> Tuple[List[Tuple[int, int, int, Dict[float, float]]], np.ndarray]:
    """Symbol-by-symbol Goertzel power computation (never a single global FFT).

    Assumes the first sample of `mono` is aligned to the start of symbol 0
    (see module docstring). Any trailing samples that do not form a full
    symbol are reported (unless ``quiet=True``) and ignored.

    ``quiet=True`` is used by the LIVE MICROPHONE receiver's continuous
    rolling-buffer search (``receiver/receiver.py``'s ``LiveFrameSearch``),
    which calls this function every search hop (roughly every 0.5s) on a
    buffer whose length is essentially never an exact multiple of one
    symbol's sample count - the trailing remainder is completely routine
    there (it is simply "not yet enough new audio for one more symbol",
    not a synchronization problem), so printing this note every hop would
    just flood the terminal during normal listening. Offline/one-shot
    callers (single pass over a complete recording) keep the note visible
    by default, where it remains a rare, genuinely informative one-off
    diagnostic.

    Returns:
        (entries, power_matrix) where entries is a list of
        (index, start_sample, end_sample, {freq: power}) tuples and
        power_matrix has shape (num_symbols, len(carriers_hz)).
    """
    n = config.samples_per_symbol
    total = mono.shape[0]
    num_symbols = total // n
    leftover = total - num_symbols * n

    if num_symbols == 0:
        raise ValueError("Recording does not contain even one full symbol.")
    if leftover > 0 and not quiet:
        leftover_ms = leftover / config.sample_rate * 1000.0
        print(
            f"NOTE: ignoring trailing {leftover} sample(s) (~{leftover_ms:.2f} ms); insufficient for a "
            "full symbol. Timing synchronization is out of scope for this stage (see module docstring)."
        )

    window = np.hanning(n)
    matrix = np.zeros((num_symbols, len(config.carriers_hz)), dtype=np.float64)
    entries: List[Tuple[int, int, int, Dict[float, float]]] = []

    for i in range(num_symbols):
        start = i * n
        end = start + n - 1
        segment = mono[start : end + 1]
        powers = compute_carrier_powers(segment, config.carriers_hz, config.sample_rate, window)
        matrix[i, :] = [powers[freq] for freq in config.carriers_hz]
        entries.append((i, start, end, powers))

    return entries, matrix


def load_calibration(path: Optional[str]) -> Dict[float, float]:
    """Load a per-carrier calibration table (Hz -> measured dB) from a JSON
    file such as:
        {"18000": -67.2, "18500": -63.4, "19000": -64.5, "19500": -72.0}
    or fall back to the built-in `DEFAULT_CALIBRATION_DB` if `path` is None.

    Returned values are the raw MEASURED levels exactly as given/loaded;
    normalization to the strongest carrier happens separately (see
    `normalize_calibration`), and no calibration file is required for
    normal --equalize operation (this function's default IS the built-in
    calibration).
    """
    if path is None:
        return dict(DEFAULT_CALIBRATION_DB)
    try:
        with open(path, "r") as fh:
            raw = json.load(fh)
    except Exception as exc:
        raise ValueError(f"Failed to read --calibration-file {path!r}: {exc}") from exc
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f"--calibration-file {path!r} must be a non-empty JSON object mapping frequency "
            'strings (Hz) to dB values, e.g. {"18000": -67.2, "18500": -63.4}.'
        )
    try:
        calibration = {float(freq_str): float(value) for freq_str, value in raw.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"--calibration-file {path!r} must map frequency strings (Hz) to numeric dB values."
        ) from exc
    if not all(math.isfinite(v) for v in calibration.values()):
        raise ValueError(f"--calibration-file {path!r} contains a non-finite dB value.")
    return calibration


def normalize_calibration(calibration_db: Dict[float, float]) -> Dict[float, float]:
    """Normalize a measured calibration table to the STRONGEST carrier
    (0 dB reference):
        relative_db[f] = calibration_db[f] - max(calibration_db.values())
    so the strongest carrier is always 0 dB and every other carrier is
    <= 0 dB (how much weaker it was measured, relative to the best)."""
    if not calibration_db:
        raise ValueError("Calibration table is empty; cannot normalize.")
    reference = max(calibration_db.values())
    return {freq: value - reference for freq, value in calibration_db.items()}


def compute_equalization_corrections(
    relative_db: Dict[float, float], max_correction_db: float
) -> Tuple[Dict[float, float], Dict[float, float], Dict[float, bool]]:
    """Turn a normalized (0-dB-referenced) calibration table into per-carrier
    POWER-domain correction factors, clamped to a safety ceiling.

    The Goertzel detector's output is a POWER (energy-like, squared
    magnitude) quantity, not an amplitude/RMS quantity. A carrier measured
    `relative_db` dB weaker than the reference therefore needs a POWER gain
    of:
        correction_factor = 10 ** (-relative_db / 10)
    Note the /10 (power-domain dB), NOT /20 (which would only be correct
    for an amplitude/RMS-domain quantity - Goertzel power is not that).

    The requested boost (in dB) is `-relative_db` (always >= 0, since
    `relative_db` is normalized to be <= 0 for every carrier - see
    `normalize_calibration`). This is clamped to `max_correction_db` to
    avoid an arbitrarily large correction if calibration uncertainty or
    channel drift make the measured calibration inaccurate for a given
    recording; any clamped carrier is reported (never silently exceeded).

    Returns:
        (correction_db, correction_factor, was_clamped) - all keyed by
        carrier frequency. `correction_db` is the ACTUALLY APPLIED
        (post-clamp) correction in dB; `correction_factor` is the
        corresponding linear power multiplier (== 10**(correction_db/10)).
    """
    correction_db: Dict[float, float] = {}
    correction_factor: Dict[float, float] = {}
    was_clamped: Dict[float, bool] = {}
    for freq, rel_db in relative_db.items():
        requested_db = -rel_db  # boost needed to compensate the measured attenuation
        clamped_db = min(requested_db, max_correction_db)
        was_clamped[freq] = clamped_db < requested_db - 1e-9
        correction_db[freq] = clamped_db + 0.0  # normalize signed zero (-0.0 -> 0.0) for clean display
        correction_factor[freq] = 10.0 ** (clamped_db / 10.0)
    return correction_db, correction_factor, was_clamped


def apply_channel_equalization(
    raw_powers: Dict[float, float], correction_factor: Dict[float, float]
) -> Dict[float, float]:
    """Apply calibration-based per-carrier equalization to raw Goertzel
    POWER values:
        equalized_power[f] = raw_power[f] * correction_factor[f]

    `correction_factor` must already be a linear POWER-domain multiplier
    (see `compute_equalization_corrections`); this function performs no
    dB<->linear conversion itself. It is intentionally a small, isolated
    function so it can later be swapped for an automated/adaptive
    calibration system without touching the rest of the detector."""
    return {freq: raw_powers[freq] * correction_factor.get(freq, 1.0) for freq in raw_powers}


def print_calibration_report(
    calibration_db: Dict[float, float],
    relative_db: Dict[float, float],
    correction_db: Dict[float, float],
    was_clamped: Dict[float, bool],
    max_correction_db: float,
    calibration_source: str,
) -> None:
    """Print the CHANNEL EQUALIZATION diagnostic block (shown whenever
    --equalize is active). Makes the distinction between the MEASURED
    channel response (calibration input), the REQUESTED (pre-clamp) boost
    implied by that measurement, and the APPLIED (post-clamp) power
    correction explicit - so a large requested boost that gets clamped is
    never misreported as if it were fully applied.

    'Requested' is derived directly from `relative_db` (requested_db =
    -relative_db, the boost needed to fully compensate the measured
    attenuation, before any safety-ceiling clamping) - this is purely a
    reporting/display computation and does not alter or duplicate the
    clamping logic itself, which remains solely in
    compute_equalization_corrections."""
    print()
    print("=" * 60)
    print("CHANNEL EQUALIZATION")
    print("=" * 60)
    print(f"\nCalibration source: {calibration_source}")
    print(f"Maximum applied correction: {max_correction_db:.1f} dB (power domain; see --max-equalization-db)")
    print("\nCalibration:\n")
    print(f"{'Frequency':<12}{'Measured':>12}{'Relative':>12}{'Requested':>13}{'Applied':>12}")
    for freq in sorted(calibration_db):
        measured = calibration_db[freq]
        relative = relative_db[freq]
        requested = -relative  # pre-clamp boost implied by the measurement, before the safety ceiling
        applied = correction_db[freq]  # ACTUALLY applied (post-clamp) - see compute_equalization_corrections
        clamp_note = f"  (clamped from +{requested:.1f} dB)" if was_clamped[freq] else ""
        print(
            f"{int(freq):>7} Hz  {measured:8.1f} dB {relative:9.1f} dB "
            f"{requested:+10.1f} dB {applied:+9.1f} dB{clamp_note}"
        )
    print(
        "\nNOTE: 'Measured'/'Relative' are the calibration inputs (dB). 'Requested' is the "
        "POWER-domain boost implied by 'Relative' before any clamping (requested_db = "
        "-relative_db). 'Applied' is the boost ACTUALLY used on Goertzel power "
        "(corrected_power = raw_power * 10**(applied_db/10)) after clamping to the "
        f"{max_correction_db:.1f} dB safety ceiling - when 'Requested' exceeds the ceiling, "
        "'Applied' is capped and marked '(clamped from ...)'; the receiver never reports a "
        "clamped correction as if it were the full requested value. These are calibration "
        "measurements with real uncertainty (see comments above DEFAULT_CALIBRATION_DB), not "
        "exact absolute channel-transfer measurements."
    )
    print("=" * 60)


def build_symbol_results(
    entries: Sequence[Tuple[int, int, int, Dict[float, float]]],
    carriers_bits: Dict[float, str],
    correction_factor: Optional[Dict[float, float]],
    ambiguous_threshold_db: float,
) -> List[SymbolResult]:
    """Turn raw per-symbol carrier powers into ranked detection results.

    The winning carrier is always chosen by *relative* comparison among the
    4 candidates (highest power wins) - never by a fixed absolute
    threshold - so unequal carrier attenuation from the acoustic channel
    does not by itself cause misdetection.

    Both RAW and (when `correction_factor` is given) EQUALIZED powers,
    winners, and confidences are always computed and stored, so the two
    can be compared side by side - equalization never hides the raw
    measurements. The DECISION fields (`winner_freq`/`detected_bits`/
    `confidence_db`) use the equalized values when equalization is active,
    and the raw values otherwise - this is the only place equalization
    actually affects the outcome.
    """
    results: List[SymbolResult] = []
    for index, start, end, raw_powers in entries:
        ranked_raw = sorted(raw_powers.items(), key=lambda kv: kv[1], reverse=True)
        raw_winner_freq, raw_winner_power = ranked_raw[0]
        raw_second_power = ranked_raw[1][1] if len(ranked_raw) > 1 else 0.0
        raw_confidence_db = compute_confidence_db(raw_winner_power, raw_second_power)

        if correction_factor is not None:
            eq_powers: Optional[Dict[float, float]] = apply_channel_equalization(raw_powers, correction_factor)
            ranked_eq = sorted(eq_powers.items(), key=lambda kv: kv[1], reverse=True)
            eq_winner_freq, eq_winner_power = ranked_eq[0]
            eq_second_power = ranked_eq[1][1] if len(ranked_eq) > 1 else 0.0
            eq_confidence_db: Optional[float] = compute_confidence_db(eq_winner_power, eq_second_power)
            decision_winner_freq, decision_confidence_db = eq_winner_freq, eq_confidence_db
        else:
            eq_powers = None
            eq_winner_freq = None
            eq_confidence_db = None
            decision_winner_freq, decision_confidence_db = raw_winner_freq, raw_confidence_db

        ambiguous = decision_confidence_db < ambiguous_threshold_db

        results.append(
            SymbolResult(
                index=index,
                start_sample=start,
                end_sample=end,
                raw_powers=raw_powers,
                eq_powers=eq_powers,
                winner_freq=decision_winner_freq,
                detected_bits=carriers_bits[decision_winner_freq],
                confidence_db=decision_confidence_db,
                ambiguous=ambiguous,
                raw_winner_freq=raw_winner_freq,
                raw_confidence_db=raw_confidence_db,
                eq_winner_freq=eq_winner_freq,
                eq_confidence_db=eq_confidence_db,
            )
        )
    return results


def attach_expected_sequence(
    results: List[SymbolResult], expected_symbols: Sequence[str], carriers_bits: Dict[float, str]
) -> List[SymbolResult]:
    """Attach expected bits/frequency/pass-fail from a known test sequence."""
    bits_to_freq = {bits: freq for freq, bits in carriers_bits.items()}
    if len(expected_symbols) != len(results):
        print(
            f"WARNING: known sequence has {len(expected_symbols)} symbols but the recording decoded "
            f"into {len(results)} symbols; comparing the first {min(len(expected_symbols), len(results))}."
        )
    updated: List[SymbolResult] = []
    for i, result in enumerate(results):
        if i < len(expected_symbols):
            expected_bits = expected_symbols[i]
            expected_freq = bits_to_freq.get(expected_bits)
            updated.append(
                replace(
                    result,
                    expected_bits=expected_bits,
                    expected_freq=expected_freq,
                    passed=(result.detected_bits == expected_bits),
                )
            )
        else:
            updated.append(result)
    return updated


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def compute_diagnostics(mono: np.ndarray, matrix: np.ndarray, results: Sequence[SymbolResult]) -> Dict[str, object]:
    """Compute RMS/peak/per-carrier-energy/confidence-spread diagnostics.

    Raw-confidence statistics are always computed (independent of whether
    equalization is active); equalized-confidence statistics are computed
    only when equalization was applied (`eq_confidence_db` populated),
    so raw and equalized results can be compared side by side."""
    raw_confidences = [r.raw_confidence_db for r in results if math.isfinite(r.raw_confidence_db)]
    eq_confidences = [
        r.eq_confidence_db for r in results if r.eq_confidence_db is not None and math.isfinite(r.eq_confidence_db)
    ]
    return {
        "rms": float(np.sqrt(np.mean(mono**2))),
        "peak": float(np.max(np.abs(mono))),
        "per_carrier_mean_energy": matrix.mean(axis=0),
        "raw_confidence_min": min(raw_confidences) if raw_confidences else float("nan"),
        "raw_confidence_max": max(raw_confidences) if raw_confidences else float("nan"),
        "raw_confidence_mean": float(np.mean(raw_confidences)) if raw_confidences else float("nan"),
        "eq_confidence_min": min(eq_confidences) if eq_confidences else None,
        "eq_confidence_max": max(eq_confidences) if eq_confidences else None,
        "eq_confidence_mean": float(np.mean(eq_confidences)) if eq_confidences else None,
        "ambiguous_count": sum(1 for r in results if r.ambiguous),
        "total_symbols": len(results),
    }


# --------------------------------------------------------------------------
# Console output
# --------------------------------------------------------------------------


def print_header(input_path: str, sample_rate: int, channels: int, duration_s: float, config: ReceiverConfig) -> None:
    carriers_str = ", ".join(str(int(f)) for f in config.carriers_hz)
    print("=" * 60)
    print("4-FSK OFFLINE DEMODULATOR")
    print("=" * 60)
    print(f"Input file       : {input_path}")
    print(f"Sample rate      : {sample_rate} Hz")
    print(f"Channels         : {channels}")
    print(f"Duration         : {duration_s:.3f} s")
    print(f"Symbol duration  : {config.symbol_duration_ms:.0f} ms")
    print(f"Samples/symbol   : {config.samples_per_symbol}")
    print(f"Carriers         : {carriers_str} Hz")
    print("=" * 60)


def print_detail_table(results: Sequence[SymbolResult], config: ReceiverConfig, show_eq: bool) -> None:
    """Per-symbol carrier energy breakdown (requirement: report energy for
    all 4 candidate carriers on every symbol). Raw and equalized power
    tables are always printed separately so raw measurements are never
    hidden; each table shows the winner/confidence computed from ITS OWN
    (raw-only or equalized-only) powers, not the final decision value."""
    freqs = config.carriers_hz

    def _print_table(title: str, key: str) -> None:
        print(f"\n{title}")
        cols = " | ".join(f"P({int(f)}Hz)" for f in freqs)
        print(f"{'Sym':>3} | {cols} | {'Winner':>8} | {'Conf(dB)':>9}")
        print("-" * (14 + 15 * len(freqs)))
        for r in results:
            if key == "raw":
                powers, winner, conf = r.raw_powers, r.raw_winner_freq, r.raw_confidence_db
            else:
                powers = r.eq_powers or r.raw_powers
                winner = r.eq_winner_freq if r.eq_winner_freq is not None else r.raw_winner_freq
                conf = r.eq_confidence_db if r.eq_confidence_db is not None else r.raw_confidence_db
            power_str = " | ".join(f"{powers[f]:11.4e}" for f in freqs)
            print(f"{r.index:>3} | {power_str} | {int(winner):>6}Hz | {conf:9.2f}")

    _print_table("PER-SYMBOL CARRIER ENERGY DETAIL (raw Goertzel power; higher = more energy)", "raw")
    if show_eq:
        _print_table("PER-SYMBOL CARRIER ENERGY DETAIL (equalized; calibration-based, see --equalize)", "eq")


def print_summary_table(results: Sequence[SymbolResult], show_expected: bool, equalize: bool = False) -> None:
    """Print the per-symbol decision summary. When `equalize` is active,
    shows RAW and EQUALIZED confidence side by side (per requirement to
    report both); otherwise prints the original single-confidence format
    unchanged, for full backward compatibility with the default (non
    -equalized) CLI behavior."""
    print()
    if equalize:
        if show_expected:
            header = f"{'Sym':>3} | {'Expected':>10} | {'Detected':>10} | {'Bits':>4} | {'RawConf':>9} | {'EqConf':>8} | Result"
            print(header)
            print("-" * len(header))
            for r in results:
                expected_str = f"{int(r.expected_freq)} Hz" if r.expected_freq is not None else "n/a"
                result_str = ("PASS" if r.passed else "FAIL") if r.passed is not None else "-"
                eq_conf_str = f"{r.eq_confidence_db:8.2f}" if r.eq_confidence_db is not None else f"{'n/a':>8}"
                print(
                    f"{r.index:>3} | {expected_str:>10} | {int(r.winner_freq):>7} Hz | "
                    f"{r.detected_bits:>4} | {r.raw_confidence_db:9.2f} | {eq_conf_str} | {result_str}"
                )
        else:
            header = f"{'Sym':>3} | {'Detected':>10} | {'Bits':>4} | {'RawConf':>9} | {'EqConf':>8}"
            print(header)
            print("-" * len(header))
            for r in results:
                eq_conf_str = f"{r.eq_confidence_db:8.2f}" if r.eq_confidence_db is not None else f"{'n/a':>8}"
                print(f"{r.index:>3} | {int(r.winner_freq):>7} Hz | {r.detected_bits:>4} | {r.raw_confidence_db:9.2f} | {eq_conf_str}")
        return

    if show_expected:
        print(f"{'Sym':>3} | {'Expected':>10} | {'Detected':>10} | {'Bits':>4} | {'Confidence':>11} | Result")
        print("-" * 62)
        for r in results:
            expected_str = f"{int(r.expected_freq)} Hz" if r.expected_freq is not None else "n/a"
            result_str = ("PASS" if r.passed else "FAIL") if r.passed is not None else "-"
            print(
                f"{r.index:>3} | {expected_str:>10} | {int(r.winner_freq):>7} Hz | "
                f"{r.detected_bits:>4} | {r.confidence_db:9.2f}dB | {result_str}"
            )
    else:
        print(f"{'Sym':>3} | {'Detected':>10} | {'Bits':>4} | {'Confidence':>11}")
        print("-" * 44)
        for r in results:
            print(f"{r.index:>3} | {int(r.winner_freq):>7} Hz | {r.detected_bits:>4} | {r.confidence_db:9.2f}dB")


def print_known_sequence_report(
    results: Sequence[SymbolResult],
    decode_start_sample: int,
    decode_end_sample: int,
    sample_rate: int,
) -> None:
    """Print the KNOWN SEQUENCE EVALUATION block, including the decode span
    that was actually decoded (see `run()`: --known-sequence limits
    decoding to exactly len(expected_symbols) symbols after the
    synchronized start, so this always matches `len(results)` when
    --known-sequence is active)."""
    correct = sum(1 for r in results if r.passed)
    total_compared = sum(1 for r in results if r.passed is not None)

    correct_bits = 0
    total_bits = 0
    for r in results:
        if r.expected_bits is not None:
            for detected_bit, expected_bit in zip(r.detected_bits, r.expected_bits):
                total_bits += 1
                if detected_bit == expected_bit:
                    correct_bits += 1

    symbol_accuracy = (correct / total_compared * 100.0) if total_compared else float("nan")
    bit_accuracy = (correct_bits / total_bits * 100.0) if total_bits else float("nan")

    expected_str = " ".join(r.expected_bits for r in results if r.expected_bits is not None)
    detected_str = " ".join(r.detected_bits for r in results)
    decode_duration_s = (decode_end_sample - decode_start_sample) / sample_rate

    print()
    print("=" * 60)
    print("KNOWN SEQUENCE EVALUATION")
    print("=" * 60)
    print("\nExpected:")
    print(expected_str)
    print("\nDetected:")
    print(detected_str)
    print(f"\nExpected symbols: {total_compared}")
    print(f"Decoded symbols: {len(results)}")
    print(f"\nSymbol accuracy: {correct}/{total_compared} ({symbol_accuracy:.1f}%)")
    print(f"Bit accuracy: {correct_bits}/{total_bits} ({bit_accuracy:.1f}%)")
    print("\nDecode span:")
    print(f"    start = {decode_start_sample} samples ({decode_start_sample / sample_rate:.6f} s)")
    print(f"    end   = {decode_end_sample} samples ({decode_end_sample / sample_rate:.6f} s)")
    print(f"    duration = {decode_duration_s:.3f} s")
    print("=" * 60)


def print_diagnostics(
    diag: Dict[str, object], config: ReceiverConfig, equalize: bool, ambiguous_threshold_db: float,
) -> None:
    """Print RMS/peak/per-carrier-energy diagnostics, plus RAW confidence
    stats always, and EQUALIZED confidence stats additionally when
    --equalize is active - so raw vs. equalized performance can be
    compared directly (requirement: report both)."""
    print("\nDiagnostics:")
    print(f"RMS level                : {diag['rms']:.6f}")
    print(f"Peak level                : {diag['peak']:.6f}")
    per_carrier_mean = diag["per_carrier_mean_energy"]
    for idx, freq in enumerate(config.carriers_hz):
        print(f"Mean raw energy @ {int(freq):>5} Hz : {per_carrier_mean[idx]:.4e}")
    print(
        f"Raw confidence min/mean/max      : {diag['raw_confidence_min']:.2f} / "
        f"{diag['raw_confidence_mean']:.2f} / {diag['raw_confidence_max']:.2f} dB"
    )
    if equalize and diag["eq_confidence_mean"] is not None:
        print(
            f"Equalized confidence min/mean/max: {diag['eq_confidence_min']:.2f} / "
            f"{diag['eq_confidence_mean']:.2f} / {diag['eq_confidence_max']:.2f} dB"
        )
    print(f"Ambiguous symbols (<{ambiguous_threshold_db:.1f}dB): {diag['ambiguous_count']}/{diag['total_symbols']}")


# --------------------------------------------------------------------------
# CSV / plot output (optional diagnostics)
# --------------------------------------------------------------------------


def write_csv(path: str, results: Sequence[SymbolResult], config: ReceiverConfig, include_eq: bool) -> None:
    """Write one row per symbol with detection details, per requirement 19.

    Existing columns (symbol_index, start_sample, ..., power_raw_*,
    power_eq_*, detected_freq, ...) are preserved unchanged for backward
    compatibility. Additional, explicitly-named raw/equalized diagnostic
    columns are appended (raw_power_*, equalized_power_*, raw_winner,
    equalized_winner, raw_confidence_db, equalized_confidence_db) so raw
    and calibration-equalized results can be compared directly without
    removing anything previously present."""
    fieldnames = ["symbol_index", "start_sample", "end_sample"]
    fieldnames += [f"power_raw_{int(f)}" for f in config.carriers_hz]
    if include_eq:
        fieldnames += [f"power_eq_{int(f)}" for f in config.carriers_hz]
    fieldnames += [
        "detected_freq", "detected_bits", "confidence_db", "ambiguous",
        "expected_freq", "expected_bits", "pass",
    ]
    fieldnames += [f"raw_power_{int(f)}" for f in config.carriers_hz]
    if include_eq:
        fieldnames += [f"equalized_power_{int(f)}" for f in config.carriers_hz]
    fieldnames += ["raw_winner", "raw_confidence_db"]
    if include_eq:
        fieldnames += ["equalized_winner", "equalized_confidence_db"]

    with open(path, "w", newline="") as fh:
        writer = csv_module.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row: Dict[str, object] = {
                "symbol_index": r.index,
                "start_sample": r.start_sample,
                "end_sample": r.end_sample,
            }
            for freq in config.carriers_hz:
                row[f"power_raw_{int(freq)}"] = r.raw_powers[freq]
            if include_eq:
                for freq in config.carriers_hz:
                    row[f"power_eq_{int(freq)}"] = r.eq_powers[freq] if r.eq_powers else ""
            row["detected_freq"] = r.winner_freq
            row["detected_bits"] = r.detected_bits
            row["confidence_db"] = r.confidence_db
            row["ambiguous"] = r.ambiguous
            row["expected_freq"] = r.expected_freq if r.expected_freq is not None else ""
            row["expected_bits"] = r.expected_bits if r.expected_bits is not None else ""
            row["pass"] = r.passed if r.passed is not None else ""
            for freq in config.carriers_hz:
                row[f"raw_power_{int(freq)}"] = r.raw_powers[freq]
            if include_eq:
                for freq in config.carriers_hz:
                    row[f"equalized_power_{int(freq)}"] = r.eq_powers[freq] if r.eq_powers else ""
            row["raw_winner"] = r.raw_winner_freq
            row["raw_confidence_db"] = r.raw_confidence_db
            if include_eq:
                row["equalized_winner"] = r.eq_winner_freq if r.eq_winner_freq is not None else ""
                row["equalized_confidence_db"] = r.eq_confidence_db if r.eq_confidence_db is not None else ""
            writer.writerow(row)

    print(f"\nWrote per-symbol CSV diagnostics -> {path}")


def maybe_plot(path: str, results: Sequence[SymbolResult], config: ReceiverConfig, include_eq: bool) -> None:
    """Optional diagnostic plot of per-carrier energy vs. time (requirement 20).
    matplotlib is only imported here, so it stays an optional dependency."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is not installed; run '.\\.venv\\Scripts\\python.exe -m pip install matplotlib' "
            "to use --plot, or omit --plot."
        ) from exc

    times = [r.index * config.symbol_duration_ms / 1000.0 for r in results]
    fig, ax = plt.subplots(figsize=(10, 5))
    for freq in config.carriers_hz:
        raw_vals = [r.raw_powers[freq] for r in results]
        ax.plot(times, raw_vals, marker="o", label=f"{int(freq)} Hz (raw)")
        if include_eq:
            eq_vals = [r.eq_powers[freq] if r.eq_powers else float("nan") for r in results]
            ax.plot(times, eq_vals, marker="x", linestyle="--", label=f"{int(freq)} Hz (eq)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Goertzel power (arbitrary units)")
    ax.set_title("Per-carrier energy vs. time")
    ax.legend(fontsize="small")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote diagnostic plot -> {path}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_carriers(carriers_str: Optional[str]) -> Tuple[float, ...]:
    if carriers_str is None:
        return DEFAULT_CARRIERS_HZ
    try:
        values = tuple(sorted(float(tok) for tok in carriers_str.split(",")))
    except ValueError as exc:
        raise ValueError(f"Could not parse --carriers {carriers_str!r} as a comma-separated list of Hz values.") from exc
    return values


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline 4-FSK physical-layer demodulator for the Audio Encryptor OVA acoustic modem.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=str, required=True, help="Path to the WAV file to demodulate.")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Expected sample rate in Hz.")
    parser.add_argument("--symbol-duration-ms", type=float, default=DEFAULT_SYMBOL_DURATION_MS, help="Symbol duration in ms.")
    parser.add_argument("--carriers", type=str, default=None, help="Comma-separated override of the 4 carrier frequencies in Hz.")
    parser.add_argument(
        "--channel-mode", type=str, default=DEFAULT_CHANNEL_MODE, choices=["average", "left", "right"],
        help="How to combine stereo channels into mono (ignored for mono input).",
    )
    parser.add_argument("--known-sequence", action="store_true", help="Compare detected symbols against a known test sequence.")
    parser.add_argument("--sequence", type=str, default=DEFAULT_KNOWN_SEQUENCE, help="Known test sequence used with --known-sequence.")
    parser.add_argument(
        "--equalize", action="store_true",
        help="Apply OPTIONAL calibration-based per-carrier channel equalization before the symbol "
        "decision (raw values are still always reported). Uses the built-in calibration by default; "
        "see --calibration-file to override.",
    )
    parser.add_argument(
        "--calibration-file", type=str, default=None,
        help="Optional path to a JSON file mapping carrier frequency strings (Hz) to measured dB levels, "
        'e.g. {"18000": -67.2, "18500": -63.4, "19000": -64.5, "19500": -72.0}. Only used with --equalize; '
        "if omitted, the built-in calibration is used. Not required for normal operation.",
    )
    parser.add_argument(
        "--max-equalization-db", type=float, default=DEFAULT_MAX_EQUALIZATION_DB,
        help="Safety ceiling (dB, power domain) on the equalization boost applied to any single carrier "
        "with --equalize, to avoid over-correcting due to calibration uncertainty/channel drift. "
        "Corrections that would exceed this are clamped and reported as clamped.",
    )
    parser.add_argument("--ambiguous-threshold-db", type=float, default=DEFAULT_AMBIGUOUS_THRESHOLD_DB, help="Confidence (dB) below which a symbol is flagged ambiguous.")
    parser.add_argument("--csv", type=str, default=None, help="Optional path to write per-symbol diagnostics as CSV.")
    parser.add_argument("--plot", type=str, default=None, help="Optional path to save a carrier-energy-vs-time diagnostic plot (requires matplotlib).")
    parser.add_argument("--quiet-detail", action="store_true", help="Suppress the per-symbol carrier energy detail table.")

    sync_group = parser.add_argument_group("timing synchronization")
    sync_group.add_argument("--no-sync", action="store_true", help="Disable timing synchronization; assume sample 0 is symbol 0 (old behavior).")
    sync_group.add_argument("--sync-band-low", type=float, default=DEFAULT_SYNC_BAND_LOW_HZ, help="Band-pass low edge (Hz) for coarse FSK-band energy detection.")
    sync_group.add_argument("--sync-band-high", type=float, default=DEFAULT_SYNC_BAND_HIGH_HZ, help="Band-pass high edge (Hz) for coarse FSK-band energy detection.")
    sync_group.add_argument("--sync-block-ms", type=float, default=DEFAULT_SYNC_BLOCK_MS, help="Block size (ms) for the coarse band-energy envelope.")
    sync_group.add_argument("--sync-threshold-db", type=float, default=DEFAULT_SYNC_THRESHOLD_DB, help="dB above the median baseline energy required to call a block 'active'.")
    sync_group.add_argument("--sync-min-active-ms", type=float, default=DEFAULT_SYNC_MIN_ACTIVE_MS, help="Minimum sustained active duration (ms) to accept a coarse region (rejects noise spikes).")
    sync_group.add_argument("--sync-search-margin-symbols", type=float, default=DEFAULT_SYNC_SEARCH_MARGIN_SYMBOLS, help="Extra symbol-periods to search before the coarse start, to tolerate coarse-stage slack.")
    sync_group.add_argument("--sync-score-symbols", type=int, default=DEFAULT_SYNC_SCORE_SYMBOLS, help="Number of consecutive symbols used to score each candidate fine-timing offset.")
    sync_group.add_argument("--sync-confidence-threshold-db", type=float, default=DEFAULT_SYNC_CONFIDENCE_THRESHOLD_DB, help="Confidence (dB) a scored symbol must reach to count as 'high confidence' during offset scoring.")
    sync_group.add_argument("--sync-confidence-cap-db", type=float, default=DEFAULT_SYNC_CONFIDENCE_CAP_DB, help="Ceiling (dB) applied to per-symbol confidence during offset scoring, to avoid floating-point noise dominating the score on noiseless signals.")
    sync_group.add_argument("--plot-sync", type=str, default=None, help="Optional path to save a band-energy-vs-time synchronization diagnostic plot (requires matplotlib).")

    timing_group = parser.add_argument_group("fine timing optimization")
    timing_group.add_argument(
        "--timing-diagnostics", action="store_true",
        help="Print the detailed FINE TIMING OPTIMIZATION diagnostic block (coarse-to-fine search stages, best offset, score).",
    )
    timing_group.add_argument(
        "--timing-csv", type=str, default=None,
        help="Optional path to write every candidate timing offset evaluated by the fine timing optimizer as CSV.",
    )
    timing_group.add_argument(
        "--timing-plot", type=str, default=None,
        help="Optional path to save a timing-score-vs-offset diagnostic plot (requires matplotlib).",
    )

    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    carriers_hz = parse_carriers(args.carriers)
    config = ReceiverConfig(sample_rate=args.sample_rate, symbol_duration_ms=args.symbol_duration_ms, carriers_hz=carriers_hz)
    config.validate()

    data, actual_sample_rate = load_wav(args.input)
    validate_recording(data, actual_sample_rate, config.sample_rate, config.samples_per_symbol)
    mono, channel_note = select_channel(data, args.channel_mode)

    duration_s = mono.shape[0] / actual_sample_rate
    print_header(args.input, actual_sample_rate, data.shape[1], duration_s, config)
    print(channel_note)

    if args.no_sync:
        print("\nTiming synchronization disabled (--no-sync); assuming symbol 0 starts at sample 0.")
        synced_mono = mono
        if args.timing_diagnostics or args.timing_csv or args.timing_plot:
            print(
                "NOTE: --timing-diagnostics/--timing-csv/--timing-plot have no effect with --no-sync "
                "(fine timing optimization runs only when synchronization is enabled)."
            )
    else:
        sync = synchronize(
            mono,
            config,
            band_low_hz=args.sync_band_low,
            band_high_hz=args.sync_band_high,
            block_ms=args.sync_block_ms,
            threshold_db=args.sync_threshold_db,
            min_active_ms=args.sync_min_active_ms,
            search_margin_symbols=args.sync_search_margin_symbols,
            score_window_symbols=args.sync_score_symbols,
            sync_confidence_threshold_db=args.sync_confidence_threshold_db,
            ambiguous_threshold_db=args.ambiguous_threshold_db,
            confidence_cap_db=args.sync_confidence_cap_db,
        )
        print()
        print_sync_report(sync, config.sample_rate)
        if args.timing_diagnostics and sync.fine_timing is not None:
            print_fine_timing_report(sync.fine_timing, config.sample_rate)
        if args.timing_csv and sync.fine_timing is not None:
            write_timing_csv(args.timing_csv, sync.fine_timing, config.sample_rate)
        if args.timing_plot and sync.fine_timing is not None:
            maybe_plot_timing(args.timing_plot, sync.fine_timing)
        synced_mono = mono[sync.detected_start_sample :]
        if args.plot_sync:
            maybe_plot_sync(args.plot_sync, sync, config.sample_rate)

    # Optional calibration-based channel equalization is set up BEFORE the
    # DEMODULATION section (and before any --known-sequence handling) so it
    # is unambiguously derived only from fixed calibration data, never from
    # the recording's payload or the known/expected sequence.
    correction_factor: Optional[Dict[float, float]] = None
    if args.equalize:
        calibration_db = load_calibration(args.calibration_file)
        missing = [f for f in config.carriers_hz if f not in calibration_db]
        if missing:
            raise ValueError(
                f"--equalize requires calibration entries for all configured carriers, but "
                f"{'--calibration-file' if args.calibration_file else 'the built-in calibration'} "
                f"is missing: {missing}."
            )
        relative_db = normalize_calibration(calibration_db)
        correction_db, correction_factor, was_clamped = compute_equalization_corrections(
            relative_db, args.max_equalization_db
        )
        calibration_source = f"--calibration-file {args.calibration_file}" if args.calibration_file else "built-in defaults"
        print_calibration_report(
            calibration_db, relative_db, correction_db, was_clamped, args.max_equalization_db, calibration_source
        )

    # Decode span selection.
    #
    # `synced_mono` (above) runs from the synchronized start to the END OF
    # THE RECORDING with no upper bound - this is the correct GENERIC
    # behavior (e.g. a future real protocol that determines its own frame
    # length from a header). In --known-sequence LAB/TEST mode, however,
    # the actual transmitted test frame is exactly len(expected_symbols)
    # symbols long (currently 12 -> 1.2s), and everything after it in the
    # recording (trailing music, silence, etc.) is NOT part of the test
    # frame and must not be decoded as if it were. Restricting the decode
    # span here (by slicing BEFORE compute_raw_power_table, which decodes
    # every full symbol-width window in whatever it is given) is what
    # bounds the number of decoded windows to exactly the known sequence
    # length - this is the only change in this section; sync/equalization
    # above are untouched, and non-(--known-sequence) behavior below is
    # unchanged (decode_mono == synced_mono, unbounded, as before).
    decode_start_sample = 0 if args.no_sync else sync.detected_start_sample
    expected_symbols: Optional[List[str]] = None
    decode_end_sample: int
    if args.known_sequence:
        expected_symbols = parse_symbol_sequence(args.sequence)
        num_symbols_to_decode = len(expected_symbols)
        decode_span_samples = num_symbols_to_decode * config.samples_per_symbol
        decode_end_sample = decode_start_sample + decode_span_samples
        if decode_end_sample > mono.shape[0]:
            print(
                f"WARNING: only {mono.shape[0] - decode_start_sample} sample(s) are available from the "
                f"decode start, but the known sequence ({num_symbols_to_decode} symbols) needs "
                f"{decode_span_samples} sample(s); decoding will be truncated to the available samples."
            )
            decode_end_sample = mono.shape[0]
        decode_mono = mono[decode_start_sample:decode_end_sample]
    else:
        decode_end_sample = mono.shape[0]
        decode_mono = synced_mono

    print()
    print("=" * 60)
    print("DEMODULATION")
    print("=" * 60)
    if args.known_sequence:
        print(f"Decode start sample: {decode_start_sample}")
        print(f"Decode end sample: {decode_end_sample}")
        print(f"Symbols to decode: {len(expected_symbols)}")
        print(f"Decode duration: {(decode_end_sample - decode_start_sample) / config.sample_rate:.3f} s")
        print(
            "NOTE: --known-sequence limits decoding to exactly the known test-sequence length after "
            "the synchronized start; any remaining recording (e.g. trailing music) is intentionally "
            "NOT decoded. Without --known-sequence, decoding proceeds to the end of the recording."
        )
    entries, matrix = compute_raw_power_table(decode_mono, config)
    # Report start/end sample indices relative to the ORIGINAL recording
    # (not the decode slice), so they're directly comparable to the input file.
    if decode_start_sample:
        entries = [(i, start + decode_start_sample, end + decode_start_sample, powers) for i, start, end, powers in entries]
    carriers_bits = carrier_bits_map(config.carriers_hz)

    results = build_symbol_results(entries, carriers_bits, correction_factor, args.ambiguous_threshold_db)

    if args.known_sequence:
        results = attach_expected_sequence(results, expected_symbols, carriers_bits)

    if not args.quiet_detail:
        print_detail_table(results, config, show_eq=args.equalize)

    print_summary_table(results, show_expected=args.known_sequence, equalize=args.equalize)

    if args.known_sequence:
        print_known_sequence_report(results, decode_start_sample, decode_end_sample, config.sample_rate)
    else:
        print(f"\nDetected bitstream:\n{' '.join(r.detected_bits for r in results)}")

    diag = compute_diagnostics(decode_mono, matrix, results)
    print_diagnostics(diag, config, args.equalize, args.ambiguous_threshold_db)

    if args.csv:
        write_csv(args.csv, results, config, include_eq=args.equalize)
    if args.plot:
        maybe_plot(args.plot, results, config, include_eq=args.equalize)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    try:
        run(args)
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
