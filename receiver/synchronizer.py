#!/usr/bin/env python3
"""
Automatic, preamble-based frame synchronization for Audio Encryptor OVA.

This is the NEW piece required to make the receiver fully automatic (no
transmitter timestamp, no --known-sequence needed for normal operation).
It is explicitly NOT a redesign of the physical layer: it is built
strictly ON TOP of the existing, validated coarse+fine timing
synchronization in ``receiver/fsk_demodulator.py`` (``synchronize()``,
``compute_raw_power_table()``, ``build_symbol_results()``), reused
verbatim, not reimplemented.

Two-stage strategy
-------------------
1. SUB-SYMBOL PHASE (reused, unchanged): run the existing coarse
   (band-energy) + fine (coarse-to-fine confidence-based) timing
   synchronization exactly as before. This nails the exact SAMPLE offset,
   modulo one symbol period, at which real 4-FSK symbol boundaries occur
   somewhere in the recording - call this the "phase". It does NOT need
   to land exactly on our frame's first symbol; it only needs to be
   correctly aligned to *a* symbol boundary, which the existing algorithm
   is already validated to do (see acoustic regression: R1/R2/R3, all
   12/12 with the known 12-symbol test sequence).

2. PREAMBLE/SYNC-WORD CORRELATION (new): starting at that phase, the
   ENTIRE rest of the recording is demodulated ONCE into a flat bit
   stream, symbol by symbol, using the existing per-symbol Goertzel
   detector (``compute_raw_power_table``/``build_symbol_results`` -
   including calibration equalization if requested). A sliding,
   symbol-aligned window is then correlated (Hamming distance) against
   the known ``common.protocol.SYNC_WORD_BITS`` (PREAMBLE+SYNC) pattern.
   The best-matching window's position is the detected frame start. This
   is what actually lets the receiver "distinguish frame from normal
   music" - a coincidental music passage occupying the FSK band would
   need to accidentally reproduce a specific 32-bit Barker-13-based
   pattern to be mistaken for a real frame, which is vanishingly
   unlikely.

Because decoding the whole recording into bits happens only ONCE (a
single pass over the data), and the sliding correlation afterwards is a
cheap string comparison, this stays fast even for a full multi-second
recording containing a much shorter FSK burst embedded in music.

Scope/limitation (stated honestly): this two-stage approach assumes the
existing coarse+fine sync's phase estimate is correct SOMEWHERE close to
the true burst (which the sliding correlation then confirms/locates
exactly); it does not exhaustively search all 9,600 possible sub-symbol
phases across the whole recording (that would be needlessly expensive
given the existing sync's demonstrated accuracy). If the coarse+fine sync
locks onto a badly wrong phase, frame detection can fail even though the
frame is present - this has not been observed in the R1/R2/R3 acoustic
tests, but is not mathematically impossible on a very different
recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from common import protocol
from receiver.fsk_demodulator import (
    DEFAULT_SYNC_BAND_HIGH_HZ,
    DEFAULT_SYNC_BAND_LOW_HZ,
    DEFAULT_SYNC_BLOCK_MS,
    DEFAULT_SYNC_CONFIDENCE_THRESHOLD_DB,
    DEFAULT_SYNC_MIN_ACTIVE_MS,
    DEFAULT_SYNC_SCORE_SYMBOLS,
    DEFAULT_SYNC_SEARCH_MARGIN_SYMBOLS,
    DEFAULT_SYNC_THRESHOLD_DB,
    ReceiverConfig,
    SymbolResult,
    build_symbol_results,
    carrier_bits_map,
    compute_raw_power_table,
    synchronize,
)

_DEFAULT_SYNC_KWARGS = dict(
    band_low_hz=DEFAULT_SYNC_BAND_LOW_HZ,
    band_high_hz=DEFAULT_SYNC_BAND_HIGH_HZ,
    block_ms=DEFAULT_SYNC_BLOCK_MS,
    threshold_db=DEFAULT_SYNC_THRESHOLD_DB,
    min_active_ms=DEFAULT_SYNC_MIN_ACTIVE_MS,
    search_margin_symbols=DEFAULT_SYNC_SEARCH_MARGIN_SYMBOLS,
    score_window_symbols=DEFAULT_SYNC_SCORE_SYMBOLS,
    sync_confidence_threshold_db=DEFAULT_SYNC_CONFIDENCE_THRESHOLD_DB,
)

# Maximum tolerated Hamming distance (out of len(SYNC_WORD_BITS)==32 bits)
# for a candidate window to be accepted as a genuine frame. 4/32 = 12.5% -
# forgiving of a couple of real symbol errors (matching this channel's
# demonstrated near-zero raw bit error rate under calibration - see
# acoustic regression R1/R2/R3, 100% symbol accuracy) while still requiring
# the vast majority of the 32-bit pattern to match exactly, which random
# music content occupying the FSK band is extremely unlikely to do by
# chance (probability of a random 32-bit pattern matching within 4 bits by
# chance alone is on the order of 2^-32 * sum_of_binomial_terms, i.e. tiny).
DEFAULT_MAX_SYNC_MISMATCH_BITS: int = 4


@dataclass(frozen=True)
class FrameLocation:
    """Result of searching a recording for a frame's SYNC_WORD."""

    found: bool
    frame_start_sample: int  # absolute sample index of the first PREAMBLE symbol
    mismatch_bits: int
    total_sync_bits: int
    all_bits: str  # the FULL decoded bit stream from `phase` to the end of the recording
    phase_sample: int  # the sub-symbol phase (0..samples_per_symbol-1) used
    symbol_results: list  # List[SymbolResult] aligned with all_bits (2 bits each)

    @property
    def sync_score_fraction(self) -> float:
        matched = self.total_sync_bits - self.mismatch_bits
        return matched / self.total_sync_bits if self.total_sync_bits else 0.0


def _hamming_distance(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def locate_frame(
    mono: np.ndarray,
    config: ReceiverConfig,
    correction_factor: Optional[Dict[float, float]] = None,
    ambiguous_threshold_db: float = 3.0,
    max_mismatch_bits: int = DEFAULT_MAX_SYNC_MISMATCH_BITS,
    sync_kwargs: Optional[dict] = None,
    quiet: bool = False,
) -> FrameLocation:
    """Search the full recording for the frame's SYNC_WORD (PREAMBLE+SYNC)
    and return its location. See module docstring for the two-stage
    strategy. Never raises for "not found" - callers check ``.found``.

    ``quiet=True`` suppresses ``compute_raw_power_table``'s routine
    "ignoring trailing sample(s)" note (see its docstring) - used by the
    live streaming search, which calls this every search hop on a
    constantly-growing rolling buffer whose length is essentially never
    an exact multiple of one symbol."""
    merged_sync_kwargs = dict(_DEFAULT_SYNC_KWARGS)
    merged_sync_kwargs.update(sync_kwargs or {})
    sync_result = synchronize(mono, config, **merged_sync_kwargs)
    phase = sync_result.detected_start_sample % config.samples_per_symbol

    tail = mono[phase:]
    n = config.samples_per_symbol
    if tail.shape[0] < n:
        return FrameLocation(
            found=False, frame_start_sample=phase, mismatch_bits=len(protocol.SYNC_WORD_BITS),
            total_sync_bits=len(protocol.SYNC_WORD_BITS), all_bits="", phase_sample=phase, symbol_results=[],
        )

    entries, _matrix = compute_raw_power_table(tail, config, quiet=quiet)
    carriers_bits = carrier_bits_map(config.carriers_hz)
    results = build_symbol_results(entries, carriers_bits, correction_factor, ambiguous_threshold_db)
    all_bits = "".join(r.detected_bits for r in results)

    sync_bits = protocol.SYNC_WORD_BITS
    sync_len = len(sync_bits)
    best_symbol_index = 0
    best_mismatch = sync_len + 1

    if len(all_bits) >= sync_len:
        for symbol_index in range(0, (len(all_bits) - sync_len) // 2 + 1):
            bit_offset = symbol_index * 2
            window = all_bits[bit_offset : bit_offset + sync_len]
            mismatch = _hamming_distance(window, sync_bits)
            if mismatch < best_mismatch:
                best_mismatch = mismatch
                best_symbol_index = symbol_index
                if mismatch == 0:
                    break  # cannot do better than an exact match

    frame_start_sample = phase + best_symbol_index * n
    found = best_mismatch <= max_mismatch_bits and len(all_bits) >= sync_len

    return FrameLocation(
        found=found,
        frame_start_sample=frame_start_sample,
        mismatch_bits=best_mismatch,
        total_sync_bits=sync_len,
        all_bits=all_bits,
        phase_sample=phase,
        symbol_results=results,
    )


def demodulate_bits(
    mono: np.ndarray,
    config: ReceiverConfig,
    correction_factor: Optional[Dict[float, float]] = None,
    ambiguous_threshold_db: float = 3.0,
    quiet: bool = False,
) -> str:
    """Demodulate ``mono`` (assumed already phase-aligned to symbol 0)
    into a flat bit string, using the exact same per-symbol Goertzel
    detector as ``locate_frame``/the offline pipeline
    (``compute_raw_power_table`` + ``build_symbol_results``). This is the
    ONE bit-detection code path shared by offline decoding, the initial
    preamble search, and the live streaming state machine's re-check of an
    already-located candidate frame - never reimplemented.

    ``quiet=True`` suppresses ``compute_raw_power_table``'s routine
    "ignoring trailing sample(s)" note (see its docstring)."""
    n = config.samples_per_symbol
    if mono.shape[0] < n:
        return ""
    entries, _matrix = compute_raw_power_table(mono, config, quiet=quiet)
    carriers_bits = carrier_bits_map(config.carriers_hz)
    results = build_symbol_results(entries, carriers_bits, correction_factor, ambiguous_threshold_db)
    return "".join(r.detected_bits for r in results)


def frame_start_symbol_index(location: FrameLocation, samples_per_symbol: int) -> int:
    """Index into ``location.all_bits`` (in SYMBOLS, i.e. multiply by 2 for
    a bit offset) at which the SYNC_WORD - and therefore the frame -
    begins. ``all_bits`` was decoded starting at ``location.phase_sample``,
    so this is simply the symbol distance from there to
    ``frame_start_sample``."""
    return (location.frame_start_sample - location.phase_sample) // samples_per_symbol
