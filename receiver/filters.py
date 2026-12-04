#!/usr/bin/env python3
"""
Thin re-export of the band-pass / short-time-energy filtering primitives
already implemented (and validated) in ``receiver/fsk_demodulator.py``.

This module exists only to satisfy the requested project layout
(``receiver/filters.py``) WITHOUT duplicating the actual filtering
implementation - everything below is imported, not re-written.
"""

from __future__ import annotations

from receiver.fsk_demodulator import (
    DEFAULT_SYNC_BAND_HIGH_HZ,
    DEFAULT_SYNC_BAND_LOW_HZ,
    DEFAULT_SYNC_BLOCK_MS,
    compute_band_energy_envelope,
    detect_coarse_region,
)

__all__ = [
    "compute_band_energy_envelope",
    "detect_coarse_region",
    "DEFAULT_SYNC_BAND_LOW_HZ",
    "DEFAULT_SYNC_BAND_HIGH_HZ",
    "DEFAULT_SYNC_BLOCK_MS",
]
