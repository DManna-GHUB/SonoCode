"""
Diagnostics for Audio Encryptor OVA.

Every diagnostic capability required by the project (carrier powers,
calibration, equalization, synchronization score, detected start
sample/time, symbol decisions, confidence, CSV/plot export) already
exists in ``receiver/fsk_demodulator.py`` and is exposed by
``receiver/receiver.py`` via ``--diagnostics`` for the NEW protocol-level
values (sync score, FEC-corrected error counts, CRC/FEC/header status).

This package re-exports both sets from one place so diagnostic tooling
(and tests) can import everything from ``diagnostics`` without duplicating
any implementation or needing to know which specific module originally
defined it.
"""

from __future__ import annotations

from receiver.fsk_demodulator import (
    compute_diagnostics,
    maybe_plot,
    print_calibration_report,
    print_diagnostics,
    write_csv,
)
from receiver.receiver import DecodeOutcome, print_diagnostics_block

__all__ = [
    "compute_diagnostics",
    "print_diagnostics",
    "write_csv",
    "maybe_plot",
    "print_calibration_report",
    "DecodeOutcome",
    "print_diagnostics_block",
]
