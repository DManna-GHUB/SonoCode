#!/usr/bin/env python3
"""
Thin re-export of ``transmitter/interleaver.py``'s ``deinterleave()``.

The interleaver algorithm is symmetric (the transmitter and receiver must
use the EXACT same matrix-shape math, see ``interleaver.py``'s module
docstring), so there is exactly ONE implementation of it, owned by
``transmitter/interleaver.py``. This module exists only so the project
layout matches the requested ``receiver/deinterleaver.py`` without
duplicating that implementation.
"""

from __future__ import annotations

from transmitter.interleaver import DEFAULT_DEPTH, deinterleave, interleave, padded_length

__all__ = ["deinterleave", "interleave", "padded_length", "DEFAULT_DEPTH"]
