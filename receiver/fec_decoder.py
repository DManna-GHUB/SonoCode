#!/usr/bin/env python3
"""
Thin re-export of ``transmitter/fec.py``'s ``decode()``.

FEC is symmetric (encode/decode are two halves of the same Hamming(7,4)
scheme, see ``fec.py``'s module docstring), so there is exactly ONE
implementation, owned by ``transmitter/fec.py``. This module exists only
so the project layout matches the requested ``receiver/fec_decoder.py``
without duplicating that implementation.
"""

from __future__ import annotations

from transmitter.fec import (
    CODE_BITS_PER_BLOCK,
    CODE_RATE,
    DATA_BITS_PER_BLOCK,
    DecodeResult,
    bits_to_bytes,
    decode,
    decode_to_bytes,
    encode,
)

__all__ = [
    "decode",
    "decode_to_bytes",
    "encode",
    "bits_to_bytes",
    "DecodeResult",
    "DATA_BITS_PER_BLOCK",
    "CODE_BITS_PER_BLOCK",
    "CODE_RATE",
]
