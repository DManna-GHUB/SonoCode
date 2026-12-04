#!/usr/bin/env python3
"""
Forward Error Correction (FEC) for Audio Encryptor OVA.

Algorithm
---------
Hamming(7,4): a linear, systematic, single-error-correcting block code.
    Data bits/block     : 4  (a "nibble")
    Coded bits/block    : 7
    Code rate           : 4/7 (~0.571)
    Correction capacity : exactly 1 bit error per 7-bit block, guaranteed.
    Detection capacity   : any 2-bit error per block is DETECTED (nonzero
                           syndrome) but is NOT correctable - attempting to
                           "correct" it will flip the WRONG bit and produce
                           incorrect data with no further warning at this
                           layer. This is why interleaving (see
                           ``interleaver.py``) is required upstream: it
                           spreads a burst of consecutive channel errors
                           across many different 7-bit blocks so that, in
                           the common case, each individual block sees at
                           most 1 error.
    Padding              : NONE. Every caller in this project only ever
                           feeds this module whole-byte data (frame header/
                           payload bytes), and a whole number of bytes is
                           always a whole number of nibbles (2 nibbles/
                           byte), so the input bit length is always an
                           exact multiple of 4 - no bit padding is ever
                           needed. If a caller ever violates this (an input
                           length not a multiple of 4 for ``encode``, or
                           not a multiple of 7 for ``decode``), this module
                           fails LOUDLY (``ValueError``) rather than
                           silently padding/truncating.

Bit layout of one 7-bit Hamming(7,4) codeword (1-indexed positions, the
standard/textbook construction where a bit position that is a power of 2
is a parity bit and every other position is a data bit):

    Position : 1   2   3   4   5   6   7
    Bit      : p1  p2  d1  p3  d2  d3  d4

    p1 = d1 ^ d2 ^ d4      (parity over positions {1,3,5,7})
    p2 = d1 ^ d3 ^ d4      (parity over positions {2,3,6,7})
    p3 = d2 ^ d3 ^ d4      (parity over positions {4,5,6,7})

Decoding recomputes the three parity checks; the resulting 3-bit syndrome
(c1 + 2*c2 + 4*c3) is either 0 (no error) or the 1-indexed position of the
single bit in error (which is then flipped to correct it).

Architecture: this module exposes exactly ``encode()``/``decode()`` at the
bit-string level and is otherwise stateless and self-contained (no
dependency on the frame format, carriers, or anything else in this
project), so a different FEC scheme could be substituted later by
providing a module with the same two functions - callers (``framing.py``,
``receiver/fec_decoder.py``) only ever call through this narrow interface.

Bit-string convention: throughout this project, a "bit string" is a
``str`` composed only of the characters ``'0'`` and ``'1'``, read
left-to-right in the same order the bits are transmitted (most-significant
/ first-transmitted bit first). This is the same convention already used
by ``transmitter/fsk_transmitter.py``'s ``parse_symbol_sequence``.
"""

from __future__ import annotations

from dataclasses import dataclass

DATA_BITS_PER_BLOCK: int = 4
CODE_BITS_PER_BLOCK: int = 7
CODE_RATE: float = DATA_BITS_PER_BLOCK / CODE_BITS_PER_BLOCK


def bytes_to_bits(data: bytes) -> str:
    """Convert bytes to a bit string, MSB first within each byte."""
    return "".join(format(byte, "08b") for byte in data)


def bits_to_bytes(bits: str) -> bytes:
    """Convert a bit string back to bytes. ``len(bits)`` must be a
    multiple of 8; raises ValueError otherwise (never silently pads or
    truncates)."""
    if len(bits) % 8 != 0:
        raise ValueError(f"bits_to_bytes: length {len(bits)} is not a multiple of 8.")
    return bytes(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))


def _encode_nibble(nibble: str) -> str:
    d1, d2, d3, d4 = (int(c) for c in nibble)
    p1 = d1 ^ d2 ^ d4
    p2 = d1 ^ d3 ^ d4
    p3 = d2 ^ d3 ^ d4
    return f"{p1}{p2}{d1}{p3}{d2}{d3}{d4}"


@dataclass(frozen=True)
class BlockDecodeResult:
    """Result of decoding one 7-bit Hamming block."""

    data_bits: str  # 4-bit decoded data
    syndrome: int  # 0 = no error detected; 1-7 = corrected bit position
    corrected: bool  # True iff syndrome != 0 (a single-bit correction was applied)


def _decode_codeword(codeword: str) -> BlockDecodeResult:
    bits = [int(c) for c in codeword]  # bits[0..6] == positions 1..7
    p1, p2, d1, p3, d2, d3, d4 = bits
    c1 = p1 ^ d1 ^ d2 ^ d4
    c2 = p2 ^ d1 ^ d3 ^ d4
    c3 = p3 ^ d2 ^ d3 ^ d4
    syndrome = c1 * 1 + c2 * 2 + c3 * 4
    corrected = syndrome != 0
    if corrected:
        bits[syndrome - 1] ^= 1
    p1, p2, d1, p3, d2, d3, d4 = bits
    return BlockDecodeResult(data_bits=f"{d1}{d2}{d3}{d4}", syndrome=syndrome, corrected=corrected)


def encode(data_bits: str) -> str:
    """Encode a bit string (length must be a multiple of ``DATA_BITS_PER_BLOCK``
    == 4) into its Hamming(7,4) codeword bit string (length ==
    ``len(data_bits) // 4 * 7``)."""
    if len(data_bits) % DATA_BITS_PER_BLOCK != 0:
        raise ValueError(
            f"fec.encode: input length {len(data_bits)} is not a multiple of "
            f"{DATA_BITS_PER_BLOCK} bits (Hamming(7,4) has no padding mode)."
        )
    if any(c not in "01" for c in data_bits):
        raise ValueError("fec.encode: input contains non-binary characters.")
    blocks = [
        _encode_nibble(data_bits[i : i + DATA_BITS_PER_BLOCK])
        for i in range(0, len(data_bits), DATA_BITS_PER_BLOCK)
    ]
    return "".join(blocks)


@dataclass(frozen=True)
class DecodeResult:
    """Result of decoding a full Hamming(7,4)-encoded bit string."""

    data_bits: str
    corrected_error_count: int  # number of 7-bit blocks in which a bit was flipped
    block_count: int
    uncorrectable: bool  # always False for this module (Hamming(7,4) always
    # "corrects" a nonzero syndrome by flipping one bit - it has no way to
    # detect a 2-bit error as uncorrectable vs. a 1-bit error; see module
    # docstring). Kept as an explicit field for architectural symmetry with
    # future FEC schemes that CAN detect uncorrectable blocks.


def decode(code_bits: str) -> DecodeResult:
    """Decode a Hamming(7,4) codeword bit string (length must be a
    multiple of ``CODE_BITS_PER_BLOCK`` == 7) back into data bits, applying
    single-bit error correction per block."""
    if len(code_bits) % CODE_BITS_PER_BLOCK != 0:
        raise ValueError(
            f"fec.decode: input length {len(code_bits)} is not a multiple of "
            f"{CODE_BITS_PER_BLOCK} bits (not a valid sequence of Hamming(7,4) blocks)."
        )
    if any(c not in "01" for c in code_bits):
        raise ValueError("fec.decode: input contains non-binary characters.")
    block_count = len(code_bits) // CODE_BITS_PER_BLOCK
    data_parts = []
    corrected_error_count = 0
    for i in range(0, len(code_bits), CODE_BITS_PER_BLOCK):
        result = _decode_codeword(code_bits[i : i + CODE_BITS_PER_BLOCK])
        data_parts.append(result.data_bits)
        if result.corrected:
            corrected_error_count += 1
    return DecodeResult(
        data_bits="".join(data_parts),
        corrected_error_count=corrected_error_count,
        block_count=block_count,
        uncorrectable=False,
    )


def encode_bytes(data: bytes) -> str:
    """Convenience: bytes -> Hamming(7,4)-encoded bit string."""
    return encode(bytes_to_bits(data))


def decode_to_bytes(code_bits: str) -> "DecodeResult":
    """Convenience: Hamming(7,4)-encoded bit string -> DecodeResult whose
    ``data_bits`` has already been validated to be a multiple of 8 bits
    and can be safely passed to ``bits_to_bytes``."""
    result = decode(code_bits)
    if len(result.data_bits) % 8 != 0:
        raise ValueError(
            f"fec.decode_to_bytes: decoded {len(result.data_bits)} data bits, not a "
            "multiple of 8; input was not a whole number of encoded bytes."
        )
    return result
