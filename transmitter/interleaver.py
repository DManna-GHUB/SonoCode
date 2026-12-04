#!/usr/bin/env python3
"""
Deterministic block interleaver for Audio Encryptor OVA.

Purpose
-------
The physical layer transmits ~10 symbols/s (20 raw bits/s). A real acoustic
burst of noise/dropout lasting roughly 200-500 ms corrupts 2-5 CONSECUTIVE
symbols, i.e. 4-10 CONSECUTIVE bits in the transmitted stream. Hamming(7,4)
(see ``fec.py``) can only correct 1 bit error per independent 7-bit block -
a burst of 4-10 consecutive bit errors landing inside as few as 1-2
physically-adjacent 7-bit blocks would overwhelm it. Interleaving breaks up
that adjacency: bits that are adjacent in the ORIGINAL (FEC-encoded) stream
are scattered apart in the TRANSMITTED stream, so a contiguous transmission
burst instead lands as (at most) 1 error in each of several DIFFERENT FEC
blocks - each independently correctable.

Algorithm: classic rectangular block interleaver
-------------------------------------------------
Given a bit string of length ``n`` and a configured ``depth`` (number of
matrix ROWS):

    1. cols = ceil(n / depth)
    2. Zero-pad the input on the right to exactly ``depth * cols`` bits
       (deterministic; the exact padding length is `depth*cols - n` and is
       fully recoverable given ``depth`` and the ORIGINAL length ``n`` -
       see ``deinterleave``'s ``original_length`` parameter).
    3. Write the padded bits ROW-MAJOR into a ``depth`` x ``cols`` matrix:
       matrix[row][col] = padded[row*cols + col]
    4. Read the matrix out COLUMN-MAJOR to produce the transmitted bit
       string: for col in 0..cols-1, for row in 0..depth-1: emit
       matrix[row][col].

Deinterleaving performs the exact inverse (fills the matrix column-major
from the received bits, reads it out row-major, then truncates the result
back to ``original_length`` bits, discarding the deterministic zero
padding). This guarantees, for ANY bit string and ANY valid depth:

    deinterleave(interleave(bits, depth), depth, len(bits)) == bits

Why this spreads bursts apart: two bits that are adjacent in the original
stream (same row, columns ``c`` and ``c+1``) land ``depth`` positions apart
in the transmitted stream (transmitted position = col*depth + row). So a
transmission burst of up to ``depth`` CONSECUTIVE corrupted bits lands on
``depth`` different ROWS of the same COLUMN, which map back to original
positions spaced ``cols`` apart. As long as ``cols >= CODE_BITS_PER_BLOCK``
(7, from ``fec.py``) - true for any payload of a few bytes or more at the
default depth - those ``cols``-apart original positions fall into
DIFFERENT 7-bit Hamming blocks, so the burst is spread into (at most) 1
error per block instead of piling up in one or two blocks. This is the
concrete mechanism by which "depth" bounds the burst length this
interleaver can convert into independently-correctable single-bit errors.

Chosen depth
------------
``DEFAULT_DEPTH = 10``. At 10 symbols/s (2 bits/symbol), a burst of up to
10 consecutive corrupted bits corresponds to up to 5 consecutive corrupted
symbols (~500 ms) - matching the burst duration this project targets (per
requirement: "consider burst errors lasting roughly 200-500 ms (2-5
symbols)"). This is deliberately NOT made huge (e.g. hundreds of rows):
a larger depth adds proportionally more interleaver latency/padding
overhead for no benefit against the stated burst-duration target, so 10
is the smallest depth that comfortably covers a 5-symbol (10-bit) burst.
It is configurable (the ``depth`` parameter here, and
``common.protocol.DEFAULT_INTERLEAVER_DEPTH`` at the protocol level) so it
can be revisited if real-world burst statistics warrant it.

Known limitation (documented, not hidden): for VERY short payloads, `cols`
can fall below 7, weakening (but not eliminating) the "different block"
guarantee above for the LAST few rows of the matrix. This is inherent to
any fixed-depth block interleaver applied to short messages and is called
out explicitly in ``tests/test_interleaver.py``.
"""

from __future__ import annotations

import math

DEFAULT_DEPTH: int = 10


def padded_length(n_bits: int, depth: int) -> int:
    """Return the total (padded) bit length the interleaver matrix will
    use for an input of length ``n_bits`` at the given ``depth`` - i.e.
    ``ceil(n_bits / depth) * depth``. Exposed separately (not just inlined
    inside ``interleave``) so capacity-calculation code
    (``common/protocol.py``) can account for interleaver padding overhead
    WITHOUT re-implementing this formula - there is exactly one
    implementation of the padding rule, used by both the actual
    interleaver and the capacity calculator."""
    if depth <= 0:
        raise ValueError(f"interleaver depth must be positive, got {depth}.")
    if n_bits == 0:
        return 0
    cols = math.ceil(n_bits / depth)
    return depth * cols


def interleave(bits: str, depth: int = DEFAULT_DEPTH) -> str:
    """Block-interleave ``bits`` (a '0'/'1' string) using ``depth`` matrix
    rows. See module docstring for the algorithm. Handles arbitrary
    lengths (including zero-length input and lengths that do not evenly
    divide ``depth``) by deterministic zero-padding."""
    if any(c not in "01" for c in bits):
        raise ValueError("interleave: input contains non-binary characters.")
    n = len(bits)
    if n == 0:
        return ""
    total = padded_length(n, depth)
    cols = total // depth
    padded = bits + "0" * (total - n)

    # matrix[row][col] = padded[row*cols + col]; emit column-major.
    out = [""] * total
    pos = 0
    for col in range(cols):
        for row in range(depth):
            out[pos] = padded[row * cols + col]
            pos += 1
    return "".join(out)


def deinterleave(bits: str, original_length: int, depth: int = DEFAULT_DEPTH) -> str:
    """Invert ``interleave``: given the (possibly zero-padded) interleaved
    bit string and the ORIGINAL pre-padding length, recover exactly the
    original bit string. ``len(bits)`` must equal
    ``padded_length(original_length, depth)`` - this is always the case
    for data produced by ``interleave(bits_of_that_original_length,
    depth)``; a mismatch raises ValueError rather than silently
    misaligning the matrix."""
    if any(c not in "01" for c in bits):
        raise ValueError("deinterleave: input contains non-binary characters.")
    if original_length == 0:
        if len(bits) != 0:
            raise ValueError("deinterleave: original_length is 0 but interleaved input is non-empty.")
        return ""
    expected_total = padded_length(original_length, depth)
    if len(bits) != expected_total:
        raise ValueError(
            f"deinterleave: interleaved input has {len(bits)} bits, expected exactly "
            f"{expected_total} bits for original_length={original_length}, depth={depth}."
        )
    cols = expected_total // depth

    # Inverse: bits were emitted column-major from matrix[row][col]; fill a
    # buffer at row*cols+col from the received (column-major) order, then
    # read the buffer back out row-major (its natural order) and truncate.
    buffer = [""] * expected_total
    pos = 0
    for col in range(cols):
        for row in range(depth):
            buffer[row * cols + col] = bits[pos]
            pos += 1
    return "".join(buffer)[:original_length]
