#!/usr/bin/env python3
"""
Binary frame protocol for Audio Encryptor OVA.

This module defines the DETERMINISTIC binary frame format shared by the
transmitter (``transmitter/framing.py``) and receiver
(``receiver/synchronizer.py``, ``receiver/receiver.py``), plus the dynamic
payload-capacity formula. It contains no audio I/O and no interactivity -
pure data-format definitions and pure functions, so both sides import
exactly the same logic instead of re-implementing it.

FRAME LAYOUT (transmission order, left to right)
=================================================

    PREAMBLE (13 symbols, 26 bits)   - Barker-13 autocorrelation sequence
    SYNC     (3 symbols, 6 bits)     - fixed marker, distinct from PREAMBLE
    HEADER_BLOCK                     - FEC + interleaved, ALWAYS 8 raw bytes:
        VERSION         (1 byte)
        FLAGS           (1 byte)
        PAYLOAD_LENGTH  (2 bytes, big-endian, unsigned)
        HEADER_CRC32    (4 bytes, big-endian) - CRC32 of the 4 bytes above
    PAYLOAD_BLOCK                    - FEC + (optionally) interleaved:
        PAYLOAD         (PAYLOAD_LENGTH bytes, arbitrary binary data)
        PAYLOAD_CRC32   (4 bytes, big-endian) - CRC32 of PAYLOAD only

Byte order: BIG-ENDIAN throughout (PAYLOAD_LENGTH, HEADER_CRC32,
PAYLOAD_CRC32) - the most significant byte is transmitted/stored first.
This is "network byte order" and is used consistently for every
multi-byte field, so there is only one convention to remember.

Why PREAMBLE+SYNC are never FEC-encoded or interleaved: they are not
"data" that needs error correction - they are a KNOWN, FIXED bit pattern
that the receiver correlates against to find the frame in the first
place. FEC/interleaving would only obscure the exact bit pattern being
searched for. A few bit errors in PREAMBLE/SYNC are tolerated by the
correlation search itself (a Hamming-distance threshold, not an exact
match) - see ``receiver/synchronizer.py``.

Why HEADER is ALWAYS FEC+interleaved regardless of the PAYLOAD's
interleaving flag: the receiver must decode HEADER (to learn
PAYLOAD_LENGTH and whether the payload is interleaved) before it knows
anything about the payload's own framing. If HEADER's own interleaving
were itself controlled by a bit stored INSIDE the header, decoding the
header would require already knowing the header's interleaving state -
a bootstrap problem. HEADER's coding is therefore fixed and unconditional;
only the PAYLOAD block's interleaving is switchable (FLAG_INTERLEAVING_ENABLED),
matching the requirement that FEC is always required while interleaving
has a diagnostic on/off switch.

CRC32 coverage (exactly, using ``transmitter/crc.py``'s CRC-32/ISO-HDLC):
    HEADER_CRC32  covers VERSION || FLAGS || PAYLOAD_LENGTH (4 bytes,
                  pre-FEC/pre-interleave). Protects the header fields
                  needed to safely parse the rest of the frame.
    PAYLOAD_CRC32 covers PAYLOAD only (pre-FEC/pre-interleave). Protects
                  the actual message content end-to-end.
    Neither CRC covers PREAMBLE, SYNC, or the other CRC field itself.

Capacity: ``max_payload_bytes()`` below computes, GIVEN an available
duration in seconds, the largest PAYLOAD_LENGTH whose resulting frame
(including PREAMBLE+SYNC+HEADER_BLOCK+PAYLOAD_BLOCK, FULLY accounting for
FEC expansion and interleaver padding) still fits - by construction, not
by any hard-coded byte limit.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Tuple

from common import constants
from transmitter import crc as crc_module
from transmitter import fec as fec_module
from transmitter import interleaver as interleaver_module

# --------------------------------------------------------------------------
# PREAMBLE + SYNC (fixed bit patterns for automatic frame detection)
# --------------------------------------------------------------------------

# Barker-13: one of the best-known short binary sequences for
# autocorrelation (its off-peak autocorrelation is always <= 1 in
# magnitude), which is exactly the property wanted here: a slid copy of
# PREAMBLE should not falsely match itself (or plausible music-derived bit
# patterns) at any offset other than the true alignment.
_BARKER_13: Tuple[int, ...] = (1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1)

# Map Barker +1/-1 to the two carriers FARTHEST apart in frequency
# (18000 Hz / 19500 Hz, i.e. symbols '00'/'11'), maximizing the
# frequency-domain separation of the two preamble symbol values for
# maximum detection robustness.
PREAMBLE_SYMBOLS: Tuple[str, ...] = tuple("11" if b == 1 else "00" for b in _BARKER_13)
PREAMBLE_SYMBOL_COUNT: int = len(PREAMBLE_SYMBOLS)  # 13

# SYNC: a short fixed marker using the OTHER two symbol values ('01','10'),
# immediately following PREAMBLE. Distinct alphabet usage from PREAMBLE
# reduces the chance that a preamble-like run of music bits also happens
# to continue into something sync-like by coincidence.
SYNC_SYMBOLS: Tuple[str, ...] = ("01", "10", "01")
SYNC_SYMBOL_COUNT: int = len(SYNC_SYMBOLS)  # 3

SYNC_WORD_SYMBOLS: Tuple[str, ...] = PREAMBLE_SYMBOLS + SYNC_SYMBOLS
SYNC_WORD_BITS: str = "".join(SYNC_WORD_SYMBOLS)
SYNC_WORD_SYMBOL_COUNT: int = len(SYNC_WORD_SYMBOLS)  # 16


# --------------------------------------------------------------------------
# Header format
# --------------------------------------------------------------------------

PROTOCOL_VERSION: int = 1

FLAG_INTERLEAVING_ENABLED: int = 0b00000001

HEADER_CORE_FORMAT: str = ">BBH"  # VERSION(1B), FLAGS(1B), PAYLOAD_LENGTH(2B) big-endian
HEADER_CORE_SIZE: int = struct.calcsize(HEADER_CORE_FORMAT)  # 4
HEADER_CRC_SIZE: int = crc_module.CRC32_NUM_BYTES  # 4
HEADER_TOTAL_SIZE: int = HEADER_CORE_SIZE + HEADER_CRC_SIZE  # 8 bytes

PAYLOAD_CRC_SIZE: int = crc_module.CRC32_NUM_BYTES  # 4

MAX_PAYLOAD_LENGTH: int = (1 << (HEADER_CORE_FORMAT.count("H") * 16)) - 1  # 65535 (uint16 field)

# The header block's channel coding is ALWAYS on (see module docstring),
# using this fixed interleaver depth (never affected by --no-interleaving).
DEFAULT_INTERLEAVER_DEPTH: int = interleaver_module.DEFAULT_DEPTH  # 10


def build_header(payload_length: int, interleaving_enabled: bool, version: int = PROTOCOL_VERSION) -> bytes:
    """Build the 8-byte HEADER_BLOCK payload (VERSION+FLAGS+PAYLOAD_LENGTH+HEADER_CRC32),
    pre-FEC/pre-interleave. Raises ValueError for out-of-range fields."""
    if not (0 <= version <= 255):
        raise ValueError(f"version must fit in 1 byte (0-255), got {version}.")
    if not (0 <= payload_length <= MAX_PAYLOAD_LENGTH):
        raise ValueError(f"payload_length {payload_length} out of range (0-{MAX_PAYLOAD_LENGTH}).")
    flags = FLAG_INTERLEAVING_ENABLED if interleaving_enabled else 0
    core = struct.pack(HEADER_CORE_FORMAT, version, flags, payload_length)
    header_crc = crc_module.crc32(core)
    return core + header_crc.to_bytes(HEADER_CRC_SIZE, "big")


@dataclass(frozen=True)
class HeaderInfo:
    """Parsed + CRC-validated contents of a HEADER_BLOCK."""

    version: int
    flags: int
    payload_length: int
    interleaving_enabled: bool
    crc_ok: bool


def parse_header(header_bytes: bytes) -> HeaderInfo:
    """Parse and CRC-check an 8-byte HEADER_BLOCK. Never raises on a CRC
    mismatch - reports it via ``crc_ok=False`` so callers can decide how to
    react (see requirement: never silently trust an invalid header)."""
    if len(header_bytes) != HEADER_TOTAL_SIZE:
        raise ValueError(f"parse_header: expected {HEADER_TOTAL_SIZE} bytes, got {len(header_bytes)}.")
    core = header_bytes[:HEADER_CORE_SIZE]
    received_crc = int.from_bytes(header_bytes[HEADER_CORE_SIZE:], "big")
    crc_ok = crc_module.verify(core, received_crc)
    version, flags, payload_length = struct.unpack(HEADER_CORE_FORMAT, core)
    return HeaderInfo(
        version=version,
        flags=flags,
        payload_length=payload_length,
        interleaving_enabled=bool(flags & FLAG_INTERLEAVING_ENABLED),
        crc_ok=crc_ok,
    )


def append_payload_crc(payload: bytes) -> bytes:
    """PAYLOAD -> PAYLOAD || PAYLOAD_CRC32 (4 bytes, big-endian)."""
    return payload + crc_module.crc32_bytes(payload, "big")


@dataclass(frozen=True)
class PayloadCrcResult:
    payload: bytes
    crc_ok: bool


def verify_payload_crc(payload_with_crc: bytes) -> PayloadCrcResult:
    """Split off and verify the trailing PAYLOAD_CRC32; never raises on
    mismatch (see requirement: report PASS/FAIL, never hide a failure)."""
    if len(payload_with_crc) < PAYLOAD_CRC_SIZE:
        raise ValueError(
            f"verify_payload_crc: input ({len(payload_with_crc)} bytes) is shorter than "
            f"PAYLOAD_CRC_SIZE ({PAYLOAD_CRC_SIZE})."
        )
    payload = payload_with_crc[:-PAYLOAD_CRC_SIZE]
    received_crc = int.from_bytes(payload_with_crc[-PAYLOAD_CRC_SIZE:], "big")
    return PayloadCrcResult(payload=payload, crc_ok=crc_module.verify(payload, received_crc))


# --------------------------------------------------------------------------
# Bit/symbol accounting (FEC expansion + interleaver padding), used for
# both actually building frames (transmitter/framing.py) and for the
# dynamic capacity calculation below - ONE formula, not two.
# --------------------------------------------------------------------------


def nibbles_for_bytes(n_bytes: int) -> int:
    return n_bytes * 2  # each byte is exactly 2 Hamming(7,4) nibbles


def encoded_bits_for_bytes(n_bytes: int) -> int:
    """Exact FEC-encoded (pre-interleave) bit length for ``n_bytes`` raw
    bytes. Public so the receiver can compute the exact pre-interleave
    length needed to call ``deinterleave(..., original_length=...)``
    without re-deriving this formula."""
    return nibbles_for_bytes(n_bytes) * fec_module.CODE_BITS_PER_BLOCK


def header_encoded_bits() -> int:
    """FEC-encoded (pre-interleave) bit length of the fixed-size HEADER_BLOCK."""
    return encoded_bits_for_bytes(HEADER_TOTAL_SIZE)


def payload_encoded_bits(payload_length: int) -> int:
    """FEC-encoded (pre-interleave) bit length of the PAYLOAD_BLOCK
    (PAYLOAD + PAYLOAD_CRC32) for a given payload length."""
    return encoded_bits_for_bytes(payload_length + PAYLOAD_CRC_SIZE)


def header_block_bits() -> int:
    """Exact bit length of the HEADER_BLOCK AFTER FEC + (always-on)
    interleaving - i.e. what actually gets modulated for the header."""
    return interleaver_module.padded_length(header_encoded_bits(), DEFAULT_INTERLEAVER_DEPTH)


def payload_block_bits(payload_length: int, interleaving_enabled: bool, depth: int = DEFAULT_INTERLEAVER_DEPTH) -> int:
    """Exact bit length of the PAYLOAD_BLOCK (PAYLOAD+PAYLOAD_CRC32) after
    FEC + (optional) interleaving."""
    raw_encoded = payload_encoded_bits(payload_length)
    if interleaving_enabled:
        return interleaver_module.padded_length(raw_encoded, depth)
    return raw_encoded


def frame_symbol_count(payload_length: int, interleaving_enabled: bool = True, depth: int = DEFAULT_INTERLEAVER_DEPTH) -> int:
    """Total number of 4-FSK symbols the COMPLETE frame (PREAMBLE+SYNC+
    HEADER_BLOCK+PAYLOAD_BLOCK) occupies for a given payload length."""
    total_bits = header_block_bits() + payload_block_bits(payload_length, interleaving_enabled, depth)
    if total_bits % constants.BITS_PER_SYMBOL != 0:
        raise AssertionError(
            f"Internal error: frame bit total {total_bits} is not a multiple of "
            f"BITS_PER_SYMBOL={constants.BITS_PER_SYMBOL}."
        )
    return SYNC_WORD_SYMBOL_COUNT + total_bits // constants.BITS_PER_SYMBOL


def frame_duration_s(payload_length: int, interleaving_enabled: bool = True, depth: int = DEFAULT_INTERLEAVER_DEPTH) -> float:
    return frame_symbol_count(payload_length, interleaving_enabled, depth) * constants.SYMBOL_DURATION


def available_symbols_for_duration(duration_s: float) -> int:
    """Whole symbols that fit in ``duration_s`` seconds (floor - a partial
    symbol cannot carry a full 4-FSK tone burst)."""
    if duration_s < 0:
        raise ValueError(f"duration_s must be >= 0, got {duration_s}.")
    return int(math.floor(duration_s / constants.SYMBOL_DURATION + 1e-9))


def max_payload_bytes(available_duration_s: float, interleaving_enabled: bool = True, depth: int = DEFAULT_INTERLEAVER_DEPTH) -> int:
    """Dynamically compute the largest PAYLOAD_LENGTH (bytes) whose frame
    fits within ``available_duration_s`` seconds, accounting for PREAMBLE,
    SYNC, HEADER, PAYLOAD, CRC32, FEC expansion, and interleaver padding -
    never a hard-coded byte limit.

    ``frame_symbol_count`` is monotonically non-decreasing in
    ``payload_length`` (more payload bytes never need FEWER symbols), so a
    binary search over payload_length correctly finds the maximum that
    fits even though the interleaver's padding makes the exact relationship
    a step function rather than perfectly linear."""
    available_symbols = available_symbols_for_duration(available_duration_s)
    min_frame_symbols = frame_symbol_count(0, interleaving_enabled, depth)
    if available_symbols < min_frame_symbols:
        return 0

    lo, hi = 0, min(MAX_PAYLOAD_LENGTH, available_symbols)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if frame_symbol_count(mid, interleaving_enabled, depth) <= available_symbols:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best
