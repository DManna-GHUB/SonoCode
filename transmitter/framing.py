#!/usr/bin/env python3
"""
Frame assembly for Audio Encryptor OVA.

Turns a raw payload (arbitrary bytes) into the exact bit string that gets
handed to ``transmitter/fsk_modulator.py`` for 4-FSK modulation, following
the pipeline required by the project:

    PAYLOAD -> +CRC32 -> FEC encode -> (optional) interleave  \\
                                                                 } -> concat
    HEADER  -> +CRC32 -> FEC encode -> (always) interleave    /

    SYNC_WORD_BITS + header_bits + payload_bits  ==  full frame bit string

This module contains NO audio/timestamp/interactivity logic (that lives in
``transmitter.py``) and does not redefine the frame FORMAT itself (that is
``common/protocol.py``'s job) - it only assembles the pieces in the right
order, calling ``crc.py``/``fec.py``/``interleaver.py`` exactly once each,
so there is a single, unambiguous place where "this is the transmit
pipeline" is expressed.
"""

from __future__ import annotations

from dataclasses import dataclass

from common import constants, protocol
from transmitter import fec, interleaver


@dataclass(frozen=True)
class FrameBuildResult:
    """Everything about one built frame, for diagnostics/UI display."""

    bits: str  # full frame bit string (SYNC_WORD + header + payload), ready to modulate
    payload_length: int  # raw payload length in bytes (pre-CRC/FEC)
    raw_frame_bytes: int  # HEADER_TOTAL_SIZE + payload_length + PAYLOAD_CRC_SIZE (logical frame size)
    interleaving_enabled: bool
    header_corrected_errors: int  # always 0 for a freshly-built frame; kept for symmetry with decode side
    num_symbols: int
    duration_s: float


def build_frame(payload: bytes, interleaving_enabled: bool = True, depth: int = protocol.DEFAULT_INTERLEAVER_DEPTH) -> FrameBuildResult:
    """Build the complete transmit bit string for ``payload``.

    Raises ValueError if ``payload`` exceeds ``protocol.MAX_PAYLOAD_LENGTH``
    (the receiver's PAYLOAD_LENGTH header field cannot represent more) -
    the caller (``transmitter.py``) is expected to have already checked
    against the DYNAMIC time-based capacity before calling this, but this
    is also enforced here as a hard backstop.
    """
    if len(payload) > protocol.MAX_PAYLOAD_LENGTH:
        raise ValueError(
            f"Payload is {len(payload)} bytes, exceeding the protocol maximum of "
            f"{protocol.MAX_PAYLOAD_LENGTH} bytes (PAYLOAD_LENGTH is a 16-bit field)."
        )

    header_bytes = protocol.build_header(len(payload), interleaving_enabled)
    header_encoded = fec.encode(fec.bytes_to_bits(header_bytes))
    # HEADER_BLOCK is ALWAYS interleaved, regardless of interleaving_enabled
    # (see common/protocol.py module docstring: bootstrap requirement).
    header_bits = interleaver.interleave(header_encoded, protocol.DEFAULT_INTERLEAVER_DEPTH)

    payload_with_crc = protocol.append_payload_crc(payload)
    payload_encoded = fec.encode(fec.bytes_to_bits(payload_with_crc))
    payload_bits = interleaver.interleave(payload_encoded, depth) if interleaving_enabled else payload_encoded

    full_bits = protocol.SYNC_WORD_BITS + header_bits + payload_bits
    num_symbols = len(full_bits) // 2

    return FrameBuildResult(
        bits=full_bits,
        payload_length=len(payload),
        raw_frame_bytes=protocol.HEADER_TOTAL_SIZE + len(payload) + protocol.PAYLOAD_CRC_SIZE,
        interleaving_enabled=interleaving_enabled,
        header_corrected_errors=0,
        num_symbols=num_symbols,
        duration_s=num_symbols * constants.SYMBOL_DURATION,
    )
