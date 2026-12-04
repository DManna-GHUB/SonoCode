#!/usr/bin/env python3
"""
CRC32 for Audio Encryptor OVA frame integrity checking.

This wraps Python's built-in ``zlib.crc32``, which implements the
standard CRC-32 algorithm known as CRC-32/ISO-HDLC (the same variant used
by Ethernet, gzip, PNG, and zlib itself) - NOT a hand-rolled/bespoke
variant. Parameters, stated explicitly (using the Rocksoft/"catalogue"
naming convention):

    Width       : 32 bits
    Polynomial  : 0x04C11DB7   (normal form)
                  0xEDB88320   (reflected form; what the bit-serial/
                                table-driven implementation actually
                                shifts against - both describe the SAME
                                polynomial, just written for different
                                bit orders)
    Init        : 0xFFFFFFFF   (register pre-set to all-ones)
    RefIn       : True         (each input byte is processed LSB-first)
    RefOut      : True         (the final register is bit-reversed
                                before XorOut is applied)
    XorOut      : 0xFFFFFFFF   (final register is XORed with all-ones)
    Check value : 0xCBF43926   (CRC-32 of the ASCII bytes "123456789",
                                the standard self-test vector for this
                                exact parameter set - verified by
                                tests/test_crc.py)

This is CRC-32/ISO-HDLC per the CRC catalogue (crcmod/reveng naming);
``zlib.crc32`` implements exactly this parameter set, which is why no
custom bit-shifting implementation is written here.

Byte order in the frame: wherever a CRC32 value is stored as 4 bytes in
the wire frame (HEADER_CRC32 or PAYLOAD_CRC32 in ``common/protocol.py``),
it is stored BIG-ENDIAN (most significant byte first), matching every
other multi-byte field in the frame. This is a framing choice made by
``common/protocol.py`` - the integer CRC value itself (as returned by the
functions here) is byte-order-agnostic until serialized.

Coverage: which frame fields each CRC32 actually protects is defined and
documented in ``common/protocol.py`` (``build_header``/``parse_header`` for
the header CRC, ``append_payload_crc``/``verify_payload_crc`` for the
payload CRC) - this module only provides the raw checksum primitive.
"""

from __future__ import annotations

import zlib

CRC32_INIT: int = 0xFFFFFFFF
CRC32_XOROUT: int = 0xFFFFFFFF
CRC32_POLY_NORMAL: int = 0x04C11DB7
CRC32_POLY_REFLECTED: int = 0xEDB88320
CRC32_NUM_BYTES: int = 4

# Standard self-test vector for CRC-32/ISO-HDLC: CRC32(b"123456789") == 0xCBF43926.
CRC32_CHECK_INPUT: bytes = b"123456789"
CRC32_CHECK_VALUE: int = 0xCBF43926


def crc32(data: bytes) -> int:
    """Compute the CRC-32/ISO-HDLC checksum of ``data`` as an unsigned
    32-bit integer (0 .. 0xFFFFFFFF)."""
    return zlib.crc32(data) & 0xFFFFFFFF


def crc32_bytes(data: bytes, byte_order: str = "big") -> bytes:
    """Compute the CRC-32 of ``data`` and return it as exactly 4 bytes,
    serialized in ``byte_order`` (default 'big', matching every other
    multi-byte field in the Audio Encryptor OVA frame format)."""
    return crc32(data).to_bytes(CRC32_NUM_BYTES, byte_order)


def verify(data: bytes, expected_crc: int) -> bool:
    """Return True iff CRC-32(data) == expected_crc."""
    return crc32(data) == expected_crc
