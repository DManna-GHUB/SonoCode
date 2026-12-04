"""Test category 4 (CRC32) and 5 (CRC corruption detection)."""

from transmitter import crc


def test_crc32_standard_check_vector():
    """CRC-32/ISO-HDLC standard self-test vector: CRC32("123456789") == 0xCBF43926."""
    assert crc.crc32(b"123456789") == 0xCBF43926
    assert crc.crc32(b"123456789") == crc.CRC32_CHECK_VALUE


def test_crc32_empty_input():
    assert crc.crc32(b"") == 0


def test_crc32_deterministic():
    data = b"Audio Encryptor OVA"
    assert crc.crc32(data) == crc.crc32(data)


def test_crc32_bytes_length_and_order():
    value = crc.crc32(b"hello")
    as_bytes = crc.crc32_bytes(b"hello", "big")
    assert len(as_bytes) == 4
    assert int.from_bytes(as_bytes, "big") == value
    # Little-endian round trip sanity (not used in the frame, but the API supports it).
    as_bytes_le = crc.crc32_bytes(b"hello", "little")
    assert int.from_bytes(as_bytes_le, "little") == value


def test_crc32_detects_single_bit_corruption():
    """Category 5: flipping any single bit must change the CRC (extremely
    high probability property of CRC32; verified exhaustively for a
    representative message)."""
    data = b"Hello from my Audio Encryptor!"
    original_crc = crc.crc32(data)
    for byte_index in range(len(data)):
        for bit_index in range(8):
            corrupted = bytearray(data)
            corrupted[byte_index] ^= 1 << bit_index
            assert crc.crc32(bytes(corrupted)) != original_crc, (
                f"CRC32 failed to detect single-bit corruption at byte {byte_index}, bit {bit_index}"
            )


def test_verify_helper():
    data = b"payload"
    good = crc.crc32(data)
    assert crc.verify(data, good) is True
    assert crc.verify(data, good ^ 1) is False
