"""Test category 6 (FEC no-error decoding) and 7 (FEC error correction)."""

import random

import pytest

from transmitter import fec


def _random_bits(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("01") for _ in range(n))


@pytest.mark.parametrize("n_nibbles", [1, 2, 5, 16, 64])
def test_fec_no_error_round_trip(n_nibbles):
    """Category 6: encode then decode with no corruption recovers the
    exact original data and reports zero corrected errors."""
    data = _random_bits(n_nibbles * 4, seed=n_nibbles)
    encoded = fec.encode(data)
    assert len(encoded) == n_nibbles * fec.CODE_BITS_PER_BLOCK
    result = fec.decode(encoded)
    assert result.data_bits == data
    assert result.corrected_error_count == 0
    assert result.block_count == n_nibbles


def test_fec_rejects_non_multiple_of_4():
    with pytest.raises(ValueError):
        fec.encode("101")  # 3 bits, not a multiple of 4


def test_fec_rejects_non_multiple_of_7():
    with pytest.raises(ValueError):
        fec.decode("101010")  # 6 bits, not a multiple of 7


@pytest.mark.parametrize("trial", range(50))
def test_fec_corrects_single_bit_error_per_block(trial):
    """Category 7: exactly one bit error anywhere in a 7-bit block is
    always corrected, for every possible single-bit-error position."""
    rng = random.Random(trial)
    data = "".join(rng.choice("01") for _ in range(4))
    encoded = fec.encode(data)
    for flip_pos in range(7):
        corrupted = list(encoded)
        corrupted[flip_pos] = "1" if corrupted[flip_pos] == "0" else "0"
        result = fec.decode("".join(corrupted))
        assert result.data_bits == data, f"Failed to correct bit {flip_pos} flipped"
        assert result.corrected_error_count == 1


def test_fec_two_bit_error_is_a_documented_limitation():
    """A 2-bit error per 7-bit block is NOT correctable by Hamming(7,4) -
    it may silently produce the WRONG data. This test documents that
    known limitation exists (not that it always mis-corrects to a
    SPECIFIC wrong value, just that it does not reliably preserve the
    original data), which is exactly why interleaving is required."""
    data = "1011"
    encoded = fec.encode(data)
    corrupted = list(encoded)
    corrupted[0] = "1" if corrupted[0] == "0" else "0"
    corrupted[1] = "1" if corrupted[1] == "0" else "0"
    result = fec.decode("".join(corrupted))
    # Not asserting equality OR inequality to `data` - by construction some
    # 2-bit error patterns happen to still decode correctly and some don't;
    # the point is decode() never raises and always returns *some* 4-bit
    # result without crashing, and does not, by itself, detect the failure
    # (uncorrectable is always False for this scheme - see fec.py docstring).
    assert len(result.data_bits) == 4
    assert result.uncorrectable is False


def test_fec_multi_block_error_isolation():
    """Corrupting one bit in EACH of several blocks corrects all of them
    independently (no cross-block interference)."""
    data = _random_bits(40, seed=1)  # 10 blocks
    encoded = fec.encode(data)
    corrupted = list(encoded)
    for block in range(10):
        pos = block * 7 + (block % 7)
        corrupted[pos] = "1" if corrupted[pos] == "0" else "0"
    result = fec.decode("".join(corrupted))
    assert result.data_bits == data
    assert result.corrected_error_count == 10


def test_bytes_bits_round_trip():
    data = bytes(range(256))
    bits = fec.bytes_to_bits(data)
    assert len(bits) == 256 * 8
    assert fec.bits_to_bytes(bits) == data


def test_encode_bytes_decode_to_bytes_round_trip():
    data = b"Audio Encryptor OVA"
    encoded_bits = fec.encode_bytes(data)
    result = fec.decode_to_bytes(encoded_bits)
    assert fec.bits_to_bytes(result.data_bits) == data
