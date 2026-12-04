"""Test category 8 (interleave/deinterleave), 9 (partial interleaver
blocks), 10 (burst-error recovery)."""

import random

import pytest

from transmitter import fec, interleaver


def _random_bits(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("01") for _ in range(n))


@pytest.mark.parametrize("n", [0, 1, 3, 4, 7, 10, 13, 37, 100, 1000])
@pytest.mark.parametrize("depth", [1, 2, 5, 10, 23])
def test_round_trip_arbitrary_lengths(n, depth):
    """Category 8/9: deinterleave(interleave(bits)) == bits for ANY length
    (including lengths that do NOT evenly divide depth - i.e. partial
    final blocks) and any depth."""
    bits = _random_bits(n, seed=n * 1000 + depth)
    interleaved = interleaver.interleave(bits, depth)
    recovered = interleaver.deinterleave(interleaved, original_length=n, depth=depth)
    assert recovered == bits


def test_partial_block_padding_is_deterministic_and_stripped():
    """Category 9: a length that does not evenly divide depth produces a
    padded interleaved stream, but deinterleave strips exactly that padding."""
    bits = "1101"  # 4 bits, depth 10 -> padded to 10 bits (6 zero-padded)
    interleaved = interleaver.interleave(bits, depth=10)
    assert len(interleaved) == 10
    recovered = interleaver.deinterleave(interleaved, original_length=4, depth=10)
    assert recovered == bits


def test_interleave_is_deterministic():
    """Category: deterministic output - same input always produces the
    same output (no randomness anywhere in the interleaver)."""
    bits = _random_bits(123, seed=7)
    assert interleaver.interleave(bits, 10) == interleaver.interleave(bits, 10)
    assert interleaver.interleave(bits, 10) == interleaver.interleave(bits, 10)


def test_interleave_actually_reorders_adjacent_bits():
    """Sanity: interleaving must actually change bit ORDER (not be a no-op)
    for a non-trivial input, otherwise it provides no burst protection."""
    bits = "0" * 50 + "1" * 50  # highly structured; a no-op would be obvious
    interleaved = interleaver.interleave(bits, depth=10)
    assert interleaved != bits


def test_padded_length_matches_actual_output_length():
    for n in [0, 1, 9, 10, 11, 99, 100, 101]:
        for depth in [1, 3, 10]:
            bits = _random_bits(n, seed=n + depth)
            assert len(interleaver.interleave(bits, depth)) == interleaver.padded_length(n, depth)


def test_deinterleave_rejects_wrong_length():
    bits = _random_bits(20, seed=1)
    interleaved = interleaver.interleave(bits, depth=10)
    with pytest.raises(ValueError):
        interleaver.deinterleave(interleaved[:-1], original_length=20, depth=10)  # wrong length


@pytest.mark.parametrize("burst_len", [1, 2, 5, 10])
def test_burst_error_recovery_with_fec(burst_len):
    """Category 10: a burst of `burst_len` CONSECUTIVE corrupted bits in
    the TRANSMITTED (interleaved) stream is fully recoverable via
    deinterleave+FEC, as long as burst_len <= interleaver depth (the
    documented design guarantee - see interleaver.py module docstring)."""
    depth = 10
    data = _random_bits(4 * 60, seed=burst_len)  # 60 Hamming(7,4) blocks
    encoded = fec.encode(data)
    interleaved = interleaver.interleave(encoded, depth)

    rng = random.Random(burst_len * 99)
    burst_start = rng.randint(0, len(interleaved) - burst_len - 1)
    corrupted = list(interleaved)
    for i in range(burst_start, burst_start + burst_len):
        corrupted[i] = "1" if corrupted[i] == "0" else "0"
    corrupted = "".join(corrupted)

    deinterleaved = interleaver.deinterleave(corrupted, original_length=len(encoded), depth=depth)
    result = fec.decode(deinterleaved)
    assert result.data_bits == data, f"Burst of {burst_len} consecutive bit errors was NOT fully recovered"
    assert result.corrected_error_count == burst_len


def test_burst_error_exceeding_depth_may_fail():
    """Documented limitation: a burst LONGER than depth can put 2 errors
    in the same FEC block, which Hamming(7,4) cannot correct. This test
    demonstrates the failure mode exists (does not assert it NEVER
    recovers - some patterns still get lucky - only that the guarantee is
    bounded by depth, as documented)."""
    depth = 10
    data = _random_bits(4 * 60, seed=12345)
    encoded = fec.encode(data)
    interleaved = interleaver.interleave(encoded, depth)

    # A burst of 2*depth guarantees at least one block gets 2 errors,
    # because depth-consecutive corrupted bits map to one bit in each of
    # `depth` DIFFERENT blocks - a burst of 2*depth hits each of those
    # blocks TWICE.
    burst_len = depth * 2
    corrupted = list(interleaved)
    for i in range(0, burst_len):
        corrupted[i] = "1" if corrupted[i] == "0" else "0"
    corrupted = "".join(corrupted)

    deinterleaved = interleaver.deinterleave(corrupted, original_length=len(encoded), depth=depth)
    # The key guarantee being tested: decode() never raises/crashes even
    # when the burst exceeds what the interleaver can fully protect
    # against (it just may return incorrect data for the affected blocks,
    # per fec.py's documented 2-bit-error limitation).
    result = fec.decode(deinterleaved)
    assert result.block_count == len(encoded) // fec.CODE_BITS_PER_BLOCK
    assert result.data_bits != data, (
        "Expected this deliberately-oversized burst to corrupt at least one block's data "
        "(if this ever fails, it is not a bug - it just means this particular random seed's "
        "2-bit error happened to still decode correctly, which is possible but not guaranteed)."
    )
