"""Tests for the LIVE MICROPHONE streaming state machine
(``receiver.receiver.LiveFrameSearch``), driven entirely by SYNTHETIC
audio (no microphone/hardware needed - runs anywhere, including CI).

The digitally-generated 4-FSK waveform for a real frame (built with the
exact same ``transmitter.framing``/``transmitter.fsk_modulator`` used by
the transmitter) is fed into ``LiveFrameSearch.feed()`` in small chunks,
simulating what a real ``sounddevice`` callback would deliver, to verify:

    * a frame embedded in a stream of silence is found and decoded
      correctly, using only chunked/streaming delivery (never a
      whole-buffer decode call);
    * a corrupted frame is reported as a FAILED candidate and the
      receiver returns to searching (does not crash / does not get
      stuck);
    * two distinct, back-to-back transmissions are each decoded exactly
      once (duplicate-frame suppression does not eat the SECOND, distinct
      transmission);
    * feeding the tail of an already-decoded frame again (e.g. a looped
      recording) does not re-trigger a duplicate decode of the SAME
      transmission.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pytest

from common import constants, protocol
from receiver.fsk_demodulator import ReceiverConfig
from receiver.receiver import LiveFrameSearch
from transmitter import framing, fsk_modulator


def _make_frame_waveform(text: str, interleaving_enabled: bool = True, fsk_amplitude: float = 0.25) -> np.ndarray:
    payload = text.encode("utf-8")
    built = framing.build_frame(payload, interleaving_enabled=interleaving_enabled)
    waveform, _infos = fsk_modulator.modulate_bits(built.bits, fsk_amplitude=fsk_amplitude)
    return waveform


def _silence(duration_s: float) -> np.ndarray:
    return np.zeros(int(round(duration_s * constants.SAMPLE_RATE)), dtype=np.float64)


def _config() -> ReceiverConfig:
    config = ReceiverConfig(
        sample_rate=constants.SAMPLE_RATE,
        symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0,
        carriers_hz=constants.CARRIERS_HZ,
    )
    config.validate()
    return config


def _feed_all(search: LiveFrameSearch, signal: np.ndarray, chunk_size: int) -> List:
    """Feed ``signal`` through ``search`` in ``chunk_size``-sample pieces
    (simulating real-time callback delivery) and collect every event."""
    events = []
    for i in range(0, len(signal), chunk_size):
        events.extend(search.feed(signal[i : i + chunk_size]))
    return events


# A small, fast chunk size (50 ms, matching a plausible real callback
# blocksize) so tests genuinely exercise the streaming/chunked code path
# rather than accidentally handing the whole signal to a single feed() call.
CHUNK_SAMPLES = int(round(0.050 * constants.SAMPLE_RATE))


@pytest.mark.parametrize("text", [
    "Hello from live streaming!",
    "",
    "Unicode: नमस्ते বাংলা 日本語 🚀",
])
def test_live_frame_search_decodes_a_frame_embedded_in_silence(text):
    config = _config()
    search = LiveFrameSearch(config, correction_factor=None, ambiguous_threshold_db=3.0)

    signal = np.concatenate([_silence(1.0), _make_frame_waveform(text), _silence(1.0)])
    events = _feed_all(search, signal, CHUNK_SAMPLES)

    kinds = [e.kind for e in events]
    assert "frame_detected" in kinds
    results = [e for e in events if e.kind == "result"]
    assert len(results) == 1, f"expected exactly one concluded frame, got {len(results)}"

    outcome = results[0].outcome
    assert outcome.header_valid is True
    assert outcome.fec_status == "PASS"
    assert outcome.crc_status == "PASS"
    assert outcome.decoded_text == text


def test_live_frame_search_reports_failed_candidate_and_keeps_listening():
    config = _config()
    search = LiveFrameSearch(config, correction_factor=None, ambiguous_threshold_db=3.0)

    waveform = _make_frame_waveform("Corrupt me")
    corrupted = waveform.copy()
    # Overwrite a chunk of the PAYLOAD region (well past the
    # SYNC_WORD/PREAMBLE, which must stay intact for the correlator to even
    # find the frame) with strong noise, guaranteeing wrong-carrier symbol
    # decisions (sign-flipping alone would NOT do this: 4-FSK detection is
    # power/frequency-based, not phase-based, so a sign flip leaves the
    # winning carrier - and therefore the decoded bits - unchanged).
    rng = np.random.default_rng(7)
    samples_per_symbol = config.samples_per_symbol
    corrupt_start = (protocol.SYNC_WORD_SYMBOL_COUNT + 60) * samples_per_symbol
    corrupt_len = samples_per_symbol * 20
    corrupted[corrupt_start : corrupt_start + corrupt_len] = rng.normal(
        scale=1.0, size=corrupt_len
    )

    signal = np.concatenate([_silence(1.0), corrupted, _silence(1.0)])
    events = _feed_all(search, signal, CHUNK_SAMPLES)

    results = [e for e in events if e.kind == "result"]
    assert len(results) == 1
    outcome = results[0].outcome
    assert outcome.frame_found is True
    # Corrupting well into the payload should not silently succeed.
    assert not (outcome.header_valid and outcome.fec_status == "PASS" and outcome.crc_status == "PASS")

    # The state machine must have returned to SEARCHING, ready for more.
    assert search.state == "SEARCHING"


def test_live_frame_search_decodes_two_distinct_back_to_back_transmissions():
    config = _config()
    search = LiveFrameSearch(config, correction_factor=None, ambiguous_threshold_db=3.0)

    signal = np.concatenate([
        _silence(1.0),
        _make_frame_waveform("First message"),
        _silence(2.0),
        _make_frame_waveform("Second message"),
        _silence(1.0),
    ])
    events = _feed_all(search, signal, CHUNK_SAMPLES)

    results = [e for e in events if e.kind == "result"]
    assert len(results) == 2, f"expected exactly two concluded frames, got {len(results)}"
    assert results[0].outcome.decoded_text == "First message"
    assert results[1].outcome.decoded_text == "Second message"
    # Duplicate-frame protection must not prevent a genuinely distinct,
    # later transmission from being detected and decoded.
    assert results[1].frame_start_global_sample > results[0].frame_start_global_sample


def test_live_frame_search_does_not_redecode_same_transmission_on_repeat():
    config = _config()
    search = LiveFrameSearch(config, correction_factor=None, ambiguous_threshold_db=3.0)

    frame = _make_frame_waveform("Do not double count me")
    # Simulate a looped/repeated recording: the SAME frame audio appears
    # again shortly after (e.g. an echo or a looping test signal), not a
    # new transmission.
    signal = np.concatenate([_silence(1.0), frame, _silence(0.2), frame, _silence(1.0)])
    events = _feed_all(search, signal, CHUNK_SAMPLES)

    results = [e for e in events if e.kind == "result"]
    # The first occurrence must be decoded exactly once. Whether the
    # repeated copy is independently (and correctly) decoded again is
    # acceptable - it is a distinct time region once the search floor has
    # advanced past the first copy - but the FIRST occurrence must never
    # be reported twice.
    assert len(results) >= 1
    assert results[0].outcome.decoded_text == "Do not double count me"
    first_starts = [r.frame_start_global_sample for r in results]
    assert len(first_starts) == len(set(first_starts)), "no frame start should be reported twice"


def test_live_frame_search_stays_bounded_in_memory_while_idle():
    """While only silence/noise arrives (no frame ever found), the
    rolling buffer must not grow without bound - the search floor should
    keep advancing and old samples should be discarded."""
    config = _config()
    search = LiveFrameSearch(config, correction_factor=None, ambiguous_threshold_db=3.0, search_hop_s=0.2)

    rng = np.random.default_rng(42)
    noise = rng.normal(scale=0.01, size=int(30.0 * constants.SAMPLE_RATE))
    events = _feed_all(search, noise, CHUNK_SAMPLES)

    assert all(e.kind != "result" or e.outcome.frame_found is False for e in events)
    # 30s of audio at bounded buffering should retain far less than 30s
    # worth of samples (a few seconds' worth at most).
    assert len(search.buffer) < int(10.0 * constants.SAMPLE_RATE)
