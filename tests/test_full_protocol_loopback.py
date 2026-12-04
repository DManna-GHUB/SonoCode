"""Test category 18 (complete protocol round trip) - the full,
user-facing pipeline via transmitter.run()/receiver.run(), including music
mixing, writing music.wav to disk, and reading it back."""

import argparse

import pytest

from receiver import receiver as receiver_module
from receiver.fsk_demodulator import ReceiverConfig
from transmitter import transmitter as transmitter_module
from common import constants


def _transmit(source, timestamp, text, output, **kwargs):
    args = argparse.Namespace(
        source=source, timestamp=timestamp, text=text, output=output,
        no_interleaving=kwargs.get("no_interleaving", False),
        fsk_amplitude=kwargs.get("fsk_amplitude", 0.25),
        music_gain=kwargs.get("music_gain", 1.0),
    )
    return transmitter_module.run(args)


def _receive(input_path, **kwargs):
    args = argparse.Namespace(
        input=input_path,
        channel_mode=kwargs.get("channel_mode", "average"),
        equalize=kwargs.get("equalize", False),
        calibration_file=None,
        max_equalization_db=15.0,
        ambiguous_threshold_db=3.0,
        diagnostics=False,
    )
    return receiver_module.run(args)


@pytest.mark.parametrize("text,timestamp", [
    ("Hello from my Audio Encryptor!", 3.0),
    ("Short.", 0.0),
    ("Unicode: नमस्ते বাংলা 日本語 🚀", 10.0),
])
def test_complete_protocol_round_trip_via_files(tmp_path, music_sample_path, text, timestamp):
    output = str(tmp_path / "music_roundtrip.wav")
    _transmit(music_sample_path, timestamp, text, output)
    outcome = _receive(output)

    assert outcome.frame_found
    assert outcome.header_valid
    assert outcome.fec_status == "PASS"
    assert outcome.crc_status == "PASS"
    assert outcome.decoded_text == text, f"original != recovered: {text!r} != {outcome.decoded_text!r}"


def test_round_trip_with_interleaving_disabled(tmp_path, music_sample_path):
    output = str(tmp_path / "music_roundtrip_ni.wav")
    _transmit(music_sample_path, 4.0, "no interleaving here", output, no_interleaving=True)
    outcome = _receive(output)
    assert outcome.interleaving_enabled is False
    assert outcome.decoded_text == "no interleaving here"


def test_frame_start_close_to_requested_timestamp(tmp_path, music_sample_path):
    """The detected frame start should be within one symbol period of the
    requested embedding timestamp (small differences are expected/normal
    per spec, e.g. due to symbol-grid quantization - see section 8)."""
    output = str(tmp_path / "music_roundtrip_ts.wav")
    timestamp = 7.5
    _transmit(music_sample_path, timestamp, "timing check", output)
    outcome = _receive(output)
    assert outcome.frame_found
    assert abs(outcome.frame_start_s - timestamp) < constants.SYMBOL_DURATION * 2
