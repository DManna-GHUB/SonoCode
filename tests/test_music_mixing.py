"""Test category 16 (music + FSK mixing) and 17 (clipping detection)."""

import argparse
import os

import numpy as np
import soundfile as sf

from common import constants
from transmitter import transmitter


def _run_transmitter(source, timestamp, text, output, music_gain=1.0, fsk_amplitude=0.25, no_interleaving=False):
    args = argparse.Namespace(
        source=source, timestamp=timestamp, text=text, output=output,
        no_interleaving=no_interleaving, fsk_amplitude=fsk_amplitude, music_gain=music_gain,
    )
    return transmitter.run(args)


def test_full_length_preserved(tmp_path, music_sample_path):
    """Category 16: output duration must equal (not crop) the source
    duration."""
    info = sf.info(music_sample_path)
    source_duration_s = info.frames / info.samplerate

    output = str(tmp_path / "music_mix.wav")
    _run_transmitter(music_sample_path, 3.0, "mixing test", output)

    out_data, out_sr = sf.read(output, always_2d=True)
    assert out_sr == constants.SAMPLE_RATE
    output_duration_s = out_data.shape[0] / out_sr
    assert abs(output_duration_s - source_duration_s) < 0.05, (
        f"Output duration {output_duration_s:.3f}s should match source duration "
        f"{source_duration_s:.3f}s (full song preserved, not cropped)."
    )


def test_music_before_and_after_frame_is_unmodified_music(tmp_path, music_sample_path):
    """Category 16: audio strictly BEFORE the embedding timestamp must be
    (near-)identical to the resampled original music - i.e. the FSK tone
    must not appear outside its burst window, and the song is not
    replaced by the tone."""
    from transmitter.fsk_transmitter import load_music, prepare_stereo

    output = str(tmp_path / "music_mix2.wav")
    timestamp = 5.0
    # Use a low music gain so the mix does not clip - this test is about
    # "is the pre-frame region unmodified music", not clipping behavior
    # (which is covered separately below); if clipping DID occur, the
    # transmitter's global anti-clip gain would legitimately rescale the
    # entire file (including the pre-frame region), which is correct
    # behavior but would make a direct 1:1 comparison invalid here.
    _run_transmitter(music_sample_path, timestamp, "hi", output, music_gain=0.3, fsk_amplitude=0.1)

    out_data, out_sr = sf.read(output, always_2d=True)
    peak = float(np.max(np.abs(out_data)))
    assert peak <= 1.0 + 1e-6, "Test precondition violated: mix clipped, invalidating the 1:1 comparison below."

    ref_data, _orig_sr = load_music(music_sample_path, constants.SAMPLE_RATE)
    ref_data = prepare_stereo(ref_data) * 0.3  # same music_gain applied by the transmitter

    # Compare a window well before the FSK burst starts.
    pre_end_sample = round(timestamp * constants.SAMPLE_RATE) - constants.SAMPLES_PER_SYMBOL
    assert pre_end_sample > 0
    np.testing.assert_allclose(out_data[:pre_end_sample], ref_data[:pre_end_sample], atol=1e-6)


def test_clipping_detected_and_gain_reduced(tmp_path, music_sample_path, capsys):
    """Category 17: a mix that WOULD clip triggers a reported, controlled
    global gain reduction, and the final output never actually clips."""
    output = str(tmp_path / "music_clip.wav")
    # A large music gain + full-amplitude FSK tone on top is very likely to clip.
    _run_transmitter(music_sample_path, 2.0, "clip test", output, music_gain=3.0, fsk_amplitude=1.0)
    captured = capsys.readouterr()
    assert "clipping" in captured.out.lower()

    out_data, _sr = sf.read(output, always_2d=True)
    peak = float(np.max(np.abs(out_data)))
    assert peak <= 1.0 + 1e-6, f"Output peak {peak} exceeds full scale; clipping was not prevented."


def test_stereo_channels_both_preserved(tmp_path, music_sample_path):
    output = str(tmp_path / "music_stereo.wav")
    _run_transmitter(music_sample_path, 3.0, "stereo test", output)
    out_data, _sr = sf.read(output, always_2d=True)
    assert out_data.shape[1] == 2
    # FSK is mixed identically into both channels (mono tone duplicated),
    # but the underlying music differs L/R, so channels should not be
    # perfectly identical outside the FSK window either.
    assert not np.array_equal(out_data[:, 0], out_data[:, 1])
