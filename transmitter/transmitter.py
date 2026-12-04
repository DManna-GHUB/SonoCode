#!/usr/bin/env python3
"""
Audio Encryptor OVA - interactive transmitter.

    python transmitter/transmitter.py

Interactive workflow (matches the required terminal UX):
    1. Prompt for a source audio file (.wav/.flac, or anything soundfile
       can read).
    2. Display its filename/duration/sample rate/channels.
    3. Prompt for an encoding timestamp (seconds).
    4. Display available duration and the DYNAMICALLY computed maximum
       payload (never hard-coded - see common/protocol.py).
    5. Prompt for text to encode (UTF-8; reports characters vs. bytes
       separately; rejects - never truncates - an oversized message).
    6. Build the frame (CRC32 -> FEC -> interleave, via
       transmitter/framing.py), modulate it to 4-FSK
       (transmitter/fsk_modulator.py, reusing the validated
       fsk_transmitter.py physical layer), mix it into the FULL original
       song at the requested timestamp, check/handle clipping, and write
       the complete-length music.wav.

Optional non-interactive arguments are accepted (useful for scripting/
testing) but running with no arguments at all is fully interactive, which
is the mandatory default operating mode.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import Callable, Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Entered text may contain arbitrary Unicode. Reconfigure stdout/stderr to
# UTF-8 explicitly so Windows consoles with a legacy codepage don't crash
# on print() (see receiver.py for the matching fix).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from common import constants, protocol  # noqa: E402
from transmitter import framing, fsk_modulator  # noqa: E402
from transmitter.fsk_transmitter import (  # noqa: E402
    assert_finite,
    compute_level_report,
    fit_length_to,
    load_music,
    prepare_stereo,
    write_wav_file,
)

BANNER_TOP = "=" * 42
BANNER_TITLE = "      AUDIO ENCRYPTOR OVA - TRANSMITTER"
DEFAULT_OUTPUT = "music.wav"
DEFAULT_FSK_AMPLITUDE = 0.25
DEFAULT_MUSIC_GAIN = 1.0
CARRIERS_KHZ_STR = " / ".join(f"{hz / 1000.0:.1f}" for hz in constants.CARRIERS_HZ) + " kHz"


def print_banner() -> None:
    print(BANNER_TOP)
    print(BANNER_TITLE)
    print(BANNER_TOP)


def prompt_source_file(preset: Optional[str]) -> str:
    while True:
        if preset is not None:
            path = preset
        else:
            print("\nEnter source audio file:")
            path = input("> ").strip().strip('"')
        if not path:
            print("ERROR: path is empty.")
            preset = None
            continue
        if not os.path.isfile(path):
            print(f"ERROR: file not found: {path}")
            if preset is not None:
                raise SystemExit(1)
            continue
        try:
            info = sf.info(path)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: could not read {path!r} as audio: {exc}")
            if preset is not None:
                raise SystemExit(1)
            continue
        return path


def prompt_timestamp(preset: Optional[float], duration_s: float) -> float:
    while True:
        if preset is not None:
            value_str = str(preset)
        else:
            print("\nEnter encoding timestamp in seconds:")
            value_str = input("> ").strip()
        try:
            timestamp = float(value_str)
        except ValueError:
            print(f"ERROR: {value_str!r} is not a valid number.")
            if preset is not None:
                raise SystemExit(1)
            preset = None
            continue
        if timestamp < 0:
            print(f"ERROR: timestamp must be >= 0, got {timestamp}.")
            if preset is not None:
                raise SystemExit(1)
            preset = None
            continue
        if timestamp >= duration_s:
            print(
                f"ERROR: timestamp ({timestamp:.3f}s) is at/after the end of the source "
                f"({duration_s:.3f}s); no audio would remain for the frame."
            )
            if preset is not None:
                raise SystemExit(1)
            preset = None
            continue
        available = duration_s - timestamp
        min_frame_s = protocol.frame_symbol_count(0) * constants.SYMBOL_DURATION
        if available < min_frame_s:
            print(
                f"ERROR: only {available:.3f}s remain after timestamp {timestamp:.3f}s, but even an "
                f"EMPTY message needs {min_frame_s:.3f}s of frame overhead (preamble+sync+header+CRC). "
                "Choose an earlier timestamp."
            )
            if preset is not None:
                raise SystemExit(1)
            preset = None
            continue
        return timestamp


def prompt_text(preset: Optional[str], max_payload_bytes: int) -> bytes:
    while True:
        if preset is not None:
            text = preset
        else:
            print("\nEnter text to encode:")
            text = input("> ")
        utf8 = text.encode("utf-8")
        if len(utf8) > max_payload_bytes:
            print("\nERROR: Message too long.")
            print(f"Entered: {len(utf8)} bytes")
            print(f"Maximum: {max_payload_bytes} bytes")
            if preset is not None:
                raise SystemExit(1)
            preset = None
            continue
        print("\nCharacters:")
        print(f"    {len(text)}")
        print("\nUTF-8 bytes:")
        print(f"    {len(utf8)}")
        return utf8


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audio Encryptor OVA - interactive transmitter.")
    parser.add_argument("--source", type=str, default=None, help="Source audio file (skips the interactive prompt).")
    parser.add_argument("--timestamp", type=float, default=None, help="Encoding timestamp in seconds (skips the interactive prompt).")
    parser.add_argument("--text", type=str, default=None, help="Text to encode (skips the interactive prompt).")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output WAV path.")
    parser.add_argument("--no-interleaving", action="store_true", help="Diagnostic: disable interleaving of the payload block.")
    parser.add_argument("--fsk-amplitude", type=float, default=DEFAULT_FSK_AMPLITUDE, help="Peak amplitude of the FSK tone, in (0, 1].")
    parser.add_argument("--music-gain", type=float, default=DEFAULT_MUSIC_GAIN, help="Linear gain applied to the source music before mixing.")
    return parser


@dataclass
class EncodeResult:
    """Everything about one encode operation - returned by
    ``encode_message`` for both the CLI (``run``, below) and GUI
    front-ends (``encoder_ui.py``) to report. There is exactly one encode
    implementation; only the reporting/UI differs."""

    mixed: np.ndarray  # final mixed stereo audio (float64), ready to write
    sample_rate: int
    frame_raw_bytes: int
    frame_duration_s: float
    output_duration_s: float
    applied_gain: float
    peak_level: float
    peak_dbfs: float
    clipped: bool
    original_sample_rate: int
    max_payload_bytes: int


def compute_max_payload(available_duration_s: float, interleaving_enabled: bool = True) -> int:
    """The one, dynamically-computed maximum-payload calculation, shared
    by the interactive CLI prompt and the GUI's "Max Payload" readout."""
    return protocol.max_payload_bytes(available_duration_s, interleaving_enabled)


def encode_message(
    source_path: str,
    timestamp_s: float,
    payload: bytes,
    fsk_amplitude: float,
    music_gain: float,
    interleaving_enabled: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> EncodeResult:
    """Build a frame from ``payload``, modulate it to 4-FSK, and mix it
    into ``source_path`` at ``timestamp_s``. Pure: never writes to disk
    (callers write ``result.mixed`` themselves - see ``run`` below and
    ``encoder_ui.py``) and never prints directly (an optional
    ``progress_cb(str)`` receives the same status lines the CLI prints,
    for a GUI that wants to show progress). Raises ``ValueError`` /
    ``RuntimeError`` for the same expected failure modes as the
    interactive CLI (message too long, timestamp out of range, would
    still clip, etc.) - this is the ONE encode implementation."""

    def _report(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    info = sf.info(source_path)
    source_duration_s = info.frames / info.samplerate
    if timestamp_s < 0:
        raise ValueError(f"timestamp must be >= 0, got {timestamp_s}.")
    if timestamp_s >= source_duration_s:
        raise ValueError(
            f"timestamp ({timestamp_s:.3f}s) is at/after the end of the source "
            f"({source_duration_s:.3f}s); no audio would remain for the frame."
        )
    available_duration_s = source_duration_s - timestamp_s
    max_payload = compute_max_payload(available_duration_s, interleaving_enabled)
    if len(payload) > max_payload:
        raise ValueError(
            f"Message too long: entered {len(payload)} bytes, maximum {max_payload} bytes "
            f"for a {available_duration_s:.3f}s window after the timestamp."
        )

    frame = framing.build_frame(payload, interleaving_enabled=interleaving_enabled)

    _report("Generating...")
    fsk_mono, _symbol_infos = fsk_modulator.modulate_bits(frame.bits, fsk_amplitude)
    assert_finite(fsk_mono, "FSK frame waveform")

    music_data, original_sr = load_music(source_path, constants.SAMPLE_RATE)
    music_data = prepare_stereo(music_data)

    start_sample = round(timestamp_s * constants.SAMPLE_RATE)
    end_sample = start_sample + fsk_mono.shape[0]
    if end_sample > music_data.shape[0]:
        raise ValueError(
            f"After resampling, the source music is {music_data.shape[0]} samples "
            f"({music_data.shape[0] / constants.SAMPLE_RATE:.6f}s), but the frame "
            f"(starting at sample {start_sample}) would need to end at sample {end_sample} "
            f"({end_sample / constants.SAMPLE_RATE:.6f}s). Choose an earlier timestamp or a shorter message."
        )

    canvas = np.zeros((music_data.shape[0], 2), dtype=np.float64)
    canvas[start_sample:end_sample, 0] = fsk_mono
    canvas[start_sample:end_sample, 1] = fsk_mono

    _report("Checking clipping...")
    mixed = music_data * music_gain + canvas
    assert_finite(mixed, "music+FSK mix")
    report = compute_level_report(mixed)
    applied_gain = 1.0
    if report.clipped:
        target_peak = 0.999
        applied_gain = target_peak / report.max_abs
        _report(
            f"[clipping] Mix peak was {report.peak_dbfs:.3f} dBFS (clipped); applying a controlled "
            f"global gain reduction of {applied_gain:.6f}x ({20*math.log10(applied_gain):.3f} dB) "
            "to bring the peak to just under 0 dBFS. This scales music and FSK together, preserving "
            "their relative balance (never a selective/normalizing rescale)."
        )
        mixed = mixed * applied_gain
        report = compute_level_report(mixed)
    if report.clipped:
        raise RuntimeError("Output would still clip after gain reduction; reduce fsk-amplitude/music-gain and retry.")

    output_duration_s = mixed.shape[0] / constants.SAMPLE_RATE
    return EncodeResult(
        mixed=mixed,
        sample_rate=constants.SAMPLE_RATE,
        frame_raw_bytes=frame.raw_frame_bytes,
        frame_duration_s=frame.duration_s,
        output_duration_s=output_duration_s,
        applied_gain=applied_gain,
        peak_level=report.max_abs,
        peak_dbfs=report.peak_dbfs,
        clipped=report.clipped,
        original_sample_rate=original_sr,
        max_payload_bytes=max_payload,
    )


def run(args: argparse.Namespace) -> str:
    print_banner()

    source_path = prompt_source_file(args.source)
    info = sf.info(source_path)
    source_duration_s = info.frames / info.samplerate

    print("\nFilename:")
    print(f"    {os.path.basename(source_path)}")
    print("\nDuration:")
    print(f"    {source_duration_s:.3f} s")
    print("\nSample rate:")
    print(f"    {info.samplerate} Hz")
    print("\nChannels:")
    print(f"    {info.channels}")

    timestamp_s = prompt_timestamp(args.timestamp, source_duration_s)
    available_duration_s = source_duration_s - timestamp_s
    interleaving_enabled = not args.no_interleaving
    max_payload = compute_max_payload(available_duration_s, interleaving_enabled)

    print("\nSource:")
    print(f"    {os.path.basename(source_path)}")
    print("\nDuration:")
    print(f"    {source_duration_s:.3f} s")
    print("\nEncoding timestamp:")
    print(f"    {timestamp_s:.3f} s")
    print("\nAvailable duration:")
    print(f"    {available_duration_s:.3f} s")
    print("\nSample rate:")
    print(f"    {constants.SAMPLE_RATE} Hz")
    print("\nModulation:")
    print("    4-FSK")
    print("\nCarriers:")
    print(f"    {CARRIERS_KHZ_STR}")
    print("\nRaw rate:")
    print(f"    {constants.RAW_BITRATE_BPS:.0f} bit/s")
    print("\nFEC:")
    print("    Hamming(7,4)")
    print("\nInterleaving:")
    print(f"    {'ENABLED' if interleaving_enabled else 'DISABLED'}")
    print("\nMaximum payload:")
    print(f"    {max_payload} bytes")

    payload = prompt_text(args.text, max_payload)

    result = encode_message(
        source_path, timestamp_s, payload, args.fsk_amplitude, args.music_gain,
        interleaving_enabled=interleaving_enabled, progress_cb=print,
    )
    print("\nFrame size:")
    print(f"    {result.frame_raw_bytes} bytes")
    print("\nEncoded duration:")
    print(f"    {result.frame_duration_s:.3f} s")
    print("\nEmbedding at:")
    print(f"    {timestamp_s:.3f} s")

    print(f"[clipping] Final peak level : {result.peak_level:.6f} ({result.peak_dbfs:.3f} dBFS) - {'CLIPPED' if result.clipped else 'OK'}")

    print(f"Writing {args.output}...")
    write_wav_file(args.output, result.mixed, result.sample_rate, "PCM_24")

    print("\nOutput duration:")
    print(f"    {result.output_duration_s:.3f} s")

    diff_s = abs(result.output_duration_s - source_duration_s)
    if diff_s > 0.01:
        print(
            f"NOTE: output duration differs from source duration by {diff_s:.3f}s "
            f"(source {source_duration_s:.3f}s, output {result.output_duration_s:.3f}s) - this is expected "
            f"resampling rounding (original sample rate {result.original_sample_rate} Hz -> {constants.SAMPLE_RATE} Hz), "
            "not cropping: every original music sample is preserved in the resampled output."
        )

    print()
    print(BANNER_TOP)
    print("TRANSMISSION COMPLETE")
    print(BANNER_TOP)
    return args.output


def main(argv=None) -> None:
    args = build_argparser().parse_args(argv)
    try:
        run(args)
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
