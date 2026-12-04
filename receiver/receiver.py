#!/usr/bin/env python3
"""
Audio Encryptor OVA - automatic receiver.

    python receiver/receiver.py                       (LIVE MICROPHONE - normal mode)
    python receiver/receiver.py --input recording.wav  (OFFLINE - debug/regression mode)

Fully automatic: does NOT require a transmitter timestamp, the expected
payload/frame length, or --known-sequence. In LIVE mode (the default, no
--input given) it continuously listens to a microphone (see
``receiver/capture.py``) and searches the incoming audio stream for a
frame; in OFFLINE mode it searches an entire pre-recorded WAV file. Both
modes use ``receiver/synchronizer.py`` (built on the existing validated
coarse+fine timing synchronization in ``fsk_demodulator.py``) and the
SAME header/payload decode helpers below (``_decode_header_block`` /
``_decode_payload_block``) - there is exactly one demodulation
implementation; only the audio SOURCE differs (microphone PCM stream vs.
WAV file PCM data) and, necessarily, the orchestration around it (a
continuous rolling-buffer search for live vs. a single pass over a
complete, fixed recording for offline).

Pipeline (receive order, both modes):
    4-FSK demodulation (fsk_demodulator.py, reused)
    -> automatic frame location (synchronizer.py)
    -> deinterleave (transmitter/interleaver.py, via deinterleaver.py)
    -> FEC decode (transmitter/fec.py, via fec_decoder.py)
    -> frame parsing (common/protocol.py)
    -> CRC32 verification (transmitter/crc.py, via common/protocol.py)
    -> UTF-8 decoding

The old ``--known-sequence`` comparison mode from ``fsk_demodulator.py``
remains available as a diagnostic-only tool (run
``python receiver/fsk_demodulator.py --known-sequence ...`` directly) -
it is NOT part of this script and is not required for normal reception.
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

# Allow running this script directly (``python receiver/receiver.py``) or
# from within the receiver/ directory, regardless of CWD, by ensuring the
# project root is on sys.path before importing sibling packages.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Decoded messages may contain arbitrary Unicode (the whole point of UTF-8
# support). Windows consoles often default to a legacy codepage (e.g.
# cp1252) that cannot represent most of Unicode and would raise
# UnicodeEncodeError on print() - reconfigure stdout/stderr to UTF-8
# explicitly so real Unicode text is never lost or crashes the receiver.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")

from common import constants, protocol  # noqa: E402
from receiver import capture, fec_decoder, deinterleaver, synchronizer  # noqa: E402
from receiver.fsk_demodulator import (  # noqa: E402
    DEFAULT_MAX_EQUALIZATION_DB,
    ReceiverConfig,
    compute_diagnostics,
    load_calibration,
    load_wav,
    normalize_calibration,
    compute_equalization_corrections,
    print_calibration_report,
    select_channel,
    validate_recording,
)

BANNER_TOP = "=" * 42
BANNER_TITLE = "       AUDIO ENCRYPTOR OVA - RECEIVER"


def print_banner() -> None:
    print(BANNER_TOP)
    print(BANNER_TITLE)
    print(BANNER_TOP)


@dataclass
class DecodeOutcome:
    """Final outcome of one receive attempt, for both printing and tests."""

    frame_found: bool
    header_valid: Optional[bool] = None
    payload_length: Optional[int] = None
    fec_status: Optional[str] = None  # "PASS" / "FAIL"
    interleaving_enabled: Optional[bool] = None
    crc_status: Optional[str] = None  # "PASS" / "FAIL"
    header_corrected_errors: int = 0
    payload_corrected_errors: int = 0
    decoded_text: Optional[str] = None
    decoded_bytes: Optional[bytes] = None
    frame_start_s: Optional[float] = None
    sync_score_matched: Optional[int] = None
    sync_score_total: Optional[int] = None


@dataclass(frozen=True)
class HeaderDecodeResult:
    """Result of attempting to decode a HEADER_BLOCK from a bit string.
    ``status`` is one of:
        "insufficient" - not enough bits available yet (live mode: keep
                          listening; offline mode: recording too short).
        "invalid"       - enough bits were available but FEC decoding
                          failed outright, or the decoded header's CRC32
                          did not match.
        "ok"            - decoded and CRC-verified successfully.
    """

    status: str
    header_info: Optional[protocol.HeaderInfo] = None
    corrected_errors: int = 0


def _decode_header_block(all_bits: str, header_start_bit: int) -> HeaderDecodeResult:
    """Deinterleave + FEC-decode + CRC-check the HEADER_BLOCK starting at
    ``header_start_bit`` within ``all_bits``. The ONE header-decode
    implementation, shared by offline ``decode_recording`` and the live
    streaming state machine (``LiveFrameSearch``)."""
    header_bits_len = protocol.header_block_bits()
    header_interleaved = all_bits[header_start_bit : header_start_bit + header_bits_len]
    if len(header_interleaved) < header_bits_len:
        return HeaderDecodeResult(status="insufficient")

    try:
        header_encoded = deinterleaver.deinterleave(
            header_interleaved,
            original_length=protocol.header_encoded_bits(),
            depth=protocol.DEFAULT_INTERLEAVER_DEPTH,
        )
        header_decode = fec_decoder.decode(header_encoded)
        header_bytes = fec_decoder.bits_to_bytes(header_decode.data_bits)
    except ValueError:
        return HeaderDecodeResult(status="invalid")

    header_info = protocol.parse_header(header_bytes)
    if not header_info.crc_ok:
        return HeaderDecodeResult(
            status="invalid", header_info=header_info, corrected_errors=header_decode.corrected_error_count
        )
    return HeaderDecodeResult(
        status="ok", header_info=header_info, corrected_errors=header_decode.corrected_error_count
    )


@dataclass(frozen=True)
class PayloadDecodeResult:
    """Result of attempting to decode a PAYLOAD_BLOCK. ``status`` is one
    of "insufficient" (not enough bits yet), "fec_fail" (FEC decoding
    failed outright), or "ok" (FEC-decoded; CRC not yet checked here -
    callers check CRC via ``protocol.verify_payload_crc`` separately,
    same as offline mode always has)."""

    status: str
    payload_with_crc: Optional[bytes] = None
    corrected_errors: int = 0


def _decode_payload_block(
    all_bits: str, payload_start_bit: int, header_info: protocol.HeaderInfo
) -> PayloadDecodeResult:
    """Deinterleave (if enabled) + FEC-decode the PAYLOAD_BLOCK starting
    at ``payload_start_bit``. The ONE payload-decode implementation,
    shared by offline ``decode_recording`` and the live streaming state
    machine (``LiveFrameSearch``)."""
    payload_bits_len = protocol.payload_block_bits(header_info.payload_length, header_info.interleaving_enabled)
    payload_interleaved = all_bits[payload_start_bit : payload_start_bit + payload_bits_len]
    if len(payload_interleaved) < payload_bits_len:
        return PayloadDecodeResult(status="insufficient")

    try:
        if header_info.interleaving_enabled:
            encoded_bits_len = protocol.payload_encoded_bits(header_info.payload_length)
            payload_encoded = deinterleaver.deinterleave(
                payload_interleaved, original_length=encoded_bits_len, depth=protocol.DEFAULT_INTERLEAVER_DEPTH
            )
        else:
            payload_encoded = payload_interleaved
        payload_decode = fec_decoder.decode(payload_encoded)
        payload_with_crc = fec_decoder.bits_to_bytes(payload_decode.data_bits)
    except ValueError:
        return PayloadDecodeResult(status="fec_fail")

    return PayloadDecodeResult(
        status="ok", payload_with_crc=payload_with_crc, corrected_errors=payload_decode.corrected_error_count
    )


def decode_recording(
    mono,
    config: ReceiverConfig,
    correction_factor: Optional[Dict[float, float]],
    ambiguous_threshold_db: float,
) -> DecodeOutcome:
    """Run the full automatic pipeline over a COMPLETE, fixed recording
    and return a structured outcome. Never raises for expected failure
    modes (no frame / bad header / FEC failure / CRC failure) - those are
    reported via the returned fields so the caller can print the exact
    required templates. (Offline mode only; see ``LiveFrameSearch`` for
    the equivalent live-streaming orchestration, which calls the same
    ``_decode_header_block``/``_decode_payload_block`` helpers above.)"""
    location = synchronizer.locate_frame(
        mono, config, correction_factor=correction_factor, ambiguous_threshold_db=ambiguous_threshold_db
    )
    outcome = DecodeOutcome(
        frame_found=location.found,
        sync_score_matched=location.total_sync_bits - location.mismatch_bits,
        sync_score_total=location.total_sync_bits,
    )
    if not location.found:
        return outcome

    outcome.frame_start_s = location.frame_start_sample / config.sample_rate

    start_symbol = synchronizer.frame_start_symbol_index(location, config.samples_per_symbol)
    header_start_bit = (start_symbol + protocol.SYNC_WORD_SYMBOL_COUNT) * 2

    header_result = _decode_header_block(location.all_bits, header_start_bit)
    if header_result.status != "ok":
        outcome.header_valid = False
        outcome.header_corrected_errors = header_result.corrected_errors
        return outcome

    header_info = header_result.header_info
    outcome.header_valid = True
    outcome.header_corrected_errors = header_result.corrected_errors
    outcome.payload_length = header_info.payload_length
    outcome.interleaving_enabled = header_info.interleaving_enabled

    payload_start_bit = header_start_bit + protocol.header_block_bits()
    payload_result = _decode_payload_block(location.all_bits, payload_start_bit, header_info)
    if payload_result.status != "ok":
        outcome.fec_status = "FAIL"
        return outcome

    outcome.fec_status = "PASS"
    outcome.payload_corrected_errors = payload_result.corrected_errors

    crc_result = protocol.verify_payload_crc(payload_result.payload_with_crc)
    outcome.crc_status = "PASS" if crc_result.crc_ok else "FAIL"
    if not crc_result.crc_ok:
        return outcome

    outcome.decoded_bytes = crc_result.payload
    try:
        outcome.decoded_text = crc_result.payload.decode("utf-8")
    except UnicodeDecodeError:
        outcome.decoded_text = None
    return outcome




def print_decode_report(outcome: DecodeOutcome) -> None:
    """Print the exact required terminal output / error-handling
    templates (sections 16-17 of the specification)."""
    if not outcome.frame_found:
        print("\nNo valid frame detected.")
        return

    print("\nFrame detected")
    print("Start:")
    print(f"    {outcome.frame_start_s:.3f} s")

    if not outcome.header_valid:
        print("Header: FAIL")
        print("Frame invalid")
        return

    print("\nHeader:")
    print("    VALID")
    print("\nPayload length:")
    print(f"    {outcome.payload_length} bytes")

    if outcome.fec_status != "PASS":
        print("\nFEC: FAIL")
        print("Frame invalid")
        return

    print("\nFEC:")
    print("    PASS")
    print("\nInterleaving:")
    print(f"    {'ENABLED' if outcome.interleaving_enabled else 'DISABLED'}")

    if outcome.crc_status != "PASS":
        print("\nFEC: PASS")
        print("CRC32: FAIL")
        print("MESSAGE NOT TRUSTED")
        return

    print("\nCRC32:")
    print("    PASS")

    print()
    print(BANNER_TOP)
    print("         DECODED MESSAGE")
    print(BANNER_TOP)
    print()
    if outcome.decoded_text is not None:
        print(outcome.decoded_text)
    else:
        print("(payload passed CRC32 but is not valid UTF-8; showing raw bytes)")
        print(outcome.decoded_bytes)
    print()
    print("Characters:")
    print(f"    {len(outcome.decoded_text) if outcome.decoded_text is not None else 'n/a'}")
    print("\nUTF-8 bytes:")
    print(f"    {len(outcome.decoded_bytes) if outcome.decoded_bytes is not None else 0}")
    print("\nFrame status:")
    print("    VALID")


def print_diagnostics_block(outcome: DecodeOutcome) -> None:
    """Preserve required diagnostics (kept separate from the clean normal
    UI above; shown with --diagnostics)."""
    print("\n" + "=" * 60)
    print("DIAGNOSTICS")
    print("=" * 60)
    print(f"Sync score                : {outcome.sync_score_matched}/{outcome.sync_score_total} bits matched")
    print(f"Header corrected errors    : {outcome.header_corrected_errors} block(s)")
    print(f"Payload corrected errors   : {outcome.payload_corrected_errors} block(s)")
    print(f"Header valid               : {outcome.header_valid}")
    print(f"FEC status                 : {outcome.fec_status}")
    print(f"CRC32 status               : {outcome.crc_status}")
    print("=" * 60)


# --------------------------------------------------------------------------
# LIVE MICROPHONE MODE
#
# The receiver's normal mode. Continuously accepts small audio chunks from
# a real-time PCM stream (see receiver/capture.py) and searches a bounded
# ROLLING buffer for a frame - it never records the whole session before
# decoding. It reuses the exact same building blocks as offline mode
# (synchronizer.locate_frame/demodulate_bits, _decode_header_block,
# _decode_payload_block, protocol.verify_payload_crc) - there is exactly
# one demodulation implementation; only the orchestration differs, because
# a continuous stream of unknown total length genuinely requires different
# bookkeeping (a rolling window + "is there enough data yet?" checks)
# than a single pass over a complete, fixed-length recording.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveEvent:
    """One notable event emitted by ``LiveFrameSearch.feed()``.

    kind == "frame_detected": a candidate SYNC_WORD was just located;
        ``outcome`` is None (its fate is not decided yet - more audio may
        still be needed for the header/payload).
    kind == "result": a candidate frame's fate has been decided (either
        successfully decoded, or definitively rejected); ``outcome``
        holds the full ``DecodeOutcome``.
    """

    kind: str
    frame_start_global_sample: int
    outcome: Optional[DecodeOutcome] = None


class LiveFrameSearch:
    """Streaming, rolling-buffer frame-search state machine.

    Call ``feed(chunk)`` with successive small mono float64 audio chunks
    (in arrival order, no gaps) as they are captured. It returns a list of
    zero or more ``LiveEvent``s produced by processing that chunk - most
    calls return an empty list (still listening / still waiting for more
    of a candidate frame to arrive).

    States
    ------
    SEARCHING: no candidate frame located yet. Every ``search_hop_samples``
        of new audio, ``synchronizer.locate_frame`` is re-run over the
        rolling window from ``search_floor`` (a global sample index that
        only ever advances forward - this is what implements duplicate-
        frame suppression: once a physical transmission has been fully
        handled, or a region has been searched and found empty, the
        search floor advances past it and it is never re-examined).
        When no match is found, the search floor advances to
        ``buffer.end_index - guard_samples`` (NOT all the way to the
        buffer's end) so a real frame whose SYNC_WORD has only partially
        arrived is never discarded before it has a chance to be found.
    CAPTURING: a candidate frame was located; more audio is awaited
        (first for the fixed-size HEADER_BLOCK, then - once the header
        reveals PAYLOAD_LENGTH - for the exact PAYLOAD_BLOCK length)
        before header/payload decoding is attempted. Buffer trimming is
        suspended for this region until the candidate's fate is decided,
        so a frame is never truncated mid-capture.

    Memory/CPU stay bounded because the rolling buffer is trimmed
    (``RollingBuffer.discard_before``) every time the search floor
    advances - the whole session's audio is never retained.
    """

    def __init__(
        self,
        config: ReceiverConfig,
        correction_factor: Optional[Dict[float, float]],
        ambiguous_threshold_db: float,
        min_search_s: float = 3.0,
        search_hop_s: float = 0.5,
        guard_s: Optional[float] = None,
    ) -> None:
        self.config = config
        self.correction_factor = correction_factor
        self.ambiguous_threshold_db = ambiguous_threshold_db
        self.buffer = capture.RollingBuffer()
        self.search_floor = 0
        self.state = "SEARCHING"
        self.capture_frame_start: Optional[int] = None
        self.capture_header_info: Optional[protocol.HeaderInfo] = None
        self.capture_header_corrected = 0
        self.capture_sync_matched: Optional[int] = None
        self.capture_sync_total: Optional[int] = None
        self._new_samples_since_hop = 0

        self.min_search_samples = max(1, int(round(min_search_s * config.sample_rate)))
        self.search_hop_samples = max(1, int(round(search_hop_s * config.sample_rate)))
        if guard_s is None:
            guard_s = protocol.SYNC_WORD_SYMBOL_COUNT * constants.SYMBOL_DURATION + 0.5
        self.guard_samples = max(1, int(round(guard_s * config.sample_rate)))

    def feed(self, chunk) -> List[LiveEvent]:
        events: List[LiveEvent] = []
        self.buffer.append(chunk)
        self._new_samples_since_hop += len(chunk)

        if self.state == "SEARCHING":
            if self._new_samples_since_hop >= self.search_hop_samples:
                self._new_samples_since_hop = 0
                event = self._try_search()
                if event is not None:
                    events.append(event)

        if self.state == "CAPTURING":
            event = self._try_capture()
            if event is not None:
                events.append(event)

        return events

    def _try_search(self) -> Optional[LiveEvent]:
        available = self.buffer.end_index - self.search_floor
        if available < self.min_search_samples:
            return None

        segment = self.buffer.slice_from(self.search_floor)
        location = synchronizer.locate_frame(
            segment, self.config, correction_factor=self.correction_factor,
            ambiguous_threshold_db=self.ambiguous_threshold_db,
            quiet=True,  # this is a routine, once-per-hop re-scan of a growing
            # rolling buffer, not a one-off diagnostic - see compute_raw_power_table.
        )
        if location.found:
            frame_start_abs = self.search_floor + location.frame_start_sample
            self.state = "CAPTURING"
            self.capture_frame_start = frame_start_abs
            self.capture_header_info = None
            self.capture_header_corrected = 0
            self.capture_sync_matched = location.total_sync_bits - location.mismatch_bits
            self.capture_sync_total = location.total_sync_bits
            return LiveEvent(kind="frame_detected", frame_start_global_sample=frame_start_abs)

        new_floor = self.buffer.end_index - self.guard_samples
        if new_floor > self.search_floor:
            self.search_floor = new_floor
            self.buffer.discard_before(self.search_floor)
        return None

    def _try_capture(self) -> Optional[LiveEvent]:
        assert self.capture_frame_start is not None
        samples_per_symbol = self.config.samples_per_symbol
        have = self.buffer.end_index - self.capture_frame_start

        header_start_samples = protocol.SYNC_WORD_SYMBOL_COUNT * samples_per_symbol
        header_len_samples = (protocol.header_block_bits() // 2) * samples_per_symbol
        header_needed = header_start_samples + header_len_samples

        if self.capture_header_info is None:
            if have < header_needed:
                return None
            region = self.buffer.slice_from(self.capture_frame_start)[:header_needed]
            bits = synchronizer.demodulate_bits(
                region, self.config, self.correction_factor, self.ambiguous_threshold_db, quiet=True
            )
            header_start_bit = protocol.SYNC_WORD_SYMBOL_COUNT * 2
            header_result = _decode_header_block(bits, header_start_bit)
            if header_result.status == "insufficient":
                # Should not happen given exact sizing above; treat as
                # "keep waiting" rather than risk a false failure report.
                return None
            if header_result.status != "ok":
                outcome = DecodeOutcome(
                    frame_found=True, header_valid=False,
                    header_corrected_errors=header_result.corrected_errors,
                    frame_start_s=self.capture_frame_start / self.config.sample_rate,
                    sync_score_matched=self.capture_sync_matched,
                    sync_score_total=self.capture_sync_total,
                )
                return self._conclude(outcome, end_samples=header_needed)
            self.capture_header_info = header_result.header_info
            self.capture_header_corrected = header_result.corrected_errors
            # Fall through immediately in case enough payload data has
            # already arrived (avoids one extra hop's worth of latency).

        header_info = self.capture_header_info
        payload_bits_len = protocol.payload_block_bits(header_info.payload_length, header_info.interleaving_enabled)
        payload_len_samples = (payload_bits_len // 2) * samples_per_symbol
        total_needed = header_needed + payload_len_samples
        if have < total_needed:
            return None

        region = self.buffer.slice_from(self.capture_frame_start)[:total_needed]
        bits = synchronizer.demodulate_bits(
            region, self.config, self.correction_factor, self.ambiguous_threshold_db, quiet=True
        )
        header_start_bit = protocol.SYNC_WORD_SYMBOL_COUNT * 2
        payload_start_bit = header_start_bit + protocol.header_block_bits()
        payload_result = _decode_payload_block(bits, payload_start_bit, header_info)

        outcome = DecodeOutcome(
            frame_found=True, header_valid=True,
            payload_length=header_info.payload_length,
            interleaving_enabled=header_info.interleaving_enabled,
            header_corrected_errors=self.capture_header_corrected,
            frame_start_s=self.capture_frame_start / self.config.sample_rate,
            sync_score_matched=self.capture_sync_matched,
            sync_score_total=self.capture_sync_total,
        )
        if payload_result.status != "ok":
            outcome.fec_status = "FAIL"
            return self._conclude(outcome, end_samples=total_needed)

        outcome.fec_status = "PASS"
        outcome.payload_corrected_errors = payload_result.corrected_errors
        crc_result = protocol.verify_payload_crc(payload_result.payload_with_crc)
        outcome.crc_status = "PASS" if crc_result.crc_ok else "FAIL"
        if crc_result.crc_ok:
            outcome.decoded_bytes = crc_result.payload
            try:
                outcome.decoded_text = crc_result.payload.decode("utf-8")
            except UnicodeDecodeError:
                outcome.decoded_text = None
        return self._conclude(outcome, end_samples=total_needed)

    def _conclude(self, outcome: DecodeOutcome, end_samples: int) -> LiveEvent:
        frame_start = self.capture_frame_start
        assert frame_start is not None
        frame_end_abs = frame_start + end_samples
        # Duplicate-frame protection: never re-search the region already
        # consumed by this just-handled frame again. This is TEMPORARY,
        # not permanent, and deliberately has NO extra guard margin here
        # (unlike the "not found" case in _try_search): the samples up to
        # frame_end_abs are fully accounted for by THIS frame, so any
        # SYNC_WORD occurrence starting at or after frame_end_abs is, by
        # construction, a genuinely NEW transmission and must remain
        # immediately detectable - even if it starts right after this one
        # with little or no gap.
        self.search_floor = frame_end_abs
        self.buffer.discard_before(self.search_floor)
        self.state = "SEARCHING"
        self.capture_frame_start = None
        self.capture_header_info = None
        self.capture_header_corrected = 0
        self.capture_sync_matched = None
        self.capture_sync_total = None
        self._new_samples_since_hop = 0
        return LiveEvent(kind="result", frame_start_global_sample=frame_start, outcome=outcome)


def print_live_startup(config: ReceiverConfig, fmt: capture.CaptureFormat) -> None:
    print_banner()
    print("\nCapture mode:")
    print("    LIVE MICROPHONE")
    print("\nInput device:")
    print(f"    [{fmt.device.index}] {fmt.device.name}  (host API: {fmt.device.hostapi_name})")
    capture.print_capture_format_report(fmt)
    if fmt.device.hostapi_name.lower() == "windows wasapi" and not fmt.exclusive_mode:
        print("\nWARNING: using WASAPI SHARED mode. The Windows audio engine MAY silently")
        print("resample or convert this stream to the device's configured mix format.")
        print("For a guaranteed native, unconverted PCM stream, close other applications")
        print("using this microphone and omit --wasapi-shared.")
    print("\nStatus:")
    print("    LISTENING...")
    print("Searching for acoustic frame...")


def print_live_result(outcome: DecodeOutcome) -> None:
    """Print the exact live-mode 'candidate frame' / 'decoded message'
    templates, then return to listening (caller prints the
    LISTENING FOR NEXT FRAME... line after this)."""
    if not outcome.header_valid:
        print("\nCandidate frame detected")
        print("Header: FAIL")
        print("Returning to frame search...")
        return
    if outcome.fec_status != "PASS":
        print("\nCandidate frame detected")
        print("FEC: FAIL")
        print("Returning to frame search...")
        return
    if outcome.crc_status != "PASS":
        print("\nCandidate frame detected")
        print("FEC: PASS")
        print("CRC32: FAIL")
        print("Returning to frame search...")
        return

    print()
    print(BANNER_TOP)
    print("         DECODED MESSAGE")
    print(BANNER_TOP)
    print()
    if outcome.decoded_text is not None:
        print(outcome.decoded_text)
    else:
        print("(payload passed CRC32 but is not valid UTF-8; showing raw bytes)")
        print(outcome.decoded_bytes)
    print()
    print("Characters:")
    print(f"    {len(outcome.decoded_text) if outcome.decoded_text is not None else 'n/a'}")
    print("\nUTF-8 bytes:")
    print(f"    {len(outcome.decoded_bytes) if outcome.decoded_bytes is not None else 0}")
    print("\nFEC:")
    print("    PASS")
    print("\nCRC32:")
    print("    PASS")


def select_input_device(args: argparse.Namespace) -> capture.AudioDevice:
    devices = capture.list_input_devices()
    if args.device:
        device = capture.find_device_by_selector(devices, args.device)
        if device is None:
            raise RuntimeError(
                f"No input device matches --device '{args.device}'.\n"
                f"Available input devices:\n{capture.format_device_list(devices)}"
            )
        return device

    device = capture.find_preferred_device(devices)
    if device is None:
        raise RuntimeError(
            "Could not automatically find a Maono PM421 (this device may enumerate "
            "generically as 'USB Mic' / 'USB Condenser Microphone') input device.\n"
            f"Available input devices:\n{capture.format_device_list(devices)}\n"
            "Pass --device <index-or-name-substring> to select one explicitly."
        )
    return device


def run_live(args: argparse.Namespace) -> None:
    """LIVE MICROPHONE MODE - the receiver's normal mode. Continuously
    listens, searches, and decodes; never exits on its own (Ctrl+C to
    stop)."""
    config = ReceiverConfig(
        sample_rate=constants.SAMPLE_RATE,
        symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0,
        carriers_hz=constants.CARRIERS_HZ,
    )
    config.validate()

    if args.list_devices:
        devices = capture.list_input_devices()
        print("\nAvailable input devices:")
        print(capture.format_device_list(devices))
        return

    device = select_input_device(args)

    fmt = capture.resolve_capture_format(
        device,
        desired_samplerate=config.sample_rate,
        desired_channels=1,
        dtype="float32",
        prefer_exclusive=not args.wasapi_shared,
    )
    print_live_startup(config, fmt)

    correction_factor = None
    if args.equalize:
        calibration_db = load_calibration(args.calibration_file)
        relative_db = normalize_calibration(calibration_db)
        correction_db, correction_factor, was_clamped = compute_equalization_corrections(
            relative_db, args.max_equalization_db
        )
        calibration_source = f"--calibration-file {args.calibration_file}" if args.calibration_file else "built-in defaults"
        print_calibration_report(calibration_db, relative_db, correction_db, was_clamped, args.max_equalization_db, calibration_source)

    blocksize = max(1, int(round(config.sample_rate * (args.block_ms / 1000.0))))
    search = LiveFrameSearch(
        config, correction_factor, args.ambiguous_threshold_db, search_hop_s=args.search_hop_s
    )

    audio_queue: "queue.Queue" = queue.Queue()

    def _callback(indata, frames, time_info, status):
        if status:
            print(f"\nWARNING: audio input status flag: {status}", file=sys.stderr)
        audio_queue.put(indata[:, 0].copy())

    stream = capture.open_input_stream(fmt, blocksize=blocksize, callback=_callback)

    # Real-time performance monitoring: comparing one small block's
    # processing time against that SAME block's duration is misleading
    # (the expensive frame-search work only runs periodically, every
    # search_hop_samples of new audio - a burst of work triggered by one
    # small block fairly belongs to the whole hop it represents, and
    # sounddevice's own internal buffering absorbs brief bursts anyway).
    # Instead: (1) accumulate processing time vs. audio time over a
    # rolling report interval and warn only on a SUSTAINED ratio close to
    # or above real-time, and (2) watch the callback->processing queue's
    # backlog directly - if it keeps growing, audio is arriving faster
    # than it is being consumed, which is the real, unambiguous symptom
    # of falling behind.
    report_interval_s = 2.0
    accum_processing_s = 0.0
    accum_audio_s = 0.0
    max_healthy_backlog = 4  # small blocks (~200ms at 50ms blocksize)

    with stream:
        try:
            while True:
                chunk = audio_queue.get()
                start_time = time.perf_counter()
                events = search.feed(chunk)
                elapsed = time.perf_counter() - start_time

                accum_processing_s += elapsed
                accum_audio_s += len(chunk) / config.sample_rate
                if accum_audio_s >= report_interval_s:
                    ratio = accum_processing_s / accum_audio_s if accum_audio_s > 0 else 0.0
                    if ratio > 0.9:
                        print(
                            f"\nWARNING: processing used {ratio * 100:.0f}% of real time over the "
                            f"last {accum_audio_s:.1f}s of audio ({accum_processing_s:.3f}s of "
                            f"processing); receiver may be falling behind real-time.",
                            file=sys.stderr,
                        )
                    accum_processing_s = 0.0
                    accum_audio_s = 0.0

                backlog = audio_queue.qsize()
                if backlog > max_healthy_backlog:
                    print(
                        f"\nWARNING: {backlog} audio block(s) are queued waiting to be processed "
                        f"(backlog growing); receiver may be falling behind real-time.",
                        file=sys.stderr,
                    )

                for event in events:
                    if event.kind == "frame_detected":
                        print("\nFRAME DETECTED")
                        print(f"Start: {event.frame_start_global_sample / config.sample_rate:.3f} s")
                    else:
                        print_live_result(event.outcome)
                        if args.diagnostics:
                            print_diagnostics_block(event.outcome)
                        print("\nLISTENING FOR NEXT FRAME...")
        except KeyboardInterrupt:
            print("\n\nStopped by user (Ctrl+C).")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audio Encryptor OVA - automatic receiver.")
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to a recording WAV file (OFFLINE/debug mode). If omitted, the receiver "
             "runs in LIVE MICROPHONE mode (the normal mode) instead.",
    )
    parser.add_argument(
        "--channel-mode", type=str, default="average", choices=["average", "left", "right"],
        help="How to combine stereo channels into mono (offline mode only; live mode captures mono directly).",
    )
    parser.add_argument("--equalize", action="store_true", help="Apply calibration-based channel equalization (recommended for real acoustic recordings).")
    parser.add_argument("--calibration-file", type=str, default=None, help="Optional calibration JSON override.")
    parser.add_argument("--max-equalization-db", type=float, default=DEFAULT_MAX_EQUALIZATION_DB, help="Equalization safety ceiling (dB).")
    parser.add_argument("--ambiguous-threshold-db", type=float, default=3.0, help="Confidence threshold (dB) below which a symbol is flagged ambiguous.")
    parser.add_argument("--diagnostics", action="store_true", help="Print the extended diagnostics block (sync score, corrected errors, etc.).")

    live_group = parser.add_argument_group("LIVE MICROPHONE mode options (ignored with --input)")
    live_group.add_argument(
        "--device", type=str, default=None,
        help="Select the input device explicitly: a numeric device index, or a "
             "case-insensitive substring of its name (see --list-devices). If omitted, "
             "the receiver searches for a Maono PM421 automatically (which may enumerate "
             "as 'USB Mic' / 'USB Condenser Microphone').",
    )
    live_group.add_argument(
        "--list-devices", action="store_true",
        help="List all available input devices and exit (does not start listening).",
    )
    live_group.add_argument(
        "--wasapi-shared", action="store_true",
        help="Use WASAPI shared mode instead of exclusive mode. Shared mode is more "
             "compatible (works even if another app is using the microphone) but the "
             "Windows audio engine may silently resample/convert the stream; exclusive "
             "mode (the default) gives a guaranteed native, unconverted PCM stream.",
    )
    live_group.add_argument(
        "--block-ms", type=float, default=50.0,
        help="Audio capture block size in milliseconds (smaller = lower latency, more overhead).",
    )
    live_group.add_argument(
        "--search-hop-s", type=float, default=0.5,
        help="How often (seconds of new audio) the rolling buffer is re-searched for a "
             "frame while listening.",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> DecodeOutcome:
    """OFFLINE / debug mode: decode a single, complete WAV file
    (``--input``). Kept for debugging, recorded acoustic experiments,
    regression testing, and offline analysis - see ``run_live`` for the
    receiver's normal (live microphone) mode, which shares the same
    decode helpers (``_decode_header_block``/``_decode_payload_block``)."""
    config = ReceiverConfig(
        sample_rate=constants.SAMPLE_RATE,
        symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0,
        carriers_hz=constants.CARRIERS_HZ,
    )
    config.validate()

    data, sample_rate = load_wav(args.input)
    validate_recording(data, sample_rate, config.sample_rate, config.samples_per_symbol)
    mono, channel_note = select_channel(data, args.channel_mode)

    print_banner()
    print("\nInput:")
    print(f"    {args.input}")
    print("\nSample rate:")
    print(f"    {sample_rate} Hz")
    print("\nChannels:")
    print(f"    {data.shape[1]}")
    print(f"\n({channel_note})")

    correction_factor = None
    if args.equalize:
        calibration_db = load_calibration(args.calibration_file)
        relative_db = normalize_calibration(calibration_db)
        correction_db, correction_factor, was_clamped = compute_equalization_corrections(relative_db, args.max_equalization_db)
        calibration_source = f"--calibration-file {args.calibration_file}" if args.calibration_file else "built-in defaults"
        print_calibration_report(calibration_db, relative_db, correction_db, was_clamped, args.max_equalization_db, calibration_source)

    print("\nSearching for frame...")
    outcome = decode_recording(mono, config, correction_factor, args.ambiguous_threshold_db)
    print_decode_report(outcome)
    if args.diagnostics:
        print_diagnostics_block(outcome)
    return outcome


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        if args.input:
            run(args)
        else:
            run_live(args)
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
