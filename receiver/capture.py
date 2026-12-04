#!/usr/bin/env python3
"""
Live microphone capture for Audio Encryptor OVA.

This module is deliberately HARDWARE-ONLY: it knows how to enumerate
audio input devices, pick a sensible one, negotiate (never silently
substitute) a capture format, open a real-time PCM stream, and hold a
bounded rolling buffer of the samples that stream produces. It knows
NOTHING about the 4-FSK protocol, framing, FEC, or CRC - that decoding
logic lives in ``receiver/receiver.py`` and is shared, unchanged, between
live and offline (``--input recording.wav``) modes. This keeps there being
exactly ONE demodulation implementation regardless of audio source.

Two capture paths exist:
    * ``load_recording(path)``       - read an existing WAV file (offline
                                        debug/regression mode).
    * ``open_input_stream(...)``     - open a real microphone as a
                                        continuous PCM stream (live mode).

Device-name matching note (see also --list-devices):
    This project's target hardware is a "Maono PM421" USB microphone.
    Windows/PortAudio does NOT always report that marketing name - on
    this development machine (and apparently on the user's machine too)
    the device enumerates generically as "USB Mic (USB Condenser
    Microphone)" across several host APIs (MME, DirectSound, WASAPI,
    WDM-KS). ``DEFAULT_DEVICE_NAME_HINTS`` therefore matches on several
    aliases, not just "maono"/"pm421", while ``DEFAULT_DEVICE_EXCLUDE_HINTS``
    explicitly blocks known-wrong endpoints (DroidCam's virtual driver,
    Stereo Mix, the generic OS "Sound Mapper" pseudo-devices) so a plain
    laptop/webcam microphone or a loopback/virtual device is never picked
    by accident. ``--device`` lets the user override the automatic pick
    with an explicit index or name substring, and ``--list-devices`` shows
    every candidate so a wrong pick is caught immediately, not silently.

WASAPI exclusive mode note: on Windows, WASAPI *shared* mode streams are
mixed through the OS audio engine, which can silently resample/convert the
stream to the device's configured mix format even if PortAudio "accepts"
the requested rate. To honor the "no hidden resampling" requirement, this
module defaults to WASAPI *exclusive* mode (a direct, unmixed connection to
the device) whenever the selected device's host API is WASAPI. Exclusive
mode can fail if another application is already using the device;
``--wasapi-shared`` opts back into shared mode with a printed warning
instead of a hard failure, since shared mode is at least usable for
debugging even though it is not guaranteed bit-exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from receiver.fsk_demodulator import load_wav

# --------------------------------------------------------------------------
# Offline path (unchanged; used by --input)
# --------------------------------------------------------------------------


def load_recording(path: str) -> Tuple[np.ndarray, int]:
    """Load a recording from a WAV file on disk (offline/debug mode)."""
    return load_wav(path)


# --------------------------------------------------------------------------
# Device enumeration and selection
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AudioDevice:
    """One PortAudio input-capable device, as reported by the OS."""

    index: int
    name: str
    hostapi_index: int
    hostapi_name: str
    max_input_channels: int
    default_samplerate: float


DEFAULT_DEVICE_NAME_HINTS: Tuple[str, ...] = (
    "maono",
    "pm421",
    "usb mic",
    "usb condenser microphone",
)

# Endpoints that must NEVER be auto-selected, even if they superficially
# match a name hint (they should not, but this is a second line of
# defense): virtual/loopback drivers and generic OS pseudo-devices.
DEFAULT_DEVICE_EXCLUDE_HINTS: Tuple[str, ...] = (
    "droidcam",
    "stereo mix",
    "sound mapper",
    "primary sound capture",
    "primary sound driver",
)

# Preferred host APIs, best first. WASAPI generally reports/exposes native
# high sample rates most accurately on modern Windows and supports
# exclusive-mode access; MME is the oldest/most-converted layer.
DEFAULT_HOSTAPI_PREFERENCE: Tuple[str, ...] = (
    "windows wasapi",
    "windows wdm-ks",
    "windows directsound",
    "mme",
)


def list_input_devices() -> List[AudioDevice]:
    """Query the OS for every input-capable audio device. Requires the
    ``sounddevice`` package (and a working PortAudio backend) to be
    installed; raises RuntimeError with a clear message if unavailable."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "The 'sounddevice' package is required for live microphone capture. "
            "Install it with: .\\.venv\\Scripts\\python.exe -m pip install sounddevice"
        ) from exc

    hostapis = sd.query_hostapis()
    devices: List[AudioDevice] = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] <= 0:
            continue
        hostapi_name = (
            hostapis[d["hostapi"]]["name"] if 0 <= d["hostapi"] < len(hostapis) else "unknown"
        )
        devices.append(
            AudioDevice(
                index=i,
                name=d["name"],
                hostapi_index=d["hostapi"],
                hostapi_name=hostapi_name,
                max_input_channels=d["max_input_channels"],
                default_samplerate=float(d["default_samplerate"]),
            )
        )
    return devices


def _matches_any(name: str, hints: Sequence[str]) -> bool:
    lowered = name.lower()
    return any(hint.lower() in lowered for hint in hints)


def _hostapi_rank(hostapi_name: str, preference: Sequence[str]) -> int:
    lowered = hostapi_name.lower()
    for rank, pref in enumerate(preference):
        if pref.lower() == lowered:
            return rank
    return len(preference)


def find_preferred_device(
    devices: Sequence[AudioDevice],
    name_hints: Sequence[str] = DEFAULT_DEVICE_NAME_HINTS,
    exclude_hints: Sequence[str] = DEFAULT_DEVICE_EXCLUDE_HINTS,
    hostapi_preference: Sequence[str] = DEFAULT_HOSTAPI_PREFERENCE,
) -> Optional[AudioDevice]:
    """Pure, hardware-free selection logic (kept separate from
    ``list_input_devices`` so it can be unit-tested against synthetic
    device lists). Returns ``None`` - never an arbitrary guess - if no
    device matches a known name hint, so the caller can fail clearly
    (or ask the user to pass --device) rather than risk silently
    recording from the wrong microphone."""
    candidates = [d for d in devices if d.max_input_channels >= 1]
    candidates = [d for d in candidates if not _matches_any(d.name, exclude_hints)]
    matched = [d for d in candidates if _matches_any(d.name, name_hints)]
    if not matched:
        return None
    matched.sort(key=lambda d: (_hostapi_rank(d.hostapi_name, hostapi_preference), d.index))
    return matched[0]


def find_device_by_selector(devices: Sequence[AudioDevice], selector: str) -> Optional[AudioDevice]:
    """Resolve an explicit ``--device`` value: an integer index, or a
    case-insensitive name substring (first input-capable match, host-API
    preference order)."""
    try:
        index = int(selector)
    except ValueError:
        index = None
    if index is not None:
        for d in devices:
            if d.index == index:
                return d
        return None
    matches = [d for d in devices if selector.lower() in d.name.lower()]
    if not matches:
        return None
    matches.sort(key=lambda d: (_hostapi_rank(d.hostapi_name, DEFAULT_HOSTAPI_PREFERENCE), d.index))
    return matches[0]


def format_device_list(devices: Sequence[AudioDevice]) -> str:
    lines = []
    for d in devices:
        lines.append(
            f"  [{d.index:>3}] {d.name}  "
            f"(host API: {d.hostapi_name}, in_channels: {d.max_input_channels}, "
            f"default_samplerate: {d.default_samplerate:.0f} Hz)"
        )
    return "\n".join(lines) if lines else "  (no input-capable devices found)"


# --------------------------------------------------------------------------
# Capture format negotiation (explicit; never a silent fallback)
# --------------------------------------------------------------------------


class CaptureFormatError(RuntimeError):
    """Raised when the selected device cannot open the REQUIRED capture
    format (sample rate/channels/sample format) natively. The receiver
    must fail clearly here rather than silently resampling, silently
    reducing the channel count, or silently accepting a different sample
    rate - see project requirement: capture format integrity."""


@dataclass(frozen=True)
class CaptureFormat:
    """A capture format that has been VERIFIED to open on ``device``
    (via PortAudio's own settings check) - not merely requested."""

    device: AudioDevice
    requested_samplerate: int
    actual_samplerate: int
    requested_channels: int
    actual_channels: int
    dtype: str
    exclusive_mode: bool  # True only if WASAPI exclusive mode was used/verified


def _wasapi_extra_settings(device: AudioDevice, exclusive: bool):
    if device.hostapi_name.lower() != "windows wasapi":
        return None
    import sounddevice as sd

    return sd.WasapiSettings(exclusive=exclusive)


def resolve_capture_format(
    device: AudioDevice,
    desired_samplerate: int,
    desired_channels: int = 1,
    dtype: str = "float32",
    prefer_exclusive: bool = True,
) -> CaptureFormat:
    """Verify that ``device`` can be opened at EXACTLY the desired sample
    rate/channels/format. Raises ``CaptureFormatError`` (never falls back
    to a different rate/format) if it cannot.

    If ``device``'s host API is WASAPI and ``prefer_exclusive`` is True,
    the check is performed in WASAPI exclusive mode first (a direct,
    unmixed connection to the device - the strongest available guarantee
    against hidden OS-side resampling). If exclusive mode is unavailable
    (e.g. the device is in use elsewhere) and ``prefer_exclusive`` is
    False, shared mode is checked instead and the returned
    ``exclusive_mode`` flag is False so callers can warn about it."""
    import sounddevice as sd

    is_wasapi = device.hostapi_name.lower() == "windows wasapi"
    attempts = [True, False] if (is_wasapi and prefer_exclusive) else [False]
    # If exclusive was explicitly disabled by the caller, only try shared.
    if is_wasapi and not prefer_exclusive:
        attempts = [False]

    last_exc: Optional[Exception] = None
    for exclusive in attempts:
        extra = _wasapi_extra_settings(device, exclusive) if is_wasapi else None
        try:
            sd.check_input_settings(
                device=device.index,
                samplerate=desired_samplerate,
                channels=desired_channels,
                dtype=dtype,
                extra_settings=extra,
            )
            return CaptureFormat(
                device=device,
                requested_samplerate=desired_samplerate,
                actual_samplerate=desired_samplerate,
                requested_channels=desired_channels,
                actual_channels=desired_channels,
                dtype=dtype,
                exclusive_mode=exclusive if is_wasapi else False,
            )
        except Exception as exc:  # sounddevice raises PortAudioError
            last_exc = exc
            continue

    mode_note = ""
    if is_wasapi and prefer_exclusive:
        mode_note = (
            " (checked in WASAPI EXCLUSIVE mode first, for a guaranteed native, "
            "unconverted PCM stream, then shared mode; both failed. Pass "
            "--wasapi-shared if you want to try shared mode only, but note shared "
            "mode lets the Windows audio engine resample/convert silently.)"
        )
    raise CaptureFormatError(
        f"Device '{device.name}' (index {device.index}) cannot be opened natively at "
        f"{desired_samplerate} Hz / {desired_channels} channel(s) / {dtype}: {last_exc}{mode_note}\n"
        f"The device's OS-reported default sample rate is {device.default_samplerate:.0f} Hz.\n"
        f"Refusing to silently resample, downmix, or substitute a different format. Options:\n"
        f"  - Reconfigure the device's default format in Windows Sound settings\n"
        f"    (Sound Control Panel -> Recording -> Properties -> Advanced) to 96000 Hz.\n"
        f"  - Pass --device to select a different input device (--list-devices to see all).\n"
        f"  - Use offline debug mode instead: --input recording.wav (a WAV file recorded\n"
        f"    at 96000 Hz through another tool)."
    )


def print_capture_format_report(fmt: CaptureFormat) -> None:
    """Exact 'capture format integrity' reporting template: Requested vs.
    Actual for every negotiated parameter, so a silent mismatch is
    impossible to miss."""
    print("\nCapture format:")
    print(f"    Requested sample rate : {fmt.requested_samplerate} Hz")
    print(f"    Actual sample rate    : {fmt.actual_samplerate} Hz")
    print(f"    Requested channels    : {fmt.requested_channels}")
    print(f"    Actual channels       : {fmt.actual_channels}")
    print(f"    Sample format         : {fmt.dtype}")
    print(
        f"    WASAPI exclusive mode : {'YES (native, unconverted stream)' if fmt.exclusive_mode else 'no'}"
    )


# --------------------------------------------------------------------------
# Real-time PCM stream
# --------------------------------------------------------------------------


def open_input_stream(
    fmt: CaptureFormat,
    blocksize: int,
    callback: Callable,
):
    """Open (but do not yet start) a real-time ``sounddevice.InputStream``
    using an ALREADY-VERIFIED ``CaptureFormat``. ``callback`` follows the
    sounddevice callback signature: ``callback(indata, frames, time, status)``.
    No resampling, no format conversion, no AGC/noise-suppression/echo-
    cancellation is requested anywhere in this call - the cleanest native
    PCM stream the device/host API can provide."""
    import sounddevice as sd

    extra = _wasapi_extra_settings(fmt.device, fmt.exclusive_mode) if fmt.device.hostapi_name.lower() == "windows wasapi" else None
    return sd.InputStream(
        device=fmt.device.index,
        samplerate=fmt.actual_samplerate,
        channels=fmt.actual_channels,
        dtype=fmt.dtype,
        blocksize=blocksize,
        callback=callback,
        extra_settings=extra,
    )


# --------------------------------------------------------------------------
# Rolling buffer (pure, hardware-free; used by the streaming state machine
# in receiver/receiver.py)
# --------------------------------------------------------------------------


class RollingBuffer:
    """Bounded, append-only rolling audio buffer for streaming capture.

    Samples are addressed by an absolute, ever-increasing "global sample
    index" (the count of samples received since capture started, i.e. the
    same indexing a continuously-running receiver would use). Old samples
    are dropped from the front ONLY when a caller explicitly says they are
    no longer needed (``discard_before``) - the buffer never silently
    drops data a caller still needs, and ``slice_from`` raises clearly if
    asked for data that has already been discarded, rather than returning
    a wrong/misaligned slice.
    """

    def __init__(self) -> None:
        self._data: np.ndarray = np.zeros(0, dtype=np.float64)
        self._start_global_index: int = 0

    def append(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float64).reshape(-1)
        if chunk.size == 0:
            return
        self._data = np.concatenate([self._data, chunk]) if self._data.size else chunk.copy()

    @property
    def start_index(self) -> int:
        """Global sample index of the first retained sample."""
        return self._start_global_index

    @property
    def end_index(self) -> int:
        """Global sample index one past the last retained sample (i.e.
        the index the NEXT appended sample will occupy)."""
        return self._start_global_index + self._data.size

    def __len__(self) -> int:
        return int(self._data.size)

    def slice_from(self, global_index: int) -> np.ndarray:
        """Return retained samples from ``global_index`` to the end of the
        buffer. Raises ValueError if ``global_index`` precedes the oldest
        retained sample (i.e. was already discarded)."""
        if global_index < self._start_global_index:
            raise ValueError(
                f"Requested global index {global_index} precedes retained history "
                f"start {self._start_global_index} (already discarded)."
            )
        rel = global_index - self._start_global_index
        return self._data[rel:]

    def discard_before(self, global_index: int) -> None:
        """Drop all retained samples strictly before ``global_index``.
        A no-op if ``global_index`` is not past the current start."""
        if global_index <= self._start_global_index:
            return
        rel = min(global_index - self._start_global_index, self._data.size)
        self._data = self._data[rel:].copy()
        self._start_global_index += rel
