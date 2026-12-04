"""Tests for receiver/capture.py's hardware-free logic: device-name
matching/exclusion safety rules, and the RollingBuffer used by the live
streaming state machine. These never touch real audio hardware (they
operate on synthetic AudioDevice lists / plain numpy arrays), so they run
in any environment, including CI machines with no microphone at all."""

import numpy as np
import pytest

from receiver.capture import (
    AudioDevice,
    RollingBuffer,
    find_device_by_selector,
    find_preferred_device,
    format_device_list,
)


def _dev(index, name, hostapi_name="Windows WASAPI", max_input_channels=1, default_samplerate=44100.0):
    return AudioDevice(
        index=index, name=name, hostapi_index=0, hostapi_name=hostapi_name,
        max_input_channels=max_input_channels, default_samplerate=default_samplerate,
    )


# A realistic device list modeled directly on this project's actual
# development machine (see session notes): the target hardware (a Maono
# PM421 USB microphone) enumerates generically as "USB Mic (USB Condenser
# Microphone)" across several host APIs, alongside a laptop webcam mic, a
# built-in array mic, a DroidCam virtual driver, and a stereo loopback
# device - exactly the situations DEFAULT_DEVICE_NAME_HINTS/
# DEFAULT_DEVICE_EXCLUDE_HINTS must handle correctly.
REALISTIC_DEVICES = [
    _dev(0, "Microsoft Sound Mapper - Input", "MME"),
    _dev(1, "USB Mic (USB Condenser Microphone)", "MME", default_samplerate=44100.0),
    _dev(2, "OMEN (OMEN Cam & Voice)", "MME", max_input_channels=2),
    _dev(3, "Microphone (Intel(R) Smart Sound Technology for Digital Microphones)", "MME", max_input_channels=4),
    _dev(4, "Microphone (DroidCam Virtual Audio)", "MME"),
    _dev(9, "Primary Sound Capture Driver", "Windows DirectSound", max_input_channels=2),
    _dev(10, "USB Mic (USB Condenser Microphone)", "Windows DirectSound"),
    _dev(22, "USB Mic (USB Condenser Microphone)", "Windows WASAPI", default_samplerate=96000.0),
    _dev(24, "Microphone (DroidCam Virtual Audio)", "Windows WASAPI"),
    _dev(29, "Stereo Mix (Realtek HD Audio Stereo input)", "Windows WDM-KS", max_input_channels=2),
    _dev(37, "Microphone 2 ()", "Windows WDM-KS"),
    _dev(42, "Microphone (USB Condenser Microphone)", "Windows WDM-KS"),
]


def test_find_preferred_device_picks_the_usb_mic_not_the_laptop_or_webcam_mic():
    picked = find_preferred_device(REALISTIC_DEVICES)
    assert picked is not None
    assert "usb" in picked.name.lower() or "condenser" in picked.name.lower()
    assert "omen" not in picked.name.lower()
    assert "intel" not in picked.name.lower()


def test_find_preferred_device_never_picks_droidcam_or_stereo_mix():
    picked = find_preferred_device(REALISTIC_DEVICES)
    assert picked is not None
    assert "droidcam" not in picked.name.lower()
    assert "stereo mix" not in picked.name.lower()

    # Even if DroidCam/Stereo Mix devices happen to superficially match a
    # (deliberately broad) name hint in some other environment, the
    # exclude list must still block them - verify directly with a
    # device list that ONLY contains excluded/other devices.
    only_bad = [
        _dev(0, "Microphone (DroidCam Virtual Audio)"),
        _dev(1, "Stereo Mix (Realtek HD Audio Stereo input)", max_input_channels=2),
        _dev(2, "Microsoft Sound Mapper - Input"),
    ]
    assert find_preferred_device(only_bad) is None


def test_find_preferred_device_prefers_wasapi_hostapi_when_duplicated():
    picked = find_preferred_device(REALISTIC_DEVICES)
    assert picked is not None
    assert picked.index == 22
    assert picked.hostapi_name == "Windows WASAPI"


def test_find_preferred_device_returns_none_when_nothing_matches():
    laptop_only = [
        _dev(0, "OMEN (OMEN Cam & Voice)", max_input_channels=2),
        _dev(1, "Microphone (Intel(R) Smart Sound Technology)", max_input_channels=4),
    ]
    assert find_preferred_device(laptop_only) is None


def test_find_preferred_device_ignores_output_only_devices():
    devices = REALISTIC_DEVICES + [_dev(50, "USB Condenser Microphone Speakers", max_input_channels=0)]
    picked = find_preferred_device(devices)
    assert picked is not None
    assert picked.max_input_channels >= 1


def test_find_device_by_selector_numeric_index():
    picked = find_device_by_selector(REALISTIC_DEVICES, "22")
    assert picked is not None
    assert picked.index == 22


def test_find_device_by_selector_name_substring():
    picked = find_device_by_selector(REALISTIC_DEVICES, "droidcam")
    assert picked is not None
    assert "droidcam" in picked.name.lower()  # explicit user override CAN select it


def test_find_device_by_selector_no_match_returns_none():
    assert find_device_by_selector(REALISTIC_DEVICES, "nonexistent-device-xyz") is None
    assert find_device_by_selector(REALISTIC_DEVICES, "9999") is None


def test_format_device_list_contains_every_device_name():
    text = format_device_list(REALISTIC_DEVICES)
    for d in REALISTIC_DEVICES:
        assert d.name in text


def test_format_device_list_empty():
    assert "no input-capable" in format_device_list([]).lower()


# --------------------------------------------------------------------------
# RollingBuffer
# --------------------------------------------------------------------------


def test_rolling_buffer_starts_empty():
    buf = RollingBuffer()
    assert len(buf) == 0
    assert buf.start_index == 0
    assert buf.end_index == 0


def test_rolling_buffer_append_grows_and_tracks_indices():
    buf = RollingBuffer()
    buf.append(np.arange(10, dtype=np.float64))
    assert len(buf) == 10
    assert buf.start_index == 0
    assert buf.end_index == 10
    buf.append(np.arange(10, 15, dtype=np.float64))
    assert len(buf) == 15
    assert buf.end_index == 15


def test_rolling_buffer_slice_from_returns_correct_samples():
    buf = RollingBuffer()
    buf.append(np.arange(20, dtype=np.float64))
    np.testing.assert_array_equal(buf.slice_from(5), np.arange(5, 20, dtype=np.float64))
    np.testing.assert_array_equal(buf.slice_from(0), np.arange(0, 20, dtype=np.float64))


def test_rolling_buffer_discard_before_trims_and_shifts_start_index():
    buf = RollingBuffer()
    buf.append(np.arange(20, dtype=np.float64))
    buf.discard_before(10)
    assert buf.start_index == 10
    assert buf.end_index == 20
    assert len(buf) == 10
    np.testing.assert_array_equal(buf.slice_from(10), np.arange(10, 20, dtype=np.float64))


def test_rolling_buffer_discard_before_is_noop_if_not_past_start():
    buf = RollingBuffer()
    buf.append(np.arange(20, dtype=np.float64))
    buf.discard_before(0)
    assert buf.start_index == 0
    assert len(buf) == 20


def test_rolling_buffer_slice_from_discarded_region_raises():
    buf = RollingBuffer()
    buf.append(np.arange(20, dtype=np.float64))
    buf.discard_before(10)
    with pytest.raises(ValueError):
        buf.slice_from(5)


def test_rolling_buffer_append_across_many_small_chunks_matches_one_big_chunk():
    buf_chunked = RollingBuffer()
    rng = np.random.default_rng(0)
    data = rng.normal(size=10_000)
    for i in range(0, len(data), 37):  # odd chunk size on purpose
        buf_chunked.append(data[i : i + 37])

    buf_whole = RollingBuffer()
    buf_whole.append(data)

    np.testing.assert_array_equal(buf_chunked.slice_from(0), buf_whole.slice_from(0))
