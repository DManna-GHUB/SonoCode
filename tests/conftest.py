import glob
import os

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def project_root() -> str:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def music_sample_path() -> str:
    """Path to a real music sample file used for mixing/end-to-end tests."""
    candidates = glob.glob(os.path.join(PROJECT_ROOT, "music_samples", "Pearlies*"))
    if not candidates:
        pytest.skip("music_samples/Pearlies*.flac not found.")
    return candidates[0]


@pytest.fixture(scope="session")
def acoustic_recordings() -> dict:
    """Paths to the real acoustic test recordings, if present."""
    recs = {}
    for name in ("test_r1.wav", "test_r2.wav", "test_r3.wav"):
        path = os.path.join(PROJECT_ROOT, "receiver_recordings", name)
        if os.path.isfile(path):
            recs[name] = path
    return recs
