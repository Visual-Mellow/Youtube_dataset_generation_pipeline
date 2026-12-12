"""Separation must preserve the caller's rate and channel layout, and the
residual must actually be mixture minus the stems (Stage 4).

The old code took 16 kHz mono, upsampled it for Demucs and handed back
``effects = mixture - vocals - drums`` clipped to +-1.0, so the stems were empty
above 8 kHz and the "effects" stem read as clipped music. These two tests are
what that bug would fail.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perception.separation import separate_stems

SR = 48_000


def _signal(n_ch: int) -> np.ndarray:
    """1.5 s of a tone plus clicks — enough structure for Demucs to split."""
    rng = np.random.default_rng(7)
    t = np.arange(int(1.5 * SR)) / SR
    x = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.02 * rng.standard_normal(t.size)
    for click in (0.4, 0.9, 1.3):
        i = int(click * SR)
        x[i:i + 240] += 0.6 * np.hanning(240)
    x = x.astype(np.float32)
    return x if n_ch == 1 else np.stack([x, x * 0.9], axis=1)


@pytest.fixture(scope="module")
def stereo():
    stems = separate_stems(_signal(2), sample_rate=SR)
    if stems is None:
        pytest.skip("Demucs unavailable")
    return stems


def test_stereo_in_stereo_out_at_the_same_rate(stereo):
    x = _signal(2)
    for name in ("drums", "bass", "other", "vocals", "music", "residual"):
        assert stereo[name].shape == x.shape, f"{name} changed shape"
        assert stereo[name].dtype == np.float32


def test_residual_is_the_real_residual_and_is_not_clipped(stereo):
    recon = stereo["music"] + stereo["vocals"] + stereo["residual"]
    assert np.abs(stereo["mixture"] - recon).max() < 1e-4
    # The old np.clip made effects.wav peak at exactly 0.00 dBFS.
    assert np.abs(stereo["residual"]).max() < 1.0


def test_separation_is_reproducible():
    """apply_model defaults to shifts=1 — a *random* input offset. Two runs then
    differed by up to 0.55 in sample value and gave 256 vs 240 detected events."""
    x = _signal(2)
    a, b = separate_stems(x, sample_rate=SR), separate_stems(x, sample_rate=SR)
    if a is None or b is None:
        pytest.skip("Demucs unavailable")
    for name in ("drums", "bass", "other", "vocals"):
        assert np.array_equal(a[name], b[name]), f"{name} is not reproducible"


def test_mono_in_mono_out():
    x = _signal(1)
    stems = separate_stems(x, sample_rate=SR)
    if stems is None:
        pytest.skip("Demucs unavailable")
    assert stems["drums"].shape == x.shape
    assert stems["effects"] is stems["residual"], "legacy alias must stay"
