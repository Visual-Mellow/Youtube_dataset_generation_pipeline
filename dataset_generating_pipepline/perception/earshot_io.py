"""The single import boundary between this pipeline and the ``earshot`` package.

Every earshot call in the codebase goes through here, so that:

- a missing install degrades to a logged warning instead of an ImportError,
- a future earshot API change is a one-file edit,
- the model-free DSP half stays usable when the CLAP/AST weights are absent.

Two tiers
---------
**DSP tier** (:func:`available`) — ``detect_events``, ``level_envs``, ``loudness``,
``music_grid``, ``sync``, ``measure``, ``load_48k``. Pure numpy/scipy/librosa: no
model weights, no network, ~0.2 s for a 30 s clip. Required.

**Model tier** (:func:`models_available`) — ``match_span``, ``describe_span``.
Needs CLAP + AST (~2.2 GB, cached under ``~/.cache/earshot/hf``) and pays a
~27 s model load once per process. Optional: without it the audibility gate
records ``grade="unchecked"`` rather than failing.

Install with ``pip install --no-deps -e ./earshot`` so pip cannot touch the
pinned torch build.

Measured on ``Dataset/raw_videos/JKa05nyUmuQ/clip_003.mp4`` (30 s): ``detect_events``
returns 117 events (3.9/s) in 0.17 s, where ``perception.onsets_v2`` returns 454
(15.1/s). See ``docs/PIPELINE_REVIEW.md``.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

LOG = logging.getLogger("visualmellow.perception.earshot_io")

#: earshot's native working rate. Passing it anything else silently resamples.
SR = 48_000

_INSTALL_HINT = (
    "earshot is required for Layer-0 detection. From the repository root run:\n"
    "    python -m pip install --no-deps -e ./earshot\n"
    "(--no-deps keeps pip away from the pinned torch build)."
)


class EarshotUnavailable(RuntimeError):
    """Raised by the strict accessors when earshot cannot be imported."""


@lru_cache(maxsize=1)
def _dsp() -> dict[str, Any] | None:
    """Import the model-free half once. Returns None when unavailable."""
    try:
        from earshot import audio as _audio
        from earshot.features import measure as _measure
        from earshot.timeline import (
            detect_events as _detect_events,
            level_envs as _level_envs,
            loudness as _loudness,
            music_grid as _music_grid,
            sync as _sync,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        LOG.warning("earshot DSP tier unavailable (%s). %s", exc, _INSTALL_HINT)
        return None
    return {
        "audio": _audio,
        "measure": _measure,
        "detect_events": _detect_events,
        "level_envs": _level_envs,
        "loudness": _loudness,
        "music_grid": _music_grid,
        "sync": _sync,
    }


@lru_cache(maxsize=1)
def _models() -> dict[str, Any] | None:
    """Import the CLAP/AST half once. Returns None when unavailable."""
    try:
        from earshot.describe import describe as _describe
        from earshot.match import match as _match
    except Exception as exc:  # pragma: no cover - environment dependent
        LOG.info("earshot model tier unavailable (%s); audibility gate will be skipped", exc)
        return None
    return {"describe": _describe, "match": _match}


def available() -> bool:
    """True when the model-free DSP tier can be used."""
    return _dsp() is not None


def models_available() -> bool:
    """True when CLAP + AST can be loaded (audibility gate, describe)."""
    return _models() is not None


def version() -> str | None:
    try:
        import earshot

        return str(getattr(earshot, "__version__", None) or "unknown")
    except Exception:
        return None


def _require_dsp() -> dict[str, Any]:
    mod = _dsp()
    if mod is None:
        raise EarshotUnavailable(_INSTALL_HINT)
    return mod


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def load_48k(
    path: Path | str,
    *,
    mono: bool = False,
    start: float | None = None,
    end: float | None = None,
) -> np.ndarray:
    """Decode any ffmpeg-readable file (incl. mp4) to float32 at 48 kHz.

    Returns shape ``(T, 2)`` by default, or ``(T,)`` when ``mono``. This is the
    rate every other function here expects; do not hand them 16 kHz audio or the
    8-16 kHz band — where clicks and snaps live — will be empty.
    """
    mod = _require_dsp()
    return mod["audio"].load(str(path), sr=SR, mono=mono, start=start, end=end)


def to_mono(x: np.ndarray) -> np.ndarray:
    """Collapse ``(T, C)`` to ``(T,)``; pass ``(T,)`` through unchanged."""
    mod = _require_dsp()
    if x.ndim == 1:
        return x
    return mod["audio"].to_mono(x)


# ---------------------------------------------------------------------------
# Event detection (the SFX clock)
# ---------------------------------------------------------------------------

def detect_events(
    x48: np.ndarray,
    *,
    zthr: float = 3.0,
    min_contrast_db: float = 3.0,
    min_gap_s: float = 0.03,
    lead: bool = True,
    min_prominence_db: float | None = None,
    nms_ms: float | None = None,
    drop_t0: bool = True,
) -> list[dict[str, Any]]:
    """Model-free event detection on 48 kHz audio.

    Each event carries ``t`` (seconds), ``shape`` (``"hit"`` | ``"swell"``),
    ``band`` (``"full"`` | ``"low"`` | ``"high"``), ``contrast_db``,
    ``prominence_db`` (contrast over a *running bed* — the absolute gate
    ``onsets_v2``'s purely local median+MAD threshold never computed),
    ``z``, ``length_ms``, ``peak_dbfs``, ``bed_db``, ``local_lufs``,
    ``centroid_hz``.

    ``min_prominence_db`` applies the absolute gate. On a synthetic suite the
    true impacts measured ``prominence_db`` 40.9 while every false positive
    measured <= 0.6, so a single threshold separates them cleanly. Density on a
    real 30 s clip: no gate 3.9/s, >=3 dB 2.0/s, >=4 dB 1.6/s, >=6 dB 1.2/s.

    ``nms_ms`` suppresses the weaker of two events closer together than that,
    keeping the higher ``contrast_db``. The detector's own ``min_gap_s`` is 30 ms,
    which is deliberately permissive; a low-frequency transient has a genuinely
    ambiguous start (one cycle of 120 Hz is 8 ms) and tends to produce a quiet
    early detection a few tens of ms before the loud one. Those are duplicates of
    one sound, not two sounds, so collapse them before counting density.

    ``drop_t0`` discards an event at exactly t=0, which is a window-boundary
    artifact rather than a sound.
    """
    mod = _require_dsp()
    if x48.size == 0:
        return []
    events = mod["detect_events"](
        x48,
        zthr=float(zthr),
        min_contrast_db=float(min_contrast_db),
        min_gap=float(min_gap_s),
        lead=bool(lead),
    )
    out = [dict(e) for e in events]
    if drop_t0:
        out = [e for e in out if float(e.get("t") or 0.0) > 1e-6]
    if min_prominence_db is not None:
        thr = float(min_prominence_db)
        out = [e for e in out if float(e.get("prominence_db") or 0.0) >= thr]
    if nms_ms:
        out = suppress_duplicates(out, nms_ms=float(nms_ms))
    return out


def suppress_duplicates(
    events: Sequence[dict[str, Any]],
    *,
    nms_ms: float = 60.0,
    key: str = "contrast_db",
) -> list[dict[str, Any]]:
    """Keep the strongest event in each ``nms_ms`` neighbourhood, by ``key``.

    Greedy non-maximum suppression over time: strongest first, then drop anything
    within the window. Returns a new time-sorted list.
    """
    if not events:
        return []
    gap_s = float(nms_ms) / 1000.0
    ranked = sorted(events, key=lambda e: -float(e.get(key) or 0.0))
    kept: list[dict[str, Any]] = []
    for e in ranked:
        t = float(e.get("t") or 0.0)
        if all(abs(t - float(k.get("t") or 0.0)) >= gap_s for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: float(e.get("t") or 0.0))


# ---------------------------------------------------------------------------
# Levels, loudness, music grid, sync
# ---------------------------------------------------------------------------

def level_envs(x48: np.ndarray) -> dict[str, Any]:
    """Band level envelopes at a 10 ms step (used by the music-gesture detector)."""
    return _require_dsp()["level_envs"](x48)


def loudness(x48: np.ndarray, *, at_start: bool = True, at_end: bool = True) -> dict[str, Any]:
    """BS.1770 momentary / short-term loudness curves, integrated LUFS, LRA, true peak."""
    return _require_dsp()["loudness"](x48, at_start=at_start, at_end=at_end)


def music_grid(mono48: np.ndarray, *, min_bpm: int = 60, max_bpm: int = 200) -> dict[str, Any]:
    """Tempo / beats / downbeats with a self-reported confidence.

    Run this on the **music stem**, not the mixture. Measured confidence on one
    clip: music stem ``clear`` (pulse_clarity 0.382) vs mixture ``weak`` (0.237);
    on another clip the mixture reports ``none`` outright.

    ``downbeats`` assume 4/4 and are documented upstream as a guess, and
    ``tempo_alt`` carries the half/double-tempo candidate — treat both as
    evidence, never as authority. Never snap a detected time by more than half
    a beat on the strength of this grid.
    """
    return _require_dsp()["music_grid"](mono48, min_bpm=min_bpm, max_bpm=max_bpm)


def sync(
    times: Sequence[dict[str, Any]],
    events: Sequence[dict[str, Any]],
    *,
    beats: Sequence[float] | None = None,
    frame_s: float | None = None,
    levels: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Match picture times (cuts/cues) against detected audio events.

    Returns per-item ``offset_ms`` (sound minus picture; negative = sound early)
    and a ``status`` of ``OK`` / ``near`` / ``swell`` / ``peak`` / ``off`` /
    ``no sound``, plus ``stats`` carrying **chance baselines**.

    Always judge an alignment rate against its ``chance`` figure. With a 0.35 s
    beat interval, chance alignment within +-80 ms is already ~0.46, so a raw
    "40 % of cuts land on a beat" is *below* chance, not evidence of a
    beat-synced edit.
    """
    return _require_dsp()["sync"](
        list(times), list(events), beats=beats, frame_s=frame_s, levels=levels
    )


def measure(
    src: Path | str | np.ndarray,
    *,
    music: bool = False,
    start: float | None = None,
    end: float | None = None,
    light: bool = False,
) -> dict[str, Any]:
    """Model-free meters: LUFS, true peak, noise floor, attack/decay, bands, f0.

    ``src`` is a path or a 48 kHz array. With ``music=True`` also returns tempo,
    beats and a Krumhansl-Kessler key estimate. Used to attach measured fields to
    every cue so a description can be checked rather than trusted.
    """
    mod = _require_dsp()
    arg = str(src) if isinstance(src, (str, Path)) else src
    return mod["measure"](arg, music=music, start=start, end=end, light=light)


# ---------------------------------------------------------------------------
# Model tier: text-vs-audio scoring
# ---------------------------------------------------------------------------

def match_span(
    path: Path | str,
    query: str,
    *,
    alts: Sequence[str] | None = None,
    start: float | None = None,
    end: float | None = None,
) -> dict[str, Any] | None:
    """Score a text description against one span of audio. None when unavailable.

    Returns ``z`` (how far the query stands out among earshot's vocabulary for
    *this* sound), ``verdict``, ``cosine``, ``percentile`` and ``p_vs_alts``
    (a softmax over the query plus ``alts``).

    Two measured cautions:

    1. **Absolute ``z`` is unusable on a dense mix.** A real, clearly audible
       rifle gunshot under trailer music scored ``z=0.64`` — far below the
       published ``strong`` bar of 3.0 — while a fabricated "helicopter rotor"
       on the same span scored ``-0.91``. Score the description against
       competing descriptions of the same span and compare, rather than testing
       ``z`` against a fixed threshold.
    2. **Purpose words are not heard.** "an impactful hit to build tension"
       scored ``z=2.28`` on a span whose truthful description scored ``0.64``.
       Build the query from source + material + action + character only; never
       from what the sound is *for*.

    Prefer a separated stem or a short trim over the full mixture: tags blur in
    dense material. Keep spans at least ~0.5 s — a 50 ms window embeds nothing.
    """
    mod = _models()
    if mod is None:
        return None
    try:
        return mod["match"](str(path), query, alts=list(alts or []), start=start, end=end)
    except Exception as exc:
        LOG.warning("earshot match failed for %s: %s", path, exc)
        return None


def describe_span(
    path: Path | str,
    *,
    start: float | None = None,
    end: float | None = None,
    top: int = 8,
) -> dict[str, Any] | None:
    """Calibrated tags + AudioSet probabilities for one span. None when unavailable.

    ``music_hints`` (genre / mood / instruments / voice) are **unvalidated**
    upstream — the top mood tag is wrong for roughly 1 in 5 tracks — so treat
    them as a weak prior and never as a label.
    """
    mod = _models()
    if mod is None:
        return None
    try:
        return mod["describe"](str(path), start=start, end=end, top=top)
    except Exception as exc:
        LOG.warning("earshot describe failed for %s: %s", path, exc)
        return None


def events_per_second(events: Sequence[dict[str, Any]], duration_s: float) -> float:
    """Anchor density, the project's primary noise metric (target 1-4 /s)."""
    if duration_s <= 0:
        return 0.0
    return len(events) / float(duration_s)
