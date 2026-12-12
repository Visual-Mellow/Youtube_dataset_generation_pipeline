"""Anchor roles: what kind of sound an anchor is a candidate for.

Roles exist so that three things stop going wrong:

1. **Prompts.** The SFX naming prompt should list SFX candidates, not 300 speech
   syllables. Filtering by role takes the shown density from ~14/s to ~2.5/s, so
   the 40-anchor cap stops truncating dense windows.
2. **Snapping.** A gunshot cue must not land on a dialogue-stem onset. Role
   compatibility is a hard constraint, not a 0.10 cost penalty.
3. **Coincident sounds.** An SFX hit landing on a kick drum is two sounds. Because
   clustering is scoped *within* a role, both survive as separate anchors linked by
   ``cluster_id`` — where v2 merged everything within 40 ms into one.

A role is a hypothesis with a confidence, not a fact. On a mixture-only clip
``sfx`` vs ``music_percussive`` is genuinely ambiguous, so ``role_confidence`` goes
to ~0.5 and :func:`compatible` treats low-confidence roles as acceptable for both.
"""
from __future__ import annotations

from typing import Any, Sequence

#: Every role an anchor can carry.
ROLES = (
    "sfx",
    "speech",
    "music_percussive",
    "music_tonal",
    "ambience_texture",
    "music_gesture",
    "visual",
)

#: Which roles may carry a cue of each ``audio_type``.
ROLE_COMPATIBILITY: dict[str, set[str]] = {
    "SFX": {"sfx", "ambience_texture", "music_percussive"},
    "AMBIENCE": {"ambience_texture", "sfx"},
    "MUSIC": {"music_percussive", "music_tonal", "music_gesture"},
    "MOVIE_BGM": {"music_tonal", "music_percussive", "music_gesture"},
    "DIALOGUE": {"speech"},
    "NARRATOR": {"speech"},
}

#: Demucs stem -> role. ``residual`` is mixture minus the four stems, which is
#: where real SFX end up once drums are no longer being subtracted away.
STEM_ROLE: dict[str, str] = {
    "vocals": "speech",
    "dialogue": "speech",
    "drums": "music_percussive",
    "bass": "music_tonal",
    "other": "music_tonal",
    "music": "music_tonal",
    "effects": "sfx",
    "residual": "sfx",
    "mixture": "sfx",
}

#: A swell this long is a bed coming up, not a one-shot.
SWELL_BED_MS = 800.0

#: Below this, a role is a guess and snapping should not treat it as exclusive.
LOW_CONFIDENCE = 0.6


def compatible(audio_type: str, anchor: dict[str, Any]) -> bool:
    """May a cue of ``audio_type`` snap onto ``anchor``?

    A role below :data:`LOW_CONFIDENCE` is permissive: on a mixture we cannot tell
    a snare from a door slam, and refusing the match would lose the cue entirely.
    """
    role = str(anchor.get("role") or "")
    if not role:
        return True  # pre-v3 anchor: let the caller's kind/stem rules decide
    allowed = ROLE_COMPATIBILITY.get(str(audio_type).upper())
    if not allowed:
        return False
    if role in allowed:
        return True
    if float(anchor.get("role_confidence") or 1.0) >= LOW_CONFIDENCE:
        return False
    # Low confidence is permissive, but never across the speech boundary. ASR word
    # spans are the one role signal that is not a guess, so a DIALOGUE cue must not
    # land on a drum hit (it did, once, when drums-stem hits became low-confidence)
    # and an SFX must not land on a syllable.
    return (str(audio_type).upper() in ("DIALOGUE", "NARRATOR")) == (role == "speech")


def assign_role(
    event: dict[str, Any],
    stem: str,
    *,
    speech_spans: Sequence[tuple[float, float]] = (),
    beat_times_ms: Sequence[float] = (),
    beat_tol_ms: float = 60.0,
) -> tuple[str, float]:
    """Return ``(role, confidence)`` for one detected event.

    ``speech_spans`` are ASR word spans in ms; an event inside one is speech
    whatever stem it came from, because separation leaks.
    """
    t_ms = float(event.get("t_ms_f") or (float(event.get("t") or 0.0) * 1000.0))
    shape = str(event.get("shape") or "hit")
    length_ms = float(event.get("length_ms") or 0.0)

    # 1. Speech wins outright: a syllable is never an SFX candidate.
    if any(s - 60 <= t_ms <= e + 60 for s, e in speech_spans):
        return "speech", 0.95
    if stem in ("vocals", "dialogue"):
        return "speech", 0.85

    # 2. A separated stem names the role directly — except drums, which is where
    # htdemucs files impact SFX as well as kicks and snares (measured: a gunshot
    # scores higher on the drums stem, +0.90, than on the mixture, +0.77). On the
    # beat grid it is percussion; off it, the role is a guess, so say so.
    if stem in STEM_ROLE and stem != "mixture":
        role = STEM_ROLE[stem]
        if shape == "swell" and length_ms >= SWELL_BED_MS and role == "sfx":
            return "ambience_texture", 0.75
        if stem == "drums" and not any(abs(t_ms - b) <= beat_tol_ms for b in beat_times_ms):
            return role, 0.55
        return role, 0.9

    # 3. Mixture only: sfx vs percussion is genuinely ambiguous, so say so.
    if shape == "swell":
        return ("ambience_texture" if length_ms >= SWELL_BED_MS else "sfx"), 0.6
    on_beat = any(abs(t_ms - b) <= beat_tol_ms for b in beat_times_ms)
    low_and_dull = (
        str(event.get("band")) == "low"
        and float(event.get("centroid_hz") or 1e9) < 300.0
    )
    if on_beat and low_and_dull:
        return "music_percussive", 0.5
    return "sfx", 0.5 if on_beat else 0.75


def v2_kind(role: str, shape: str) -> str:
    """The ``kind`` an older reader expects for this role/shape.

    v3 anchors keep every v2 field so `annotate/snap.py`, `eval/run_eval.py`,
    `tools/*` and existing artifacts keep working untouched. ``audio_swell`` is
    the one genuinely new kind — v2 had no way to represent a slow-attack sound.
    """
    if role == "speech":
        return "speech_start"
    if shape == "swell":
        return "audio_swell"
    return "audio_onset"
