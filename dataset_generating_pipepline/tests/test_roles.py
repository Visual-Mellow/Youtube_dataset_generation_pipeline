"""Role assignment, role-scoped clustering and the density cap (anchors v3).

The point of roles is that two sounds at the same instant in different roles must
BOTH survive — that is the beat-sync case v2 merged away — while duplicates of one
sound in the same role must not.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perception.anchors import _cap_density_per_role, _cluster_within_role
from perception.roles import assign_role, compatible


def _a(t_ms: float, role: str, *, contrast: float = 10.0, prom: float = 10.0, stem: str = "mixture"):
    return {
        "t_ms_f": t_ms, "t_ms": int(t_ms), "role": role, "stem": stem,
        "contrast_db": contrast, "prominence_db": prom, "role_confidence": 0.9,
    }


# --- clustering -----------------------------------------------------------

def test_same_role_duplicates_merge_keeping_the_stronger():
    out = _cluster_within_role([
        _a(1000, "sfx", contrast=5.0, stem="mixture"),
        _a(1010, "sfx", contrast=20.0, stem="effects"),
    ], cluster_ms=30)
    assert len(out) == 1
    assert out[0]["contrast_db"] == 20.0, "must keep the stronger detection"


def test_different_roles_at_the_same_instant_both_survive():
    """An SFX hit landing on a kick drum is two sounds, not one."""
    out = _cluster_within_role([
        _a(1000, "sfx"),
        _a(1005, "music_percussive"),
    ], cluster_ms=30)
    assert len(out) == 2, "v2 merged these; v3 must not"
    roles = {a["role"] for a in out}
    assert roles == {"sfx", "music_percussive"}
    for a in out:
        assert a.get("coincident_with"), "coincident anchors must be cross-linked"


def test_far_apart_same_role_both_survive():
    out = _cluster_within_role([_a(1000, "sfx"), _a(5000, "sfx")], cluster_ms=30)
    assert len(out) == 2


# --- density cap ----------------------------------------------------------

def test_cap_keeps_the_strongest_and_exempts_visual():
    audible = [_a(i * 100, "sfx", prom=float(i)) for i in range(60)]
    visual = [_a(i * 100 + 50, "visual", prom=0.0) for i in range(60)]
    out = _cap_density_per_role(audible + visual, max_per_s=4.0, duration_ms=10_000)
    sfx = [a for a in out if a["role"] == "sfx"]
    vis = [a for a in out if a["role"] == "visual"]
    assert len(sfx) == 40, "4/s over 10 s"
    assert min(a["prominence_db"] for a in sfx) == 20.0, "must drop the weakest"
    # Cuts live in the visual role and build_windows needs them, so never capped.
    assert len(vis) == 60


# --- role assignment ------------------------------------------------------

def test_speech_span_beats_the_stem():
    """Separation leaks, so an event inside an ASR word span is speech regardless."""
    role, conf = assign_role({"t": 1.0, "shape": "hit"}, "effects", speech_spans=[(900.0, 1200.0)])
    assert role == "speech" and conf > 0.9


def test_drums_stem_is_percussive_not_sfx():
    assert assign_role({"t": 1.0, "shape": "hit"}, "drums")[0] == "music_percussive"


def test_drums_hit_off_the_beat_grid_is_a_guess():
    """htdemucs files impact SFX into drums too, so off-grid is ambiguous."""
    on = assign_role({"t": 1.0, "shape": "hit"}, "drums", beat_times_ms=[1000.0])
    off = assign_role({"t": 1.0, "shape": "hit"}, "drums", beat_times_ms=[2500.0])
    assert on[1] > 0.6 and off[1] < 0.6
    assert compatible("SFX", {"role": "music_percussive", "role_confidence": off[1]})


def test_long_swell_is_a_bed():
    role, _ = assign_role({"t": 1.0, "shape": "swell", "length_ms": 1500}, "effects")
    assert role == "ambience_texture"


def test_mixture_only_role_is_low_confidence():
    """On a mixture, sfx vs percussion is genuinely ambiguous — say so."""
    _, conf = assign_role(
        {"t": 1.0, "shape": "hit", "band": "low", "centroid_hz": 120},
        "mixture", beat_times_ms=[1000.0],
    )
    assert conf <= 0.6


# --- compatibility --------------------------------------------------------

def test_sfx_cue_cannot_snap_to_speech():
    assert not compatible("SFX", {"role": "speech", "role_confidence": 0.95})
    assert compatible("DIALOGUE", {"role": "speech", "role_confidence": 0.95})


def test_low_confidence_role_is_permissive():
    """Refusing an ambiguous mixture anchor would lose the cue entirely."""
    assert compatible("MUSIC", {"role": "sfx", "role_confidence": 0.5})
    assert not compatible("MUSIC", {"role": "sfx", "role_confidence": 0.9})


def test_permissiveness_never_crosses_the_speech_boundary():
    """A low-confidence drum hit is still not a syllable, and vice versa."""
    assert not compatible("DIALOGUE", {"role": "music_percussive", "role_confidence": 0.55})
    assert not compatible("SFX", {"role": "speech", "role_confidence": 0.3})
    assert compatible("SFX", {"role": "music_percussive", "role_confidence": 0.55})


def test_pre_v3_anchor_without_a_role_is_allowed():
    assert compatible("SFX", {"kind": "audio_onset"})
