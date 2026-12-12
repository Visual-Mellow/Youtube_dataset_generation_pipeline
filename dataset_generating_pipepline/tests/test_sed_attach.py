"""SED class hints land on anchors (no model, no audio: run_sed is faked)."""
from __future__ import annotations

import numpy as np
import pytest

from core.config import load_pipeline_config
from perception.anchors import _attach_sed_v3


def _anchors():
    return [
        {"id": "a000", "kind": "audio_onset", "t_ms": 100, "t_ms_f": 100.0, "role": "sfx"},
        {"id": "a001", "kind": "audio_onset", "t_ms": 600, "t_ms_f": 600.0, "role": "music_percussive"},
        {"id": "a002", "kind": "cut", "t_ms": 620, "t_ms_f": 620.0, "role": "visual"},
        {"id": "a003", "kind": "audio_onset", "t_ms": 9000, "t_ms_f": 9000.0, "role": "sfx"},
    ]


def _fake(events):
    def run_sed(audio, sr, **kw):
        return {"available": True, "backend": "panns_cnn14_sed", "classes": ["x"],
                "frame_hop_s": 0.01, "events": events, "n_raw_events": len(events)}
    return run_sed


def _call(monkeypatch, events, anchors):
    import perception.sed.infer as infer
    monkeypatch.setattr(infer, "run_sed", _fake(events))
    perc = load_pipeline_config("high").perception
    return _attach_sed_v3(anchors, np.zeros(16000, dtype=np.float32), perc,
                          out_dir=None, clip_sha="deadbeef", force=True)


def test_event_attaches_to_every_anchor_in_its_span(monkeypatch):
    anchors = _anchors()
    doc = _call(monkeypatch, [
        {"class": "Gunshot, gunfire", "prob": 0.8, "group": "impact",
         "t_ms_f": 90.0, "t_end_ms_f": 650.0},
    ], anchors)
    by_id = {a["id"]: a for a in anchors}
    # a000 and a001 are inside the span; a003 is 8 s away.
    assert [s["class"] for s in by_id["a000"]["sed"]] == ["Gunshot, gunfire"]
    assert by_id["a001"].get("sed")
    assert not by_id["a003"].get("sed")
    # Visual anchors never get a class: a gunshot label on a `cut` would read as
    # evidence to the bed snapper.
    assert not by_id["a002"].get("sed")
    assert doc["attached"] == 2 and doc["unmatched"] == 0 and doc["anchors_with_sed"] == 2
    assert doc["backend"] == "panns_cnn14_sed"


def test_class_only_attaches_to_a_role_that_could_carry_it(monkeypatch):
    """A SED span says "speech is audible somewhere here", not "this anchor is speech"."""
    anchors = _anchors()
    doc = _call(monkeypatch, [
        # map_label("Speech") → audio_type DIALOGUE, group speech.
        {"class": "Speech", "prob": 0.6, "audio_type": "DIALOGUE", "group": "speech",
         "t_ms_f": 80.0, "t_end_ms_f": 700.0},
    ], anchors)
    # a000 is role=sfx and a001 role=music_percussive: both inside the span, neither
    # may carry DIALOGUE, so the hint is dropped rather than put on a bass note.
    assert all(not a.get("sed") for a in anchors)
    assert doc["attached"] == 0 and doc["unmatched"] == 1


def test_event_with_no_anchor_in_range_is_counted_not_created(monkeypatch):
    anchors = _anchors()
    before = len(anchors)
    doc = _call(monkeypatch, [
        {"class": "Siren", "prob": 0.9, "group": "tonal", "t_ms_f": 4000.0, "t_end_ms_f": 4500.0},
    ], anchors)
    assert len(anchors) == before, "v3 must not turn SED events into anchors"
    assert doc["unmatched"] == 1 and doc["attached"] == 0


def test_hints_per_anchor_are_capped_and_ranked(monkeypatch):
    anchors = _anchors()
    events = [
        {"class": f"c{i}", "prob": i / 10.0, "group": "impact", "t_ms_f": 95.0, "t_end_ms_f": 105.0}
        for i in range(1, 7)
    ]
    _call(monkeypatch, events, anchors)
    sed = anchors[0]["sed"]
    assert len(sed) == 3
    assert [s["class"] for s in sed] == ["c6", "c5", "c4"]  # highest prob first


def test_disabled_sed_is_a_no_op(monkeypatch):
    from dataclasses import replace
    anchors = _anchors()
    perc = load_pipeline_config("high").perception
    perc = replace(perc, sed=replace(perc.sed, enabled=False))
    doc = _attach_sed_v3(anchors, np.zeros(10, dtype=np.float32), perc,
                         out_dir=None, clip_sha="x", force=False)
    assert doc["backend"] == "off" and doc["available"] is False
    assert all(not a.get("sed") for a in anchors)


def test_snap_class_cost_wakes_up_with_a_hint():
    """The whole point: _class_match returns the neutral 0.5 without `sed`."""
    from annotate.snap import _class_match
    cue = {"audio_class": "a single rifle gunshot", "audio_type": "SFX"}
    bare = {"kind": "audio_onset"}
    hinted = {"kind": "audio_onset", "sed": [{"class": "Gunshot, gunfire", "prob": 0.8, "group": "impact"}]}
    irrelevant = {"kind": "audio_onset", "sed": [{"class": "Music", "prob": 0.9, "group": "tonal"}]}
    assert _class_match(cue, bare) == pytest.approx(0.5)
    # A correct class must beat no class — it used to score 0.4 against 0.5, so
    # wiring SED in would have made every hinted anchor more expensive to snap to.
    assert _class_match(cue, hinted) > 0.5
    # A class that says nothing about this cue is neutral, never a penalty.
    assert _class_match(cue, irrelevant) == pytest.approx(0.5)
