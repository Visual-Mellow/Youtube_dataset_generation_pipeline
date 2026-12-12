"""Two cues at one instant, and names that only one sample produced.

Three behaviours are gated here, all of them failures found by looking at
`JKa05nyUmuQ/clip_003` frame by frame:

1. A machine gun firing at 17.12 s (muzzle flash visible) was proposed and then
   dropped, because a coincident synthesizer whoosh held the same anchor and
   dedupe keyed on `(anchor_id, audio_type)`.
2. Nothing in the pipeline could tell an invented name from a real one. Sampling
   the audio-only pass several times can: a hallucination rarely recurs.
3. A visibly revving car engine at 10 s was rejected because no onset was free
   within the assignment window.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from annotate.proposer import vote_cues
from annotate.snap import snap_all_v2
from annotate.verifier import _rule_consensus, _rule_merge
from core.config import load_pipeline_config


def _cue(cue_id: str, text: str, *, t: int = 17120, a_type: str = "SFX", **extra):
    c = {
        "cue_id": cue_id, "audio_type": a_type, "audio_class": text, "audio_prompt": text,
        "start_time_ms": t, "duration_ms": 300, "end_time_ms": t + 300,
        "anchor_id": "a301", "event_type": "EVENT",
    }
    c.update(extra)
    return c


# --- 1. coincidence -------------------------------------------------------

def test_two_different_sounds_on_one_anchor_both_survive():
    kept, _, rejected = _rule_merge(
        [
            _cue("c1", "electronic synthesizer whoosh"),
            _cue("c2", "rapid machine gun fire"),
        ],
        load_pipeline_config("high"),
    )
    assert len(kept) == 2, [c["audio_class"] for c in kept]
    assert rejected == []


def test_the_same_sound_named_twice_on_one_anchor_still_merges():
    """The regression this dedupe exists for: `heavy percussive beat` x3 at 2.000 s."""
    kept, _, rejected = _rule_merge(
        [
            _cue("c1", "heavy percussive beat", t=2000, a_type="MUSIC"),
            _cue("c2", "heavy percussive beat", t=2000, a_type="MUSIC"),
            _cue("c3", "a heavy percussive beat", t=2000, a_type="MUSIC"),
        ],
        load_pipeline_config("high"),
    )
    assert len(kept) == 1
    assert len(rejected) == 2


# --- 2. self-consistency --------------------------------------------------

def test_the_vote_is_on_the_anchor_not_the_wording():
    """Measured: the same sound is re-worded (sim 0.33) and re-timed by seconds
    between samples, so only the anchor the model names can be voted on."""
    runs = [
        [_cue("a", "heavy synth bass thud", anchor_id="a323")],
        [_cue("b", "deep cinematic drum hit", t=19500, anchor_id="a323")],
        [_cue("c", "distant church bell", anchor_id="a999")],
    ]
    out = vote_cues(runs)
    by_text = {c["audio_class"]: c for c in out}
    assert by_text["heavy synth bass thud"]["consensus_votes"] == 2, out
    assert by_text["deep cinematic drum hit"]["consensus_votes"] == 2
    assert by_text["distant church bell"]["consensus_votes"] == 1
    assert all(c["consensus_runs"] == 3 for c in out)


def test_two_coincident_names_on_one_anchor_both_keep_the_groups_votes():
    """Voting on place must not re-collapse the machine gun into the whoosh."""
    runs = [
        [_cue("a", "electronic synthesizer whoosh"), _cue("b", "rapid machine gun fire")],
        [_cue("c", "electronic synthesizer whoosh")],
    ]
    out = vote_cues(runs)
    assert len(out) == 3
    assert {c["audio_class"] for c in out} == {
        "electronic synthesizer whoosh", "rapid machine gun fire",
    }
    assert all(c["consensus_votes"] == 2 for c in out)


def test_an_empty_sample_is_not_counted_against_the_others():
    """One of three samples returned 0 cues on a real run; that must not make
    every surviving cue look like a 1-of-3 one-off."""
    out = vote_cues([[_cue("a", "a door slam")], [], [_cue("b", "a door slam")]])
    assert all(c["consensus_runs"] == 2 for c in out)
    assert all(c["consensus_votes"] == 2 for c in out)


def test_one_off_name_is_rejected_but_kept_with_a_reason():
    kept, actions, rejected = _rule_consensus([
        _cue("c1", "rapid machine gun fire", consensus_votes=3, consensus_runs=3),
        _cue("c2", "steady rain in a city environment", consensus_votes=1, consensus_runs=3),
    ])
    assert [c["cue_id"] for c in kept] == ["c1"]
    assert [c["cue_id"] for c in rejected] == ["c2"]
    assert rejected[0]["reject_reason"]
    assert actions[0]["actor"] == "rule:low_consensus"


def test_the_picture_counts_as_a_vote():
    """A visible muzzle flash keeps a cue only one audio sample heard."""
    kept, _, rejected = _rule_consensus([
        _cue("c1", "rapid machine gun fire", consensus_votes=1, consensus_runs=3,
             confirmed_by_av=True, visual_evidence="muzzle flash"),
    ])
    assert [c["cue_id"] for c in kept] == ["c1"]
    assert rejected == []
    assert kept[0]["consensus_effective_votes"] == 2


def test_a_single_sample_run_is_left_alone():
    """LOW, ASR seeds and A/V-only claims carry no consensus_runs."""
    kept, _, rejected = _rule_consensus([_cue("c1", "a door slam")])
    assert len(kept) == 1 and rejected == []


# --- 3. visual priority ---------------------------------------------------

def _anchors():
    return [
        {"id": "a010", "kind": "audio_onset", "t_ms": 10000, "t_ms_f": 10000.0, "role": "sfx",
         "stem": "drums", "role_confidence": 0.9, "prominence_db": 20.0, "timing_source": "earshot"},
        {"id": "v004", "kind": "cut", "t_ms": 10050, "t_ms_f": 10050.0, "role": "visual",
         "stem": "visual", "role_confidence": 1.0, "timing_source": "visual"},
    ]


def test_a_sound_the_picture_shows_is_timed_from_the_visual_anchor():
    cfg = load_pipeline_config("high")
    cues = [
        _cue("loud", "heavy metal impact", t=10000, anchor_id=None),
        _cue("car", "car engine revving", t=10060, anchor_id=None,
             visual_evidence="black muscle car driving past camera"),
    ]
    out, _ = snap_all_v2(cues, _anchors(), cfg, 30000)
    car = next(c for c in out if c["cue_id"] == "car")
    assert car["audibility"] == "visual_support", car
    assert car["anchor_id"] == "v004"
    assert car["assigned_by"] == "visual_anchor"
    assert car["timing_source"] == "visual"


def test_a_sound_nothing_shows_is_still_rejected():
    """The helicopter hole stays shut: no visual_evidence, no rescue."""
    cfg = load_pipeline_config("high")
    cues = [
        _cue("loud", "heavy metal impact", t=10000, anchor_id=None),
        _cue("heli", "helicopter rotor wash", t=10060, anchor_id=None),
    ]
    out, _ = snap_all_v2(cues, _anchors(), cfg, 30000)
    heli = next(c for c in out if c["cue_id"] == "heli")
    assert heli["audibility"] == "not_audible"
    assert heli.get("snap_rejected") is True
