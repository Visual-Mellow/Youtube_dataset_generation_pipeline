"""Windowing: no LLM, no audio — pure interval arithmetic."""
from __future__ import annotations

from core.windowing import plan_scene_windows


def _cores(duration, boundaries=(), **kw):
    kw.setdefault("target_ms", 30_000)
    kw.setdefault("max_ms", 40_000)
    return [(w.start_ms, w.end_ms) for w in plan_scene_windows(duration, boundaries, **kw)]


def test_spec_examples():
    assert _cores(30_000) == [(0, 30_000)]                       # 30 s → one window
    assert _cores(47_000) == [(0, 30_000), (30_000, 47_000)]     # tail is long enough
    assert _cores(36_000) == [(0, 36_000)]                       # short tail swallowed
    assert _cores(41_000) == [(0, 30_000), (30_000, 41_000)]     # 41 > max, so two


def test_context_is_preceding_and_not_core():
    ws = plan_scene_windows(47_000, [], target_ms=30_000, max_ms=40_000)
    assert ws[0].context_start_ms == 0
    assert ws[1].context_start_ms == 25_000 < ws[1].start_ms
    # Cores tile exactly: no overlap for one sound to be annotated twice in.
    assert [w.end_ms for w in ws[:-1]] == [w.start_ms for w in ws[1:]]
    assert ws[-1].end_ms == 47_000


def test_snaps_to_a_nearby_boundary_only():
    near, far = 14_200, 9_000
    assert _cores(30_000, [near], target_ms=15_000, max_ms=20_000, min_tail_ms=8_000)[0] == (0, near)
    # Outside snap_tol_ms the boundary is ignored rather than deforming the window.
    assert _cores(30_000, [far], target_ms=15_000, max_ms=20_000, min_tail_ms=8_000)[0] == (0, 15_000)


def test_never_exceeds_max_and_always_covers():
    for duration in (1, 500, 7_000, 30_001, 55_000, 121_000):
        ws = plan_scene_windows(duration, [12_000, 41_500, 90_000], target_ms=15_000, max_ms=20_000)
        assert ws[0].start_ms == 0 and ws[-1].end_ms == duration
        assert all(0 < w.end_ms - w.start_ms <= 20_000 for w in ws)
        assert [w.end_ms for w in ws[:-1]] == [w.start_ms for w in ws[1:]]
    assert plan_scene_windows(0, [], target_ms=15_000, max_ms=20_000) == []


def test_bed_stitch_replaces_a_second_fragment():
    from annotate.proposer import stitch_beds

    first = [{"cue_id": "a", "audio_type": "AMBIENCE", "event_type": "CONTINUOUS",
              "audio_class": "steady rain on pavement", "start_time_ms": 0, "duration_ms": 15_000}]
    second = [{"cue_id": "b", "audio_type": "AMBIENCE", "event_type": "CONTINUOUS",
               "audio_class": "steady rain on pavement", "start_time_ms": 15_000, "end_time_ms": 30_000},
              {"cue_id": "c", "audio_type": "SFX", "event_type": "INSTANT",
               "audio_class": "a car door slams", "start_time_ms": 16_000, "duration_ms": 300}]
    kept = stitch_beds(first, second)
    assert [c["cue_id"] for c in kept] == ["c"]          # the bed fragment is gone
    assert first[0]["end_time_ms"] == 30_000             # it extended the original
    assert first[0]["duration_ms"] == 30_000


def test_high_proposer_wires_windows_to_media_and_prompt(monkeypatch):
    """The HIGH path end to end with a fake Gemini: no network, no ffmpeg.

    Catches the wiring the pure-interval tests cannot: the prompt's format keys,
    the media offsets (context lead-in included) and the outside_core drop.
    """
    import perception.audio_io as audio_io
    from core.config import load_pipeline_config
    from annotate import proposer

    spans: list[tuple[int, int]] = []
    monkeypatch.setattr(audio_io, "extract_audio_bytes",
                        lambda p, *, start_ms, duration_ms, sample_rate: spans.append((start_ms, duration_ms)) or b"wav")
    monkeypatch.setattr(audio_io, "extract_video_bytes",
                        lambda p, *, start_ms, duration_ms: spans.append((start_ms, duration_ms)) or b"mp4")

    cfg = load_pipeline_config(level="high")
    anchors = [
        {"id": f"a{i:03d}", "kind": "audio_onset", "t_ms": t, "role": "sfx", "role_confidence": 0.9}
        for i, t in enumerate(range(500, 30_000, 1_000))
    ]
    prompts: list[str] = []

    def fake_llm(stage, model, prompt, **kw):
        prompts.append(prompt)
        # One in-core cue plus one in the context lead-in, which must be dropped.
        core_start = int(prompt.split("This window on the ORIGINAL timeline: [")[1].split(",")[0]) \
            if "This window on the ORIGINAL timeline: [" in prompt else \
            int(prompt.split("Window: [")[1].split(",")[0])
        return {"cues": [
            {"cue_id": "cue_001", "audio_type": "SFX", "event_type": "INSTANT",
             "audio_class": "a door slams", "start_time_ms": core_start + 1_000, "duration_ms": 200},
            {"cue_id": "cue_002", "audio_type": "SFX", "event_type": "INSTANT",
             "audio_class": "a ghost from the lead-in", "start_time_ms": core_start - 3_000,
             "duration_ms": 200},
        ]}

    cues = proposer.propose_cues(
        clip_path="clip.mp4", clip_bytes=b"mp4", duration_ms=30_000,
        explanation={}, anchors_doc={"anchors": anchors}, cfg=cfg, llm_call=fake_llm,
    )

    windows = proposer.build_windows(30_000, cfg, anchors)
    assert len(windows) >= 2, "a 30 s clip must still be split for HIGH"
    # `audio_only_votes` samples of the audio-only pass, then one A/V pass, per window.
    per_window = int(cfg.flags.audio_only_votes) + 1
    assert len(prompts) == per_window * len(windows), "audio-only samples + A/V pass per window"
    # Media spans start at the context lead-in, not at the core.
    assert spans[:per_window] == [
        (windows[0].context_start_ms, windows[0].end_ms - windows[0].context_start_ms)
    ] * per_window
    assert spans[per_window] == (windows[1].context_start_ms, windows[1].end_ms - windows[1].context_start_ms)
    assert windows[1].context_start_ms < windows[1].start_ms
    # Every surviving cue is inside some window core, and the lead-in ghosts are gone.
    assert cues and all("ghost" not in c["audio_class"] for c in cues)
    assert len({c["cue_id"] for c in cues}) == len(cues), "cue ids are namespaced per window"
