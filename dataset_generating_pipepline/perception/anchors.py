"""Merge Layer-0 detectors into one sorted ``anchors.json`` timeline.

v1: classic onsets + scenes + speech (schema 2.0.0).
v2: onsets_v2 + SED + video_cues_v2 fusion (schema 2.1.0, additive fields).

Caching: artifacts live under ``features/<vid>/<clip>/perception/`` and are
keyed by ``clip_sha256`` + ``separation_used`` (+ v2 knobs) so changing the
clip or toggling Demucs / SED / onsets_v2 invalidates the cache.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.schemas import PipelineConfig, PerceptionConfig, SnapConfig

LOG = logging.getLogger("visualmellow.perception.anchors")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, data: Any) -> None:
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def build_anchors(
    clip_path: Path | str,
    cfg: PipelineConfig,
    *,
    out_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run the full Layer-0 stack and return (optionally cache) the anchor doc."""
    clip_path = Path(clip_path)
    perc: PerceptionConfig = cfg.perception
    use_separation = bool(cfg.flags.separation)
    anchor_version = int(getattr(cfg, "anchor_version", None) or perc.anchor_version or 1)
    sed_backend = perc.sed.backend if perc.sed.enabled else "off"

    clip_sha = _hash_file(clip_path)
    if out_dir is not None and not force:
        cached = _try_load_cache(
            out_dir, clip_sha, use_separation,
            anchor_version=anchor_version,
            onsets_v2=bool(perc.onsets_v2.enabled and anchor_version == 2),
            sed_backend=sed_backend if anchor_version >= 2 else "off",
            fingerprint=_config_fingerprint(cfg) if anchor_version >= 3 else None,
        )
        if cached is not None:
            LOG.info("Reusing cached anchors (%d entries) for %s", len(cached.get("anchors") or []), clip_path.name)
            return cached

    if anchor_version >= 3:
        return _build_anchors_v3(clip_path, cfg, out_dir=out_dir, clip_sha=clip_sha, force=force)
    if anchor_version == 2 and perc.onsets_v2.enabled:
        return _build_anchors_v2(clip_path, cfg, out_dir=out_dir, clip_sha=clip_sha, force=force)
    return _build_anchors_v1(clip_path, cfg, out_dir=out_dir, clip_sha=clip_sha)


def load_or_build_anchors(
    clip_path: Path | str,
    cfg: PipelineConfig,
    out_dir: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper that always caches under ``out_dir``."""
    return build_anchors(clip_path, cfg, out_dir=out_dir, force=force)


def _build_anchors_v1(
    clip_path: Path,
    cfg: PipelineConfig,
    *,
    out_dir: Path | None,
    clip_sha: str,
) -> dict[str, Any]:
    from perception.audio_io import decode_mono
    from perception.onsets import detect_onsets
    from perception.beats import detect_beats, flag_on_beat
    from perception.tagger import tag_audio, tags_near
    from perception.scenes import extract_visual_anchors, visual_anchors_as_dicts
    from perception.speech import transcribe_words, speech_anchors
    from perception.separation import separate_stems, save_stems

    perc = cfg.perception
    snap = cfg.snap
    use_separation = bool(cfg.flags.separation)

    t0 = time.perf_counter()
    audio = decode_mono(clip_path, sample_rate=perc.sample_rate)
    duration_ms = int(round(len(audio) / perc.sample_rate * 1000))

    stems = None
    separation_used = False
    if use_separation:
        stems = separate_stems(audio, sample_rate=perc.sample_rate)
        separation_used = stems is not None
        if not separation_used:
            LOG.warning("Separation requested but unavailable; using mixture + beat-grid filter")

    onset_kwargs = dict(
        hop_ms=perc.onset_hop_ms,
        delta=perc.onset_delta,
        min_gap_ms=perc.onset_min_gap_ms,
    )
    if separation_used and stems is not None:
        mixture_onsets = detect_onsets(stems["mixture"], perc.sample_rate, stem="mixture", **onset_kwargs)
        effects_onsets = detect_onsets(stems["effects"], perc.sample_rate, stem="effects", **onset_kwargs)
        dialogue_onsets = detect_onsets(stems["dialogue"], perc.sample_rate, stem="dialogue", **onset_kwargs)
        music_onsets = detect_onsets(stems["music"], perc.sample_rate, stem="music", **onset_kwargs)
        all_onsets = effects_onsets + dialogue_onsets + music_onsets
        stem_times = {o["t_ms"] for o in all_onsets}
        for o in mixture_onsets:
            if all(abs(o["t_ms"] - t) > snap.dedupe_ms for t in stem_times):
                all_onsets.append(o)
    else:
        all_onsets = detect_onsets(audio, perc.sample_rate, stem="mixture", **onset_kwargs)

    beat_info = detect_beats(audio, perc.sample_rate)
    all_onsets = flag_on_beat(all_onsets, beat_info["beats_ms"], tol_ms=50)
    tag_result = tag_audio(audio, perc.sample_rate, topk=perc.tagger_topk)
    visual = extract_visual_anchors(clip_path, fps=perc.anchor_fps)
    visual_dicts = visual_anchors_as_dicts(visual)
    cuts = [v for v in visual_dicts if v["kind"] == "cut"]
    motions = [v for v in visual_dicts if v["kind"] == "motion"]
    asr = transcribe_words(audio, perc.sample_rate, model_name=perc.whisper_model)
    speech = speech_anchors(asr)
    music_boundaries = _music_boundaries(
        stems["music"] if separation_used and stems is not None else audio,
        perc.sample_rate,
    )

    raw_events: list[dict[str, Any]] = []
    for o in all_onsets:
        raw_events.append({
            "t_ms": int(o["t_ms"]),
            "kind": "audio_onset",
            "stem": o.get("stem", "mixture"),
            "strength": float(o.get("strength") or 0.0),
            "on_music_beat": bool(o.get("on_music_beat")),
            "tagger_topk": tags_near(tag_result, int(o["t_ms"])),
        })
    for c in cuts:
        raw_events.append({
            "t_ms": int(c["t_ms"]), "kind": "cut", "stem": "visual",
            "strength": float(c.get("strength") or 0.0),
        })
    for m in motions:
        raw_events.append({
            "t_ms": int(m["t_ms"]), "kind": "motion", "stem": "visual",
            "strength": float(m.get("strength") or 0.0),
        })
    for s in speech:
        raw_events.append(s)
    for b in music_boundaries:
        raw_events.append(b)

    anchors = _dedupe_and_enrich(raw_events, cuts, motions, snap)
    for i, a in enumerate(anchors):
        a["id"] = f"a{i:03d}"

    elapsed = time.perf_counter() - t0
    doc = {
        "schema_version": "2.0.0",
        "anchor_version": 1,
        "clip_path": str(clip_path),
        "clip_sha256": clip_sha,
        "clip_duration_ms": duration_ms,
        "separation_used": separation_used,
        "sample_rate": perc.sample_rate,
        "tempo_bpm": beat_info.get("tempo_bpm"),
        "beats_ms": beat_info.get("beats_ms") or [],
        "tagger": {"available": tag_result.get("available", False), "clip_topk": tag_result.get("clip_topk") or []},
        "asr": {
            "available": asr.get("available", False),
            "language": asr.get("language"),
            "segments": asr.get("segments") or [],
            "word_count": len(asr.get("words") or []),
        },
        "counts": _counts(anchors),
        "anchors": anchors,
        "elapsed_s": round(elapsed, 3),
        "created_at": _utc_now(),
    }
    return _finalize(doc, out_dir, stems, perc.sample_rate, separation_used, elapsed)


def _build_anchors_v2(
    clip_path: Path,
    cfg: PipelineConfig,
    *,
    out_dir: Path | None,
    clip_sha: str,
    force: bool = False,
) -> dict[str, Any]:
    from perception.audio_io import decode_mono, decode_dsp
    from perception.onsets_v2 import detect_onsets_v2
    from perception.beats import detect_beats, flag_on_beat
    from perception.tagger import tag_audio, tags_near
    from perception.speech import transcribe_words, speech_anchors
    from perception.separation import separate_stems, save_stems
    from perception.timebase import build_timebase_doc
    from perception.avsync import estimate_av_offset

    perc = cfg.perception
    snap = cfg.snap
    use_separation = bool(cfg.flags.separation)
    ov2 = perc.onsets_v2

    t0 = time.perf_counter()
    timebase = build_timebase_doc(clip_path, perception_dir=out_dir, extract_pts=True)
    audio16 = decode_mono(clip_path, sample_rate=perc.sample_rate)
    audio32 = decode_dsp(clip_path, sample_rate=ov2.sr_dsp)
    duration_ms = int(round(len(audio16) / perc.sample_rate * 1000))

    stems16 = None
    stems32 = None
    separation_used = False
    if use_separation:
        stems16 = separate_stems(audio16, sample_rate=perc.sample_rate)
        separation_used = stems16 is not None
        if separation_used and stems16 is not None:
            # Resample stems to DSP rate for onset v2.
            import librosa
            stems32 = {
                k: librosa.resample(v.astype("float32"), orig_sr=perc.sample_rate, target_sr=ov2.sr_dsp)
                if k != "mixture" else librosa.resample(
                    (stems16.get("mixture") if stems16.get("mixture") is not None else audio16).astype("float32"),
                    orig_sr=perc.sample_rate, target_sr=ov2.sr_dsp,
                )
                for k, v in stems16.items()
            }
            stems32["mixture"] = librosa.resample(audio16.astype("float32"), orig_sr=perc.sample_rate, target_sr=ov2.sr_dsp)
        else:
            LOG.warning("Separation requested but unavailable; mixture-only onsets v2")

    ov2_cfg = ov2.as_dict()
    if separation_used and stems32 is not None:
        effects = detect_onsets_v2(stems32["effects"], ov2.sr_dsp, stem="effects", cfg=ov2_cfg)
        dialogue = detect_onsets_v2(stems32["dialogue"], ov2.sr_dsp, stem="dialogue", cfg=ov2_cfg)
        music = detect_onsets_v2(stems32["music"], ov2.sr_dsp, stem="music", cfg=ov2_cfg)
        mixture = detect_onsets_v2(stems32["mixture"], ov2.sr_dsp, stem="mixture", cfg=ov2_cfg)
        all_onsets = effects + dialogue + music
        stem_times = [float(o["t_ms_f"]) for o in all_onsets]
        for o in mixture:
            if all(abs(float(o["t_ms_f"]) - t) > 20 for t in stem_times):
                all_onsets.append(o)
    else:
        all_onsets = detect_onsets_v2(audio32, ov2.sr_dsp, stem="mixture", cfg=ov2_cfg)

    beat_info = detect_beats(audio16, perc.sample_rate)
    # flag_on_beat expects t_ms
    all_onsets = flag_on_beat(all_onsets, beat_info["beats_ms"], tol_ms=50)

    tag_result = tag_audio(audio16, perc.sample_rate, topk=perc.tagger_topk)
    for o in all_onsets:
        o["tagger_topk"] = tags_near(tag_result, int(o["t_ms"]))

    # SED
    sed_doc: dict[str, Any] = {"available": False, "events": [], "backend": "off"}
    if perc.sed.enabled:
        try:
            from perception.sed.infer import run_sed

            sed_audio = audio32
            if separation_used and stems32 is not None and "effects" in stems32:
                sed_audio = stems32["effects"]
            sed_doc = run_sed(
                sed_audio,
                ov2.sr_dsp,
                backend_name=perc.sed.backend,
                out_dir=out_dir,
                clip_sha=clip_sha,
                separation_used=separation_used,
                onsets=all_onsets,
                force=force,
                cfg=perc.sed.as_dict(),
            )
        except Exception as exc:
            LOG.warning("SED failed: %s", exc)

    # Speech + music boundaries
    asr = transcribe_words(audio16, perc.sample_rate, model_name=perc.whisper_model)
    speech = speech_anchors(asr)
    music_boundaries = _music_boundaries(
        stems16["music"] if separation_used and stems16 is not None else audio16,
        perc.sample_rate,
    )

    # Video cues v2
    video_doc: dict[str, Any] = {"anchors": [], "motion_times_ms": [], "motion_energy": [], "available": False}
    if perc.video_cues_v2.enabled and cfg.flags.video_cues_v2:
        try:
            from perception.video_cues import extract_video_cues_v2
            import numpy as np

            pts = None
            if out_dir is not None:
                pts_path = Path(out_dir) / "frame_pts_s.npy"
                if pts_path.is_file():
                    pts = np.load(pts_path)
            video_doc = extract_video_cues_v2(
                clip_path,
                frame_pts_s=pts,
                use_farneback=perc.video_cues_v2.use_farneback,
                use_transnet=perc.video_cues_v2.use_transnet,
                min_intensity_change=float(
                    getattr(perc.video_cues_v2, "min_intensity_change", 5.0) or 5.0
                ),
            )
        except Exception as exc:
            LOG.warning("video_cues_v2 failed (%s); falling back to scenes.py", exc)
            from perception.scenes import extract_visual_anchors, visual_anchors_as_dicts

            visual = extract_visual_anchors(clip_path, fps=perc.anchor_fps)
            video_doc = {"anchors": visual_anchors_as_dicts(visual), "available": True,
                         "motion_times_ms": [], "motion_energy": []}

    avsync = estimate_av_offset(
        [float(o.get("t_ms_f", o["t_ms"])) for o in all_onsets],
        [float(o.get("strength_norm") or o.get("strength") or 0) for o in all_onsets],
        video_doc.get("motion_times_ms") or [],
        video_doc.get("motion_energy") or [],
    )
    if cfg.apply_av_offset and avsync.get("available") and abs(float(avsync.get("av_offset_ms") or 0)) > 1:
        delta = float(avsync["av_offset_ms"])
        LOG.warning("Applying A/V offset %+0.1f ms to audio anchors", delta)
        for o in all_onsets:
            o["t_ms_f"] = float(o.get("t_ms_f", o["t_ms"])) + delta
            o["t_ms"] = int(round(o["t_ms_f"]))
            if o.get("t_end_ms_f") is not None:
                o["t_end_ms_f"] = float(o["t_end_ms_f"]) + delta

    anchors = _fuse_v2(
        onsets=all_onsets,
        sed_events=sed_doc.get("events") or [],
        speech=speech,
        music_boundaries=music_boundaries,
        video_anchors=video_doc.get("anchors") or [],
        fusion=perc.fusion,
        snap=snap,
    )
    for i, a in enumerate(anchors):
        a["id"] = f"a{i:03d}"
        if not a.get("tagger_topk"):
            a["tagger_topk"] = tags_near(tag_result, int(a["t_ms"]))

    elapsed = time.perf_counter() - t0
    snrs = [float(a["snr_db"]) for a in anchors if a.get("snr_db") is not None]
    doc = {
        "schema_version": "2.1.0",
        "anchor_version": 2,
        "clip_path": str(clip_path),
        "clip_sha256": clip_sha,
        "clip_duration_ms": duration_ms,
        "separation_used": separation_used,
        "onsets_v2": True,
        "sed_backend": sed_doc.get("backend"),
        "sample_rate": perc.sample_rate,
        "sample_rate_dsp": ov2.sr_dsp,
        "tempo_bpm": beat_info.get("tempo_bpm"),
        "beats_ms": beat_info.get("beats_ms") or [],
        "timebase": timebase,
        "av_offset_ms": avsync.get("av_offset_ms"),
        "av_offset_confidence": avsync.get("av_offset_confidence"),
        "tagger": {"available": tag_result.get("available", False), "clip_topk": tag_result.get("clip_topk") or []},
        "asr": {
            "available": asr.get("available", False),
            "language": asr.get("language"),
            "segments": asr.get("segments") or [],
            "word_count": len(asr.get("words") or []),
        },
        "sed": {
            "available": sed_doc.get("available", False),
            "backend": sed_doc.get("backend"),
            "n_events": sed_doc.get("n_events", 0),
            "native_resolution_s": sed_doc.get("native_resolution_s"),
        },
        "mean_snr_db": (sum(snrs) / len(snrs)) if snrs else None,
        "counts": _counts(anchors),
        "anchors": anchors,
        "elapsed_s": round(elapsed, 3),
        "created_at": _utc_now(),
    }
    return _finalize(doc, out_dir, stems, E.SR, separation_used, elapsed)


def _build_anchors_v3(
    clip_path: Path,
    cfg: PipelineConfig,
    *,
    out_dir: Path | None,
    clip_sha: str,
    force: bool = False,
) -> dict[str, Any]:
    """Layer-0 v3: role-scoped anchors from earshot's model-free event detector.

    Three differences from v2 that matter:

    - **One detector, gated.** ``earshot.detect_events`` at 48 kHz, filtered by an
      absolute ``prominence_db`` over the running bed, then NMS, then a per-role
      density cap. v2 emitted 360 events/30 s on this material; this emits ~3/s.
    - **Roles, clustered within.** Clustering happens inside a ``(stem, role)``
      group only, so an SFX hit on a kick drum survives as two anchors sharing a
      ``cluster_id`` instead of being merged into one.
    - **Visual anchors are kept AND attached.** v2 attached a cut to any audio
      anchor within 100 ms and dropped it as a standalone anchor; with an onset
      every 77 ms that absorbed 27 of 28 cuts, leaving ``counts["cut"] == 0`` so
      proposer windows never snapped to a scene. Here a cut is always its own
      anchor *and* recorded as ``visual_support`` on neighbours.
    """
    from perception import earshot_io as E
    from perception.roles import assign_role, v2_kind
    from perception.speech import transcribe_words, speech_anchors
    from perception.separation import separate_stems
    from perception.timebase import build_timebase_doc
    from perception.audio_io import decode_mono
    from perception.tagger import tag_audio, tags_near

    if not E.available():
        LOG.error("earshot unavailable; falling back to anchors v2. %s", E._INSTALL_HINT)
        return _build_anchors_v2(clip_path, cfg, out_dir=out_dir, clip_sha=clip_sha, force=force)

    perc = cfg.perception
    det = perc.detector
    snap = cfg.snap
    t0 = time.perf_counter()

    timebase = build_timebase_doc(clip_path, perception_dir=out_dir, extract_pts=True)
    x48 = E.load_48k(clip_path)                      # (T, 2) float32 @ 48 kHz
    mono48 = E.to_mono(x48)
    duration_ms = int(round(len(x48) / E.SR * 1000))

    # --- stems -------------------------------------------------------------
    # Keyed by stem name; "mixture" is always present so a clip without
    # separation still produces anchors.
    # Separation runs on the 48 kHz stereo signal we already decoded: Demucs is a
    # 44.1 kHz stereo model, and the old 16 kHz mono round trip emptied every
    # stem above 8 kHz. ``residual`` replaces the subtracted "effects" stem.
    streams: dict[str, Any] = {"mixture": x48}
    separation_used = False
    stems = None
    if cfg.flags.separation:
        stems = separate_stems(x48, sample_rate=E.SR)
        separation_used = stems is not None
        if separation_used and stems is not None:
            # The four real stems only. ``residual`` (mixture minus all four) is
            # written for inspection but NOT detected on: measured 30 dB below the
            # mixture and it loses to the mixture on 4 of 5 SFX spans, so every
            # event it adds to the `sfx` clock is a separation artefact.
            for name in ("drums", "bass", "other", "vocals"):
                if stems.get(name) is not None:
                    streams[name] = stems[name]
        else:
            LOG.warning("Separation requested but unavailable; mixture-only v3 anchors")

    # --- speech + beat grid (needed before roles can be assigned) ----------
    audio16 = decode_mono(clip_path, sample_rate=perc.sample_rate)
    asr = transcribe_words(audio16, perc.sample_rate, model_name=perc.whisper_model)
    speech = speech_anchors(asr)
    speech_spans = [
        (float(s.get("t_ms") or 0), float(s.get("end_ms") or s.get("t_ms") or 0))
        for s in speech
    ]

    # The beat grid comes from the music stem when there is one. Measured: a music
    # stem reports confidence "clear" (pulse_clarity 0.38) where the mixture reports
    # "weak" (0.24) or "none" — a grid read off a mixture is not a grid.
    # Prefer the combined music stem (drums+bass+other): drums alone carries the
    # pulse but a tracker does better with harmony present to place the downbeat.
    grid_input, grid_source = mono48, "mixture"
    if separation_used and stems is not None and stems.get("music") is not None:
        grid_input, grid_source = E.to_mono(stems["music"]), "stem:music"
    elif "drums" in streams:
        grid_input, grid_source = E.to_mono(streams["drums"]), "stem:drums"
    grid = E.music_grid(grid_input)
    beats_ms = [float(b) * 1000.0 for b in (grid.get("beats") or [])]
    downbeats_ms = [float(b) * 1000.0 for b in (grid.get("downbeats") or [])]

    # --- detect per stream, assign a role, gate -----------------------------
    raw: list[dict[str, Any]] = []
    per_stream: dict[str, int] = {}
    for stem, signal in streams.items():
        events = E.detect_events(
            signal,
            zthr=det.zthr,
            min_contrast_db=det.min_contrast_db,
            min_gap_s=det.min_gap_ms / 1000.0,
            min_prominence_db=det.min_prominence_db,
            nms_ms=det.nms_ms,
        )
        per_stream[stem] = len(events)
        for e in events:
            t_ms = float(e["t"]) * 1000.0
            role, conf = assign_role(
                {**e, "t_ms_f": t_ms}, stem,
                speech_spans=speech_spans, beat_times_ms=beats_ms,
            )
            raw.append(_v3_anchor(e, t_ms, stem, role, conf, beats_ms, downbeats_ms))

    # --- cluster within role (cap comes after everything is assembled) -------
    anchors = _cluster_within_role(raw, float(getattr(perc.fusion, "intra_role_cluster_ms", 30)))

    # --- speech + music boundaries as anchors -------------------------------
    for s in speech:
        item = dict(s)
        item.setdefault("t_ms_f", float(item.get("t_ms") or 0))
        item["role"] = "speech"
        item["role_confidence"] = 0.95
        item["shape"] = "speech"
        anchors.append(item)
    music_src, music_sr = (grid_input, E.SR) if grid_source == "stem:music" else (audio16, perc.sample_rate)
    for b in _music_boundaries(music_src, music_sr):
        item = dict(b)
        item["role"] = "music_tonal"
        item["role_confidence"] = 0.6
        anchors.append(item)

    # --- visual cues: keep as anchors AND attach as support -----------------
    video_doc: dict[str, Any] = {"anchors": [], "motion_times_ms": [], "motion_energy": []}
    if perc.video_cues_v2.enabled and cfg.flags.video_cues_v2:
        try:
            from perception.video_cues import extract_video_cues_v2
            import numpy as np

            pts = None
            if out_dir is not None:
                pts_path = Path(out_dir) / "frame_pts_s.npy"
                if pts_path.is_file():
                    pts = np.load(pts_path)
            video_doc = extract_video_cues_v2(
                clip_path, frame_pts_s=pts,
                use_farneback=perc.video_cues_v2.use_farneback,
                use_transnet=perc.video_cues_v2.use_transnet,
                min_intensity_change=float(perc.video_cues_v2.min_intensity_change or 5.0),
            )
        except Exception as exc:
            LOG.warning("video_cues_v2 failed: %s", exc)

    visual = [v for v in (video_doc.get("anchors") or []) if v.get("kind") != "motion"]
    anchors = _attach_visual_support(anchors, visual, float(getattr(perc.fusion, "visual_attach_ms", 100)))
    for v in visual:
        item = dict(v)
        item["role"] = "visual"
        item["role_confidence"] = 1.0
        item.setdefault("t_ms_f", float(item.get("t_ms") or 0))
        item["timing_source"] = "visual"
        anchors.append(item)

    # --- finish -------------------------------------------------------------
    # Cap now, so ASR syllables and stem onsets are both inside budget. Visual
    # anchors are exempt (see _UNCAPPED_ROLES).
    anchors = _cap_density_per_role(anchors, det.max_per_s_per_role, duration_ms)

    # Class hints from frame-level SED, after the cap so a hint cannot land on an
    # anchor that is about to be dropped.
    sed_doc = _attach_sed_v3(
        anchors, audio16, perc, out_dir=out_dir, clip_sha=clip_sha, force=force,
    )

    tag_result = tag_audio(audio16, perc.sample_rate, topk=perc.tagger_topk)
    cut_times = [int(v.get("t_ms") or 0) for v in visual if v.get("kind") == "cut"]
    motion_times = [int(v.get("t_ms") or 0) for v in visual
                    if v.get("kind") in {"motion_spike", "motion_stop"}]
    anchors.sort(key=lambda a: float(a.get("t_ms_f", a.get("t_ms") or 0)))
    for i, a in enumerate(anchors):
        a["id"] = f"a{i:03d}"
        a["score"] = _score_anchor(a, perc.fusion)
        a.setdefault("tagger_topk", tags_near(tag_result, int(a.get("t_ms") or 0)))
        a["near_cut_ms"] = _nearest_time(cut_times, int(a.get("t_ms") or 0), snap.near_cut_tol_ms)
        a["near_motion_peak_ms"] = _nearest_time(motion_times, int(a.get("t_ms") or 0), snap.near_cut_tol_ms)

    elapsed = time.perf_counter() - t0
    role_counts: dict[str, int] = {}
    for a in anchors:
        role_counts[str(a.get("role") or "?")] = role_counts.get(str(a.get("role") or "?"), 0) + 1
    doc = {
        "schema_version": "3.0.0",
        "anchor_version": 3,
        "clip_path": str(clip_path),
        "clip_sha256": clip_sha,
        "clip_duration_ms": duration_ms,
        "separation_used": separation_used,
        "detector": det.as_dict(),
        "config_fingerprint": _config_fingerprint(cfg),
        "sample_rate": perc.sample_rate,
        "sample_rate_dsp": E.SR,
        "tempo_bpm": grid.get("tempo"),
        "tempo_alt_bpm": grid.get("tempo_alt"),
        "beat_confidence": grid.get("confidence"),
        "pulse_clarity": grid.get("pulse_clarity"),
        "beat_regularity": grid.get("beat_regularity"),
        "grid_source": grid_source,
        "beats_ms": [int(round(b)) for b in beats_ms],
        "downbeats_ms": [int(round(b)) for b in downbeats_ms],
        "timebase": timebase,
        "tagger": {"available": tag_result.get("available", False),
                   "clip_topk": tag_result.get("clip_topk") or []},
        "sed_backend": sed_doc.get("backend"),
        "sed": sed_doc,
        "asr": {
            "available": asr.get("available", False),
            "language": asr.get("language"),
            "segments": asr.get("segments") or [],
            "word_count": len(asr.get("words") or []),
        },
        "events_per_stream": per_stream,
        "counts": _counts(anchors),
        "role_counts": role_counts,
        "density_per_s": round(len(anchors) / max(duration_ms / 1000.0, 1e-6), 2),
        # The number that matters for prompt noise: how dense is the SFX clock the
        # naming prompt actually sees. Total density includes visual support and
        # speech syllables, which are filtered out before the prompt is built.
        "density_per_s_by_role": {
            r: round(n / max(duration_ms / 1000.0, 1e-6), 2) for r, n in role_counts.items()
        },
        "anchors": anchors,
        "elapsed_s": round(elapsed, 3),
        "created_at": _utc_now(),
    }
    LOG.info(
        "Anchors v3: %d anchors (%.2f/s) roles=%s grid=%s(%s)",
        len(anchors), doc["density_per_s"], role_counts, grid.get("confidence"), grid_source,
    )
    return _finalize(doc, out_dir, stems, E.SR, separation_used, elapsed)


def _v3_anchor(
    e: dict[str, Any],
    t_ms: float,
    stem: str,
    role: str,
    conf: float,
    beats_ms: list[float],
    downbeats_ms: list[float],
) -> dict[str, Any]:
    """One detected event as a v3 anchor, carrying every v2 field as well.

    The v2 names are kept so `annotate/snap.py`, `eval/run_eval.py` and `tools/*`
    keep working untouched: ``snr_db`` <- ``prominence_db`` (same units, better
    estimator), ``strength``/``strength_norm`` <- ``contrast_db``, ``bands`` <-
    ``[band]``.
    """
    from perception.roles import v2_kind

    shape = str(e.get("shape") or "hit")
    length_ms = float(e.get("length_ms") or 50.0)
    prom = float(e.get("prominence_db") or 0.0)
    contrast = float(e.get("contrast_db") or 0.0)
    band = str(e.get("band") or "full")
    beat_dt = min((t_ms - b for b in beats_ms), key=abs, default=None)
    down_dt = min((t_ms - b for b in downbeats_ms), key=abs, default=None)
    return {
        # v3
        "role": role,
        "role_confidence": round(float(conf), 2),
        "shape": shape,
        "band": band,
        "prominence_db": round(prom, 2),
        "contrast_db": round(contrast, 2),
        "bed_db": e.get("bed_db"),
        "local_lufs": e.get("local_lufs"),
        "centroid_hz": e.get("centroid_hz"),
        "length_ms": round(length_ms, 1),
        "beat_dt_ms": None if beat_dt is None else round(float(beat_dt), 1),
        "downbeat_dt_ms": None if down_dt is None else round(float(down_dt), 1),
        # v2 compatibility
        "kind": v2_kind(role, shape),
        "stem": stem,
        "t_ms": int(round(t_ms)),
        "t_ms_f": round(t_ms, 1),
        "t_end_ms_f": round(t_ms + length_ms, 1),
        "end_reliable": shape == "hit" and prom >= 6.0,
        "snr_db": round(prom, 2),
        "strength": round(contrast, 2),
        "strength_norm": round(min(1.0, contrast / 60.0), 4),
        "bands": [{"low": "lf", "high": "mid", "full": "lf"}.get(band, "mid")],
        "low_confidence": prom < 3.0,
        "uncertainty_ms": 40.0 if shape == "swell" else (8.0 if prom >= 6.0 else 60.0),
        "on_music_beat": bool(beat_dt is not None and abs(beat_dt) <= 50.0),
        "timing_source": "dsp_event",
        "sources": ["earshot_events"],
    }


def _cluster_within_role(
    anchors: list[dict[str, Any]],
    cluster_ms: float,
) -> list[dict[str, Any]]:
    """Merge duplicates inside a ``(stem, role)`` group; never across groups.

    Anchors in different roles that land together are linked by ``cluster_id`` and
    ``coincident_with`` instead of merged, so a gunshot on a kick drum yields two
    anchors and can carry two cues.
    """
    # Grouped by ROLE, not (stem, role): bass and "other" are both tonal music, so
    # the same chord detected in both stems is one anchor. Different roles are never
    # merged, which is the point — an SFX hit on a kick drum stays two anchors.
    groups: dict[str, list[dict[str, Any]]] = {}
    for a in anchors:
        groups.setdefault(str(a.get("role")), []).append(a)

    kept: list[dict[str, Any]] = []
    for group in groups.values():
        group.sort(key=lambda a: float(a.get("t_ms_f") or 0))
        merged: list[dict[str, Any]] = []
        for a in group:
            if merged and abs(float(a["t_ms_f"]) - float(merged[-1]["t_ms_f"])) <= cluster_ms:
                if float(a.get("contrast_db") or 0) > float(merged[-1].get("contrast_db") or 0):
                    merged[-1] = a
                continue
            merged.append(a)
        kept.extend(merged)

    kept.sort(key=lambda a: float(a.get("t_ms_f") or 0))
    # Link coincident anchors: same instant, different role. This is what lets a
    # consumer see "a gunshot AND a kick landed here" instead of one merged event.
    for i, a in enumerate(kept):
        others = [
            b for b in kept
            if b is not a
            and b.get("role") != a.get("role")
            and abs(float(b["t_ms_f"]) - float(a["t_ms_f"])) <= cluster_ms
        ]
        a["cluster_id"] = f"c{i:03d}"
        if others:
            a["coincident_with"] = sorted({str(b.get("role")) for b in others})
    return kept


#: Roles the density cap does not apply to. ``visual`` anchors are cheap support,
#: and the ``cut`` anchors among them are structurally required: `build_windows`
#: snaps proposer windows to cuts, so dropping one changes the windowing.
_UNCAPPED_ROLES = {"visual"}


def _cap_density_per_role(
    anchors: list[dict[str, Any]],
    max_per_s: float,
    duration_ms: int,
) -> list[dict[str, Any]]:
    """Keep the strongest N per audible role so one role cannot flood the prompt."""
    if not max_per_s or duration_ms <= 0:
        return anchors
    budget = max(1, int(round(max_per_s * duration_ms / 1000.0)))
    by_role: dict[str, list[dict[str, Any]]] = {}
    for a in anchors:
        by_role.setdefault(str(a.get("role")), []).append(a)
    out: list[dict[str, Any]] = []
    for role, group in by_role.items():
        if role in _UNCAPPED_ROLES or len(group) <= budget:
            out.extend(group)
            continue
        # Strength first; ASR-derived anchors have no prominence, so fall back.
        group.sort(key=lambda a: -(
            float(a.get("prominence_db") or 0)
            or float(a.get("contrast_db") or 0)
            or float(a.get("strength") or 0)
        ))
        LOG.info("Density cap: role=%s %d -> %d anchors", role, len(group), budget)
        out.extend(group[:budget])
    return sorted(out, key=lambda a: float(a.get("t_ms_f") or 0))


def _attach_visual_support(
    anchors: list[dict[str, Any]],
    visual: list[dict[str, Any]],
    tol_ms: float,
) -> list[dict[str, Any]]:
    """Record nearby picture events on audio anchors, without consuming them."""
    for v in visual:
        vt = float(v.get("t_ms_f", v.get("t_ms") or 0))
        kind = str(v.get("kind"))
        best, best_d = None, None
        for a in anchors:
            if str(a.get("role")) == "visual":
                continue
            d = abs(float(a.get("t_ms_f") or 0) - vt)
            if d <= tol_ms and (best_d is None or d < best_d):
                best, best_d = a, d
        if best is None:
            continue
        vs = dict(best.get("visual_support") or {})
        vs[f"{kind}_dt_ms"] = int(round(float(best["t_ms_f"]) - vt))
        if kind == "intensity_change":
            vs["intensity_delta"] = v.get("delta")
            vs["intensity_direction"] = v.get("direction")
        best["visual_support"] = vs
        best["sources"] = sorted(set((best.get("sources") or []) + [kind]))
    return anchors


def _attach_sed_v3(
    anchors: list[dict[str, Any]],
    audio16,
    perc,
    *,
    out_dir: Path | None,
    clip_sha: str,
    force: bool,
) -> dict[str, Any]:
    """Run frame-level SED once and hang its classes on nearby audio anchors.

    v3 does **not** turn SED events into anchors. The event detector already owns
    the timeline, and `extract_events` over 527 AudioSet classes emits hundreds of
    overlapping spans — feeding those in as anchors is the v2 flood again. What
    snap and the prompt actually need from SED is a *class*: `snap._class_match`
    reads `anchor["sed"]` and returns a neutral 0.5 without it, so the 0.30
    class-match weight was inert on every v3 clip, and the prompt fell back to
    clip-level tagger labels.

    Each event is attached to every non-visual anchor that is inside its span
    (±``sed.gate_search_ms``) *and* whose role could carry the class. An event
    with no such anchor is counted in ``unmatched``, never created: a sound only
    SED hears still has no anchor (see README §18).
    """
    doc: dict[str, Any] = {
        "available": False, "backend": "off",
        "n_events": 0, "attached": 0, "unmatched": 0, "anchors_with_sed": 0,
    }
    if not perc.sed.enabled:
        return doc

    # Visual anchors have no spectrum to classify, and a gunshot class on a `cut`
    # would be read as evidence by the bed snapper.
    targets = [a for a in anchors if str(a.get("role") or "") != "visual"]
    if not targets:
        return doc

    try:
        from perception.sed.infer import run_sed
        from perception.roles import compatible

        sed_cfg = perc.sed.as_dict()
        result = run_sed(
            audio16,
            perc.sample_rate,
            backend_name=perc.sed.backend,
            out_dir=out_dir,
            clip_sha=clip_sha,
            separation_used=False,   # SED runs on the mixture: PANNs is trained on mixtures
            onsets=targets,          # gate SED times onto v3 anchors, not onsets_v2
            force=force,
            cfg=sed_cfg,
        )
    except Exception as exc:
        LOG.warning("SED failed (%s); anchors keep tagger_topk only", exc)
        return doc

    events = list(result.get("events") or [])
    tol = float(sed_cfg.get("gate_search_ms", 250) or 250)
    attached = 0
    unmatched = 0
    for ev in events:
        t0 = float(ev.get("t_ms_f") if ev.get("t_ms_f") is not None else (ev.get("t_ms") or 0))
        t1 = float(ev.get("t_end_ms_f") or t0)
        # Span, not nearest: a SED event is a class active over a span, and taking
        # the nearest anchor hung "Speech 0.59" on whichever one happened to be
        # closest to the span's start (measured: a bass note at 72 ms). Role too:
        # "speech is audible somewhere in this 1.6 s" is not evidence about an
        # anchor the ASR spans already judged non-speech, and such a hint reads as
        # fact in the naming prompt. `compatible` keeps the low-confidence
        # permissiveness and the hard speech boundary. An event with no
        # audio_type claims nothing about role, so it attaches on time alone.
        ev_type = str(ev.get("audio_type") or "").upper()
        hit = [a for a in targets
               if t0 - tol <= _anchor_t(a) <= t1 + tol
               and (not ev_type or compatible(ev_type, a))]
        if not hit:
            unmatched += 1
            continue
        for a in hit:
            a.setdefault("sed", []).append({
                "class": ev.get("class") or ev.get("label"),
                "prob": float(ev.get("prob") or 0.0),
                "group": ev.get("group"),
                "t_ms_f": t0,
                "t_end_ms_f": ev.get("t_end_ms_f"),
                "dt_ms": round(t0 - _anchor_t(a), 1),
            })
            attached += 1

    # Cap per anchor: one 30 s clip can light up a dozen AudioSet classes at once,
    # and the prompt line has to stay readable.
    with_sed = 0
    for a in targets:
        if a.get("sed"):
            a["sed"] = sorted(a["sed"], key=lambda x: -float(x.get("prob") or 0))[:3]
            with_sed += 1

    doc.update({
        "available": bool(result.get("available")),
        "backend": result.get("backend") or "off",
        "classes": len(result.get("classes") or []),
        "frame_hop_s": result.get("frame_hop_s"),
        "n_raw_events": result.get("n_raw_events", 0),
        "n_events": len(events),
        "attached": attached,
        "unmatched": unmatched,
        "anchors_with_sed": with_sed,
        "gate_search_ms": tol,
    })
    LOG.info(
        "SED (%s): %d events → %d (event, anchor) hints on %d/%d anchors, "
        "%d events with no compatible anchor in span ±%.0f ms",
        doc["backend"], len(events), attached, with_sed, len(targets), unmatched, tol,
    )
    if doc["backend"] == "panns_cnn14_windowed" and perc.sed.backend == "panns_cnn14_sed":
        LOG.warning(
            "SED fell back to 1 s windowed tagging: the decision-level checkpoint "
            "(~/panns_data/Cnn14_DecisionLevelMax.pth) is missing. Classes are still "
            "attached, but at 1 s resolution — not the frame-level extents the config asks for."
        )
    return doc


def _anchor_t(a: dict[str, Any]) -> float:
    """Anchor time in ms, preferring the sub-ms float."""
    v = a.get("t_ms_f")
    return float(v if v is not None else (a.get("t_ms") or 0))


def _config_fingerprint(cfg: PipelineConfig) -> str:
    """sha256 of the resolved perception config, for cache invalidation.

    Computed from the config rather than a hand-listed set of knobs, because every
    stale-cache bug in this repo has come from forgetting to add one.
    """
    perc = cfg.perception
    payload = {
        "anchor_version": int(getattr(cfg, "anchor_version", 0) or 0),
        "detector": perc.detector.as_dict(),
        "sed": perc.sed.as_dict(),
        "separation": bool(cfg.flags.separation),
        "video_cues_v2": bool(cfg.flags.video_cues_v2 and perc.video_cues_v2.enabled),
        "intra_role_cluster_ms": getattr(perc.fusion, "intra_role_cluster_ms", None),
        "visual_attach_ms": getattr(perc.fusion, "visual_attach_ms", None),
        "whisper_model": perc.whisper_model,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]


def _fuse_v2(
    *,
    onsets: list[dict[str, Any]],
    sed_events: list[dict[str, Any]],
    speech: list[dict[str, Any]],
    music_boundaries: list[dict[str, Any]],
    video_anchors: list[dict[str, Any]],
    fusion,
    snap: SnapConfig,
) -> list[dict[str, Any]]:
    """Cluster audio candidates and attach visual support."""
    audio_cands: list[dict[str, Any]] = []
    for o in onsets:
        audio_cands.append(dict(o))
    for e in sed_events:
        audio_cands.append(dict(e))
    for s in speech:
        item = dict(s)
        item.setdefault("t_ms_f", float(item.get("t_ms") or 0))
        item.setdefault("timing_source", "asr")
        audio_cands.append(item)
    for b in music_boundaries:
        item = dict(b)
        item.setdefault("t_ms_f", float(item.get("t_ms") or 0))
        audio_cands.append(item)

    cluster_ms = float(getattr(fusion, "audio_cluster_ms", 40))
    audio_cands.sort(key=lambda e: (float(e.get("t_ms_f", e.get("t_ms") or 0)), -_rank(e)))

    merged: list[dict[str, Any]] = []
    for e in audio_cands:
        t = float(e.get("t_ms_f", e.get("t_ms") or 0))
        if merged and abs(t - float(merged[-1].get("t_ms_f", merged[-1].get("t_ms") or 0))) <= cluster_ms:
            merged[-1] = _prefer_merge(merged[-1], e)
            continue
        merged.append(dict(e))

    # Attach visual support within ±visual_attach_ms; keep video-only separately.
    vis_tol = float(getattr(fusion, "visual_attach_ms", 100))
    visual_only: list[dict[str, Any]] = []
    used_visual = set()
    for vi, v in enumerate(video_anchors):
        vt = float(v.get("t_ms_f", v.get("t_ms") or 0))
        best_i = None
        best_d = None
        for i, a in enumerate(merged):
            at = float(a.get("t_ms_f", a.get("t_ms") or 0))
            d = abs(at - vt)
            if d <= vis_tol and (best_d is None or d < best_d):
                best_d, best_i = d, i
        kind = v.get("kind")
        if best_i is not None:
            a = merged[best_i]
            vs = dict(a.get("visual_support") or {})
            if kind in {"motion_stop", "motion_spike", "motion"}:
                vs["motion_stop_dt_ms" if kind == "motion_stop" else "motion_spike_dt_ms"] = int(round(
                    float(a.get("t_ms_f", a["t_ms"])) - vt
                ))
            if kind == "cut":
                vs["cut_dt_ms"] = int(round(float(a.get("t_ms_f", a["t_ms"])) - vt))
            if kind == "intensity_change":
                vs["intensity_change_dt_ms"] = int(round(float(a.get("t_ms_f", a["t_ms"])) - vt))
                vs["intensity_delta"] = v.get("delta")
                vs["intensity_direction"] = v.get("direction")
            a["visual_support"] = vs
            src = list(a.get("sources") or [])
            src.append(str(kind))
            a["sources"] = sorted(set(src))
            used_visual.add(vi)
        else:
            # Skip duplicate motion aliases for visual-only list (keep motion_spike not motion).
            if kind == "motion":
                continue
            item = dict(v)
            item["timing_source"] = "visual"
            # Intensity changes are a strong visual cue (notebook-validated); keep them
            # as first-class visual anchors for the LLM, not low-confidence fillers.
            if kind != "intensity_change":
                item["low_confidence"] = True
            visual_only.append(item)

    # Score audio merged anchors.
    for a in merged:
        a["score"] = _score_anchor(a, fusion)
        a.setdefault("t_ms", int(round(float(a.get("t_ms_f", a.get("t_ms") or 0)))))
        a.setdefault("t_ms_f", float(a["t_ms"]))
        a.setdefault("on_music_beat", False)
        a.setdefault("tagger_topk", [])
        a.setdefault("sources", _default_sources(a))

    # Near cut/motion enrich from video list.
    cut_times = [int(v.get("t_ms") or 0) for v in video_anchors if v.get("kind") == "cut"]
    motion_times = [int(v.get("t_ms") or 0) for v in video_anchors if v.get("kind") in {"motion", "motion_spike", "motion_stop"}]
    for a in merged + visual_only:
        t = int(a.get("t_ms") or 0)
        a["near_cut_ms"] = _nearest_time(cut_times, t, snap.near_cut_tol_ms)
        a["near_motion_peak_ms"] = _nearest_time(motion_times, t, snap.near_cut_tol_ms)

    all_anchors = merged + visual_only
    all_anchors.sort(key=lambda a: float(a.get("t_ms_f", a.get("t_ms") or 0)))
    return all_anchors


def _rank(e: dict[str, Any]) -> float:
    kind = e.get("kind")
    # speech > sed_event (prob>0.5) > audio_onset > music_boundary > cut > motion*
    if kind == "speech_start":
        return 50
    if kind == "sed_event" and float(e.get("prob") or 0) > 0.5:
        return 40 + float(e.get("prob") or 0)
    if kind == "audio_onset":
        return 30 + float(e.get("strength_norm") or 0)
    if kind == "sed_event":
        return 25
    if kind == "music_boundary":
        return 20
    if kind == "cut":
        return 10
    return 0


def _prefer_merge(prev: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    if _rank(new) > _rank(prev):
        combined = dict(new)
        for key in ("transcript", "end_ms", "tagger_topk", "on_music_beat", "bands", "sed",
                    "t_end_ms_f", "end_reliable", "snr_db", "rise_time_ms", "sources", "visual_support"):
            if key not in combined and key in prev:
                combined[key] = prev[key]
        # Keep SED hints even when onset wins.
        if prev.get("kind") == "sed_event" and not combined.get("sed"):
            combined["sed"] = prev.get("sed") or [{
                "class": prev.get("class"), "prob": prev.get("prob"), "group": prev.get("group"),
            }]
            src = list(combined.get("sources") or [])
            src.append("sed")
            combined["sources"] = sorted(set(src))
        return combined
    for key in ("transcript", "end_ms", "tagger_topk", "on_music_beat", "bands", "sed",
                "t_end_ms_f", "end_reliable", "snr_db", "sources", "visual_support"):
        if key not in prev and key in new:
            prev[key] = new[key]
    if new.get("kind") == "sed_event":
        prev["sed"] = new.get("sed") or [{
            "class": new.get("class"), "prob": new.get("prob"), "group": new.get("group"),
        }]
        src = list(prev.get("sources") or [])
        src.append("sed")
        prev["sources"] = sorted(set(src))
    return prev


def _score_anchor(a: dict[str, Any], fusion) -> float:
    onset_n = float(a.get("strength_norm") or 0)
    if not onset_n and a.get("strength"):
        onset_n = min(1.0, float(a["strength"]) / 10.0)
    sed_p = 0.0
    if a.get("sed"):
        sed_p = max(float(x.get("prob") or 0) for x in a["sed"])
    elif a.get("kind") == "sed_event":
        sed_p = float(a.get("prob") or 0)
    snr = float(a.get("snr_db") or 0)
    snr_n = max(0.0, min(1.0, snr / 20.0))
    vis = 1.0 if a.get("visual_support") else 0.0
    beat_pen = 0.0 if not a.get("on_music_beat") else 1.0  # small penalty term in plan
    return float(
        getattr(fusion, "w_onset", 0.35) * onset_n
        + getattr(fusion, "w_sed", 0.30) * sed_p
        + getattr(fusion, "w_snr", 0.15) * snr_n
        + getattr(fusion, "w_visual", 0.15) * vis
        + getattr(fusion, "w_beat", 0.05) * (1.0 - beat_pen)
    )


def _default_sources(a: dict[str, Any]) -> list[str]:
    src = []
    if a.get("kind") == "audio_onset":
        bands = a.get("bands") or []
        src.extend([f"superflux_{b}" for b in bands] or ["superflux"])
    if a.get("kind") == "sed_event" or a.get("sed"):
        src.append("sed")
    if a.get("kind") == "speech_start":
        src.append("asr")
    return sorted(set(src))


def _nearest_time(times: list[int], t: int, tol: int) -> int | None:
    if not times:
        return None
    best = min(times, key=lambda x: abs(x - t))
    return best if abs(best - t) <= tol else None


def _counts(anchors: list[dict[str, Any]]) -> dict[str, int]:
    keys = (
        "audio_onset", "sed_event", "cut", "motion", "motion_spike", "motion_stop",
        "flash", "intensity_change", "speech_start", "music_boundary",
    )
    out = {k: sum(1 for a in anchors if a.get("kind") == k) for k in keys}
    out["total"] = len(anchors)
    return out


def _finalize(doc, out_dir, stems, sample_rate, separation_used, elapsed):
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(out_dir / "anchors.json", doc)
        if separation_used and stems is not None:
            try:
                from perception.separation import save_stems
                save_stems(stems, out_dir / "stems", sample_rate=sample_rate)
            except Exception as exc:
                LOG.warning("Could not save stem WAVs: %s", exc)
        LOG.info("Anchors written: %d total (%.1fs) → %s", len(doc["anchors"]), elapsed, out_dir / "anchors.json")
    else:
        LOG.info("Anchors built: %d total (%.1fs)", len(doc["anchors"]), elapsed)
    return doc


def _try_load_cache(
    out_dir: Path,
    clip_sha: str,
    separation_used: bool,
    *,
    anchor_version: int = 1,
    onsets_v2: bool = False,
    sed_backend: str = "off",
    fingerprint: str | None = None,
) -> dict[str, Any] | None:
    path = Path(out_dir) / "anchors.json"
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("clip_sha256") != clip_sha:
            return None
        if bool(doc.get("separation_used")) != bool(separation_used):
            return None
        if int(doc.get("anchor_version") or (2 if str(doc.get("schema_version", "")).startswith("2.1") else 1)) != int(anchor_version):
            return None
        if fingerprint is not None:
            # v3: one hash over the whole resolved perception config, so a new knob
            # cannot be forgotten here and silently serve stale anchors.
            if doc.get("config_fingerprint") != fingerprint:
                return None
        elif anchor_version == 2:
            if bool(doc.get("onsets_v2")) != bool(onsets_v2):
                return None
            if (doc.get("sed_backend") or "off") != (sed_backend or "off"):
                return None
        if not isinstance(doc.get("anchors"), list):
            return None
        return doc
    except Exception:
        return None


def _music_boundaries(audio, sample_rate: int, hop_s: float = 0.5) -> list[dict[str, Any]]:
    """MFCC self-similarity novelty → coarse music-section boundaries."""
    import numpy as np
    import librosa

    try:
        hop = max(1, int(round(sample_rate * hop_s)))
        mf = librosa.feature.mfcc(y=audio.astype(np.float32), sr=sample_rate, n_mfcc=20, hop_length=hop)
        mf = (mf - mf.mean(1, keepdims=True)) / (mf.std(1, keepdims=True) + 1e-6)
        if mf.shape[1] < 3:
            return []
        d = np.linalg.norm(np.diff(mf, axis=1), axis=0)
        thr = float(d.mean() + 1.0 * d.std())
        out = []
        last_t = -9999.0
        for i, score in enumerate(d):
            t_s = (i + 1) * hop_s
            if score < thr:
                continue
            left = d[i - 1] if i > 0 else 0.0
            right = d[i + 1] if i + 1 < len(d) else 0.0
            if score < left or score < right:
                continue
            if t_s - last_t < 2.0:
                continue
            out.append({
                "t_ms": int(round(t_s * 1000)),
                "t_ms_f": round(t_s * 1000, 1),
                "kind": "music_boundary",
                "stem": "music",
                "strength": float(score),
            })
            last_t = t_s
        return out
    except Exception as exc:
        LOG.warning("Music-boundary detection failed: %s", exc)
        return []


def _dedupe_and_enrich(
    events: list[dict[str, Any]],
    cuts: list[dict[str, Any]],
    motions: list[dict[str, Any]],
    snap: SnapConfig,
) -> list[dict[str, Any]]:
    """v1 dedupe within ``dedupe_ms``, attach nearest cut/motion, sort by time."""
    if not events:
        return []
    events = sorted(events, key=lambda e: (int(e["t_ms"]), -float(e.get("strength") or 0.0)))
    merged: list[dict[str, Any]] = []
    for e in events:
        if merged and abs(int(e["t_ms"]) - int(merged[-1]["t_ms"])) <= snap.dedupe_ms:
            prev = merged[-1]
            prefer_new = False
            rank = {"speech_start": 3, "audio_onset": 2, "music_boundary": 2, "cut": 1, "motion": 0}
            if rank.get(e["kind"], 0) > rank.get(prev["kind"], 0):
                prefer_new = True
            elif rank.get(e["kind"], 0) == rank.get(prev["kind"], 0) and float(e.get("strength") or 0) > float(prev.get("strength") or 0):
                prefer_new = True
            if prefer_new:
                combined = dict(e)
                for key in ("transcript", "end_ms", "tagger_topk", "on_music_beat", "word_count"):
                    if key not in combined and key in prev:
                        combined[key] = prev[key]
                merged[-1] = combined
            else:
                for key in ("transcript", "end_ms", "tagger_topk", "on_music_beat"):
                    if key not in prev and key in e:
                        prev[key] = e[key]
            continue
        merged.append(dict(e))

    cut_times = [int(c["t_ms"]) for c in cuts]
    motion_times = [int(m["t_ms"]) for m in motions]
    for a in merged:
        t = int(a["t_ms"])
        a["near_cut_ms"] = _nearest_time(cut_times, t, snap.near_cut_tol_ms)
        a["near_motion_peak_ms"] = _nearest_time(motion_times, t, snap.near_cut_tol_ms)
        a.setdefault("on_music_beat", False)
        a.setdefault("tagger_topk", [])
    return sorted(merged, key=lambda a: int(a["t_ms"]))


def format_anchors_for_prompt(
    anchors: list[dict[str, Any]],
    start_ms: int,
    end_ms: int,
    *,
    limit: int = 40,
    roles: set[str] | None = None,
) -> str:
    """Human-readable anchor list for Gemini slot-filling prompts (v2 denser).

    ``roles`` restricts the list to v3 anchors carrying those roles, so the SFX
    naming prompt is not handed hundreds of speech syllables. Anchors with no
    ``role`` (pre-v3 artifacts) always pass, so old clips keep working.
    """
    sel = [a for a in anchors if start_ms <= int(a.get("t_ms") or 0) <= end_ms]
    if roles:
        sel = [a for a in sel if not a.get("role") or str(a.get("role")) in roles]
    if len(sel) > limit:
        priority = {
            "speech_start": 0, "sed_event": 1, "audio_onset": 2, "music_boundary": 3,
            "intensity_change": 4, "cut": 5, "motion_stop": 6, "motion_spike": 7,
            "motion": 8, "flash": 9,
        }
        sel = sorted(
            sel,
            key=lambda a: (
                priority.get(a.get("kind"), 9),
                -float(a.get("score") or a.get("strength") or 0),
            ),
        )[:limit]
        sel = sorted(sel, key=lambda a: int(a.get("t_ms") or 0))

    lines = []
    for a in sel:
        t_s = float(a.get("t_ms_f", a.get("t_ms") or 0)) / 1000.0
        bits = [f"{a.get('id', '?')} t={t_s:.3f}s {a.get('kind')}"]
        if a.get("role"):
            # "?" = the role is a guess (a drums-stem hit off the beat grid is as
            # likely an impact as a kick). Without it the model reads a gunshot
            # labelled role=music_percussive as a drum.
            unsure = "?" if float(a.get("role_confidence") or 1.0) < 0.6 else ""
            bits.append(f"role={a['role']}{unsure}")
        if a.get("coincident_with"):
            bits.append("with=" + "+".join(str(r) for r in a["coincident_with"]))
        if a.get("t_end_ms_f") is not None:
            bits.append(f"end≈{float(a['t_end_ms_f'])/1000.0:.2f}s")
        if a.get("snr_db") is not None:
            bits.append(f"snr={float(a['snr_db']):.0f}dB")
        if a.get("sed"):
            sed = ",".join(
                f"{x.get('class') or x.get('label')} {float(x.get('prob') or 0):.2f}"
                for x in a["sed"][:3]
            )
            bits.append(f"sed=[{sed}]")
        elif a.get("kind") == "sed_event" and a.get("class"):
            bits.append(f"sed=[{a.get('class')} {float(a.get('prob') or 0):.2f}]")
        vs = a.get("visual_support") or {}
        if vs.get("motion_stop_dt_ms") is not None:
            bits.append(f"vis=motion_stop({int(vs['motion_stop_dt_ms']):+d}ms)")
        elif vs.get("cut_dt_ms") is not None:
            bits.append(f"vis=cut({int(vs['cut_dt_ms']):+d}ms)")
        elif vs.get("intensity_change_dt_ms") is not None:
            bits.append(
                f"vis=intensity({vs.get('intensity_direction', '?')}"
                f",Δ={vs.get('intensity_delta', '?')})"
            )
        if a.get("kind") == "intensity_change":
            bits.append(
                f"Δ={a.get('delta')} ({a.get('direction')}) "
                f"{a.get('intensity_before')}→{a.get('intensity_after')}"
            )
        if a.get("stem"):
            bits.append(f"stem={a['stem']}")
        if a.get("bands"):
            bits.append("bands=" + "+".join(a["bands"]))
        if a.get("on_music_beat"):
            bits.append("on_beat")
        if a.get("transcript"):
            bits.append(f'text="{str(a["transcript"])[:80]}"')
        if a.get("score") is not None:
            bits.append(f"score={float(a['score']):.2f}")
        lines.append("  " + " ".join(bits))
    return "\n".join(lines) if lines else "  (none detected)"
