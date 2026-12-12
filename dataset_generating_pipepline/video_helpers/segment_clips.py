"""Scene-aware clip segmentation.

Replaces fixed-duration slicing with PySceneDetect scene grouping: detect scenes,
then hand their boundaries to ``core.windowing.plan_scene_windows``, which is the
one implementation of "cut this timeline near a target, on a boundary when one is
close, never past max, no stub tail". The HIGH proposer's windows come from the
same function, so clips and windows cannot drift apart.

``mode="fixed"`` keeps the original contiguous fixed-duration behaviour.
"""
from __future__ import annotations

import logging
from typing import Any

from core.schemas import SegmentationConfig
from core.windowing import plan_scene_windows
from perception.scenes import detect_scenes_pyscenedetect

LOG = logging.getLogger("visualmellow.segment")


def plan_clip_intervals(
    source_path,
    duration_ms: int,
    seg: SegmentationConfig,
) -> list[dict[str, Any]]:
    """Return clip interval dicts ready for ffmpeg extraction.

    Each dict has: ``source_start_ms``, ``source_end_ms``, ``duration_ms``,
    ``scene_boundaries_ms`` (cut points inside the clip, relative to source).
    """
    if seg.mode == "fixed":
        return _fixed_intervals(duration_ms, int(round(seg.target_clip_s * 1000)))
    return _scene_grouped_intervals(source_path, duration_ms, seg)


def _fixed_intervals(duration_ms: int, clip_ms: int) -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    start = 0
    while start < duration_ms:
        end = min(start + clip_ms, duration_ms)
        clips.append({
            "source_start_ms": start,
            "source_end_ms": end,
            "duration_ms": end - start,
            "scene_boundaries_ms": [],
        })
        start = end
    return clips


def _scene_grouped_intervals(
    source_path,
    duration_ms: int,
    seg: SegmentationConfig,
) -> list[dict[str, Any]]:
    scenes = detect_scenes_pyscenedetect(
        source_path,
        threshold=seg.scene_threshold,
        min_scene_len=seg.min_scene_len_frames,
    )
    boundaries = sorted({
        int(round(s * 1000)) for s, _ in scenes if 0 < s * 1000 < duration_ms
    })

    target_ms = int(round(seg.target_clip_s * 1000))
    windows = plan_scene_windows(
        duration_ms,
        boundaries,
        target_ms=target_ms,
        max_ms=int(round(seg.max_clip_s * 1000)),
        min_tail_ms=int(round(seg.min_tail_s * 1000)),
        context_ms=0,  # clips are self-contained; only the proposer wants a lead-in
        # Clips should land on a real scene change whenever one sits anywhere in
        # the legal span, not only within the proposer's tight tolerance.
        snap_tol_ms=target_ms,
    )

    clips: list[dict[str, Any]] = []
    for w in windows:
        clips.append({
            "source_start_ms": w.start_ms,
            "source_end_ms": w.end_ms,
            "duration_ms": w.end_ms - w.start_ms,
            # Interior cut points, on the source clock (as before).
            "scene_boundaries_ms": [b for b in boundaries if w.start_ms < b < w.end_ms],
        })

    LOG.info(
        "Scene segmentation: %d scenes → %d clips (target=%.0fs max=%.0fs)",
        len(scenes), len(clips), seg.target_clip_s, seg.max_clip_s,
    )
    return clips
