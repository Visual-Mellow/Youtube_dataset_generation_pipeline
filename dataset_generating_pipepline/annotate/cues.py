"""Normalize and validate Gemini cue payloads into dataset records."""
from __future__ import annotations

from typing import Any

from core.constants import (
    ALIGNMENT_RELATIONS,
    AUDIO_TYPES,
    EVENT_TYPES,
    VALID_SOURCES,
)


def validate_cues(cues: Any, duration_ms: int) -> None:
    """Reject cues with invalid fields, provenance, or clip-relative time ranges."""
    if not isinstance(cues, list):
        raise ValueError("cues must be a list")
    required = (
        "cue_id", "audio_type", "audio_class", "audio_prompt", "cue_trigger",
        "alignment_relation", "event_type", "start_time_ms", "duration_ms",
        "end_time_ms", "source", "annotation_type",
    )
    for i, cue in enumerate(cues):
        if not isinstance(cue, dict) or any(key not in cue for key in required):
            raise ValueError(f"Cue {i} lacks required dataset fields")
        start, duration, end = int(cue["start_time_ms"]), int(cue["duration_ms"]), int(cue["end_time_ms"])
        if start < 0 or duration <= 0 or end != start + duration or end > duration_ms:
            raise ValueError(f"Cue {i} has invalid time interval {start}+{duration}={end}, clip={duration_ms}")
        if cue["source"] not in VALID_SOURCES or cue["annotation_type"] != "pseudo_ground_truth":
            raise ValueError(f"Cue {i} provenance must be gemini/gemini+dsp pseudo-ground-truth")
        ann = cue.get("temporal_annotation", {})
        if ann:
            if ann.get("annotation_type") != "pseudo_ground_truth":
                raise ValueError(f"Cue {i} temporal annotation provenance is invalid")
            if ann.get("source") not in VALID_SOURCES and ann.get("source") is not None:
                raise ValueError(f"Cue {i} temporal annotation source is invalid")


def normalize_cues(response: Any, duration_ms: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize Gemini cue fields, clamp times, and attach pseudo-label provenance."""
    if isinstance(response, dict):
        raw_cues = response.get("cues") or response.get("audio_cues") or response.get("results")
    elif isinstance(response, list):
        raw_cues = response
    else:
        raise ValueError("Gemini cue result must be an object or list")
    if not isinstance(raw_cues, list):
        raise ValueError("Gemini cue response is missing a cues list")
    cues: list[dict[str, Any]] = []
    normalizations: list[dict[str, Any]] = []
    for i, raw in enumerate(raw_cues, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"Cue {i} is not an object")
        typ = str(raw.get("audio_type", "")).upper()
        if typ not in AUDIO_TYPES:
            raise ValueError(f"Cue {i} has invalid audio_type {typ!r}")
        start_raw = raw.get("start_time_ms")
        duration_raw = raw.get("duration_ms")
        end_raw = raw.get("end_time_ms")
        if start_raw is None or duration_raw is None:
            raise ValueError(f"Cue {i} is missing start_time_ms or duration_ms")
        start = int(round(float(start_raw)))
        dur = int(round(float(duration_raw)))
        start0, dur0 = start, dur
        start = min(max(0, start), max(duration_ms - 1, 0))
        dur = min(max(1, dur), duration_ms - start)
        end = start + dur
        changed = start != start0 or dur != dur0 or (end_raw is not None and int(round(float(end_raw))) != end)
        if changed:
            normalizations.append({
                "cue_index": i - 1,
                "from": {"start_time_ms": start0, "duration_ms": dur0, "end_time_ms": end_raw},
                "to": {"start_time_ms": start, "duration_ms": dur, "end_time_ms": end},
                "reason": "clamped_to_clip_or_end_recomputed",
            })
        audio_class = str(raw.get("audio_class") or "").strip()
        audio_prompt = (
            audio_class
            if str(raw.get("audio_type", "")).upper() != "MOVIE_BGM"
            else str(raw.get("audio_prompt") or audio_class).strip()
        )
        fields = {
            "audio_type": typ,
            "audio_class": audio_class,
            "audio_prompt": audio_prompt,
            "cue_trigger": str(raw.get("cue_trigger") or "").strip(),
            "alignment_relation": str(raw.get("alignment_relation") or "").upper(),
            "event_type": str(raw.get("event_type") or "").upper(),
            "visual_evidence": str(raw.get("visual_evidence") or "").strip(),
            "source_audio_context": str(raw.get("source_audio_context") or "not clearly audible").strip(),
        }
        if not fields["audio_class"] or not fields["audio_prompt"] or not fields["cue_trigger"]:
            raise ValueError(f"Cue {i} must have audio_class, audio_prompt, and cue_trigger")
        if fields["alignment_relation"] not in ALIGNMENT_RELATIONS:
            raise ValueError(f"Cue {i} has invalid alignment_relation {fields['alignment_relation']!r}")
        if fields["event_type"] not in EVENT_TYPES:
            raise ValueError(f"Cue {i} has invalid event_type {fields['event_type']!r}")
        cue_id = str(raw.get("cue_id") or f"cue_{i:03d}")
        if any(c["cue_id"] == cue_id for c in cues):
            cue_id = f"{cue_id}_{i:03d}"
        src = str(raw.get("source") or "gemini")
        if src not in VALID_SOURCES:
            src = "gemini"
        cues.append({
            "cue_id": cue_id,
            **fields,
            "start_time_ms": start,
            "duration_ms": dur,
            "end_time_ms": end,
            "temporal_annotation": {
                "start_time_ms": start,
                "duration_ms": dur,
                "end_time_ms": end,
                "source": src,
                "annotation_type": "pseudo_ground_truth",
            },
            "source": src,
            "annotation_type": "pseudo_ground_truth",
        })
    validate_cues(cues, duration_ms)
    return cues, normalizations
