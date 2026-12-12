"""Canonical on-disk layout for one clip's extracted artifacts."""
from __future__ import annotations

from pathlib import Path


def resolve_perception_dir(base: Path, processing_level: str = "high") -> Path:
    """The per-level perception dir, falling back to the shared legacy one.

    Reading code needs this because artifacts written before the per-level split
    still live at ``<clip>/perception/``.
    """
    per_level = base / "perception" / processing_level
    if (per_level / "anchors.json").is_file():
        return per_level
    legacy = base / "perception"
    if (legacy / "anchors.json").is_file():
        return legacy
    return per_level


def clip_paths(
    output_dir: Path,
    video_id: str,
    clip_id: str,
    processing_level: str = "low",
) -> dict[str, Path]:
    """Return the canonical output paths for one clip's artifacts.

    Perception is shared across levels; annotations are per-level so LOW and
    HIGH can coexist under the same clip directory.
    """
    base = output_dir / "features" / video_id / clip_id
    ann = base / "annotations" / processing_level
    return {
        "base": base,
        # Per-level, because LOW and HIGH use different separation settings and a
        # shared dir meant each run overwrote the other's anchors.json — which
        # destroys the provenance of the earlier run's cues (their anchor_ids
        # point at anchors that no longer exist at those times).
        "perception": base / "perception" / processing_level,
        "perception_legacy": base / "perception",
        "annotations": ann,
        "tokens": base / "video_tokens.pt",
        "times": base / "token_timestamps.json",
        "token_meta": base / "video_token_metadata.json",
        "explanation": ann / "gemini_explanation.json",
        "cues": ann / "cue_annotations.json",
        "rejected": ann / "rejected_cues.json",
        "verifier_log": ann / "verifier_log.jsonl",
        "record": ann / "record.json",
        # Legacy v1 paths (read-only fallback for old artifacts).
        "legacy_explanation": base / "gemini_explanation.json",
        "legacy_cues": base / "cue_annotations.json",
        "legacy_record": base / "record.json",
    }
