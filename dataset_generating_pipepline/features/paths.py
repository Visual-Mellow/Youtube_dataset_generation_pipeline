"""Canonical on-disk layout for one clip's extracted artifacts."""
from __future__ import annotations

from pathlib import Path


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
        "perception": base / "perception",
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
