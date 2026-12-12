"""Train/val/test split assignment and aggregate dataset_metadata.json."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from core.constants import PIPELINE_VERSION, SCHEMA_VERSION
from utils.io import atomic_json, load_json, utc_now


def assign_split(video_id: str) -> str:
    """Assign a source video deterministically to a dataset split (80/10/10)."""
    x = int(hashlib.sha256(video_id.encode()).hexdigest()[:8], 16) % 100
    return "train" if x < 80 else "validation" if x < 90 else "test"


def update_splits_and_metadata(
    output_dir: Path,
    input_dir: Path,
    current_video_id: str,
    video_model: str,
    gemini_model: str,
    clip_duration_ms: int,
    *,
    processing_level: str = "low",
) -> None:
    """Rebuild source-level split lists and aggregate dataset metadata."""
    ids: set[str] = set()
    dataset = output_dir / "dataset.jsonl"
    if dataset.exists():
        for line in dataset.read_text(encoding="utf-8").splitlines():
            try:
                ids.add(str(json.loads(line)["video_id"]))
            except Exception:
                continue
    ids.add(current_video_id)
    rows = (
        [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
        if dataset.exists()
        else []
    )
    total_source_clips = 0
    for source_dir in (p for p in input_dir.iterdir() if p.is_dir()):
        try:
            source_metadata = load_json(source_dir / "video_metadata.json")
            total_source_clips += len(source_metadata.get("clips", []))
            ids.add(str(source_metadata.get("video_id") or source_dir.name))
        except Exception:
            continue
    total_source_clips = max(
        total_source_clips,
        len({(r.get("video_id"), r.get("clip_id")) for r in rows}),
    )
    splits = {
        name: sorted(v for v in ids if assign_split(v) == name)
        for name in ("train", "validation", "test")
    }
    atomic_json(output_dir / "splits.json", splits)
    atomic_json(
        output_dir / "dataset_metadata.json",
        {
            "dataset_version": SCHEMA_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "created_at": utc_now(),
            "clip_duration_ms": clip_duration_ms,
            "overlap_ms": 0,
            "video_model": video_model,
            "gemini_model": gemini_model,
            "gemini_received_audio": True,
            "annotation_type": "pseudo_ground_truth",
            "annotation_source": "gemini+dsp",
            "processing_level_last": processing_level,
            "number_of_source_videos": len(ids),
            "number_of_clips": total_source_clips,
            "number_of_completed_records": len(rows),
            "split_policy": "stable SHA-256 bucket by source video_id (80/10/10)",
        },
    )
