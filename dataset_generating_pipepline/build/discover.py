"""Discover clips under Dataset/raw_videos for the builder loop."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from build.ledger import read_clip_table

LOG = logging.getLogger("visualmellow.dataset")


def discover(
    input_dir: Path,
    video_filter: str | None,
    clip_filter: str | None,
) -> list[tuple[Path, dict[str, Any], Path, dict[str, Any]]]:
    """Find valid clips under the input directory and apply optional ID filters."""
    found = []
    for video_dir in sorted(p for p in input_dir.iterdir() if p.is_dir()):
        if video_filter and video_dir.name != video_filter:
            continue
        try:
            metadata, status = read_clip_table(video_dir)
        except Exception as exc:
            LOG.exception("Skipping invalid video directory %s: %s", video_dir, exc)
            continue
        clips = metadata.get("clips")
        if not isinstance(clips, list):
            raise ValueError(f"Invalid clips array in {video_dir / 'video_metadata.json'}")
        status_path = video_dir / "processing_status.json"
        for clip in clips:
            if clip_filter and str(clip.get("clip_id")) != clip_filter:
                continue
            found.append((video_dir, clip, status_path, status))
    return found
