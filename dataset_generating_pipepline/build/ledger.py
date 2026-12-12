"""Per-video processing_status.json ledger helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.io import atomic_json, load_json, utc_now


def read_clip_table(video_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load one video's clip metadata and persistent processing ledger."""
    meta_path = video_dir / "video_metadata.json"
    status_path = video_dir / "processing_status.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}")
    meta = load_json(meta_path)
    if not status_path.is_file():
        raise FileNotFoundError(
            f"Missing {status_path}; run download_and_clip.py to initialize the ledger"
        )
    status = load_json(status_path)
    return meta, status


def save_status(path: Path, status: dict[str, Any]) -> None:
    """Refresh the ledger timestamp and save it atomically."""
    status["updated_at"] = utc_now()
    atomic_json(path, status)
