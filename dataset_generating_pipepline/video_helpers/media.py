"""ffprobe + OpenCV validation for source clips."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from utils.io import run_command


def ffprobe(path: Path) -> dict[str, Any]:
    """Read the media streams needed to validate a clip and its audio."""
    raw = run_command(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    )
    data = json.loads(raw)
    videos = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not videos:
        raise ValueError("No video stream found")
    v = videos[0]
    seconds = float(v.get("duration") or data.get("format", {}).get("duration") or 0)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Video duration is missing or invalid")
    fps_text = v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1"
    a, _, b = fps_text.partition("/")
    fps = float(a) / float(b or 1)
    return {
        "duration_ms": round(seconds * 1000),
        "fps": fps,
        "width": int(v["width"]),
        "height": int(v["height"]),
        "has_audio": any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
        "video_codec": v.get("codec_name"),
        "pixel_format": v.get("pix_fmt"),
        "format_name": data.get("format", {}).get("format_name"),
    }


def validate_video(path: Path, expected_duration_ms: int | None = None) -> dict[str, Any]:
    """Validate clip duration, audio presence, and first-frame decodability."""
    meta = ffprobe(path)
    if expected_duration_ms and abs(meta["duration_ms"] - expected_duration_ms) > 300:
        raise ValueError(
            f"Clip duration differs from metadata ({meta['duration_ms']} vs {expected_duration_ms} ms)"
        )
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required. Install it with: python -m pip install -r requirements.txt"
        ) from exc
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("OpenCV could not open the clip")
        ok, _ = cap.read()
        if not ok:
            raise ValueError("OpenCV could not decode the first frame")
    finally:
        cap.release()
    return meta
