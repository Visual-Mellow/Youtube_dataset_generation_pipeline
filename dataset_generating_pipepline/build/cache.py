"""Cache freshness checks for VideoMAE / legacy Gemini artifacts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from annotate.cues import validate_cues
from annotate.prompts import build_legacy_cue_prompt, model_explanation_prompt
from core.constants import TOKEN_FRAMES, TOKEN_WINDOW_S, VIDEO_TYPES
from utils.io import hash_file, hash_prompt, load_json


def cached_explanation(
    path: Path,
    prompt_hash: str,
    model_name: str,
    clip_sha256: str,
) -> dict[str, Any] | None:
    """Reuse an explanation only when model, prompt, clip, and schema still match."""
    try:
        data = load_json(path)
        response = data["response"]
        required = ("video_content", "scene_gravity", "scene_interpretation", "audio_asthetics")
        if (
            all(isinstance(response.get(k), str) for k in required)
            and response.get("video_type") in VIDEO_TYPES
            and data.get("prompt_sha256") == prompt_hash
            and data.get("model") == model_name
            and data.get("clip_sha256") == clip_sha256
            and data.get("gemini_received_audio") is True
        ):
            return data
    except Exception:
        pass
    return None


def cached_cues(
    path: Path,
    prompt_hash: str,
    duration_ms: int,
    model_name: str,
    clip_sha256: str,
) -> dict[str, Any] | None:
    """Reuse annotations only when provenance, timing, prompt, and clip still match."""
    try:
        data = load_json(path)
        if (
            data.get("prompt_sha256") != prompt_hash
            or data.get("annotation_type") != "pseudo_ground_truth"
            or data.get("model") != model_name
            or data.get("clip_sha256") != clip_sha256
            or data.get("gemini_received_audio") is not True
        ):
            return None
        validate_cues(data.get("cues"), duration_ms)
        return data
    except Exception:
        return None


def cache_is_current(
    paths: dict[str, Path],
    *,
    clip_path: Path,
    duration_ms: int,
    video_model: str,
    gemini_model: str,
) -> bool:
    """Check whether all expensive artifacts match the current input and settings."""
    try:
        record = load_json(paths["record"])
        if record.get("schema_version") != "1.0.0" or not isinstance(record.get("source_video"), dict):
            return False
        token_meta = load_json(paths["token_meta"])
        sampling = token_meta.get("sampling", {})
        clip_sha256 = hash_file(clip_path)
        if (
            token_meta.get("model_name") != video_model
            or token_meta.get("clip_sha256") != clip_sha256
            or sampling.get("window_seconds") != TOKEN_WINDOW_S
            or sampling.get("frames_per_window") != TOKEN_FRAMES
        ):
            return False
        explanation_prompt, _, _ = model_explanation_prompt()
        explanation_prompt = explanation_prompt.replace("{duration}", str(duration_ms))
        explanation = cached_explanation(
            paths["explanation"],
            hash_prompt(explanation_prompt),
            gemini_model,
            clip_sha256,
        )
        if explanation is None:
            return False
        cue_prompt = build_legacy_cue_prompt(duration_ms, explanation["response"])
        return (
            cached_cues(
                paths["cues"],
                hash_prompt(cue_prompt),
                duration_ms,
                gemini_model,
                clip_sha256,
            )
            is not None
        )
    except Exception:
        return False
