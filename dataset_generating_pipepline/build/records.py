"""Build and validate per-clip dataset records."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from annotate.cues import validate_cues
from build.jsonl import iter_jsonl_records
from core.constants import PIPELINE_VERSION, SCHEMA_VERSION, VALID_SOURCES, VIDEO_TYPES
from utils.io import load_json, utc_now


def artifact_provenance(
    model: str,
    prompt_name: str,
    prompt_hash: str,
    clip: Path,
    clip_sha256: str,
    gemini_received_audio: bool,
) -> dict[str, Any]:
    """Create shared provenance fields for generated explanation and cue files."""
    return {
        "model": model,
        "prompt_name": prompt_name,
        "prompt_sha256": prompt_hash,
        "generation_timestamp": utc_now(),
        "gemini_received_audio": gemini_received_audio,
        "source_clip": str(clip),
        "clip_sha256": clip_sha256,
    }


def build_clip_record(
    *,
    video_id: str,
    clip_id: str,
    clip_entry: dict[str, Any],
    clip_path: Path,
    video_meta: dict[str, Any],
    source_video_metadata: dict[str, Any],
    paths: dict[str, Path],
    output_dir: Path,
    level: str,
    explanation: dict[str, Any],
    cue_artifact: dict[str, Any],
    ann_result: dict[str, Any],
    anchors_doc: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the canonical per-clip record written to record.json + dataset.jsonl."""
    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "processing_level": level,
        "video_id": video_id,
        "clip_id": clip_id,
        "source_start_ms": int(clip_entry["source_start_ms"]),
        "source_end_ms": int(clip_entry["source_end_ms"]),
        "clip_duration_ms": video_meta["duration_ms"],
        "source_video": {
            k: source_video_metadata.get(k)
            for k in ("video_id", "youtube_url", "title", "source_duration_ms", "fps", "width", "height")
        },
        "video": {"path": str(clip_path), **video_meta},
        "features": {
            "video_tokens": str(paths["tokens"].relative_to(output_dir)),
            "token_timestamps": str(paths["times"].relative_to(output_dir)),
            "token_metadata": str(paths["token_meta"].relative_to(output_dir)),
            "perception": str(paths["perception"].relative_to(output_dir)),
        },
        "gemini_explanation": {
            "artifact": str(paths["explanation"].relative_to(output_dir)),
            "video_type": explanation["video_type"],
            "video_type_source": "gemini",
            "gemini_received_audio": True,
        },
        "audio_cues": cue_artifact["cues"],
        "rejected_cues": cue_artifact.get("rejected_cues") or [],
        "annotation_provenance": {
            "source": "gemini+dsp",
            "annotation_type": "pseudo_ground_truth",
            "human_verified": False,
            "gemini_received_audio": True,
            "model": cue_artifact.get("model"),
            "explain_model": explanation.get("model"),
            "processing_level": level,
            "llm_call_count": ann_result.get("llm_call_count", 0),
            "separation_used": bool(anchors_doc.get("separation_used")),
            "anchor_counts": anchors_doc.get("counts"),
            "generated_at": cue_artifact.get("generation_timestamp"),
            "normalizations": cue_artifact.get("normalizations") or [],
        },
    }


def validate_record(
    record: dict[str, Any],
    duration_ms: int,
    paths: dict[str, Path],
    output_dir: Path,
) -> None:
    """Validate one dataset row and every artifact it references."""
    if not isinstance(record.get("source_video"), dict):
        raise ValueError("Dataset record is missing source-video metadata")
    if abs((int(record.get("source_end_ms", -1)) - int(record.get("source_start_ms", -1))) - duration_ms) > 300:
        raise ValueError("Record source interval does not match clip duration")
    validate_cues(record.get("audio_cues"), duration_ms)
    for key in ("tokens", "times", "token_meta", "explanation", "cues"):
        if not paths[key].is_file() or paths[key].stat().st_size == 0:
            raise ValueError(f"Required artifact absent/empty: {paths[key]}")
    import torch

    tokens = torch.load(paths["tokens"], map_location="cpu", weights_only=True)
    times = load_json(paths["times"])
    if (
        not isinstance(tokens, torch.Tensor)
        or tokens.ndim != 2
        or tokens.shape[1] != load_json(paths["token_meta"])["hidden_dimension"]
    ):
        raise ValueError("VideoMAE tensor has invalid dimensions")
    if len(times) != tokens.shape[0] or any(
        not (0 <= int(t["start_ms"]) < int(t["end_ms"]) <= duration_ms) for t in times
    ):
        raise ValueError("Token-to-time mapping is invalid")
    explanation = load_json(paths["explanation"])
    response = explanation.get("response")
    if (
        not isinstance(response, dict)
        or any(
            not isinstance(response.get(k), str) or not response[k].strip()
            for k in ("video_content", "scene_gravity", "scene_interpretation", "audio_asthetics")
        )
        or response.get("video_type") not in VIDEO_TYPES
        or explanation.get("gemini_received_audio") is not True
    ):
        raise ValueError("Gemini explanation artifact is invalid or lacks audiovisual provenance")
    cue_artifact = load_json(paths["cues"])
    if cue_artifact.get("annotation_type") != "pseudo_ground_truth":
        raise ValueError("Cue annotation provenance is invalid")
    if cue_artifact.get("source") not in VALID_SOURCES:
        raise ValueError("Cue annotation source is invalid")
    if cue_artifact.get("gemini_received_audio") is not True:
        raise ValueError("Cue annotation missing audiovisual provenance")
    validate_cues(cue_artifact.get("cues"), duration_ms)
    if cue_artifact.get("cues") != record.get("audio_cues"):
        raise ValueError("Cue artifact and dataset record disagree")
    provenance = record.get("annotation_provenance", {})
    if (
        provenance.get("source") not in VALID_SOURCES
        or provenance.get("annotation_type") != "pseudo_ground_truth"
        or provenance.get("human_verified") is not False
    ):
        raise ValueError("Dataset record provenance is invalid")
    if not paths["record"].is_file() or not paths["record"].stat().st_size:
        raise ValueError("Dataset record was not written")
    level = record.get("processing_level") or "low"
    if not any(
        r.get("video_id") == record["video_id"]
        and r.get("clip_id") == record["clip_id"]
        and (r.get("processing_level") or "low") == level
        for r in iter_jsonl_records(output_dir / "dataset.jsonl")
    ):
        raise ValueError("Dataset JSONL record is missing")


def validate_completed(
    paths: dict[str, Path],
    output_dir: Path,
    video_id: str,
    clip_id: str,
) -> None:
    """Validate the saved record and required files before treating a clip as complete."""
    for key in ("tokens", "times", "token_meta", "explanation", "cues", "record"):
        if not paths[key].is_file() or not paths[key].stat().st_size:
            raise ValueError(f"Missing artifact {key}")
    record = load_json(paths["record"])
    validate_record(record, int(record["clip_duration_ms"]), paths, output_dir)
    if record.get("video_id") != video_id or record.get("clip_id") != clip_id:
        raise ValueError("Record identity mismatch")
