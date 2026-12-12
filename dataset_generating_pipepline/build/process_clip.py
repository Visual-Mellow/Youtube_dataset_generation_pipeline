"""Per-clip pipeline: validate → VideoMAE → perception → annotate → record."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from annotate.orchestrator import annotate_clip
from build.jsonl import upsert_jsonl
from build.ledger import save_status
from build.records import build_clip_record, validate_completed, validate_record
from build.splits import update_splits_and_metadata
from core.config import load_pipeline_config
from core.constants import DATASET_LOG as LOG
from features.paths import clip_paths
from features.videomae import extract_videomae, load_cached_tokens
from perception.anchors import load_or_build_anchors
from utils.io import atomic_json, atomic_torch_save, hash_file, load_json, utc_now
from utils.ui_log import UILogWriter
from video_helpers.media import validate_video


def _prepare_workspace(
    video_dir: Path,
    clip_entry: dict[str, Any],
    output_dir: Path,
    status_doc: dict[str, Any],
    level: str,
) -> tuple[str, str, Path, dict[str, Path], dict[str, Any], str]:
    """Resolve ids/paths and ensure feature/annotation directories exist."""
    video_id = str(status_doc.get("video_id") or video_dir.name)
    clip_id = str(clip_entry["clip_id"])
    clip_path = video_dir / str(clip_entry["filename"])
    source_video_metadata = load_json(video_dir / "video_metadata.json")
    paths = clip_paths(output_dir, video_id, clip_id, level)
    paths["base"].mkdir(parents=True, exist_ok=True)
    paths["annotations"].mkdir(parents=True, exist_ok=True)
    paths["perception"].mkdir(parents=True, exist_ok=True)
    ledger_key = f"{clip_id}:{level}"
    return video_id, clip_id, clip_path, paths, source_video_metadata, ledger_key


def _resume_or_start_ledger(
    *,
    ledger: dict[str, Any],
    status_path: Path,
    status_doc: dict[str, Any],
    paths: dict[str, Path],
    output_dir: Path,
    video_id: str,
    clip_id: str,
    clip_path: Path,
    expected_ms: int,
    level: str,
    force: bool,
) -> str | None:
    """Return ``\"skipped\"`` if completed cache is still valid; else mark processing and return None."""
    if ledger.get("status") == "processing":
        LOG.warning("Recovering interrupted processing state for %s/%s (%s)", video_id, clip_id, level)
        ledger.update(status="pending", error="Recovered stale processing status after previous run stopped")
        save_status(status_path, status_doc)

    if ledger.get("status") == "completed" and not force:
        try:
            validate_completed(paths, output_dir, video_id, clip_id)
            completed_video_meta = validate_video(clip_path, expected_ms)
            if not completed_video_meta["has_audio"]:
                raise ValueError("Completed clip no longer has its original audio stream")
            if paths["cues"].is_file() and paths["record"].is_file():
                cue_doc = load_json(paths["cues"])
                if cue_doc.get("clip_sha256") == hash_file(clip_path) and cue_doc.get("processing_level") == level:
                    return "skipped"
            ledger.update(status="pending", error="Cached artifacts do not match current level/sha")
        except Exception as exc:
            LOG.warning(
                "Completed ledger has invalid artifacts for %s/%s (%s); retrying: %s",
                video_id, clip_id, level, exc,
            )
            ledger.update(status="pending", error=f"Invalid completed artifacts: {exc}")

    ledger["status"] = "processing"
    ledger["attempts"] = int(ledger.get("attempts", 0)) + 1
    ledger["started_at"] = utc_now()
    ledger["completed_at"] = None
    ledger["error"] = None
    ledger["dataset_path"] = str(paths["annotations"])
    ledger["processing_level"] = level
    save_status(status_path, status_doc)
    return None


def _step_validate_clip(
    ui_log: UILogWriter,
    clip_path: Path,
    expected_ms: int,
    video_id: str,
    clip_id: str,
    level: str,
) -> tuple[dict[str, Any], str]:
    """Validate A/V decode and return ``(video_meta, clip_sha256)``."""
    ui_log.step_begin("validate", "Validate clip video + audio")
    video_meta = validate_video(clip_path, expected_ms)
    if not video_meta["has_audio"]:
        raise ValueError(
            "Source clip has no audio stream; this dataset requires original audiovisual Gemini input"
        )
    clip_sha256 = hash_file(clip_path)
    LOG.debug(
        "[%s/%s] video validated (%dms, audio present, level=%s)",
        video_id, clip_id, video_meta["duration_ms"], level,
    )
    ui_log.step_end("validate", "clip ok", outputs={**video_meta, "clip_sha256": clip_sha256})
    return video_meta, clip_sha256


def _step_extract_videomae(
    *,
    ui_log: UILogWriter,
    clip_path: Path,
    paths: dict[str, Path],
    video_meta: dict[str, Any],
    clip_sha256: str,
    video_model: str,
    device: str,
    max_retries: int,
    force: bool,
    video_id: str,
    clip_id: str,
) -> Any:
    """Extract or reuse VideoMAE tokens; persist tensors + timestamps + metadata."""
    import torch

    ui_log.step_begin("videomae", "VideoMAE token extraction", inputs={"model": video_model, "device": device})
    cached_tokens = None if force else load_cached_tokens(paths, torch, clip_sha256)
    tokens_reused = cached_tokens is not None
    if cached_tokens is None:
        tokens, token_times, token_meta = None, None, None
        for attempt in range(1, max_retries + 1):
            try:
                tokens, token_times, token_meta = extract_videomae(
                    clip_path, video_meta, video_model, device,
                )
                break
            except Exception:
                if attempt >= max_retries:
                    raise
                LOG.exception(
                    "VideoMAE attempt %d/%d failed for %s/%s",
                    attempt, max_retries, video_id, clip_id,
                )
                time.sleep(min(2 ** (attempt - 1), 10))
        assert tokens is not None and token_times is not None and token_meta is not None
        token_meta["clip_sha256"] = clip_sha256
        atomic_torch_save(torch, tokens, paths["tokens"])
        atomic_json(paths["times"], token_times)
        atomic_json(paths["token_meta"], token_meta)
    else:
        tokens, token_times, token_meta = cached_tokens
        if token_meta.get("model_name") != video_model and not force:
            tokens_reused = False
            tokens, token_times, token_meta = extract_videomae(
                clip_path, video_meta, video_model, device,
            )
            token_meta["clip_sha256"] = clip_sha256
            atomic_torch_save(torch, tokens, paths["tokens"])
            atomic_json(paths["times"], token_times)
            atomic_json(paths["token_meta"], token_meta)

    token_action = "reused" if tokens_reused else "generated"
    LOG.info(
        "%s/%s: Video tokens %s (%d x %d)",
        video_id, clip_id, token_action, tokens.shape[0], tokens.shape[1],
    )
    ui_log.tool_call(
        "videomae",
        "extract_videomae",
        args={"model": video_model, "reused": tokens_reused},
        result={"shape": list(tokens.shape), "action": token_action},
    )
    if not tokens_reused:
        ui_log.file_written("videomae", paths["tokens"])
        ui_log.file_written("videomae", paths["times"])
        ui_log.file_written("videomae", paths["token_meta"])
    ui_log.step_end(
        "videomae",
        token_action,
        outputs={"token_shape": list(tokens.shape), "paths": [str(paths["tokens"]), str(paths["times"])]},
    )
    return tokens


def _step_build_perception(
    *,
    ui_log: UILogWriter,
    clip_path: Path,
    paths: dict[str, Path],
    cfg: Any,
    force: bool,
    video_id: str,
    clip_id: str,
) -> dict[str, Any]:
    """Layer-0 DSP anchors (onsets / SED / video cues / …), cached under perception/."""
    LOG.info("%s/%s: Perception (separation=%s)…", video_id, clip_id, cfg.flags.separation)
    ui_log.step_begin(
        "perception",
        "Layer-0 perception (anchors)",
        inputs={
            "separation": cfg.flags.separation,
            "anchor_version": getattr(cfg, "anchor_version", cfg.perception.anchor_version),
            "sed_backend": cfg.perception.sed.backend if cfg.perception.sed.enabled else "off",
            "out_dir": str(paths["perception"]),
        },
    )
    ui_log.tool_call(
        "perception",
        "demucs_separation",
        args={"enabled": cfg.flags.separation},
        result={"note": "runs inside build_anchors when enabled"},
    )
    anchors_doc = load_or_build_anchors(clip_path, cfg, paths["perception"], force=force)
    ui_log.data_block("perception", "output", "Anchor counts", anchors_doc.get("counts"))
    ui_log.file_written(
        "perception",
        paths["perception"] / "anchors.json",
        detail=anchors_doc.get("counts"),
    )
    ui_log.step_end(
        "perception",
        f"{anchors_doc['counts']['total']} anchors",
        outputs={
            "counts": anchors_doc.get("counts"),
            "separation_used": anchors_doc.get("separation_used"),
            "anchor_version": anchors_doc.get("anchor_version"),
            "sed_backend": anchors_doc.get("sed_backend"),
            "mean_snr_db": anchors_doc.get("mean_snr_db"),
            "av_offset_ms": anchors_doc.get("av_offset_ms"),
        },
    )
    LOG.info(
        "%s/%s: Anchors ready (%d total: %s)",
        video_id, clip_id, anchors_doc["counts"]["total"], anchors_doc["counts"],
    )
    return anchors_doc


def _step_annotate(
    *,
    clip_path: Path,
    video_meta: dict[str, Any],
    anchors_doc: dict[str, Any],
    cfg: Any,
    paths: dict[str, Path],
    clip_sha256: str,
    force: bool,
    ui_log: UILogWriter,
    max_retries: int,
    video_id: str,
    clip_id: str,
    level: str,
) -> dict[str, Any]:
    """Gemini explain / propose / verify (and HIGH judge); returns annotate_clip result."""
    last = None
    ann_result = None
    for attempt in range(1, max_retries + 1):
        try:
            ann_result = annotate_clip(
                clip_path=clip_path,
                duration_ms=video_meta["duration_ms"],
                anchors_doc=anchors_doc,
                cfg=cfg,
                out_dir=paths["annotations"],
                clip_sha256=clip_sha256,
                force=force,
                ui_log=ui_log,
                ui_log_fresh=False,
            )
            break
        except Exception as exc:
            last = exc
            if attempt >= max_retries:
                raise
            LOG.warning("Annotate attempt %d/%d failed: %s", attempt, max_retries, exc)
            time.sleep(min(2 ** (attempt - 1), 10))
    if ann_result is None:
        raise RuntimeError(f"Annotation failed: {last}")

    cue_artifact = ann_result["cue_artifact"]
    LOG.info(
        "%s/%s: Annotations %s (%d cues, %d rejected, %d LLM calls, level=%s)",
        video_id, clip_id,
        "reused" if ann_result.get("reused") else "generated",
        len(cue_artifact["cues"]),
        len(cue_artifact.get("rejected_cues") or []),
        ann_result.get("llm_call_count", 0),
        level,
    )
    return ann_result


def _step_write_record(
    *,
    ui_log: UILogWriter,
    video_dir: Path,
    output_dir: Path,
    video_id: str,
    clip_id: str,
    clip_entry: dict[str, Any],
    clip_path: Path,
    video_meta: dict[str, Any],
    source_video_metadata: dict[str, Any],
    paths: dict[str, Path],
    level: str,
    ann_result: dict[str, Any],
    anchors_doc: dict[str, Any],
    video_model: str,
    cfg: Any,
    expected_ms: int,
) -> dict[str, Any]:
    """Write record.json, upsert dataset.jsonl, refresh splits/metadata, validate."""
    explanation = ann_result["explanation"]
    cue_artifact = ann_result["cue_artifact"]
    record = build_clip_record(
        video_id=video_id,
        clip_id=clip_id,
        clip_entry=clip_entry,
        clip_path=clip_path,
        video_meta=video_meta,
        source_video_metadata=source_video_metadata,
        paths=paths,
        output_dir=output_dir,
        level=level,
        explanation=explanation,
        cue_artifact=cue_artifact,
        ann_result=ann_result,
        anchors_doc=anchors_doc,
    )
    atomic_json(paths["record"], record)
    ui_log.file_written("clip_pipeline", paths["record"], detail={"cue_count": len(cue_artifact["cues"])})
    ui_log.step_end("clip_pipeline", "completed", outputs={"record": str(paths["record"])})
    upsert_jsonl(output_dir / "dataset.jsonl", record)
    validate_record(record, video_meta["duration_ms"], paths, output_dir)
    update_splits_and_metadata(
        output_dir,
        video_dir.parent,
        video_id,
        video_model,
        cfg.models.proposer,
        int(source_video_metadata.get("clip_duration_ms") or expected_ms),
        processing_level=level,
    )
    validate_completed(paths, output_dir, video_id, clip_id)
    return record


def _handle_clip_failure(
    *,
    ui_log: UILogWriter,
    ledger: dict[str, Any],
    status_path: Path,
    status_doc: dict[str, Any],
    exc: BaseException,
    video_id: str,
    clip_id: str,
) -> str:
    """Update ledger on failure/interrupt; re-raise KeyboardInterrupt; else return ``failed``."""
    ui_log.message(f"Pipeline failed: {type(exc).__name__}: {exc}")
    ui_log.step_end("clip_pipeline", f"failed: {exc}")
    if isinstance(exc, KeyboardInterrupt):
        ledger["status"] = "pending"
        ledger["error"] = "Interrupted; will resume using cached stage artifacts"
    else:
        ledger["status"] = "failed"
        ledger["error"] = f"{type(exc).__name__}: {exc}"[:4000]
        ledger["failed_at"] = utc_now()
    save_status(status_path, status_doc)
    if isinstance(exc, KeyboardInterrupt):
        raise
    LOG.exception("[%s/%s] ✗ failed: %s", video_id, clip_id, exc)
    return "failed"


def process_clip(
    video_dir: Path,
    clip_entry: dict[str, Any],
    output_dir: Path,
    status_path: Path,
    status_doc: dict[str, Any],
    *,
    video_model: str,
    gemini_model: str,
    device: str,
    max_retries: int,
    force: bool,
    processing_level: str = "low",
    pipeline_cfg: Any | None = None,
) -> str:
    """Resume or process one clip while tracking status and caching each stage.

    Stages: VideoMAE tokens → Layer-0 perception → Gemini annotate (LOW/HIGH).
    Returns ``processed`` | ``skipped`` | ``failed``.
    """
    cfg = pipeline_cfg or load_pipeline_config(processing_level)
    level = cfg.level
    expected_ms = int(clip_entry["duration_ms"])

    video_id, clip_id, clip_path, paths, source_video_metadata, ledger_key = _prepare_workspace(
        video_dir, clip_entry, output_dir, status_doc, level,
    )
    ledger = status_doc.setdefault("clips", {}).setdefault(
        ledger_key,
        {"status": "pending", "attempts": 0, "clip_id": clip_id, "processing_level": level},
    )

    skip = _resume_or_start_ledger(
        ledger=ledger,
        status_path=status_path,
        status_doc=status_doc,
        paths=paths,
        output_dir=output_dir,
        video_id=video_id,
        clip_id=clip_id,
        clip_path=clip_path,
        expected_ms=expected_ms,
        level=level,
        force=force,
    )
    if skip:
        return skip

    ui_log = UILogWriter(
        paths["annotations"] / "pipeline.ui.log",
        fresh=force,
        meta={
            "title": f"{video_id}/{clip_id} (level={level})",
            "video_id": video_id,
            "clip_id": clip_id,
            "processing_level": level,
            "clip_path": str(clip_path),
        },
    )
    ui_log.step_begin(
        "clip_pipeline",
        f"Process {video_id}/{clip_id}",
        inputs={"expected_ms": expected_ms, "force": force, "video_model": video_model},
    )

    try:
        # 1) Validate source clip
        video_meta, clip_sha256 = _step_validate_clip(
            ui_log, clip_path, expected_ms, video_id, clip_id, level,
        )
        # 2) VideoMAE visual tokens
        _step_extract_videomae(
            ui_log=ui_log,
            clip_path=clip_path,
            paths=paths,
            video_meta=video_meta,
            clip_sha256=clip_sha256,
            video_model=video_model,
            device=device,
            max_retries=max_retries,
            force=force,
            video_id=video_id,
            clip_id=clip_id,
        )
        # 3) Layer-0 DSP anchors
        anchors_doc = _step_build_perception(
            ui_log=ui_log,
            clip_path=clip_path,
            paths=paths,
            cfg=cfg,
            force=force,
            video_id=video_id,
            clip_id=clip_id,
        )
        # 4) Gemini annotate (explain / propose / verify [/ judge])
        ann_result = _step_annotate(
            clip_path=clip_path,
            video_meta=video_meta,
            anchors_doc=anchors_doc,
            cfg=cfg,
            paths=paths,
            clip_sha256=clip_sha256,
            force=force,
            ui_log=ui_log,
            max_retries=max_retries,
            video_id=video_id,
            clip_id=clip_id,
            level=level,
        )
        # 5) Persist record + dataset index
        _step_write_record(
            ui_log=ui_log,
            video_dir=video_dir,
            output_dir=output_dir,
            video_id=video_id,
            clip_id=clip_id,
            clip_entry=clip_entry,
            clip_path=clip_path,
            video_meta=video_meta,
            source_video_metadata=source_video_metadata,
            paths=paths,
            level=level,
            ann_result=ann_result,
            anchors_doc=anchors_doc,
            video_model=video_model,
            cfg=cfg,
            expected_ms=expected_ms,
        )
        ledger["status"] = "completed"
        ledger["completed_at"] = utc_now()
        ledger["error"] = None
        save_status(status_path, status_doc)
        LOG.debug("[%s/%s] dataset record written; status=completed level=%s", video_id, clip_id, level)
        return "processed"
    except BaseException as exc:
        return _handle_clip_failure(
            ui_log=ui_log,
            ledger=ledger,
            status_path=status_path,
            status_doc=status_doc,
            exc=exc,
            video_id=video_id,
            clip_id=clip_id,
        )
