#!/usr/bin/env python3
"""Build resumable VisualMellow clip records with VideoMAE features and Gemini pseudo-labels.

This file is the CLI entry only. Implementation lives in:

  build/          discover, process_clip, records, splits, cache, ledger, jsonl
  features/       VideoMAE tokens + artifact path layout
  annotate/       prompts, cue normalize/validate, Gemini orchestrator
  perception/     Layer-0 DSP anchors
  video_helpers/  media probe / validate
  utils/          io, env, locking, ui_log
  core/           constants, schemas, config
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

# Ensure package + repo root are importable when launched as a script.
_PIPELINE_DIR = Path(__file__).resolve().parent
_RL_ROOT = _PIPELINE_DIR.parent
if str(_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_DIR))
if str(_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(_RL_ROOT))

from core.constants import (  # noqa: E402
    DATASET_LOG as LOG,
    DEFAULT_EXTRACTED,
    DEFAULT_RAW,
    GEMINI_MODEL_DEFAULT,
    LOGGER_FORMAT,
    VIDEO_MODEL_DEFAULT,
)
from core.config import load_pipeline_config  # noqa: E402
from core.schemas import ModelConfig  # noqa: E402
from build.discover import discover  # noqa: E402
from build.process_clip import process_clip  # noqa: E402
from utils.env import load_local_env  # noqa: E402
from utils.locking import acquire_lock  # noqa: E402


def configure_logging(level: str) -> None:
    """Set concise pipeline logs and silence routine HTTP/client chatter."""
    logging.basicConfig(level=getattr(logging, level), format=LOGGER_FORMAT, force=True)
    for logger_name in ("httpx", "httpcore", "google_genai", "google.genai", "urllib3"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for the dataset builder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXTRACTED)
    parser.add_argument("--video-id")
    parser.add_argument("--clip-id")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--video-model", default=VIDEO_MODEL_DEFAULT)
    parser.add_argument(
        "--gemini-model",
        default=os.getenv("GEMINI_VIDEO_EXPLAIN_MODEL", GEMINI_MODEL_DEFAULT),
    )
    parser.add_argument(
        "--processing-level",
        choices=("low", "high"),
        default="low",
        help="low = Layer 0 + one anchored Gemini call; high = Demucs + per-window proposers + judge",
    )
    parser.add_argument(
        "--anchor-version",
        type=int,
        choices=(1, 2),
        default=None,
        help="Layer-0 anchor algorithm version (1=legacy, 2=SuperFlux+SED).",
    )
    parser.add_argument(
        "--apply-av-offset",
        action="store_true",
        help="Apply estimated A/V offset to audio anchors (default: warn only).",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    args = parser.parse_args(argv)
    if args.max_retries < 1:
        parser.error("--max-retries must be at least 1")
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    return args


def build_pipeline_config(args: argparse.Namespace):
    """Load pipeline_config.json and apply CLI overrides (level, anchor version, models)."""
    overrides: dict = {}
    if args.anchor_version is not None:
        overrides["anchor_version"] = args.anchor_version
        overrides["perception"] = {"anchor_version": args.anchor_version}
    if args.apply_av_offset:
        overrides["apply_av_offset"] = True
    pipeline_cfg = load_pipeline_config(args.processing_level, overrides=overrides or None)
    if args.apply_av_offset:
        pipeline_cfg = replace(pipeline_cfg, apply_av_offset=True)
    if args.gemini_model and args.gemini_model != GEMINI_MODEL_DEFAULT:
        pipeline_cfg = replace(
            pipeline_cfg,
            models=ModelConfig(
                explain=args.gemini_model,
                proposer=args.gemini_model,
                judge=pipeline_cfg.models.judge,
            ),
        )
    return pipeline_cfg


def process_discovered_clips(
    items: list,
    *,
    output_dir: Path,
    args: argparse.Namespace,
    pipeline_cfg,
) -> dict[str, int]:
    """Run process_clip for every discovered item; return processed/skipped/failed counts."""
    counts = {"processed": 0, "skipped": 0, "failed": 0}
    videos: dict[str, list] = {}
    for item in items:
        videos.setdefault(item[0].name, []).append(item)

    total = len(items)
    total_videos = len(videos)
    videos_skipped = 0
    for _video_id, video_items in videos.items():
        video_counts = {"processed": 0, "skipped": 0, "failed": 0}
        for video_dir, clip, status_path, status in video_items:
            outcome = process_clip(
                video_dir,
                clip,
                output_dir,
                status_path,
                status,
                video_model=args.video_model,
                gemini_model=pipeline_cfg.models.explain,
                device=args.device,
                max_retries=args.max_retries,
                force=args.force,
                processing_level=pipeline_cfg.level,
                pipeline_cfg=pipeline_cfg,
            )
            counts[outcome] += 1
            video_counts[outcome] += 1
        if video_counts["skipped"] == len(video_items):
            videos_skipped += 1

    LOG.info(
        "Dataset build complete (level=%s): skipped %d/%d videos and %d/%d clips; processed %d; failed %d.",
        pipeline_cfg.level,
        videos_skipped,
        total_videos,
        counts["skipped"],
        total,
        counts["processed"],
        counts["failed"],
    )
    return counts


def main(argv: list[str] | None = None) -> int:
    """CLI: configure → discover clips → process each → release lock."""
    args = parse_args(argv)
    configure_logging(args.log_level)
    load_local_env()

    pipeline_cfg = build_pipeline_config(args)
    LOG.info(
        "Processing level=%s anchor_v=%s (separation=%s per_window=%s audio_only=%s judge=%s)",
        pipeline_cfg.level,
        pipeline_cfg.anchor_version,
        pipeline_cfg.flags.separation,
        pipeline_cfg.flags.per_window_proposer,
        pipeline_cfg.flags.audio_only_pass,
        pipeline_cfg.flags.llm_judge,
    )

    lock = None
    try:
        # 1) Exclusive builder lock under Dataset/extracted/
        lock = acquire_lock(args.output_dir)

        # 2) Find clips to process (optional --video-id / --clip-id filters)
        items = discover(args.input_dir, args.video_id, args.clip_id)
        if args.video_id and not items:
            raise ValueError(f"No clips found for video ID {args.video_id}")
        if args.clip_id and not items:
            raise ValueError(f"No clips found for clip ID {args.clip_id}")
        if not items:
            raise RuntimeError("No clips discovered under input directory")

        # 3) Per-clip: validate → VideoMAE → perception → annotate → record
        counts = process_discovered_clips(
            items,
            output_dir=args.output_dir,
            args=args,
            pipeline_cfg=pipeline_cfg,
        )
        return 1 if counts["failed"] else 0
    except KeyboardInterrupt:
        LOG.warning(
            "Interrupted. Completed artifacts are cached; processing clip will be retried next run."
        )
        return 130
    except Exception:
        LOG.exception("Dataset build could not start")
        return 1
    finally:
        if lock:
            try:
                lock.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
