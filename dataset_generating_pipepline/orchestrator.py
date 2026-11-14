"""Batch orchestrator for youtube_links.csv.

Flow per CSV row
----------------
1. resolve_processing_level  — low|high from CSV column or CLI default
2. should_skip_row           — already downloaded + extracted (unless --force)
3. download_and_publish      — yt-dlp download, cut clips, hard-link into Dataset/videos/
4. resolve_video_id          — id from CSV row or URL
5. run_feature_extraction    — VideoMAE + Layer-0 + Gemini cues → queries.json

``process_links`` is the public entry used by ``run_youtube_links.py``.
Inject ``acquire_fn`` / ``extract_fn`` for tests (no real YouTube / Gemini).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from core.constants import *
from utils.downloaders import download_error_text
from utils.loaders import (
    is_extracted,
    is_processed,
    load_rows,
    publish_clips,
    save_rows,
    upsert_clip_index,
)
from utils.ui_log import UILogWriter, render_html
from video_helpers.video_extraction import extract_video
import video_helpers.download_and_clip as acquire


def empty_counts() -> dict[str, int]:
    """Zeroed counters returned by process_links (and logged at batch end)."""
    return {
        "skipped": 0,
        "acquired": 0,
        "download_error": 0,
        "empty": 0,
        "extracted": 0,
        "extract_error": 0,
    }


def resolve_processing_level(row: dict[str, str], default_level: str) -> str:
    """Pick LOW/HIGH for this row: CSV ``processing_level`` wins, else CLI default."""
    level = (row.get("processing_level") or default_level or "low").strip().lower()
    return level if level in {"low", "high"} else "low"


def should_skip_row(row: dict[str, str], force: bool) -> bool:
    """True when status=processed and extract_status=extracted and --force was not passed."""
    downloaded = is_processed(row.get("status", "")) and not force
    extracted = is_extracted(row.get("extract_status", "")) and not force
    return bool(downloaded and extracted)


def needs_download(row: dict[str, str], force: bool) -> bool:
    """True when the source has not been acquired yet (or --force re-download)."""
    return not (is_processed(row.get("status", "")) and not force)


def resolve_video_id(row: dict[str, str], url: str) -> str:
    """YouTube id from the CSV row, or parsed from the URL as a fallback."""
    return row.get("video_id") or acquire.youtube_id_from_url(url) or ""


def mark_download_error(
    row: dict[str, str],
    url: str,
    exc: BaseException,
) -> str:
    """Write download_error fields onto the row; return the CSV-sized error message."""
    message = download_error_text(exc)
    row["status"] = "download_error"
    row["error"] = message
    row["video_id"] = row.get("video_id") or acquire.youtube_id_from_url(url) or ""
    row["processed_at"] = acquire.now()
    return message


def mark_download_success(
    row: dict[str, str],
    *,
    video_id: str,
    n_clips: int,
    processing_level: str,
) -> None:
    """Mark the row as downloaded: status=processed, clear error, store clip count."""
    row["video_id"] = video_id
    row["status"] = "processed"
    row["error"] = ""
    row["n_clips"] = str(n_clips)
    row["clips_dir"] = f"Dataset/raw_videos/{video_id}"
    row["processed_at"] = acquire.now()
    row["processing_level"] = processing_level


def mark_extract_error(row: dict[str, str], message: str) -> None:
    """Record why feature/cue extraction stopped for this video."""
    row["extract_status"] = "extract_error"
    row["extract_error"] = message


def mark_extract_success(row: dict[str, str], video_id: str, processing_level: str) -> None:
    """Mark the row fully done: extract_status=extracted."""
    row["video_id"] = video_id
    row["extract_status"] = "extracted"
    row["extract_error"] = ""
    row["processing_level"] = processing_level


def publish_acquired_clips(
    *,
    video_id: str,
    url: str,
    raw_dir: Path,
    videos_dir: Path,
    clip_index_path: Path,
    clips: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Hard-link raw clips into Dataset/videos/ and refresh this video's clip_index.csv rows."""
    folder = raw_dir / video_id
    published = publish_clips(video_id, folder, clips, videos_dir)
    upsert_clip_index(clip_index_path, video_id, url, published)
    return published


def download_and_publish(
    *,
    url: str,
    raw_dir: Path,
    videos_dir: Path,
    clip_index_path: Path,
    clip_duration: int,
    force: bool,
    acquire_fn: Callable[..., dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Download one URL, cut clips under raw_videos/<id>/, publish to Dataset/videos/.

    Returns ``(video_id, published_clip_rows)``. Raises on download failure
    (caller turns that into CSV download_error).
    """
    metadata = acquire_fn(url, raw_dir, clip_duration, force)
    video_id = str(metadata["video_id"])
    clips = list(metadata.get("clips") or [])
    published = publish_acquired_clips(
        video_id=video_id,
        url=url,
        raw_dir=raw_dir,
        videos_dir=videos_dir,
        clip_index_path=clip_index_path,
        clips=clips,
    )
    return video_id, published


def run_feature_extraction(
    *,
    video_id: str,
    raw_dir: Path,
    extract_dir: Path,
    queries_path: Path,
    force: bool,
    processing_level: str,
    extract_fn: Callable[..., int],
) -> int:
    """Run VideoMAE + perception + Gemini annotate for one video; merge cues into queries.json.

    Returns how many grounding queries were written. Accepts test doubles that
    omit ``processing_level`` (falls back without the kwarg).
    """
    try:
        return extract_fn(
            video_id,
            raw_dir,
            extract_dir,
            queries_path,
            force,
            processing_level=processing_level,
        )
    except TypeError:
        # Self-test fakes may not accept processing_level=.
        return extract_fn(video_id, raw_dir, extract_dir, queries_path, force)


def open_batch_log(csv_path: Path, force: bool, processing_level: str, row_count: int) -> UILogWriter:
    """Start the batch UI log next to youtube_links.csv (rendered to HTML at the end)."""
    batch_log = UILogWriter(
        csv_path.parent / "youtube_links.ui.log",
        fresh=force,
        meta={
            "title": "YouTube links batch",
            "csv": str(csv_path),
            "processing_level": processing_level,
        },
    )
    batch_log.step_begin(
        "batch",
        "Process youtube_links.csv",
        inputs={"row_count": row_count},
    )
    return batch_log


def finalize_batch_log(batch_log: UILogWriter, counts: dict[str, int]) -> None:
    """Close the batch step and best-effort render sibling .ui.html for the browser viewer."""
    batch_log.step_end("batch", "finished", outputs=counts)
    try:
        render_html(batch_log.path)
    except Exception as exc:
        LOG.debug("Could not render batch UI log HTML: %s", exc)

def process_one_row(
    row: dict[str, str],
    *,
    rows: list[dict[str, str]],
    fieldnames: list[str],
    csv_path: Path,
    counts: dict[str, int],
    batch_log: UILogWriter,
    raw_dir: Path,
    videos_dir: Path,
    clip_index_path: Path,
    extract_dir: Path,
    queries_path: Path,
    clip_duration: int,
    force: bool,
    default_level: str,
    acquire_fn: Callable[..., dict[str, Any]],
    extract_fn: Callable[..., int],
) -> None:
    """Run download (if needed) then extract for a single CSV row; update counts + CSV."""
    url = row.get("youtube_url", "").strip()
    if not url:
        # Blank youtube_url cell — ignore, do not count as an error.
        counts["empty"] += 1
        return

    row_level = resolve_processing_level(row, default_level)

    # Already fully done → nothing to do unless --force.
    if should_skip_row(row, force):
        LOG.info("Skipping video that is already downloaded and extracted %s", url)
        batch_log.message(f"Skipped (already done): {url}")
        counts["skipped"] += 1
        return

    video_step = f"video:{row.get('video_id') or url}"
    batch_log.step_begin(
        video_step,
        f"Row: {url}",
        inputs={"row": {k: row.get(k, "") for k in COLUMNS}},
    )

    # --- Stage A: download + clip + publish ---------------------------------
    if needs_download(row, force):
        LOG.info("Acquiring %s", url)
        batch_log.step_begin(
            f"{video_step}:download",
            "Download + clip",
            inputs={"url": url, "clip_duration": clip_duration},
        )
        try:
            video_id, published = download_and_publish(
                url=url,
                raw_dir=raw_dir,
                videos_dir=videos_dir,
                clip_index_path=clip_index_path,
                clip_duration=clip_duration,
                force=force,
                acquire_fn=acquire_fn,
            )
        except Exception as exc:
            message = mark_download_error(row, url, exc)
            save_rows(csv_path, rows, fieldnames)
            counts["download_error"] += 1
            LOG.error("%s | %s", message, url)
            batch_log.step_end(f"{video_step}:download", message, outputs={"error": message})
            batch_log.step_end(video_step, "download_error")
            return

        mark_download_success(
            row,
            video_id=video_id,
            n_clips=len(published),
            processing_level=row_level,
        )
        save_rows(csv_path, rows, fieldnames)
        counts["acquired"] += 1
        LOG.info(
            "Downloaded %s: %d clips in %s and Dataset/videos/",
            video_id,
            len(published),
            row["clips_dir"],
        )
        batch_log.step_end(
            f"{video_step}:download",
            f"{len(published)} clips",
            outputs={
                "video_id": video_id,
                "n_clips": len(published),
                "clips_dir": row["clips_dir"],
            },
        )

    # --- Stage B: feature + cue extraction ----------------------------------
    video_id = resolve_video_id(row, url)
    if not video_id:
        mark_extract_error(row, "clip extraction failed: missing video id")
        save_rows(csv_path, rows, fieldnames)
        counts["extract_error"] += 1
        LOG.error("clip extraction failed: missing video id | %s", url)
        batch_log.step_end(video_step, "missing video_id")
        return

    LOG.info("Extracting features and cues for %s (level=%s)", video_id, row_level)
    batch_log.step_begin(
        f"{video_step}:extract",
        f"Extract {video_id}",
        inputs={"level": row_level, "extract_dir": str(extract_dir)},
    )
    try:
        n_queries = run_feature_extraction(
            video_id=video_id,
            raw_dir=raw_dir,
            extract_dir=extract_dir,
            queries_path=queries_path,
            force=force,
            processing_level=row_level,
            extract_fn=extract_fn,
        )
    except Exception as exc:
        message = str(exc).splitlines()[-1][:500]
        mark_extract_error(row, message)
        save_rows(csv_path, rows, fieldnames)
        counts["extract_error"] += 1
        LOG.error("clip extraction failed for %s: %s", video_id, message)
        batch_log.step_end(f"{video_step}:extract", message, outputs={"error": message})
        batch_log.step_end(video_step, "extract_error")
        return

    mark_extract_success(row, video_id, row_level)
    save_rows(csv_path, rows, fieldnames)
    counts["extracted"] += 1
    LOG.info("Extracted %s: %d grounding queries written", video_id, n_queries)
    batch_log.step_end(
        f"{video_step}:extract",
        f"{n_queries} queries",
        outputs={
            "n_queries": n_queries,
            "per_clip_ui_logs": (
                f"Dataset/extracted/features/{video_id}/*/annotations/{row_level}/pipeline.ui.log"
            ),
        },
    )
    batch_log.step_end(video_step, "ok")


def process_links(
    csv_path: Path,
    *,
    raw_dir: Path,
    videos_dir: Path,
    clip_index_path: Path,
    extract_dir: Path,
    queries_path: Path,
    clip_duration: int,
    force: bool,
    processing_level: str = "low",
    acquire_fn: Callable[..., dict[str, Any]] = acquire.acquire_url,
    extract_fn: Callable[..., int] = extract_video,
) -> dict[str, int]:
    """Download missing videos, then extract features and cues for unfinished rows.

    Returns counters: skipped / acquired / download_error / empty / extracted / extract_error.
    """
    rows, fieldnames = load_rows(csv_path)
    counts = empty_counts()
    if not rows:
        return counts

    batch_log = open_batch_log(csv_path, force, processing_level, len(rows))

    for row in rows:
        process_one_row(
            row,
            rows=rows,
            fieldnames=fieldnames,
            csv_path=csv_path,
            counts=counts,
            batch_log=batch_log,
            raw_dir=raw_dir,
            videos_dir=videos_dir,
            clip_index_path=clip_index_path,
            extract_dir=extract_dir,
            queries_path=queries_path,
            clip_duration=clip_duration,
            force=force,
            default_level=processing_level,
            acquire_fn=acquire_fn,
            extract_fn=extract_fn,
        )

    finalize_batch_log(batch_log, counts)
    return counts
