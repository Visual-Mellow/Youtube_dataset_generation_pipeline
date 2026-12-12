"""dataset.jsonl index: iterate and upsert clip×level records."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Iterator

LOG = logging.getLogger("visualmellow.dataset")


def iter_jsonl_records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield clip records from compact JSONL or legacy pretty-printed multi-line JSON."""
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8")
    dec = json.JSONDecoder()
    idx, n = 0, len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = dec.raw_decode(text, idx)
        except json.JSONDecodeError:
            LOG.warning("Ignoring malformed JSONL fragment at offset %d", idx)
            idx += 1
            continue
        if isinstance(obj, dict):
            yield obj
        else:
            LOG.warning("Ignoring non-object JSONL record (%s)", type(obj).__name__)
        idx = end


def upsert_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Atomically replace or append one clip×level record in the JSONL index."""
    rows: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    for old in iter_jsonl_records(path):
        key = (old.get("video_id"), old.get("clip_id"), old.get("processing_level") or "low")
        rows[key] = old
    key = (record["video_id"], record["clip_id"], record.get("processing_level") or "low")
    rows[key] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for k in sorted(rows):
            f.write(json.dumps(rows[k], ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
