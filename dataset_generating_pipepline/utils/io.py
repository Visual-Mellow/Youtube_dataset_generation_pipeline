"""Atomic file I/O, hashing, and small JSON helpers shared across the pipeline."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, data: Any) -> None:
    """Atomically serialize JSON so interrupted writes do not corrupt metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(torch: Any, data: Any, path: Path) -> None:
    """Save a tensor artifact through a temporary file and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def load_json(path: Path) -> Any:
    """Load a UTF-8 JSON artifact from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def hash_prompt(prompt: str) -> str:
    """Return a stable SHA-256 digest for a prompt string."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def hash_file(path: Path) -> str:
    """Hash a media file in chunks without loading it into memory at once."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_command(command: list[str]) -> str:
    """Run an external command and raise a concise error if it fails."""
    proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(command)}\n{proc.stderr[-2500:]}"
        )
    return proc.stdout.strip()
