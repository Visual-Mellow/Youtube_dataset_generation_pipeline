"""Single-writer lock for the dataset builder process."""
from __future__ import annotations

import ctypes
import json
import os
import time
from pathlib import Path

from utils.io import utc_now


def pid_is_alive(pid: int) -> bool:
    """Check whether a process ID exists using the current platform's native API."""
    if pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) reports WinError 87 rather than ESRCH for missing PIDs.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        from ctypes import wintypes

        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if handle:
            kernel32.CloseHandle(handle)
            return True
        return ctypes.get_last_error() == 5  # Access denied means the process exists.
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def acquire_lock(output_dir: Path) -> Path:
    """Acquire the single-builder lock and recover it only if its owner has exited."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / ".build_dataset.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        # A killed process cannot run its finally block. Remove the lock only
        # after checking the recorded PID is no longer alive, then acquire once.
        owner = None
        try:
            owner = json.loads(lock.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            owner = None
        if owner is not None:
            pid = int(owner.get("pid", -1))
            if pid_is_alive(pid):
                raise RuntimeError(f"Another dataset builder is still running (pid={pid}, lock={lock})")
        else:
            try:
                if time.time() - lock.stat().st_mtime < 30:
                    raise RuntimeError(f"Unverifiable recent dataset lock: {lock}")
            except FileNotFoundError:
                pass
        try:
            lock.unlink()
        except FileNotFoundError:
            pass
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError(f"Another dataset builder acquired the lock: {lock}") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": os.getpid(), "started_at": utc_now()}))
    return lock
