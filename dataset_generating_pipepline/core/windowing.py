"""One timeline-into-windows planner, shared by clip segmentation and the proposer.

Both callers want the same thing: cut a timeline into chunks near ``target_ms``,
never longer than ``max_ms``, with every cut landing on a scene boundary when one
is close, and no stub shorter than ``min_tail_ms`` left at the end. Clip
segmentation uses ``context_ms=0``; the HIGH proposer asks for preceding context
so a window can hear what a sound continues from without re-annotating it.

Windows tile the core timeline exactly: ``w[i].end_ms == w[i + 1].start_ms``. The
context lead-in overlaps the previous window and is *not* part of the core, which
is what keeps one sound from being annotated twice (the old 1 s overlap had no
such distinction, so six of the judge's eight drops were cross-window duplicates
of the same sound).
"""
from __future__ import annotations

from typing import Iterable, NamedTuple


class Window(NamedTuple):
    """``[start_ms, end_ms)`` is the core; media spans ``[context_start_ms, end_ms)``."""

    context_start_ms: int
    start_ms: int
    end_ms: int


def plan_scene_windows(
    duration_ms: int,
    boundaries_ms: Iterable[int],
    *,
    target_ms: int,
    max_ms: int,
    min_tail_ms: int = 10_000,
    context_ms: int = 5_000,
    snap_tol_ms: int = 1_500,
) -> list[Window]:
    """Tile ``[0, duration_ms)`` into scene-snapped windows."""
    duration_ms = int(duration_ms)
    if duration_ms <= 0:
        return []
    target_ms = max(1, int(target_ms))
    max_ms = max(target_ms, int(max_ms))
    bounds = sorted({int(b) for b in boundaries_ms if 0 < int(b) < duration_ms})

    out: list[Window] = []
    start = 0
    while start < duration_ms:
        hard_end = min(duration_ms, start + max_ms)
        end = min(duration_ms, start + target_ms)
        if bounds and end < duration_ms:
            near = min(bounds, key=lambda b: abs(b - end))
            # Snap only to a boundary that leaves a window worth sending.
            if abs(near - end) <= snap_tol_ms and start + target_ms // 2 <= near <= hard_end:
                end = near
        # Swallow a tail too short to annotate on its own, if max_ms allows it.
        if duration_ms - end < min_tail_ms and duration_ms <= hard_end:
            end = duration_ms
        end = min(end, hard_end)
        if end <= start:  # unreachable for target_ms >= 1; cheap insurance
            break
        out.append(Window(max(0, start - context_ms), start, end))
        start = end
    return out
