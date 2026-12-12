"""Deterministic timing snap to Layer-0 anchors.

v1: nearest onset within tolerances (legacy).
v2: class-aware Hungarian assignment within ±assign_window_ms.

Never invents times; only moves a cue onto an existing anchor.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Optional, Sequence

import numpy as np

from core.schemas import PipelineConfig

LOG = logging.getLogger("visualmellow.annotate.snap")

_BED_TYPES = {"AMBIENCE", "MUSIC", "MOVIE_BGM"}
_SFX_STEMS = {"residual", "effects", "mixture"}  # "effects" is the pre-Stage-4 name
_STOP = {"a", "an", "the", "of", "on", "in", "with", "and", "continuous", "close", "mid", "distant"}


def _nearest(
    anchors: Sequence[dict[str, Any]],
    ms: int,
    *,
    kinds: set[str] | None = None,
    stems: set[str] | None = None,
    tol_ms: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    best = None
    best_d = None
    for a in anchors:
        if kinds and a.get("kind") not in kinds:
            continue
        if stems and a.get("stem") not in stems and a.get("kind") != "speech_start":
            if "speech_start" not in (kinds or set()):
                continue
        d = abs(int(a["t_ms"]) - ms)
        if best is None or d < best_d:
            best, best_d = a, d
    if best is not None and tol_ms is not None and best_d > tol_ms:
        return None
    return best


def _anchor_t_ms(a: dict[str, Any]) -> float:
    if a.get("t_ms_f") is not None:
        return float(a["t_ms_f"])
    return float(a.get("t_ms") or 0)


#: Returned when SED says nothing about an anchor. Also the FLOOR once it does:
#: see _class_match.
_CLASS_MATCH_NEUTRAL = 0.5


def _class_match(cue: dict[str, Any], anchor: dict[str, Any]) -> float:
    """How much the anchor's SED classes support this cue's naming, in [0, 1].

    Enters the cost as ``w_c * (1 - match)``, so higher is cheaper.

    Two things about the scale, both of which were wrong before:

    - An AudioSet label (``"Gunshot, gunfire"``) and a caption (``"a single rifle
      gunshot"``) share one or two words *by construction*, so a Jaccard-style
      ratio tops out near 0.5 — below the 0.5 returned for NO hint. A correct
      class therefore scored **worse than no class at all** (measured: 0.4 vs
      0.5). A shared token is now a full hit, scaled by the class probability.
    - The result is floored at the neutral value, so SED evidence can only help.
      shortcut: no penalty for a non-matching class, because with `eval/gold/`
      empty there is nothing to calibrate one against — and span-attached hints
      mean most anchors in a music passage carry "Music" whatever the cue is.
      Revisit once gold labels exist.
    """
    sed = anchor.get("sed") or []
    if anchor.get("kind") == "sed_event" and anchor.get("prob") is not None:
        sed = list(sed) + [{"class": anchor.get("class"), "prob": anchor.get("prob"), "group": anchor.get("group")}]
    if not sed:
        return _CLASS_MATCH_NEUTRAL  # graceful degrade when SED is unavailable
    text = str(cue.get("audio_class") or cue.get("audio_prompt") or "").lower()
    tokens = {t for t in re.findall(r"[a-z0-9]+", text) if t not in _STOP}
    audio_type = str(cue.get("audio_type") or "").upper()
    best = 0.0
    for s in sed:
        label = str(s.get("class") or s.get("label") or "").lower()
        prob = float(s.get("prob") or 0)
        ltoks = {t for t in re.findall(r"[a-z0-9]+", label) if t not in _STOP}
        hit = 1.0 if (tokens & ltoks) else 0.0
        if not hit:
            # Group-level soft match via the ontology, for labels that share no word.
            group = str(s.get("group") or "")
            if group == "impact" and any(k in text for k in ("hit", "gun", "glass", "bang", "shot", "impact", "punch")):
                hit = 0.6
            elif group == "speech" and audio_type in {"DIALOGUE", "NARRATOR"}:
                hit = 0.8
        best = max(best, prob * hit)
    return float(np.clip(max(best, _CLASS_MATCH_NEUTRAL), 0.0, 1.0))


def _strength_norm(anchor: dict[str, Any]) -> float:
    if anchor.get("strength_norm") is not None:
        return float(anchor["strength_norm"])
    if anchor.get("score") is not None:
        return float(np.clip(anchor["score"], 0, 1))
    if anchor.get("prob") is not None:
        return float(anchor["prob"])
    s = float(anchor.get("strength") or 0)
    return float(np.clip(s / 10.0, 0, 1))


def snap_cue(
    cue: dict[str, Any],
    anchors: Sequence[dict[str, Any]],
    cfg: PipelineConfig,
    duration_ms: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Snap one cue (v1 nearest); return (updated_cue, action_or_None)."""
    a_type = str(cue.get("audio_type") or "").upper()
    start = int(cue.get("start_time_ms") or 0)
    dur = int(cue.get("duration_ms") or 100)
    end = start + dur
    new_start, new_end = start, end
    anchor = None
    large = False
    end_source = "llm"

    if a_type == "SFX":
        anchor = _nearest(anchors, start, kinds={"audio_onset", "sed_event"}, stems={"residual", "effects"}, tol_ms=cfg.snap.sfx_snap_ms)
        if anchor is None:
            anchor = _nearest(anchors, start, kinds={"audio_onset", "sed_event"}, stems={"mixture"}, tol_ms=cfg.snap.sfx_snap_ms)
        if anchor is not None:
            new_start = int(round(_anchor_t_ms(anchor)))
            new_end, end_source = _end_from_anchor(anchor, new_start, dur, cue)
    elif a_type in {"DIALOGUE", "NARRATOR"}:
        anchor = _nearest(anchors, start, kinds={"speech_start"}, tol_ms=cfg.snap.sfx_snap_ms * 2)
        if anchor is not None:
            new_start = int(round(_anchor_t_ms(anchor)))
            if anchor.get("end_ms"):
                new_end = int(anchor["end_ms"])
                end_source = "asr"
            elif anchor.get("t_end_ms_f") is not None:
                new_end = int(round(float(anchor["t_end_ms_f"])))
                end_source = "dsp"
            else:
                new_end = new_start + dur
    elif a_type in _BED_TYPES:
        anchor = _nearest(anchors, start, kinds={"cut", "music_boundary"}, tol_ms=cfg.snap.bed_snap_ms)
        if anchor is not None:
            new_start = int(round(_anchor_t_ms(anchor)))
        if a_type != "MOVIE_BGM":
            end_anchor = _nearest(anchors, end, kinds={"cut", "music_boundary"}, tol_ms=cfg.snap.bed_snap_ms)
            if end_anchor is not None and int(round(_anchor_t_ms(end_anchor))) > new_start + 100:
                new_end = int(round(_anchor_t_ms(end_anchor)))
                end_source = "dsp"
            else:
                new_end = new_start + (end - start)
        else:
            new_end = new_start + dur
    else:
        return cue, None

    new_start = max(0, min(new_start, max(duration_ms - 50, 0)))
    new_end = max(new_start + 50, min(new_end, duration_ms))
    delta = new_start - start
    if abs(delta) > cfg.snap.bed_snap_ms:
        large = True
    if new_start == start and new_end == end:
        if cue.get("anchor_id") is None and anchor is not None:
            cue = dict(cue)
            cue["anchor_id"] = anchor.get("id")
            cue["timing_source"] = anchor.get("timing_source")
            cue["uncertainty_ms"] = anchor.get("uncertainty_ms")
            cue["end_source"] = end_source
        return cue, None

    updated = dict(cue)
    updated["start_time_ms"] = new_start
    updated["end_time_ms"] = new_end
    updated["duration_ms"] = new_end - new_start
    updated["snap_delta_ms"] = delta
    updated["end_source"] = end_source
    if anchor is not None:
        updated["anchor_id"] = anchor.get("id")
        updated["timing_source"] = anchor.get("timing_source")
        updated["uncertainty_ms"] = anchor.get("uncertainty_ms")
    action = {
        "action": "retime",
        "actor": "rule:snap",
        "before": {"start_time_ms": start, "duration_ms": dur, "end_time_ms": end},
        "after": {"start_time_ms": new_start, "duration_ms": new_end - new_start, "end_time_ms": new_end},
        "evidence": {
            "anchor_id": (anchor or {}).get("id"),
            "anchor_t_ms": (anchor or {}).get("t_ms"),
            "delta_ms": delta,
            "large_correction": large,
            "end_source": end_source,
        },
        "reason": f"snapped {a_type} by {delta:+d} ms to nearest anchor",
    }
    return updated, action


#: Which anchor kinds/stems may carry which cue type. Pre-v3 anchors have no
#: ``role`` field, so this is expressed over ``kind``/``stem``; plan stage 3
#: replaces it with ROLE_COMPATIBILITY.
_TYPE_TO_KINDS: dict[str, set[str]] = {
    "SFX": {"audio_onset", "audio_swell", "sed_event"},
    "AMBIENCE": {"audio_onset", "audio_swell", "sed_event", "music_boundary", "cut"},
    "MUSIC": {"audio_onset", "audio_swell", "music_boundary", "sed_event", "cut", "music_gesture"},
    "MOVIE_BGM": {"music_boundary", "cut", "music_gesture", "audio_onset"},
    "DIALOGUE": {"speech_start"},
    "NARRATOR": {"speech_start"},
}


def _role_ok(audio_type: str, anchor: dict[str, Any]) -> bool:
    """Is this anchor an acceptable carrier for a cue of this type?

    Guards the ``anchor_id`` shortcut: the model naming an anchor is useful, the
    model putting a gunshot on a speech anchor is not.

    v3 anchors carry an explicit ``role``, which is authoritative. Older anchors
    have only ``kind``/``stem``, so fall back to those.
    """
    if anchor.get("role"):
        from perception.roles import compatible

        return compatible(audio_type, anchor)
    allowed = _TYPE_TO_KINDS.get(str(audio_type).upper())
    if not allowed:
        return False
    kind = str(anchor.get("kind") or "")
    if kind not in allowed:
        return False
    if str(audio_type).upper() == "SFX" and kind == "audio_onset":
        # An SFX cue should not land on a dialogue-stem onset (a speech syllable).
        return str(anchor.get("stem") or "") != "dialogue"
    return True


def _visual_anchors(anchors: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cuts, flashes and intensity changes — PTS-timed, so DSP still owns time."""
    return [
        a for a in anchors
        if str(a.get("role") or "") == "visual" or str(a.get("stem") or "") == "visual"
    ]


def _seen_on_screen(cue: dict[str, Any]) -> bool:
    """Did the A/V pass actually see this sound happen?

    ``visual_evidence`` is the discriminating field: the audio-only prompt is told
    to leave it empty (it has no picture), so a non-empty value means the pass
    that could see the frames named the same sound. ``cue_trigger`` is required on
    every cue and so says nothing.
    """
    return bool(str(cue.get("visual_evidence") or "").strip())


def _apply_anchor(
    cue: dict[str, Any],
    anchor: dict[str, Any],
    duration_ms: int,
    *,
    source: str,
) -> dict[str, Any]:
    """Move a cue onto ``anchor`` and record how it got there."""
    start = int(cue.get("start_time_ms") or 0)
    dur = int(cue.get("duration_ms") or 100)
    new_start = int(round(_anchor_t_ms(anchor)))
    new_end, end_source = _end_from_anchor(anchor, new_start, dur, cue)
    new_start = max(0, min(new_start, max(duration_ms - 50, 0)))
    new_end = max(new_start + 50, min(new_end, duration_ms))
    updated = dict(cue)
    updated.update(
        start_time_ms=new_start,
        end_time_ms=new_end,
        duration_ms=new_end - new_start,
        snap_delta_ms=new_start - start,
        anchor_id=anchor.get("id"),
        timing_source=anchor.get("timing_source"),
        uncertainty_ms=anchor.get("uncertainty_ms"),
        end_source=end_source,
        assigned_by=source,
    )
    updated.setdefault("audibility", "audible")
    return updated


def _end_from_anchor(anchor: dict[str, Any], new_start: int, dur: int, cue: dict[str, Any]) -> tuple[int, str]:
    event_type = str(cue.get("event_type") or "").upper()
    if event_type in {"CONTINUOUS", "SEGMENT", "GLOBAL"}:
        return new_start + dur, "llm"
    if anchor.get("end_reliable") and anchor.get("t_end_ms_f") is not None:
        return max(new_start + 50, int(round(float(anchor["t_end_ms_f"])))), "dsp"
    if anchor.get("t_end_ms_f") is not None and str(anchor.get("timing_source") or "").startswith("sed"):
        return max(new_start + 50, int(round(float(anchor["t_end_ms_f"])))), "sed"
    return new_start + max(dur, 50), "llm"


def snap_all_v2(
    cues: list[dict[str, Any]],
    anchors: Sequence[dict[str, Any]],
    cfg: PipelineConfig,
    duration_ms: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Class-aware Hungarian assignment for SFX; beds/dialogue use v1 rules."""
    from scipy.optimize import linear_sum_assignment

    actions: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = [None] * len(cues)  # type: ignore
    window = float(getattr(cfg.snap, "assign_window_ms", 400))
    max_cost = float(getattr(cfg.snap, "max_cost", 0.85))
    w_t = float(getattr(cfg.snap, "w_t", 0.45))
    w_c = float(getattr(cfg.snap, "w_c", 0.30))
    w_s = float(getattr(cfg.snap, "w_s", 0.15))
    w_stem = float(getattr(cfg.snap, "w_stem", 0.10))

    # Honour the anchor the model actually chose. The proposer prompt asks it to
    # name a listed anchor_id and let DSP own the timing, then the old code threw
    # that away and re-derived everything from start_time_ms — so a correctly
    # identified anchor could still lose its cue to a louder neighbour.
    by_id = {str(a.get("id")): a for a in anchors if a.get("id")}
    direct = 0
    sfx_idx = []
    for i, cue in enumerate(cues):
        a_type = str(cue.get("audio_type") or "").upper()
        claimed = by_id.get(str(cue.get("anchor_id") or ""))
        if claimed is not None and _role_ok(a_type, claimed):
            out[i] = _apply_anchor(cue, claimed, duration_ms, source="llm_anchor_id")
            action = {
                "cue_id": cue.get("cue_id"),
                "action": "retime",
                "actor": "rule:snap_v2",
                "before": {"start_time_ms": int(cue.get("start_time_ms") or 0)},
                "after": {"start_time_ms": out[i]["start_time_ms"]},
                "evidence": {"anchor_id": claimed.get("id"), "assigned_by": "llm_anchor_id",
                             "delta_ms": out[i].get("snap_delta_ms")},
                "reason": f"model named {claimed.get('id')} and its kind/stem is compatible",
            }
            actions.append(action)
            direct += 1
            continue
        if a_type == "SFX":
            sfx_idx.append(i)
        else:
            updated, action = snap_cue(cue, anchors, cfg, duration_ms)
            out[i] = updated
            if action is not None:
                action["cue_id"] = updated.get("cue_id")
                actions.append(action)

    # Candidates an SFX cue may land on. v3 anchors are filtered by role, so a
    # gunshot can no longer be assigned to a speech syllable or a music-stem onset
    # (the old filter accepted any `audio_onset` and charged a 0.10 stem penalty).
    cand_anchors = [
        a for a in anchors
        if (_role_ok("SFX", a) if a.get("role")
            else a.get("kind") in {"audio_onset", "audio_swell", "sed_event"})
    ]
    vis_anchors = _visual_anchors(anchors)
    # Allow impact_times_ms bursts to share anchors — handled after unique assign.
    if not sfx_idx or not cand_anchors:
        for i in sfx_idx:
            updated, action = snap_cue(cues[i], anchors, cfg, duration_ms)
            out[i] = updated
            if action is not None:
                action["cue_id"] = updated.get("cue_id")
                actions.append(action)
        return out, actions  # type: ignore

    n_c, n_a = len(sfx_idx), len(cand_anchors)
    cost = np.full((n_c, n_a), 1e6, dtype=np.float64)
    for ci, cue_i in enumerate(sfx_idx):
        cue = cues[cue_i]
        start = float(cue.get("start_time_ms") or 0)
        for aj, a in enumerate(cand_anchors):
            at = _anchor_t_ms(a)
            dt = abs(at - start)
            if dt > window:
                continue
            class_m = _class_match(cue, a)
            strength = _strength_norm(a)
            stem_pen = 0.0 if a.get("stem") in _SFX_STEMS or a.get("kind") == "sed_event" else 1.0
            cost[ci, aj] = (
                w_t * (dt / window)
                + w_c * (1.0 - class_m)
                + w_s * (1.0 - strength)
                + w_stem * stem_pen
            )

    ri, ci_a = linear_sum_assignment(cost)
    assigned_anchor = {int(r): int(c) for r, c in zip(ri, ci_a) if cost[r, c] < 1e5}

    used_anchors: set[int] = set()
    for ci, cue_i in enumerate(sfx_idx):
        cue = cues[cue_i]
        start = int(cue.get("start_time_ms") or 0)
        dur = int(cue.get("duration_ms") or 100)
        aj = assigned_anchor.get(ci)
        if aj is None or cost[ci, aj] > max_cost or aj in used_anchors:
            # Visual fallback, before rejecting. A sound the picture shows is not a
            # hallucination just because no onset landed near it: a car engine under
            # a music bed has no sharp attack, and a coincident louder hit takes the
            # one anchor the Hungarian assignment allows. Time it from the visual
            # anchor — a cut/flash/intensity change, PTS-exact — so DSP still owns
            # the timestamp and the audibility stage can grade the claim.
            # shortcut: any visual anchor within the assign window will do; it does
            # not check that the anchor depicts *this* sound. Tighten once Stage 6
            # can grade the span.
            vis = _nearest(vis_anchors, start, tol_ms=int(window)) if _seen_on_screen(cue) else None
            if vis is not None:
                updated = _apply_anchor(cue, vis, duration_ms, source="visual_anchor")
                updated["audibility"] = "visual_support"
                out[cue_i] = updated
                actions.append({
                    "cue_id": cue.get("cue_id"),
                    "action": "retime",
                    "actor": "rule:snap_v2",
                    "before": {"start_time_ms": start, "audibility": cue.get("audibility")},
                    "after": {"start_time_ms": updated["start_time_ms"], "audibility": "visual_support"},
                    "evidence": {
                        "anchor_id": vis.get("id"),
                        "anchor_kind": vis.get("kind"),
                        "assigned_by": "visual_anchor",
                        "delta_ms": updated.get("snap_delta_ms"),
                        "visual_evidence": cue.get("visual_evidence"),
                    },
                    "reason": "no audio anchor free, but the picture shows it; timed from the visual anchor",
                })
                continue
            # Reject → mark not_audible (verifier will soft-reject).
            updated = dict(cue)
            updated["audibility"] = "not_audible"
            updated["snap_rejected"] = True
            updated["snap_cost"] = float(cost[ci, aj]) if aj is not None else None
            out[cue_i] = updated
            actions.append({
                "cue_id": cue.get("cue_id"),
                "action": "snap_reject",
                "actor": "rule:snap_v2",
                "before": {"start_time_ms": start},
                "after": {"audibility": "not_audible"},
                "evidence": {"cost": updated.get("snap_cost"), "max_cost": max_cost},
                "reason": "no class-aware anchor within cost budget",
            })
            continue

        used_anchors.add(aj)
        anchor = cand_anchors[aj]
        new_start = int(round(_anchor_t_ms(anchor)))
        new_end, end_source = _end_from_anchor(anchor, new_start, dur, cue)
        new_start = max(0, min(new_start, max(duration_ms - 50, 0)))
        new_end = max(new_start + 50, min(new_end, duration_ms))
        delta = new_start - start
        updated = dict(cue)
        updated["start_time_ms"] = new_start
        updated["end_time_ms"] = new_end
        updated["duration_ms"] = new_end - new_start
        updated["snap_delta_ms"] = delta
        updated["anchor_id"] = anchor.get("id")
        updated["timing_source"] = anchor.get("timing_source")
        updated["uncertainty_ms"] = anchor.get("uncertainty_ms")
        updated["end_source"] = end_source
        updated["snap_cost"] = float(cost[ci, aj])
        updated["audibility"] = updated.get("audibility") or "audible"
        out[cue_i] = updated
        actions.append({
            "cue_id": cue.get("cue_id"),
            "action": "retime",
            "actor": "rule:snap_v2",
            "before": {"start_time_ms": start, "duration_ms": dur},
            "after": {"start_time_ms": new_start, "duration_ms": new_end - new_start, "end_time_ms": new_end},
            "evidence": {
                "anchor_id": anchor.get("id"),
                "anchor_t_ms": anchor.get("t_ms"),
                "delta_ms": delta,
                "cost": float(cost[ci, aj]),
                "end_source": end_source,
            },
            "reason": f"snap_v2 assigned to {anchor.get('id')} cost={cost[ci, aj]:.3f}",
        })

        # Burst impact_times_ms: snap each listed time without exclusive lock.
        impacts = cue.get("impact_times_ms") or []
        if impacts:
            snapped_impacts = []
            for it in impacts:
                near = _nearest(cand_anchors, int(it), kinds={"audio_onset", "sed_event"}, tol_ms=int(window))
                snapped_impacts.append(int(round(_anchor_t_ms(near))) if near else int(it))
            updated["impact_times_ms"] = snapped_impacts

    n_visual = sum(
        1 for c in out if isinstance(c, dict) and c.get("assigned_by") == "visual_anchor"
    )
    LOG.info(
        "Snap v2: %d via model anchor_id, %d SFX assigned by cost, %d rescued by a visual anchor, %d actions",
        direct, len(used_anchors), n_visual, len(actions),
    )
    return out, actions  # type: ignore


def snap_all(
    cues: list[dict[str, Any]],
    anchors: Sequence[dict[str, Any]],
    cfg: PipelineConfig,
    duration_ms: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Snap every cue; dispatch v1/v2 from config."""
    version = int(getattr(cfg.snap, "version", 1) or 1)
    if version >= 2 and getattr(cfg.flags, "snap_v2", True):
        return snap_all_v2(cues, anchors, cfg, duration_ms)
    out = []
    actions = []
    for cue in cues:
        updated, action = snap_cue(cue, anchors, cfg, duration_ms)
        out.append(updated)
        if action is not None:
            action["cue_id"] = updated.get("cue_id")
            actions.append(action)
    LOG.info("Snap: %d/%d cues retimed", len(actions), len(cues))
    return out, actions
