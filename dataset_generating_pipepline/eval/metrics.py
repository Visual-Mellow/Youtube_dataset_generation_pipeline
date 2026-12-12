"""Onset / offset / event metrics for Layer-0 anchors and cues vs gold.

Two families:

**Anchor metrics** (``onset_errors``, ``precision_recall_at_collar``,
``offset_errors``) score the Layer-0 detector against gold onsets.

**Cue metrics** (``coverage``, ``hallucination_rate``, ``over_rejection_rate``)
score the annotation layer, and exist because precision and recall on anchors
say nothing about the three failures that actually matter for this dataset:
sounds that were never named, sounds named that are not audible, and audible
sounds thrown away. Each needs its own gold track — see ``eval/GOLD_PROTOCOL.md``.

Every rate is reported with a ``jackknife`` band so a single clip cannot look
like a trend.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np


def _onset(e: dict[str, Any]) -> float:
    if e.get("onset_ms") is not None:
        return float(e["onset_ms"])
    if e.get("t_ms_f") is not None:
        return float(e["t_ms_f"])
    return float(e.get("t_ms") or e.get("start_time_ms") or 0)


def _offset(e: dict[str, Any]) -> float | None:
    for key in ("offset_ms", "t_end_ms_f", "end_ms", "end_time_ms"):
        if e.get(key) is not None:
            return float(e[key])
    return None


def hungarian_match(
    pred_ms: Sequence[float],
    gold_ms: Sequence[float],
    collar_ms: float = 50.0,
) -> list[tuple[int, int, float]]:
    """One-to-one matches within collar. Returns (pred_i, gold_j, abs_err)."""
    if not pred_ms or not gold_ms:
        return []
    from scipy.optimize import linear_sum_assignment

    p = np.asarray(pred_ms, dtype=np.float64)
    g = np.asarray(gold_ms, dtype=np.float64)
    cost = np.abs(p[:, None] - g[None, :])
    # Forbid matches beyond collar by large cost.
    big = 1e9
    cost = np.where(cost <= collar_ms, cost, big)
    ri, ci = linear_sum_assignment(cost)
    out: list[tuple[int, int, float]] = []
    for i, j in zip(ri, ci):
        err = float(cost[i, j])
        if err >= big / 2:
            continue
        out.append((int(i), int(j), err))
    return out


def onset_errors(
    pred_events: Sequence[dict[str, Any]],
    gold_events: Sequence[dict[str, Any]],
    collar_ms: float = 200.0,
) -> dict[str, Any]:
    pred = [_onset(e) for e in pred_events]
    gold = [_onset(e) for e in gold_events]
    matches = hungarian_match(pred, gold, collar_ms=collar_ms)
    errs = [m[2] for m in matches]
    n_gold = len(gold)
    n_pred = len(pred)

    def pct_within(tol: float) -> float:
        if not errs:
            return 0.0
        return 100.0 * sum(1 for e in errs if e <= tol) / len(errs)

    return {
        "n_gold": n_gold,
        "n_pred": n_pred,
        "n_matched": len(matches),
        "median_err_ms": float(np.median(errs)) if errs else None,
        "p90_err_ms": float(np.percentile(errs, 90)) if errs else None,
        "mean_err_ms": float(np.mean(errs)) if errs else None,
        "pct_within_20": pct_within(20),
        "pct_within_50": pct_within(50),
        "pct_within_100": pct_within(100),
        "pct_within_200": pct_within(200),
        "errors_ms": errs,
    }


def precision_recall_at_collar(
    pred_events: Sequence[dict[str, Any]],
    gold_events: Sequence[dict[str, Any]],
    collar_ms: float = 50.0,
) -> dict[str, Any]:
    pred = [_onset(e) for e in pred_events]
    gold = [_onset(e) for e in gold_events]
    matches = hungarian_match(pred, gold, collar_ms=collar_ms)
    tp = len(matches)
    fp = len(pred) - tp
    fn = len(gold) - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "collar_ms": collar_ms}


def offset_errors(
    pred_events: Sequence[dict[str, Any]],
    gold_events: Sequence[dict[str, Any]],
    collar_ms: float = 200.0,
) -> dict[str, Any]:
    """Offset error for onset-matched pairs that both have offsets."""
    pred_on = [_onset(e) for e in pred_events]
    gold_on = [_onset(e) for e in gold_events]
    matches = hungarian_match(pred_on, gold_on, collar_ms=collar_ms)
    errs: list[float] = []
    for pi, gi, _ in matches:
        po = _offset(pred_events[pi])
        go = _offset(gold_events[gi])
        if po is None or go is None:
            continue
        errs.append(abs(po - go))
    return {
        "n_pairs": len(errs),
        "median_err_ms": float(np.median(errs)) if errs else None,
        "p90_err_ms": float(np.percentile(errs, 90)) if errs else None,
        "errors_ms": errs,
    }


def event_f1_sed_eval(
    pred_events: Sequence[dict[str, Any]],
    gold_events: Sequence[dict[str, Any]],
    collar_s: float = 0.2,
    class_aware: bool = False,
) -> dict[str, Any]:
    """Optional sed_eval event-based F1. Falls back to collar F1 if unavailable."""
    try:
        import sed_eval
        import dcase_util
    except Exception:
        pr = precision_recall_at_collar(pred_events, gold_events, collar_ms=collar_s * 1000)
        return {"available": False, "fallback_f1": pr["f1"], "class_aware": class_aware, **pr}

    # Minimal sed_eval path: build event lists as seconds.
    ref = dcase_util.containers.MetaDataContainer([
        {
            "event_label": (e.get("label") or e.get("kind") or "event") if class_aware else "event",
            "event_onset": _onset(e) / 1000.0,
            "event_offset": (_offset(e) or (_onset(e) + 50)) / 1000.0,
        }
        for e in gold_events
    ])
    est = dcase_util.containers.MetaDataContainer([
        {
            "event_label": (e.get("label") or e.get("kind") or e.get("audio_class") or "event") if class_aware else "event",
            "event_onset": _onset(e) / 1000.0,
            "event_offset": (_offset(e) or (_onset(e) + 50)) / 1000.0,
        }
        for e in pred_events
    ])
    labels = sorted({x["event_label"] for x in ref} | {x["event_label"] for x in est}) or ["event"]
    evaluator = sed_eval.sound_event.EventBasedMetrics(
        event_label_list=labels,
        t_collar=collar_s,
        percentage_of_length=0.0,
    )
    evaluator.evaluate(reference_event_list=ref, estimated_event_list=est)
    overall = evaluator.results_overall_metrics()
    return {
        "available": True,
        "class_aware": class_aware,
        "f_measure": overall.get("f_measure", {}).get("f_measure"),
        "precision": overall.get("f_measure", {}).get("precision"),
        "recall": overall.get("f_measure", {}).get("recall"),
        "raw": overall,
    }


# ---------------------------------------------------------------------------
# Density and per-role grouping
# ---------------------------------------------------------------------------

def density_per_s(events: Sequence[dict[str, Any]], duration_ms: float) -> float:
    """Events per second — the project's primary noise metric (target 1-4 /s).

    ``tools/diagnose_anchors.py`` treats >8 /s as noisy, and the fused anchor
    list measured 14.3 /s before the detector was replaced.
    """
    if not duration_ms or duration_ms <= 0:
        return 0.0
    return len(events) / (float(duration_ms) / 1000.0)


def _role(e: dict[str, Any]) -> str:
    """Grouping key: anchor ``role`` (v3), else a cue's audio type, else kind.

    ``type`` is what the gold importer writes for an ``EVENT`` row; ``audio_type``
    is what a cue carries; ``kind`` is what pre-v3 anchors carry.
    """
    for key in ("role", "audio_type", "type", "kind"):
        value = e.get(key)
        if value:
            return str(value)
    return "unknown"


def group_by_role(events: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        out.setdefault(_role(e), []).append(dict(e))
    return out


def summarize_by_role(
    pred_events: Sequence[dict[str, Any]],
    gold_events: Sequence[dict[str, Any]],
    *,
    duration_ms: float | None = None,
    collar_ms: float = 50.0,
) -> dict[str, Any]:
    """Precision / recall / density per role.

    Roles are scored independently because the failure modes differ: a flood of
    speech-syllable anchors and a flood of SFX anchors have the same global
    density but very different consequences for cue naming.
    """
    pred_groups = group_by_role(pred_events)
    gold_groups = group_by_role(gold_events)
    roles = sorted(set(pred_groups) | set(gold_groups))
    # Gold uses audio_type names (SFX, DIALOGUE); pre-v3 anchors carry kinds
    # (audio_onset, speech_start). When the two vocabularies do not intersect at
    # all, a per-role precision/recall is not a measurement of anything, so
    # report density only and say so rather than printing a confident 0.000.
    comparable = bool(set(pred_groups) & set(gold_groups))
    out: dict[str, Any] = {}
    for role in roles:
        p = pred_groups.get(role, [])
        g = gold_groups.get(role, [])
        if comparable:
            row = precision_recall_at_collar(p, g, collar_ms=collar_ms)
        else:
            row = {"precision": None, "recall": None, "f1": None,
                   "tp": 0, "fp": 0, "fn": 0, "collar_ms": collar_ms}
        row["comparable"] = comparable
        row["n_pred"] = len(p)
        row["n_gold"] = len(g)
        if duration_ms:
            row["density_per_s"] = density_per_s(p, duration_ms)
        out[role] = row
    return out


# ---------------------------------------------------------------------------
# Cue-layer metrics
# ---------------------------------------------------------------------------

def _span(e: dict[str, Any]) -> tuple[float, float]:
    start = _onset(e)
    end = _offset(e)
    return start, (end if end is not None and end > start else start + 50.0)


def _overlaps(a: dict[str, Any], b: dict[str, Any], pad_ms: float = 0.0) -> bool:
    a0, a1 = _span(a)
    b0, b1 = _span(b)
    return (a0 - pad_ms) < b1 and (b0 - pad_ms) < a1


def coverage(
    cues: Sequence[dict[str, Any]],
    gold_events: Sequence[dict[str, Any]],
    *,
    pad_ms: float = 200.0,
) -> dict[str, Any]:
    """Share of gold events that fall inside some kept cue's span.

    The headline "did we cover every audible sound" number. Distinct from recall
    on anchors: a sound can be anchored correctly and still never be named.
    """
    if not gold_events:
        return {"coverage": None, "n_gold": 0, "n_covered": 0, "uncovered": []}
    covered = 0
    uncovered: list[dict[str, Any]] = []
    for g in gold_events:
        g_on = _onset(g)
        hit = any(
            (_span(c)[0] - pad_ms) <= g_on <= (_span(c)[1] + pad_ms) for c in cues
        )
        if hit:
            covered += 1
        else:
            uncovered.append({"onset_ms": g_on, "label": g.get("label") or g.get("type")})
    return {
        "coverage": covered / len(gold_events),
        "n_gold": len(gold_events),
        "n_covered": covered,
        "uncovered": uncovered,
    }


def hallucination_rate(
    cues: Sequence[dict[str, Any]],
    silent_entries: Sequence[dict[str, Any]],
    gold_events: Sequence[dict[str, Any]],
    *,
    collar_ms: float = 400.0,
    grades: Sequence[str] = ("confirmed",),
) -> dict[str, Any]:
    """Share of high-confidence cues that describe something visible but silent.

    A cue counts as hallucinated when it overlaps a ``SILENT`` gold region (a
    visible source with no sound) and no gold ``EVENT`` sits within ``collar_ms``.
    Restricted to ``grades`` because a cue the pipeline already flagged as
    unverified is not a false claim — it is a labelled hypothesis.
    """
    pool = [
        c for c in cues
        if not grades or str(c.get("audibility_grade") or "confirmed") in set(grades)
    ]
    if not pool or not silent_entries:
        return {
            "hallucination_rate": None if not pool else 0.0,
            "n_scored": len(pool),
            "n_hallucinated": 0,
            "offenders": [],
            "note": "no SILENT gold regions" if not silent_entries else None,
        }
    gold_on = [_onset(g) for g in gold_events]
    offenders: list[dict[str, Any]] = []
    for c in pool:
        if not any(_overlaps(c, s) for s in silent_entries):
            continue
        c_on = _onset(c)
        if any(abs(c_on - g) <= collar_ms for g in gold_on):
            continue  # a real sound happens there too
        offenders.append({
            "cue_id": c.get("cue_id"),
            "onset_ms": c_on,
            "audio_class": c.get("audio_class"),
        })
    return {
        "hallucination_rate": len(offenders) / len(pool),
        "n_scored": len(pool),
        "n_hallucinated": len(offenders),
        "offenders": offenders,
    }


def over_rejection_rate(
    kept_cues: Sequence[dict[str, Any]],
    rejected_cues: Sequence[dict[str, Any]],
    gold_events: Sequence[dict[str, Any]],
    *,
    collar_ms: float = 200.0,
) -> dict[str, Any]:
    """Share of gold events that appear only among rejected cues.

    The user-facing complaint "some rejected cues should not be rejected", as a
    number. A gold event counts as over-rejected when a rejected cue sits within
    ``collar_ms`` of it and no kept cue does.
    """
    if not gold_events:
        return {"over_rejection_rate": None, "n_gold": 0, "n_over_rejected": 0, "offenders": []}
    kept_on = [_onset(c) for c in kept_cues]
    rej = [(c, _onset(c)) for c in rejected_cues]
    offenders: list[dict[str, Any]] = []
    for g in gold_events:
        g_on = _onset(g)
        if any(abs(g_on - k) <= collar_ms for k in kept_on):
            continue
        near = [c for c, t in rej if abs(g_on - t) <= collar_ms]
        if near:
            offenders.append({
                "onset_ms": g_on,
                "gold_label": g.get("label") or g.get("type"),
                "rejected_cue_ids": [c.get("cue_id") for c in near],
                "reject_reasons": sorted({str(c.get("reject_reason") or "?") for c in near}),
            })
    return {
        "over_rejection_rate": len(offenders) / len(gold_events),
        "n_gold": len(gold_events),
        "n_over_rejected": len(offenders),
        "offenders": offenders,
    }


def gesture_pr(
    pred_gestures: Sequence[dict[str, Any]],
    gold_gestures: Sequence[dict[str, Any]],
    *,
    collar_ms: float = 2000.0,
    kind_aware: bool = False,
) -> dict[str, Any]:
    """Music-gesture precision / recall at a bar-scale collar.

    ``collar_ms`` defaults to roughly one bar at 120 BPM. Gestures are judged far
    more loosely than SFX onsets because a drop's perceived moment is genuinely
    spread over a beat or two.
    """
    if kind_aware:
        kinds = sorted({str(g.get("kind")) for g in pred_gestures} | {str(g.get("kind")) for g in gold_gestures})
        rows = {}
        for k in kinds:
            rows[k] = precision_recall_at_collar(
                [g for g in pred_gestures if str(g.get("kind")) == k],
                [g for g in gold_gestures if str(g.get("kind")) == k],
                collar_ms=collar_ms,
            )
        return {"per_kind": rows, "collar_ms": collar_ms}
    return precision_recall_at_collar(pred_gestures, gold_gestures, collar_ms=collar_ms)


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------

def jackknife(
    clip_summaries: Sequence[dict[str, Any]],
    fn: Callable[[Sequence[dict[str, Any]]], float | None],
) -> dict[str, Any]:
    """Leave-one-clip-out band for an aggregate statistic.

    With a dozen gold clips a single unusual clip moves any pooled rate several
    points, so a bare number invites reading noise as progress. ``lo``/``hi`` are
    the extremes over all leave-one-out refits; treat a change inside that band
    as no change.
    """
    rows = list(clip_summaries)
    full = fn(rows)
    if len(rows) < 2 or full is None:
        return {"value": full, "lo": full, "hi": full, "n": len(rows), "note": "need >=2 clips for a band"}
    loo: list[float] = []
    for i in range(len(rows)):
        v = fn(rows[:i] + rows[i + 1 :])
        if v is not None:
            loo.append(float(v))
    if not loo:
        return {"value": full, "lo": full, "hi": full, "n": len(rows)}
    return {
        "value": float(full),
        "lo": float(min(loo)),
        "hi": float(max(loo)),
        "n": len(rows),
        "half_width": float((max(loo) - min(loo)) / 2.0),
    }


def summarize_clip(
    pred_events: Sequence[dict[str, Any]],
    gold_events: Sequence[dict[str, Any]],
    *,
    duration_ms: float | None = None,
    cues: Sequence[dict[str, Any]] | None = None,
    rejected_cues: Sequence[dict[str, Any]] | None = None,
    silent_entries: Sequence[dict[str, Any]] | None = None,
    gold_gestures: Sequence[dict[str, Any]] | None = None,
    pred_gestures: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Anchor metrics always; cue and gesture metrics when those inputs exist."""
    out: dict[str, Any] = {
        "onset": onset_errors(pred_events, gold_events),
        "pr50": precision_recall_at_collar(pred_events, gold_events, 50.0),
        "offset": offset_errors(pred_events, gold_events),
        "event_f1_agnostic": event_f1_sed_eval(pred_events, gold_events, class_aware=False),
        "event_f1_class": event_f1_sed_eval(pred_events, gold_events, class_aware=True),
        "by_role": summarize_by_role(pred_events, gold_events, duration_ms=duration_ms),
    }
    if duration_ms:
        out["density_per_s"] = density_per_s(pred_events, duration_ms)
    if cues is not None:
        out["coverage"] = coverage(cues, gold_events)
        out["hallucination"] = hallucination_rate(cues, silent_entries or [], gold_events)
        out["over_rejection"] = over_rejection_rate(cues, rejected_cues or [], gold_events)
    if gold_gestures is not None and pred_gestures is not None:
        out["gestures"] = gesture_pr(pred_gestures, gold_gestures)
    return out


def _pool_counts(rows: Sequence[dict[str, Any]], key: str) -> tuple[int, int, int]:
    tp = fp = fn = 0
    for s in rows:
        pr = s.get(key) or {}
        tp += int(pr.get("tp") or 0)
        fp += int(pr.get("fp") or 0)
        fn += int(pr.get("fn") or 0)
    return tp, fp, fn


def _ratio(rows: Sequence[dict[str, Any]], section: str, num: str, den: str) -> float | None:
    """Pool a rate by summing numerators and denominators, not by averaging rates."""
    n = d = 0
    for s in rows:
        blk = s.get(section) or {}
        n += int(blk.get(num) or 0)
        d += int(blk.get(den) or 0)
    return (n / d) if d else None


def aggregate(clip_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool anchor and cue metrics across clips, with leave-one-out bands.

    Rates are pooled over summed counts rather than averaged per clip, so a clip
    with three gold events does not weigh as much as one with sixty.
    """
    rows = list(clip_summaries)
    all_errs: list[float] = []
    for s in rows:
        all_errs.extend(s.get("onset", {}).get("errors_ms") or [])
    tp, fp, fn = _pool_counts(rows, "pr50")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    def pct(tol: float) -> float:
        if not all_errs:
            return 0.0
        return 100.0 * sum(1 for e in all_errs if e <= tol) / len(all_errs)

    def _prec(rs: Sequence[dict[str, Any]]) -> float | None:
        a, b, _ = _pool_counts(rs, "pr50")
        return (a / (a + b)) if (a + b) else None

    def _rec(rs: Sequence[dict[str, Any]]) -> float | None:
        a, _, c = _pool_counts(rs, "pr50")
        return (a / (a + c)) if (a + c) else None

    densities = [float(s["density_per_s"]) for s in rows if s.get("density_per_s") is not None]

    out: dict[str, Any] = {
        "n_clips": len(rows),
        "n_matched_onsets": len(all_errs),
        "median_onset_err_ms": float(np.median(all_errs)) if all_errs else None,
        "p90_onset_err_ms": float(np.percentile(all_errs, 90)) if all_errs else None,
        "pct_within_20": pct(20),
        "pct_within_50": pct(50),
        "pct_within_100": pct(100),
        "pct_within_200": pct(200),
        "precision_50": prec,
        "recall_50": rec,
        "f1_50": f1,
        "precision_50_band": jackknife(rows, _prec),
        "recall_50_band": jackknife(rows, _rec),
        "median_density_per_s": float(np.median(densities)) if densities else None,
        "max_density_per_s": float(max(densities)) if densities else None,
    }

    # Cue-layer rates, present only when the clips carried cues.
    if any("coverage" in s for s in rows):
        out["coverage"] = _ratio(rows, "coverage", "n_covered", "n_gold")
        out["coverage_band"] = jackknife(rows, lambda rs: _ratio(rs, "coverage", "n_covered", "n_gold"))
    if any("hallucination" in s for s in rows):
        out["hallucination_rate"] = _ratio(rows, "hallucination", "n_hallucinated", "n_scored")
        out["hallucination_band"] = jackknife(
            rows, lambda rs: _ratio(rs, "hallucination", "n_hallucinated", "n_scored")
        )
    if any("over_rejection" in s for s in rows):
        out["over_rejection_rate"] = _ratio(rows, "over_rejection", "n_over_rejected", "n_gold")
        out["over_rejection_band"] = jackknife(
            rows, lambda rs: _ratio(rs, "over_rejection", "n_over_rejected", "n_gold")
        )
    return out


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------

#: Targets from the plan. ``None`` on either side means unbounded.
GATE_TARGETS: dict[str, tuple[float | None, float | None]] = {
    # metric: (min, max)
    "recall_50": (0.85, None),
    "precision_50": (0.60, None),
    "median_onset_err_ms": (None, 15.0),
    "p90_onset_err_ms": (None, 40.0),
    "max_density_per_s": (None, 4.0),
    "coverage": (0.80, None),
    "hallucination_rate": (None, 0.05),
    "over_rejection_rate": (None, 0.10),
}


def check_gate(
    agg: dict[str, Any],
    *,
    targets: dict[str, tuple[float | None, float | None]] | None = None,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare an aggregate against absolute targets and an optional baseline.

    A metric absent from ``agg`` is skipped rather than failed, so the gate is
    usable before the cue layer and the gesture track exist. A regression against
    ``baseline`` is only reported when it exceeds that metric's jackknife
    half-width, so noise between runs does not block a stage.
    """
    targets = targets or GATE_TARGETS
    checks: list[dict[str, Any]] = []
    for metric, (lo, hi) in targets.items():
        value = agg.get(metric)
        if value is None:
            checks.append({"metric": metric, "status": "skip", "reason": "not measured"})
            continue
        v = float(value)
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        row = {"metric": metric, "value": v, "min": lo, "max": hi,
               "status": "pass" if ok else "fail"}
        band = agg.get(f"{metric.replace('_rate', '')}_band") or agg.get(f"{metric}_band")
        if baseline is not None and baseline.get(metric) is not None:
            base = float(baseline[metric])
            half = float((band or {}).get("half_width") or 0.0)
            worse_is_higher = hi is not None
            delta = v - base
            regressed = (delta > half) if worse_is_higher else (delta < -half)
            row["baseline"] = base
            row["delta"] = delta
            row["regressed"] = bool(regressed)
            if regressed:
                row["status"] = "regressed"
        checks.append(row)
    failed = [c for c in checks if c["status"] in {"fail", "regressed"}]
    return {
        "passed": not failed,
        "n_checked": sum(1 for c in checks if c["status"] != "skip"),
        "n_failed": len(failed),
        "checks": checks,
    }
