"""Evaluate Layer-0 anchors and annotated cues against gold labels.

    # anchors only
    python -m eval.run_eval --features-dir ../Dataset/extracted/features --level high

    # with the cue layer, enforcing the plan's targets
    python -m eval.run_eval --features-dir ../Dataset/extracted/features --level high \\
        --cues --gate --baseline eval/baseline_stage1.json

``--gate`` exits non-zero when a target is missed or a metric has regressed past
its jackknife band against ``--baseline``, so a stage cannot ship on a hunch.
Freeze a baseline per stage with ``--save-baseline``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.metrics import GATE_TARGETS, aggregate, check_gate, summarize_clip

#: Anchor kinds that represent an audible event. ``audio_swell`` is the
#: slow-attack class (risers, whooshes, fade-in ambience) that anchors v3 emits
#: and the older detectors could not represent at all.
AUDIO_KINDS = {"audio_onset", "audio_swell", "speech_start", "sed_event", "music_boundary"}


def _load_gold(gold_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not gold_dir.is_dir():
        return out
    for path in sorted(gold_dir.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        cid = str(doc.get("clip_id") or path.stem)
        out[cid] = doc
        if "/" in cid:
            out[cid.split("/")[-1]] = doc
            out[cid.replace("/", "_")] = doc
    return out


def _pred_from_anchors(anchors_doc: dict[str, Any], *, audio_only: bool = True) -> list[dict[str, Any]]:
    preds = []
    for a in anchors_doc.get("anchors") or []:
        kind = a.get("kind")
        if audio_only and kind not in AUDIO_KINDS:
            continue
        preds.append({
            "label": kind,
            "onset_ms": a.get("t_ms_f", a.get("t_ms")),
            "offset_ms": a.get("t_end_ms_f", a.get("end_ms")),
            "kind": kind,
            **{k: a.get(k) for k in ("id", "stem", "score", "role", "prominence_db", "shape") if k in a},
        })
    return preds


def _resolve_clip_keys(gold_key: str, features_dir: Path) -> tuple[str, str] | None:
    """Map gold clip_id → (video_id, clip_id)."""
    if "/" in gold_key:
        vid, cid = gold_key.split("/", 1)
        if (features_dir / vid / cid).is_dir():
            return vid, cid
    if "_" in gold_key:
        parts = gold_key.rsplit("_", 1)
        if len(parts) == 2 and (features_dir / parts[0] / parts[1]).is_dir():
            return parts[0], parts[1]
        for vid in features_dir.iterdir() if features_dir.is_dir() else []:
            if not vid.is_dir():
                continue
            for cand in (gold_key, gold_key.replace(vid.name + "_", "")):
                if (vid / cand).is_dir():
                    return vid.name, cand
                if gold_key.startswith(vid.name + "_"):
                    rest = gold_key[len(vid.name) + 1 :]
                    if (vid / rest).is_dir():
                        return vid.name, rest
    if features_dir.is_dir():
        for vid in features_dir.iterdir():
            if (vid / gold_key).is_dir():
                return vid.name, gold_key
    return None


def _anchors_path(base: Path, level: str) -> Path | None:
    """Per-level perception dir (v3) if present, else the shared legacy one."""
    for cand in (base / "perception" / level / "anchors.json", base / "perception" / "anchors.json"):
        if cand.is_file():
            return cand
    return None


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _empty_result(args: argparse.Namespace, stamp: str) -> dict[str, Any]:
    return {
        "timestamp": stamp,
        "level": args.level,
        "anchor_version": args.anchor_version,
        "n_gold_files": 0,
        "message": "no gold",
        "aggregate": aggregate([]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--gold-dir", type=Path, default=Path(__file__).resolve().parent / "gold")
    ap.add_argument("--level", default="high", choices=("low", "high"))
    ap.add_argument("--anchor-version", type=int, default=3, choices=(1, 2, 3))
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--cues", action="store_true",
                    help="also score the annotation layer (coverage / hallucination / over-rejection)")
    ap.add_argument("--gate", action="store_true", help="enforce targets; exit 1 on failure")
    ap.add_argument("--baseline", type=Path, default=None,
                    help="previous results JSON to check for regressions")
    ap.add_argument("--save-baseline", type=Path, default=None,
                    help="write this run's aggregate as a baseline")
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    gold = _load_gold(args.gold_dir)
    if not gold:
        print(f"No gold labels found in {args.gold_dir}")
        print("  1. template : python -m eval.make_gold_template ...")
        print("  2. label    : see eval/GOLD_PROTOCOL.md")
        print("  3. import   : python -m eval.import_audacity ...")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out = args.out_dir / f"{stamp}_v{args.anchor_version}_{args.level}.json"
        out.write_text(json.dumps(_empty_result(args, stamp), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote empty baseline → {out}")
        # No gold is not a gate failure: it is a missing measurement.
        return 0

    clip_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for key, gdoc in gold.items():
        cid = str(gdoc.get("clip_id") or key)
        if cid in seen:
            continue
        seen.add(cid)
        resolved = _resolve_clip_keys(cid, args.features_dir)
        if resolved is None:
            print(f"SKIP (features missing): {cid}")
            continue
        vid, clip = resolved
        base = args.features_dir / vid / clip
        anchors_path = _anchors_path(base, args.level)
        if anchors_path is None:
            print(f"SKIP (no anchors): {vid}/{clip}")
            continue
        anchors = _load_json(anchors_path)
        pred = _pred_from_anchors(anchors)
        gold_events = gdoc.get("events") or []
        duration_ms = gdoc.get("duration_ms") or anchors.get("clip_duration_ms")

        kwargs: dict[str, Any] = {"duration_ms": duration_ms}
        if args.cues:
            ann = base / "annotations" / args.level
            cue_doc = _load_json(ann / "cue_annotations.json")
            rej_doc = _load_json(ann / "rejected_cues.json")
            kwargs.update(
                cues=cue_doc.get("cues") or [],
                rejected_cues=(rej_doc.get("cues") if rej_doc else None) or cue_doc.get("rejected_cues") or [],
                silent_entries=gdoc.get("silent") or [],
            )
            gest = _load_json(ann / "music_gestures.json")
            if gdoc.get("gestures") is not None and gest:
                kwargs.update(
                    gold_gestures=gdoc.get("gestures") or [],
                    pred_gestures=gest.get("gestures") or [],
                )

        summary = summarize_clip(pred, gold_events, **kwargs)
        summary.update(
            clip_id=f"{vid}/{clip}",
            schema_version=anchors.get("schema_version"),
            stratum=gdoc.get("stratum"),
            n_pred=len(pred),
            n_gold=len(gold_events),
        )
        clip_rows.append(summary)

        onset = summary["onset"]
        line = (
            f"{vid}/{clip}: matched={onset['n_matched']}/{onset['n_gold']} "
            f"med={onset['median_err_ms']} F1@50={summary['pr50']['f1']:.3f}"
        )
        if summary.get("density_per_s") is not None:
            line += f" density={summary['density_per_s']:.2f}/s"
        if summary.get("coverage", {}).get("coverage") is not None:
            line += f" coverage={summary['coverage']['coverage']:.2f}"
        print(line)

    if not clip_rows:
        print("\nNo clips could be scored (gold exists but no matching anchors).")
        return 1 if args.gate else 0

    agg = aggregate(clip_rows)
    print("\n=== Aggregate ===")
    for k, v in agg.items():
        if k.endswith("_band") and isinstance(v, dict):
            if v.get("value") is not None:
                print(f"  {k}: {v['value']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] n={v['n']}")
            continue
        print(f"  {k}: {v}")

    # Per-role breakdown, pooled across clips.
    roles: dict[str, dict[str, Any]] = {}
    any_comparable = False
    for s in clip_rows:
        for role, row in (s.get("by_role") or {}).items():
            acc = roles.setdefault(role, {"tp": 0, "fp": 0, "fn": 0, "n_pred": 0, "n_gold": 0})
            for k in ("tp", "fp", "fn", "n_pred", "n_gold"):
                acc[k] += int(row.get(k) or 0)
            any_comparable = any_comparable or bool(row.get("comparable"))
    if roles:
        print("\n=== Per role (pooled) ===")
        print(f"  {'role':22s} {'n_pred':>7s} {'n_gold':>7s} {'prec':>6s} {'rec':>6s}")
        for role, acc in sorted(roles.items()):
            if any_comparable:
                p = acc["tp"] / (acc["tp"] + acc["fp"]) if (acc["tp"] + acc["fp"]) else 0.0
                r = acc["tp"] / (acc["tp"] + acc["fn"]) if (acc["tp"] + acc["fn"]) else 0.0
                cells = f"{p:6.3f} {r:6.3f}"
            else:
                cells = f"{'-':>6s} {'-':>6s}"
            print(f"  {role:22s} {acc['n_pred']:7d} {acc['n_gold']:7d} {cells}")
        if not any_comparable:
            print("  (gold labels carry audio types, anchors carry kinds: no shared role")
            print("   vocabulary yet, so per-role precision/recall is not measurable.")
            print("   It becomes meaningful once anchors emit a `role` field.)")

    baseline_agg = None
    if args.baseline and args.baseline.is_file():
        base_doc = _load_json(args.baseline)
        baseline_agg = base_doc.get("aggregate") or base_doc

    gate = check_gate(agg, targets=GATE_TARGETS, baseline=baseline_agg)
    print("\n=== Gate ===")
    for c in gate["checks"]:
        if c["status"] == "skip":
            print(f"  -    {c['metric']:24s} (not measured)")
            continue
        mark = {"pass": "PASS", "fail": "FAIL", "regressed": "REGR"}[c["status"]]
        bound = f"min {c['min']}" if c["min"] is not None else f"max {c['max']}"
        extra = ""
        if "baseline" in c:
            extra = f"  (baseline {c['baseline']:.3f}, delta {c['delta']:+.3f})"
        print(f"  {mark} {c['metric']:24s} {c['value']:.3f}  [{bound}]{extra}")
    print(f"  => {gate['n_checked']} checked, {gate['n_failed']} failed")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "timestamp": stamp,
        "level": args.level,
        "anchor_version": args.anchor_version,
        "features_dir": str(args.features_dir),
        "gold_dir": str(args.gold_dir),
        "scored_cues": bool(args.cues),
        "aggregate": agg,
        "gate": gate,
        "clips": clip_rows,
    }
    out = args.out_dir / f"{stamp}_v{args.anchor_version}_{args.level}.json"
    out.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nWrote {out}")

    if args.save_baseline:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(
            json.dumps({"timestamp": stamp, "aggregate": agg}, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote baseline → {args.save_baseline}")

    if args.gate and not gate["passed"]:
        print("\nGATE FAILED")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
