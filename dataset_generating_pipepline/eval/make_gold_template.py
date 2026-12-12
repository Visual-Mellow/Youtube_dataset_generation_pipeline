"""Seed an Audacity label track for hand-labelling, so gold is corrected not written.

Rows come from the model-free detector (measured at 93.2 % recall on a real film
mix, 0.5 ms median timing error) and are emitted as **editable** ``EVENT|`` rows
with a ``?`` placeholder description. The labeller fixes a time, names the sound,
or deletes the row — far less work than placing every onset by hand.

Reference rows the importer ignores are also written:

- ``ANCHOR|`` — what the pipeline's own Layer-0 currently produces, for comparison
- ``CUE|``    — what Gemini named last run, so you can see where it went wrong

A measured header (density, tempo, beat confidence, cut count, loudness) is written
as ``#`` comments so you can pick the clip's stratum from numbers instead of a guess.

Usage::

    # one clip, seeded from the clip's own audio
    python -m eval.make_gold_template --video-id JKa05nyUmuQ --clip-id clip_003

    # a whole gold set in one go, with suggested strata
    python -m eval.make_gold_template --batch --limit 12

Then label per ``eval/GOLD_PROTOCOL.md`` and import with ``eval.import_audacity``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Seeds below this prominence over the running bed are usually bed texture, not
#: events. 6 dB gives ~1.2 seeds/s on real material, a sane starting density for
#: a human to correct upward.
SEED_PROMINENCE_DB = 6.0
SEED_NMS_MS = 80.0

#: Clips shorter than this are segmentation stubs, not material worth labelling.
#: They exist because the current tail-merge rule emits a remainder instead of
#: absorbing it (one real clip is 0.92 s long). Plan stage 5 fixes the cause.
MIN_CLIP_S = 5.0


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _find_clip_media(repo_root: Path, video_id: str, clip_id: str) -> Path | None:
    """The clip's own audio source: raw_videos first, then the published copy."""
    cands = [
        repo_root / "Dataset" / "raw_videos" / video_id / f"{clip_id}.mp4",
        repo_root / "Dataset" / "videos" / f"{video_id}_{clip_id}.mp4",
    ]
    for c in cands:
        if c.is_file():
            return c
    return None


def profile_clip(media: Path, *, music_stem: Path | None = None) -> dict[str, Any]:
    """Cheap, model-free measurements that inform the stratum choice.

    Beat tracking runs on ``music_stem`` when one exists. It matters a lot: on
    real clips the music stem reports ``confidence="clear"`` (pulse_clarity 0.38)
    where the mixture reports ``weak`` (0.24) or ``none``. A grid read off the
    mixture is not a grid, and any cut-on-beat rate computed against it is noise.
    """
    from perception import earshot_io as E

    out: dict[str, Any] = {"media": str(media)}
    if not E.available():
        out["error"] = "earshot unavailable"
        return out
    x = E.load_48k(media)
    dur_s = len(x) / E.SR
    raw = E.detect_events(x)
    seeds = E.detect_events(x, min_prominence_db=SEED_PROMINENCE_DB, nms_ms=SEED_NMS_MS)

    grid_source = "mixture"
    grid_input = E.to_mono(x)
    if music_stem is not None and music_stem.is_file():
        try:
            grid_input = E.to_mono(E.load_48k(music_stem))
            grid_source = "music_stem"
        except Exception:
            grid_source = "mixture"
    grid = E.music_grid(grid_input)
    out["grid_source"] = grid_source
    try:
        meas = E.measure(media, music=True, light=True)
    except Exception:
        meas = {}
    out.update(
        duration_s=round(dur_s, 2),
        n_events_raw=len(raw),
        density_raw_per_s=round(len(raw) / dur_s, 2) if dur_s else None,
        n_seeds=len(seeds),
        density_seeds_per_s=round(len(seeds) / dur_s, 2) if dur_s else None,
        n_swells=sum(1 for e in seeds if e.get("shape") == "swell"),
        tempo=grid.get("tempo"),
        tempo_alt=grid.get("tempo_alt"),
        pulse_clarity=grid.get("pulse_clarity"),
        beat_confidence=grid.get("confidence"),
        n_downbeats=len(grid.get("downbeats") or []),
        lufs=meas.get("lufs"),
        lra_lu=meas.get("lra_lu"),
        brightness_hz=meas.get("brightness_hz"),
        key=(meas.get("key") or [{}])[0].get("key") if meas.get("key") else None,
    )
    return out


def suggest_stratum(profile: dict[str, Any], anchors_doc: dict[str, Any] | None) -> str:
    """A measured hint, not a verdict — the labeller overrides it.

    Deliberately crude: beat confidence plus event density plus cut rate. The
    real beat-sync decision needs the chance baseline (plan stage 8); this only
    has to spread 12 clips across four buckets.
    """
    density = float(profile.get("density_seeds_per_s") or 0)
    beat_conf = str(profile.get("beat_confidence") or "none")
    n_cuts = 0
    if anchors_doc:
        n_cuts = sum(1 for a in anchors_doc.get("anchors") or [] if a.get("kind") == "cut")
    dur = float(profile.get("duration_s") or 30) or 30
    cuts_per_s = n_cuts / dur

    clarity = float(profile.get("pulse_clarity") or 0.0)
    on_stem = profile.get("grid_source") == "music_stem"

    # A readable pulse plus fast cutting is the beat-sync signature. Require the
    # grid to come from a music stem, because a mixture grid is not trustworthy.
    if on_stem and (beat_conf == "clear" or clarity >= 0.30) and cuts_per_s >= 0.25:
        return "beat_sync"
    if density >= 1.4 or cuts_per_s >= 0.45:
        return "action"
    if density < 0.7:
        return "ambience"
    return "dialogue"


def build_labels(
    *,
    seeds: list[dict[str, Any]],
    anchors_doc: dict[str, Any] | None,
    cue_doc: dict[str, Any] | None,
    describe_hints: dict[int, str] | None = None,
) -> list[tuple[float, float, str]]:
    """Editable ``EVENT|`` seeds first, then ignored reference rows."""
    rows: list[tuple[float, float, str]] = []

    for i, e in enumerate(seeds):
        t0 = float(e.get("t") or 0.0)
        length_ms = float(e.get("length_ms") or 50.0)
        t1 = t0 + max(0.05, length_ms / 1000.0)
        shape = e.get("shape") or "hit"
        hint = (describe_hints or {}).get(i)
        # A swell is a slow-attack sound: riser, whoosh, fade-in bed.
        kind = "AMBIENCE" if shape == "swell" and length_ms >= 800 else "SFX"
        desc = hint or "?"
        note = f"[{shape} {e.get('band')} prom={float(e.get('prominence_db') or 0):.0f}dB]"
        rows.append((t0, t1, f"EVENT|{kind}|{desc} {note}"))

    if anchors_doc:
        for a in anchors_doc.get("anchors") or []:
            t0 = float(a.get("t_ms_f") if a.get("t_ms_f") is not None else a.get("t_ms") or 0) / 1000.0
            t1_raw = a.get("t_end_ms_f") if a.get("t_end_ms_f") is not None else a.get("end_ms")
            t1 = float(t1_raw) / 1000.0 if t1_raw is not None else t0 + 0.05
            if t1 <= t0:
                t1 = t0 + 0.05
            label = f"ANCHOR|{a.get('kind', 'anchor')}|{a.get('stem') or ''}|{a.get('id', '')}"
            rows.append((t0, t1, label))

    if cue_doc:
        for c in cue_doc.get("cues") or []:
            t0 = float(c.get("start_time_ms") or 0) / 1000.0
            end = c.get("end_time_ms") or ((c.get("start_time_ms") or 0) + (c.get("duration_ms") or 50))
            t1 = float(end) / 1000.0
            if t1 <= t0:
                t1 = t0 + 0.05
            cls = (c.get("audio_class") or c.get("audio_prompt") or "cue").replace("\t", " ")[:80]
            rows.append((t0, t1, f"CUE|{c.get('audio_type', '')}|{cls}"))

    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


HEADER = """\
# Gold label template — EDIT THIS FILE. See eval/GOLD_PROTOCOL.md
#
# EVENT| rows below are DETECTOR SEEDS, not truth. Your job:
#   - replace every "?" with what you actually hear (source, material, action)
#   - fix the start time (zoom to 10 ms; this set measures timing to ~15 ms)
#   - DELETE rows that are not a distinct sound (very common, and a valid edit)
#   - ADD the sounds the detector missed
#   - set the type: SFX | DIALOGUE | AMBIENCE | MUSIC | NARRATOR
#   - unsure of the end? write "END? description" and leave end = start + 0.05
#
# Then add, by hand:
#   BED|AMBIENCE|room tone with distant traffic      (drag a region)
#   GESTURE|drop_hit|music cuts to sub on the door   (drop_hit drop_out stop
#                                                     build_up swell stinger mood_turn)
#   SILENT|helicopter visible behind the car         (visible, NOT audible —
#                                                     this is the hallucination denominator)
#
# ANCHOR| and CUE| rows are the pipeline's current output, shown for comparison.
# They are IGNORED on import; leave them or delete them as you prefer.
"""


def write_audacity(
    path: Path,
    rows: list[tuple[float, float, str]],
    *,
    profile: dict[str, Any] | None = None,
    stratum: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER)
        if profile:
            f.write("#\n# Measured (model-free):\n")
            for key in ("duration_s", "density_raw_per_s", "density_seeds_per_s", "n_seeds",
                        "n_swells", "tempo", "tempo_alt", "beat_confidence", "pulse_clarity",
                        "lufs", "lra_lu", "brightness_hz", "key"):
                if profile.get(key) is not None:
                    f.write(f"#   {key:20s} {profile[key]}\n")
        if stratum:
            f.write(f"#   suggested stratum   {stratum}  (override if it is wrong)\n")
        f.write("#\n")
        for start, end, label in rows:
            f.write(f"{start:.6f}\t{end:.6f}\t{label}\n")


def seed_one(
    *,
    repo_root: Path,
    features_dir: Path,
    video_id: str,
    clip_id: str,
    level: str,
    out_dir: Path,
    with_hints: bool = False,
) -> dict[str, Any] | None:
    media = _find_clip_media(repo_root, video_id, clip_id)
    if media is None:
        print(f"SKIP {video_id}/{clip_id}: no clip media found")
        return None

    from perception import earshot_io as E

    if not E.available():
        raise SystemExit("earshot unavailable; run: pip install --no-deps -e ./earshot")

    from features.paths import resolve_perception_dir
    stem = resolve_perception_dir(features_dir / video_id / clip_id, level) / "stems" / "music.wav"
    profile = profile_clip(media, music_stem=stem if stem.is_file() else None)
    if (profile.get("duration_s") or 0) < MIN_CLIP_S:
        print(
            f"SKIP {video_id}/{clip_id}: {profile.get('duration_s')}s stub "
            f"(< {MIN_CLIP_S}s — segmentation tail bug, see plan stage 5)"
        )
        return None
    x = E.load_48k(media)
    seeds = E.detect_events(x, min_prominence_db=SEED_PROMINENCE_DB, nms_ms=SEED_NMS_MS)

    hints: dict[int, str] = {}
    if with_hints and E.models_available():
        for i, e in enumerate(seeds):
            t = float(e["t"])
            res = E.describe_span(media, start=max(0.0, t - 0.1), end=t + 0.6, top=3)
            tags = (res or {}).get("top_tags") or []
            if tags:
                # A hint, clearly marked: CLAP tags blur in a dense mix and are
                # wrong often enough that an unmarked guess would anchor the labeller.
                hints[i] = f"?maybe {tags[0].get('term')} (z={float(tags[0].get('z') or 0):.1f})"

    base = features_dir / video_id / clip_id
    anchors = None
    for cand in (base / "perception" / level / "anchors.json", base / "perception" / "anchors.json"):
        if cand.is_file():
            anchors = _load(cand)
            break
    cues = _load(base / "annotations" / level / "cue_annotations.json")
    stratum = suggest_stratum(profile, anchors)

    rows = build_labels(seeds=seeds, anchors_doc=anchors, cue_doc=cues or None, describe_hints=hints)
    out = out_dir / f"{video_id}_{clip_id}_{level}.txt"
    write_audacity(out, rows, profile=profile, stratum=stratum)

    n_event = sum(1 for r in rows if r[2].startswith("EVENT|"))
    print(
        f"{video_id}/{clip_id:9s} {stratum:10s} seeds={n_event:3d} "
        f"({profile.get('density_seeds_per_s')}/s, {profile.get('n_swells')} swells) "
        f"beat={profile.get('beat_confidence')} → {out.name}"
    )
    return {"video_id": video_id, "clip_id": clip_id, "stratum": stratum,
            "n_seeds": n_event, "profile": profile, "template": str(out)}


def _has_music_stem(clip_base: Path) -> bool:
    return any((clip_base / "perception" / p / "stems" / "music.wav").is_file()
               for p in ("high", "low", ""))


def _discover(repo_root: Path, features_dir: Path, per_video: int) -> list[tuple[str, str]]:
    """Clips to seed, preferring ones whose music stem already exists.

    A clip with a separated music stem gets a trustworthy beat grid, which is
    what the stratum suggestion and the beat-sync profile both depend on.
    """
    raw = repo_root / "Dataset" / "raw_videos"
    out: list[tuple[str, str]] = []
    if not raw.is_dir():
        return out
    for vid in sorted(p for p in raw.iterdir() if p.is_dir()):
        clips = sorted(vid.glob("clip_*.mp4"))
        ranked = sorted(
            clips,
            key=lambda c: (
                not _has_music_stem(features_dir / vid.name / c.stem),
                c.stem,
            ),
        )
        out.extend((vid.name, c.stem) for c in ranked[: max(1, per_video)])
    return out


def main() -> int:
    repo_root = ROOT.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features-dir", type=Path, default=repo_root / "Dataset" / "extracted" / "features")
    ap.add_argument("--video-id")
    ap.add_argument("--clip-id")
    ap.add_argument("--level", default="high", choices=("low", "high"))
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "gold_templates")
    ap.add_argument("--batch", action="store_true", help="seed every clip found under Dataset/raw_videos")
    ap.add_argument("--limit", type=int, default=None, help="with --batch, stop after N clips")
    ap.add_argument("--per-video", type=int, default=2,
                    help="with --batch, max clips per video so the set stays varied")
    ap.add_argument("--hints", action="store_true",
                    help="add CLAP tag hints per seed (needs the model tier; slow)")
    args = ap.parse_args()

    if args.batch:
        chosen = _discover(repo_root, args.features_dir, args.per_video)
        if args.limit:
            chosen = chosen[: args.limit]
        print(f"Seeding {len(chosen)} templates from {len(set(v for v, _ in chosen))} videos\n")
        results = []
        for vid, clip in chosen:
            r = seed_one(repo_root=repo_root, features_dir=args.features_dir, video_id=vid,
                         clip_id=clip, level=args.level, out_dir=args.out_dir, with_hints=args.hints)
            if r:
                results.append(r)

        strata: dict[str, list[str]] = {}
        for r in results:
            strata.setdefault(r["stratum"], []).append(f"{r['video_id']}/{r['clip_id']}")
        print("\n=== Suggested strata (GOLD_PROTOCOL.md wants ~3 per stratum) ===")
        for s in ("beat_sync", "action", "dialogue", "ambience"):
            got = strata.get(s, [])
            flag = "" if len(got) >= 3 else "   <- under-filled, re-pick by hand"
            print(f"  {s:10s} {len(got)}{flag}")
            for c in got:
                print(f"      {c}")
        missing = [s for s in ("beat_sync", "action", "dialogue", "ambience") if len(strata.get(s, [])) < 3]
        if missing:
            print(f"\nNOTE: {', '.join(missing)} under-filled. The suggestion is a crude DSP")
            print("heuristic; override --stratum at import time based on what you hear.")
        print(f"\nTemplates in {args.out_dir}")
        print("Next: open each in Audacity over the clip, label per eval/GOLD_PROTOCOL.md,")
        print("then import with eval.import_audacity --stratum <s> --annotator <you>")
        return 0

    if not args.video_id or not args.clip_id:
        ap.error("--video-id and --clip-id are required without --batch")
    seed_one(repo_root=repo_root, features_dir=args.features_dir, video_id=args.video_id,
             clip_id=args.clip_id, level=args.level, out_dir=args.out_dir, with_hints=args.hints)
    return 0


if __name__ == "__main__":
    sys.exit(main())
