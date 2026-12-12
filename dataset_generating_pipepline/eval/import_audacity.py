"""Convert hand-edited Audacity label tracks into gold JSON.

Four tracks, distinguished by a prefix on the label text (see
``eval/GOLD_PROTOCOL.md``)::

    EVENT|SFX|glass bottle set down on wood     a discrete audible sound
    BED|AMBIENCE|room tone with distant traffic a continuous bed (a region)
    GESTURE|drop_hit|music cuts to sub on the   a music gesture
    SILENT|helicopter passing behind the car    visible, but NOT audible

``SILENT`` is the denominator for the hallucination metric and the cheapest
track to label: it records what the picture shows but the mix does not contain,
which is exactly what a visually-led annotator invents.

An end time may be marked unreliable by prefixing the description with ``END?``;
those rows keep their onset but are excluded from offset scoring.

Machine-written template rows (``ANCHOR|``, ``CUE|``) are skipped so a template
can be edited in place. A bare row with no recognised prefix is treated as an
``EVENT``, which keeps older single-track gold files working.

Usage::

    python -m eval.import_audacity \\
      --labels eval/gold_templates/g-6g2uEjF1s_clip_001_high.txt \\
      --clip-id g-6g2uEjF1s/clip_001 \\
      --out eval/gold/g-6g2uEjF1s_clip_001.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

#: Prefix → key in the output document.
TRACKS = {
    "EVENT": "events",
    "BED": "beds",
    "GESTURE": "gestures",
    "SILENT": "silent",
}

#: Machine-written rows in a template, ignored unless re-prefixed by hand.
TEMPLATE_PREFIXES = ("ANCHOR|", "CUE|", "MUSIC_GESTURE|")


def _split_label(label: str) -> tuple[str, str | None, str]:
    """``"EVENT|SFX|glass clink"`` → ``("EVENT", "SFX", "glass clink")``.

    Accepts a legacy ``GOLD|`` prefix and bare text, both treated as events.
    """
    text = label.strip()
    if text.startswith("GOLD|"):
        text = text[5:].strip()
    head, sep, rest = text.partition("|")
    track = head.strip().upper()
    if not sep or track not in TRACKS:
        return "EVENT", None, text
    typ, sep2, desc = rest.partition("|")
    if not sep2:
        # "SILENT|helicopter" — no type field for this track.
        return track, None, rest.strip()
    return track, (typ.strip() or None), desc.strip()


def parse_audacity(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Parse one label file into ``{events, beds, gestures, silent}``."""
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in TRACKS.values()}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            parts = line.split()
        if len(parts) < 3:
            continue
        try:
            start_s, end_s = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        label = "\t".join(parts[2:]).strip()
        if any(label.startswith(p) for p in TEMPLATE_PREFIXES):
            continue

        track, typ, desc = _split_label(label)
        end_confident = True
        if desc.upper().startswith("END?"):
            end_confident = False
            desc = desc[4:].lstrip(" :-")

        row: dict[str, Any] = {
            "onset_ms": round(start_s * 1000, 1),
            "offset_ms": round(end_s * 1000, 1),
            "end_confident": end_confident,
            "label": desc,
        }
        if track == "GESTURE":
            row["kind"] = typ
        elif typ:
            row["type"] = typ
        out[TRACKS[track]].append(row)

    for rows in out.values():
        rows.sort(key=lambda r: r["onset_ms"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, required=True, action="append",
                    help="Audacity label file; repeat to merge several tracks")
    ap.add_argument("--clip-id", required=True)
    ap.add_argument("--video-id", default=None)
    ap.add_argument("--video-type", default=None)
    ap.add_argument("--stratum", default=None,
                    help="beat_sync | action | dialogue | ambience (see GOLD_PROTOCOL.md)")
    ap.add_argument("--duration-ms", type=int, default=None)
    ap.add_argument("--annotator", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    merged: dict[str, list[dict[str, Any]]] = {k: [] for k in TRACKS.values()}
    for label_path in args.labels:
        for key, rows in parse_audacity(label_path).items():
            merged[key].extend(rows)
    for rows in merged.values():
        rows.sort(key=lambda r: r["onset_ms"])

    doc = {
        "clip_id": args.clip_id,
        "video_id": args.video_id,
        "video_type": args.video_type,
        "stratum": args.stratum,
        "duration_ms": args.duration_ms,
        "annotator": args.annotator,
        "sources": [str(p) for p in args.labels],
        **merged,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = ", ".join(f"{len(v)} {k}" for k, v in merged.items())
    print(f"Wrote {counts} → {args.out}")
    if not merged["events"]:
        print("WARNING: no EVENT rows — anchor metrics will be empty for this clip")
    if not merged["silent"]:
        print("NOTE: no SILENT rows — this clip cannot measure the hallucination rate")


if __name__ == "__main__":
    main()
