# Gold labelling protocol

Every tuning decision in this pipeline so far has been made blind: `eval/gold/` is
empty, and the synthetic suite passed while the detector emitted **378 detections
for 35 true events**. This protocol produces the smallest gold set that can gate
the work — about 12 clips, roughly 8 person-hours.

You are not labelling from scratch. `make_gold_template` seeds candidate rows from
a detector measured at 93.2 % recall on a real film mix, and your job is to
**correct** them: fix a time, rename a label, delete a row that is not a sound,
add the ones that are missing.

## 1. Pick the clips

12 clips from at least 6 different videos, 3 per stratum:

| stratum | what it is | why it is in the set |
|---|---|---|
| `beat_sync` | music-driven edit, cuts on the beat | the case the effort profile must recognise |
| `action` | dense SFX, impacts, gunfire, vehicles | where the anchor flood and masking hurt most |
| `dialogue` | people talking, sparse effects | catches speech being mislabelled as SFX |
| `ambience` | establishing shots, beds, little discrete action | catches slow-attack sounds and bed boundaries |

Two further requirements, because two metrics are otherwise unmeasurable:

- **at least 2 clips containing an audible music drop or build-up** — otherwise
  gesture precision/recall has no denominator;
- **at least 1 clip with a visible but silent source** (a helicopter, car, or gun
  on screen with no corresponding sound) — this is the only way to measure the
  hallucination rate.

## 2. Generate the template

```bash
cd dataset_generating_pipepline
python -m eval.make_gold_template \
  --features-dir ../Dataset/extracted/features \
  --video-id <VIDEO_ID> --clip-id clip_000 --level high
```

Open the resulting `.txt` in Audacity (File → Import → Labels) over the clip's
audio. Machine rows are prefixed `ANCHOR|` or `CUE|` and are **ignored on import**,
so you can leave them in place as a reference while you work.

## 3. Label four tracks

All four live in one label file, distinguished by a prefix. Format is Audacity's
own: `start<TAB>end<TAB>label`.

```
EVENT|SFX|glass bottle set down on wood
EVENT|DIALOGUE|man says "I don't like it"
BED|AMBIENCE|room tone with distant traffic
GESTURE|drop_hit|music cuts to sub as the door opens
SILENT|helicopter passing behind the car
```

### `EVENT` — every discrete audible sound
One row per sound. **Zoom to 10 ms to place the start**; the whole point of this
set is to measure timing to ~15 ms, so a start placed by eye at second-resolution
is worse than no row at all. Write the end only when you are confident where it
is. When you are not, set `end = start + 0.05` and prefix the description with
`END?`:

```
3.481	3.531	EVENT|SFX|END? low sub impact, tail buried under music
```

Those rows still count for onset metrics and are excluded from offset scoring.

Type field: `SFX`, `DIALOGUE`, `AMBIENCE`, `MUSIC`, `NARRATOR`.

### `BED` — continuous sounds, as regions
Music beds, room tone, rain, engine drones. Drag a region rather than clicking a
point. Mark where it audibly *starts* and *stops*, not where the scene changes.

### `GESTURE` — music movement
Use the `kind` vocabulary: `drop_hit`, `drop_out`, `stop`, `build_up`, `swell`,
`stinger`, `mood_turn`. Place it at the moment you *perceive* the gesture landing
(the downbeat the drop hits, the peak of a riser). These are scored at a ±1-bar
collar, so do not agonise over a few tens of ms.

### `SILENT` — visible but not audible
A region covering the time a source is visible on screen while contributing
nothing to the mix. This is the cheapest track to label and the only source of the
hallucination denominator — do not skip it. If a clip genuinely has none, say so
in your notes rather than inventing one.

## 4. Import

```bash
python -m eval.import_audacity \
  --labels eval/gold_templates/<VIDEO_ID>_clip_000_high.txt \
  --clip-id <VIDEO_ID>/clip_000 \
  --video-id <VIDEO_ID> --stratum action --duration-ms 30000 \
  --annotator <your-name> \
  --out eval/gold/<VIDEO_ID>_clip_000.json
```

The importer warns when a clip has no `EVENT` rows (anchor metrics will be empty)
and notes when it has no `SILENT` rows (no hallucination measurement).

## 5. Agreement check — do this before labelling all 12

Have **two people label the same first 3 clips independently**, then compare onset
agreement at a 50 ms collar:

```bash
python -m eval.run_eval --features-dir ../Dataset/extracted/features --level high
```

If agreement between the two annotators is below about **0.75**, the problem is the
protocol, not the detector: either the collar is too tight for the material or
"one sound" is being counted differently (a three-hit flam as one event or three).
Fix the instructions and re-label before going further. A detector cannot be held
to a standard tighter than two humans can agree on.

Record the agreement figure in the commit message that adds the gold files.

## 6. Rules of thumb

- **Label what you hear, not what you see.** If the picture shows an impact and
  the mix has nothing there, that is a `SILENT` row, not an `EVENT`.
- **One sound, one row.** A machine-gun burst is one `BED`/`EVENT` with the burst
  noted, not forty rows — unless you can genuinely place each shot.
- **Do not label what you cannot hear in isolation.** Solo the region. If you
  cannot tell whether something is there, leave it out; a guessed row poisons both
  precision and recall.
- **Trust your ears over the template.** The seeded rows are a detector's opinion.
  Deleting a row is a valid and common edit.
- **Work on the mixture**, not a stem. The dataset describes what a listener
  hears, and stems contain separation artifacts that are not audible in the mix.

## 7. What each metric needs

| metric | needs |
|---|---|
| anchor precision / recall / timing | `EVENT` |
| density per role | `EVENT` (nothing extra) |
| coverage | `EVENT` + the pipeline's kept cues |
| over-rejection rate | `EVENT` + kept and rejected cues |
| hallucination rate | `SILENT` + kept cues with an audibility grade |
| gesture P/R | `GESTURE` |
| bed boundaries | `BED` |
