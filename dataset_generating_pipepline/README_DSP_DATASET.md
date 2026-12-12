# Dataset pipeline reference (architecture, code level)

Quick start and one-command runs live in the repository [README](../README.md). This file is the
**code-level map**: what each stage receives, what it returns, which file it writes, which model it
uses and why.

Core idea, and the one rule the whole design serves:

> **Local DSP owns every timestamp. The LLM only *names* what is audible.**

Gemini samples video at 1–5 fps, so it cannot see a 20 ms transient and cannot be trusted with a
start time. It is a naming function over a timeline that signal processing has already fixed. Every
cue's final time comes from an anchor (`annotate/snap.py`); the judge may keep, drop or relabel a cue
and **never retime** it.

---

## 1. The two layers

```
         ┌────────────────────────── Layer 0: DSP owns time ──────────────────────────┐
clip.mp4 │ 48 kHz stereo → [Demucs stems] → earshot detect_events → role → cluster   │ anchors.json
         │ + Whisper word spans + music grid + PySceneDetect/Farneback picture cues   │ (399 anchors)
         └────────────────────────────────────────────────────────────────────────────┘
                                             │  anchor ids + times + roles
                                             ▼
         ┌────────────────────────── Layer 1: the LLM names ──────────────────────────┐
         │ explanation (1 call) → per-window proposer (audio-only FIRST, then A/V)    │ cue_annotations
         │ → rule verifier → SNAP onto anchors → merge → Pro judge (keep/drop/label)  │ .json
         └────────────────────────────────────────────────────────────────────────────┘
```

Two invariants carry the design:

- **Roles are the join between the layers.** Every anchor carries one of seven roles
  (`perception/roles.py`). The role decides what the prompt is allowed to see, what a cue may snap
  onto, and what counts as a duplicate.
- **`role_confidence` encodes honest ignorance.** A drums-stem hit *off* the beat grid is as likely
  an impact as a kick, so it renders in the prompt as `role=music_percussive?` and snapping stays
  permissive — but never across the speech boundary, because ASR word spans are the one role signal
  that is not a guess.

---

## 2. End-to-end flow, with the function that does it

| # | Stage | Code | Input | Output |
|---|---|---|---|---|
| A | add link | `run.py` → `run_youtube_links.py` → `orchestrator.process_links` | URL | row in `Dataset/metadata/youtube_links.csv` |
| B | download | `video_helpers/download_and_clip.py` (yt-dlp) | URL | `Dataset/raw_videos/<vid>/source.mp4` + `video_metadata.json` |
| C | segment | `video_helpers/segment_clips.py::plan_clip_intervals` → `core/windowing.py::plan_scene_windows` | source duration + PySceneDetect scene boundaries | `clip_NNN.mp4` (~30 s, max 40 s, re-encoded) |
| D | build | `build_dataset.py` → `build/discover.py` → `build/process_clip.py` | one clip file | everything below |
| D1 | validate A/V | `video_helpers/media.py::validate_video` | clip path | `video_meta` (duration, fps, has_audio) + `clip_sha256` |
| D2 | visual tokens | `features/videomae.py::extract_videomae` | 16 sampled frames | `video_tokens.pt` `[T,768]` + `token_timestamps.json` |
| D3 | **Layer 0** | `perception/anchors.py::build_anchors` → `_build_anchors_v3` | clip path + config | `perception/<level>/anchors.json` |
| D4 | **Layer 1** | `annotate/orchestrator.py::annotate_clip` | clip + `anchors.json` | `annotations/<level>/cue_annotations.json` (+ logs) |
| D5 | record | `build/records.py::build_clip_record` | all of the above | `record.json`, row in `Dataset/extracted/dataset.jsonl` |

`clip_sha256` plus a config fingerprint is the cache key at D2, D3 and D4, so replacing a clip or
changing a knob invalidates exactly the stages it affects and nothing else.

---

## 3. Layer 0 — how a timeline is made (`perception/anchors.py::_build_anchors_v3`)

One decode, then every detector reads the same samples.

```
earshot_io.load_48k(clip)            → x48  (T,2) float32 @ 48 kHz          # one ffmpeg decode
   ├─ separation.separate_stems(x48) → drums bass other vocals (+music, residual)   [HIGH only]
   ├─ speech.transcribe_words        → word spans           (faster-whisper small)
   ├─ earshot_io.music_grid(music)   → beats, downbeats      (on the MUSIC stem, never the mixture)
   ├─ for each stream:
   │     earshot_io.detect_events    → onsets gated on prominence_db over a RUNNING bed → NMS
   │     roles.assign_role(ev, stem, speech_spans, beats) → (role, role_confidence)
   ├─ _cluster_within_role(30 ms)    → coincident sounds survive as linked anchors
   ├─ speech_anchors + _music_boundaries + video_cues (cut / flash / motion / intensity_change)
   ├─ _attach_visual_support(±100 ms) → picture evidence recorded ON audio anchors
   └─ _cap_density_per_role(4/s)     → visual roles exempt (windowing needs every cut)
                                      → anchors.json
```

### Why each piece exists

| Piece | Model / method | Why this one |
|---|---|---|
| decode | ffmpeg → **48 kHz stereo** | Demucs is a 44.1 kHz **stereo** model; the old 16 kHz mono round trip left every stem empty above 8 kHz (measured: old `effects.wav` 10–16 kHz = −200 dB) |
| separation | **htdemucs** (`demucs.apply_model`, `shifts=0`, MPS→CPU fallback) | Detecting on stems finds sounds the mixture buries. `shifts=1` (the default) is a *random* input offset: two runs on one clip gave 256 vs 240 events, so it is pinned to 0 and two MPS runs are now bit-identical |
| event detection | **earshot `detect_events`** (model-free) | Gated on `prominence_db`, i.e. contrast over a *running* bed. `onsets_v2` thresholded against a purely local 600 ms median, so a quiet passage thresholded against its own noise floor: 360 events/30 s against a 1–4/s target, 139 of them in silence |
| roles | `perception/roles.py` (rules over stem + beat grid + ASR spans) | Cheap, inspectable, and the only thing standing between a gunshot and a dialogue syllable at snap time |
| ASR | **faster-whisper `small`**, word timestamps | Word spans are the one role signal that is not a guess, so the speech boundary is a hard constraint |
| class hints | **PANNs CNN14** — decision-level `SoundEventDetection` (frame-level, 10 ms) + the clip `AudioTagging` | `_attach_sed_v3` runs SED once on the mixture and hangs each event's class on every non-visual anchor that is **inside its span** *and* **could carry that class** (`roles.compatible`), as `sed=[{class, prob, group, dt_ms}]`, top 3 per anchor. Span, because a SED event is a class active over a span, not a point; role, because attaching by time alone put `sed=[Speech 0.59]` on bass notes. v3 deliberately creates **no `sed_event` anchors**: 527 AudioSet classes of overlapping spans is the v2 flood again |
| beat grid | earshot `music_grid` on the **music** stem | A grid fitted to the mixture locks onto SFX. `w_beat` is 0: v2 used being-on-a-beat as a *penalty*, backwards for beat-synced video, so `beat_dt_ms` is recorded as data instead |
| picture cues | PySceneDetect + Farneback optical flow (`perception/video_cues.py`), PTS-timed | `cut` anchors are what proposer windows snap to; `intensity_change` grounds the A/V prompt |
| timebase | `perception/timebase.py` (ffprobe PTS array) | `frame_index / fps` drifts on VFR sources; every video time goes through the PTS array |

### One anchor, as written

```json
{"id": "a042", "kind": "audio_onset", "t_ms": 3873, "t_ms_f": 3873.0,
 "t_end_ms_f": 4126.0, "end_reliable": true, "uncertainty_ms": 8.0,
 "stem": "drums", "role": "music_percussive", "role_confidence": 0.9,
 "shape": "hit", "band": "high", "centroid_hz": 377, "length_ms": 253.0,
 "prominence_db": 6.4, "contrast_db": 21.0, "bed_db": -7.8, "local_lufs": -7.3,
 "snr_db": 6.4, "strength": 21.0, "strength_norm": 0.35,
 "on_music_beat": true, "beat_dt_ms": 3.0, "downbeat_dt_ms": 333.0,
 "timing_source": "dsp_event", "sources": ["earshot_events", "motion_stop"],
 "cluster_id": "c030", "coincident_with": ["sfx"],
 "visual_support": {"motion_stop_dt_ms": -12}, "tagger_topk": [["Boom", 0.66]]}
```

`prominence_db` is the gate (contrast over a *running* bed, not an absolute level), `bed_db` is that
bed, `cluster_id` + `coincident_with` are how two simultaneous sounds in different roles stay two
anchors, and `timing_source` + `uncertainty_ms` say who owns the time and how well.

`drums` **is the SFX stem.** htdemucs has no SFX class, so gunshots, punches and impacts land in
`drums` — which is why the old `effects = mixture − vocals − drums` was *worse than the raw mixture*
for SFX. Separation now subtracts nothing; `residual` is written for inspection and deliberately not
detected on. Measured on this clip with earshot `match`: gunshot +0.90 on drums vs +0.77 on the
mixture and −0.45 on the residual.

---

## 4. Windowing — one planner, two callers (`core/windowing.py`)

Both clip segmentation and the HIGH proposer want the same thing: cut a timeline into chunks near a
target, land each cut on a scene boundary when one is close, never exceed a maximum, and leave no
stub at the end. That is **one** function:

```python
plan_scene_windows(duration_ms, boundaries_ms, *, target_ms, max_ms,
                   min_tail_ms=10_000, context_ms=5_000, snap_tol_ms=1_500)
    -> list[Window]            # Window(context_start_ms, start_ms, end_ms)
```

- **Cores tile exactly**: `w[i].end_ms == w[i+1].start_ms`. There is no overlap knob.
- `context_ms` of *preceding* media is attached to each later window and declared **context only**
  in the prompt. A cue starting before the core is dropped (`outside_core`), which is what removes
  cross-window duplicates structurally instead of asking the judge to notice them.
- Callers: `video_helpers/segment_clips.py` (`context_ms=0`, target 30 s / max 40 s, boundaries from
  PySceneDetect) and `annotate/proposer.py::build_windows` (target 15 s / max 20 s, boundaries from
  the clip's `cut` anchors).

```
clip_003, 30 000 ms, 28 cut anchors:
  Window(context_start_ms=0,     start_ms=0,     end_ms=15127)   ← snapped to a real cut
  Window(context_start_ms=10127, start_ms=15127, end_ms=30000)   ← 5 s of context before its core
```

Before: six 6 s windows with 1 s overlap → **12 Gemini calls** per clip, the 60-anchor prompt cap hit
in three of them, and 6 of the judge's 8 drops were cross-window duplicates of one sound. Now: two
windows → **4 calls**, no truncation, duplicates impossible by construction.

---

## 5. Layer 1 — the LLM, step by step (`annotate/orchestrator.py::annotate_clip`)

### 5.1 Explanation — 1 call, `gemini-3-flash-preview`

| | |
|---|---|
| **in** | whole clip as `video/mp4` inline bytes, sampled at `gemini_video_fps=5`; `EXPLANATION_PROMPT` |
| **out** | `{video_content (beat sheet), scene_gravity, scene_interpretation, audio_asthetics, video_type}` |
| **file** | `annotations/<level>/gemini_explanation.json`, raw in `llm/explanation_01.json` |
| **why** | Gives the proposer a compact story so it is not naming sounds blind. It is *context*, never a source of times. (`audio_asthetics` is misspelled in the key and the code depends on it.) |

### 5.2 Proposer — audio-only FIRST, then A/V (`annotate/proposer.py`)

For each window, two calls in this order:

| | audio-only pass | A/V pass |
|---|---|---|
| **stage** | `proposer_audio_only` | `proposer_av` |
| **model** | `gemini-3-flash-preview` | `gemini-3-flash-preview` |
| **in** | `audio/wav` 16 kHz of `[context_start, core_end]`, anchors filtered to `NAMEABLE_ROLES` | `video/mp4` of the same span at 5 fps, anchors filtered to `NAMEABLE_ROLES ∪ {visual}` |
| **out** | cues: `audio_type, event_type, alignment_relation, sound_source, material, action, character, audio_class, alt_hypotheses, audible, source_audio_context, start_time_ms, …` | the same, plus `cue_trigger` / `visual_evidence` |
| **role** | **owns the naming** — it has no picture, so it cannot name a sound because something is visible | adds visual grounding and any cue the audio pass missed, kept but tagged `visual_only_claim` |

Ordering is the fix for a measured failure: with A/V first, a **visible helicopter with no rotor
noise** became a cue, because the A/V pass had already committed to the label and the audio pass was
merged in as a second opinion. `merge_proposals` now keeps audio naming and takes only what needs
eyes. Nothing is deleted there — a picture-only claim is a labelled hypothesis, which is useful data.

Mechanics that exist because each one broke something:

- **`cue_id` is namespaced at creation** (`w000ao_cue_005_03`). Every window numbered its cues from
  `cue_001`, the judge keys verdicts by id, and one collision applied **one verdict to four unrelated
  cues** — a percussion hit, a punch, rain and a line of dialogue all had `audio_class` overwritten
  with the same string.
- **No clock-shift heuristic.** The prompt states the window's origin on the original timeline and
  the schema requires an absolute time; a cue outside the core is simply wrong and is dropped with a
  reason. Guessing that cues were clip-relative once stacked six cues on a window's first frame.
- **A missing `start_time_ms` discards the cue** instead of defaulting it to 0.
- **`max_anchors_per_s` (10/s), not a flat per-window cap.** A 15 s window shows ~150 lines instead
  of truncating at 60. In the run below, window 1 showed **87** anchors — 27 of which the old cap
  would have silently dropped.
- **Beds are stitched across windows** (`stitch_beds`): a bed that continues into the next window
  extends the earlier cue instead of shipping as two fragments.
- **Four description fields, assembled mechanically** into the CLAP query by `cues.build_match_query`
  with purpose words stripped. Measured: *"an impactful hit to build tension"* scores z=2.28 against
  a span whose truthful description (*"a single isolated rifle gunshot"*) scores 0.64 — purpose
  language beats truth, so it has to be removed by construction, not discouraged in prose.
- **Dialogue is seeded from ASR** (`_seed_dialogue_from_asr`), so speech can never be missed by the
  LLM; `NAMEABLE_ROLES` deliberately excludes `speech` because a vocals stem yields ~100 syllable
  anchors per 30 s that would crowd out the SFX.

### 5.3 Verifier — rules, no LLM (`annotate/verifier.py`)

Order matters; each step writes an entry to `verifier_log.jsonl`.

```
unique ids → _rule_audibility → _rule_retype_speech → _rule_description_lint → _rule_split
           → snap.snap_all  ← DSP takes the timestamps here
           → _rule_merge (dedupe)  → reject not_audible SFX/DIALOGUE → CLAP soft score → judge
```

- `_rule_audibility` grades a cue against its anchor's `snr_db` within `audibility_tol_ms`.
- `_rule_retype_speech` retypes `SFX | man says "I don't like it"` to DIALOGUE (ASR span overlap or
  quoted text).
- `_rule_split` breaks a multi-onset blob into one cue per impact more than 150 ms apart.
- **`snap.snap_all_v2`** is a Hungarian one-to-one assignment, cost =
  `0.45·time + 0.30·SED class match + 0.15·strength + 0.10·stem`, within ±400 ms, constrained by
  `roles.compatible()`. The class term reads `anchor["sed"]` and returns a neutral 0.5 when an anchor
  has no hint; a *matching* class used to score **0.4**, i.e. worse than no information at all, so
  `_class_match` now treats a shared token as a full hit scaled by the class probability and floors
  the result at the neutral value — SED evidence can help a cue find its anchor but never penalise. SFX that win no anchor are marked `not_audible` and rejected. Beds snap to
  `cut` / `music_boundary` within ±600 ms; dialogue to `speech_start`.
- **Dedupe runs *after* snap**, because two cues 300 ms apart look distinct until snap puts both on
  the same anchor — which is how one clip shipped `MUSIC | heavy percussive beat` three times at
  2.000 s. `_rule_merge` keys on `(anchor_id, audio_type)`.

### 5.4 Judge — HIGH only, 1 call, `gemini-3.1-pro-preview`

| | |
|---|---|
| **in** | the whole clip + the surviving cue list, each with its snapped time and audibility |
| **out** | per `cue_id`: `keep` / `drop` / `relabel` + reason |
| **why a Pro model** | semantic adjudication across the whole clip is the one judgement worth the extra cost; naming a window is not |
| **hard limit** | it may **never retime**. A `relabel` is re-checked for speech text, because it runs after `_rule_retype_speech` |

Every rejected cue is kept in `rejected_cues.json` with its reason. Nothing is dropped silently.

---

## 6. Models, and why each one

| Where | Model | Why it, and not something else |
|---|---|---|
| explanation, proposer | `gemini-3-flash-preview` | Cheap enough to call per window, multimodal (accepts raw `audio/wav` *and* `video/mp4` inline), and good enough at *naming*. Timing is not its job, so Pro-level reasoning buys nothing here |
| judge | `gemini-3.1-pro-preview` | One whole-clip semantic pass: "is this cue real, is the type right". Worth a strong model once per clip |
| visual tokens | `MCG-NJU/videomae-base` | Standard video backbone; `[T,768]` tokens are the dataset's visual features. **Not used for audio** — it never sees the waveform |
| separation | `htdemucs` | The only widely available 4-stem model that runs on MPS in seconds; `drums` turns out to be the SFX stem |
| ASR | `faster-whisper small` | Word-level timestamps on CPU in real time; `small` is the accuracy/latency knee for word spans |
| SED | PANNs **CNN14** decision-level (`Cnn14_DecisionLevelMax.pth`, 327 MB, fetched on first use by the SED backend only) | AudioSet 527-class coverage at 10 ms frames. Supplies the *class*, never the edges. Without that checkpoint `PANNsSED` silently degrades to 1 s windowed tagging — which is what HIGH was doing while the config said `panns_cnn14_sed`; `anchors.json` now records which backend actually ran and a fallback logs a warning |
| event detection | earshot `detect_events` | **Model-free.** 3.9 events/s and 0.5 ms median timing error on real mixes, with no checkpoint to download and nothing to drift |
| CLAP / AST (optional) | earshot `match` / `describe` | Scores a description against the actual span, so a cue's words can be checked instead of trusted. ~2.2 GB, so it is an optional tier (`earshot_io.available()`), and a missing install degrades rather than crashes |

All Gemini traffic goes through `Utils/llm.py::query_gemini_multimodal` with
`response_schema` (JSON mode), `temperature=0`, `seed=7`, one validated retry, and the generation
config written into `llm_calls.jsonl` — so a run is reproducible and a changed output can be
attributed to a changed prompt rather than to sampling. A window showing ≥10 anchors that comes back
with **0 cues is retried, not accepted as silence**.

---

## 7. LOW vs HIGH

Flags live in `core/pipeline_config.json` under `levels.low|high` and resolve into frozen dataclasses
(`core/schemas.py`) via `core/config.py::load_pipeline_config`.

| | LOW | HIGH |
|---|---|---|
| separation | off (mixture only) | **htdemucs** stems |
| SED backend | `windowed_tagger` (clip tagger over 0.75 s windows) | `panns_cnn14_sed` (frame-level) |
| proposer | 1 A/V call over the whole clip | per window: audio-only **then** A/V |
| audio-only pass | no | yes |
| judge | no | `gemini-3.1-pro-preview` |
| Gemini calls / 30 s clip | 2 | **6** (1 explain + 4 proposer + 1 judge) |
| perception dir | `perception/low/` | `perception/high/` |

Perception is **per level**. It used to be shared, so running LOW after HIGH overwrote HIGH's anchors
and broke the provenance of HIGH's cues: their `anchor_id`s pointed at anchors that no longer existed
at those times. Read it through `features/paths.py::resolve_perception_dir()`, which falls back to the
legacy shared path for old clips.

---

## 8. Artifacts per clip

```text
Dataset/extracted/features/<video_id>/<clip_id>/
  video_tokens.pt                  # [T,768] VideoMAE
  token_timestamps.json            # token → ms, via the PTS array
  perception/<low|high>/
    anchors.json                   # THE timeline: anchors[] with id/kind/t_ms/role/…
    stems/*.wav                    # HIGH: drums bass other vocals music residual (mono 48 kHz)
    sed_probs_*.npz, frame_pts_s.npy
  annotations/<low|high>/
    gemini_explanation.json
    cue_annotations.json           # FINAL cues (+ rejected_cues + verifier_log)
    rejected_cues.json             # every drop, with its reason
    verifier_log.jsonl             # one line per rule action
    llm_calls.jsonl                # stage, model, latency, prompt hash, generation config
    llm/<stage>_NN.json            # raw Gemini responses — read these first when debugging
    pipeline.log                   # short stage lines
    pipeline.ui.log                # structured JSONL (tools/view_ui_log.py renders it)
    labels_<level>.txt / anchors_<level>.txt   # Audacity label tracks
  record.json                      # the dataset row (also appended to ../dataset.jsonl)
```

Every cue is a Gemini pseudo-label: `annotation_type: "pseudo_ground_truth"`, `source: "gemini+dsp"`,
`human_verified: false`. After snap it carries `anchor_id`, `snap_delta_ms`, `timing_source`,
`uncertainty_ms`, `end_source` and its `proposed{…}` original, so you can always see what the model
asked for versus what DSP granted.

---

## 9. What changed (stages 1–5)

| Stage | Change | Measured reason |
|---|---|---|
| 1 | `perception/earshot_io.py` is the **single** boundary to the `earshot` sibling repo; DSP tier required, CLAP+AST tier optional. `eval/metrics.py` gained coverage / hallucination / over-rejection / per-role density + a one-clip jackknife; `tests/test_synthetic.py` gates **precision**, not just timing on matched onsets | the old suite passed while the detector emitted 10× false positives |
| 2 | `Utils/llm.py`: `response_schema`, JSON mime, `temperature=0`, `seed=7`, one validated retry, generation config logged. `annotate/schemas.py` holds a schema per stage. Proposer runs **audio-only first**; cues without `start_time_ms` are rejected; `cue_id` namespaced per window; dedupe moved **after** snap | one truncated reply silently cost a 4.4 s window; one id collision applied one verdict to four cues |
| 3 | **anchors v3**: earshot's model-free detector gated on `prominence_db`, seven roles + `role_confidence` (`perception/roles.py`), clustering **within** a role, visual cuts kept as anchors, per-level perception dirs, one `config_fingerprint` cache key | `onsets_v2` emitted 360 events/30 s (target 1–4/s) and discarded 68 % of its own refinement; v2 absorbed 27 of 28 cuts so windows never snapped to a scene |
| 4 | `perception/separation.py` rewritten: one resample to Demucs' native 44.1 kHz **in stereo**, own normalisation, `shifts=0`, MPS with CPU fallback, nothing subtracted | `drums` is the SFX stem, not a residual; `shifts=1` made separation non-reproducible |
| 5 | **`core/windowing.py::plan_scene_windows`** — one planner for clip segmentation *and* proposer windows. Cores tile, 5 s context lead-in, `outside_core` drop, `max_anchors_per_s`, bed stitching. `window_overlap_ms` deleted; the 75-line greedy scene packer deleted | 12 Gemini calls per 30 s clip, the 60-anchor cap hit in 3 of 6 windows, and 6 of the judge's 8 drops were cross-window duplicates of one sound |

### clip_003 HIGH, before → after

| | before | now |
|---|---|---|
| anchors | 430 (14.3/s), 418 of them raw onsets | 399, every audible role 0.5–4/s |
| SFX cues on a real SFX anchor | 0 (`effects` stem was music) | 17 of 29 on `drums` |
| cues on an anchor with a SED class | 0 (SED never ran on v3) | 11 of 35 |
| SED backend actually used at HIGH | `panns_cnn14_windowed` (1 s), unreported | `panns_cnn14_sed` (10 ms), recorded in `anchors.json` |
| windows with 0 cues | 1 (an 11.3–15.7 s hole) | 0 |
| proposer windows / Gemini calls | 6 / 12 | 2 / 4 (6 with explain + judge) |
| anchors shown per window | capped at 60 (truncated) | 82–151, the cap no longer binds |
| cross-window duplicate drops | 6 of the judge's 8 | 2 of its 7, both *bed* naming, 0 event duplicates |
| duplicate `cue_id` | 4 cues shared one verdict | none |
| reproducible rebuild | no | Demucs bit-identical; anchor totals still ±2 (see §18) |

### Verified run (2026-12-04, `--processing-level high --force --log-level DEBUG`)

```text
validate      0.1s   30 000 ms, 24 fps, 640x360, has_audio=true, sha256=3a7988ae…
videomae      7.3s   video_tokens.pt  [64, 768]
perception   25.2s   399 anchors  {audio_onset 125, speech_start 91, intensity_change 44,
                     cut 28, motion_spike 27, motion_stop 27, flash 13, music_boundary 6}
                     separation_used=true  anchor_version=3  sed_backend=panns_cnn14_windowed
                     (this run predates the SED fix; HIGH now reports panns_cnn14_sed)
                     density/s by role: speech 3.03 · music_tonal 2.87 · music_percussive 1.73 · sfx 0.80 · ambience 0.23
                     events per stream: mixture 55 · drums 63 · bass 73 · other 46 · vocals 60
explanation  18.8s   gemini-3-flash-preview   video 3 040 268 B @5fps, prompt 1 491 ch → video_type=ACTION
proposer    221.0s   windows (28 cuts): [ctx 0 | core 0–15 127] [ctx 10 127 | core 15 127–30 000]
  w1 audio  46.9s    audio 484 142 B, prompt 12 449 ch,  87 anchors shown → 14 cues
  w1 a/v    80.7s    video 1 148 338 B, prompt 21 980 ch, 151 anchors shown → 20 cues
                     merge: 14 audio-named (5 picture-confirmed) + 15 A/V-only claims kept for grading
  w2 audio  59.0s    audio 636 014 B, prompt 11 971 ch,  82 anchors shown → 10 cues
  w2 a/v    33.5s    video 1 612 632 B, prompt 22 031 ch, 149 anchors shown →  9 cues
                     stitch_beds: extended w000av_cue_020_19 (MUSIC) to 30 000 ms, no second fragment
                     → 45 raw cues
verifier     39.4s   set_audibility 45 · description_lint 10/45 · split 4 · retime 60 (snap v2:
                     51 via model anchor_id, 2 SFX by cost) · merge 25 · reject 9 · judge 35
                     judge (gemini-3.1-pro-preview): keep 24, relabel 4, reject 7
record        0.0s   28 cues, 34 rejected, 6 LLM calls, 312.3 s wall
```

#### Re-run after wiring SED in (same clip, same config)

```text
perception   SED (panns_cnn14_sed): 10 events → 78 (event, anchor) hints on 78/260 anchors,
             0 events with no compatible anchor in span ±250 ms      [probs (3001, 527) @10 ms]
proposer     same two windows; one window failed `validate` and was retried, as designed
verifier     snap v2: 31 via model anchor_id, 4 SFX assigned by cost (was 2)
             judge: kept 35 / 39 — 4 dropped (was 7 of 35)
record       35 cues, 14 rejected (was 34), 6 LLM calls, 431.9 s
```

**11 of 35 cues now sit on an anchor carrying a SED class** (was 0 of 28). The one that matters:

```text
11160ms SFX  anchor=a161 role=music_percussive stem=drums sed=[Explosion 0.26] :: "Thunderous explosion"
12468ms DIAL anchor=a180 role=speech          stem=vocals sed=[Speech 0.60]    :: male voice saying "I can't avoid."
```

An SFX cue landing on a *drums-stem, music_percussive* anchor because SED heard an explosion there is
the whole point of roles + class hints: htdemucs files impacts under `drums`, the role is therefore a
low-confidence guess, and the class is what breaks the tie.

Of the earlier run's 28 final cues, **27 sat on an anchor** and 26 carry `timing_source=dsp_event`; the one
anchor-less cue is the clip-length MUSIC bed. `outside_core` fired 0 times and there were **0
cross-window merges** — the two duplicates the judge still caught are both the *bed* named
differently in the two windows (`"aggressive rhythmic action music theme"` vs `"heavy percussive
electronic music with deep bass"`), which `stitch_beds` misses because it keys on text similarity.

---

## 10. Debugging recipes

```bash
cd dataset_generating_pipepline
source ../.venv/bin/activate

# One clip, HIGH, every log line
python build_dataset.py --video-id JKa05nyUmuQ --clip-id clip_003 \
       --processing-level high --force --log-level DEBUG

# What the model actually returned (always start here)
cat ../Dataset/extracted/features/JKa05nyUmuQ/clip_003/annotations/high/llm/proposer_audio_only_02.json

# Why a cue is gone
jq -r '.action + " " + .cue_id + " " + (.reason // "")' \
   ../Dataset/extracted/features/JKa05nyUmuQ/clip_003/annotations/high/verifier_log.jsonl

# Structured run log as HTML
python tools/view_ui_log.py ../Dataset/extracted/features/JKa05nyUmuQ/clip_003/annotations/high/pipeline.ui.log --open

# Timeline, levels, plots, anchor diagnosis
python -m tools.inspect_clip   --features-dir ../Dataset/extracted/features --video-id JKa05nyUmuQ --clip-id clip_003 --level high
python -m tools.compare_levels --features-dir ../Dataset/extracted/features --video-id JKa05nyUmuQ --clip-id clip_003
python -m tools.plot_anchors   --features-dir ../Dataset/extracted/features --video-id JKa05nyUmuQ --clip-id clip_003 --level high
python -m tools.diagnose_anchors --video ../Dataset/raw_videos/JKa05nyUmuQ/clip_003.mp4

# Gates
python -m pytest tests/ -q              # 34 tests
python -m tests.test_synthetic          # detector table: v1 / v2 / earshot
python -m eval.run_eval --features-dir ../Dataset/extracted/features --level high --cues --gate
```

---

## 11. Config reference (`core/pipeline_config.json`)

| Section | Key knobs | Effect |
|---|---|---|
| `models` | `explain`, `proposer`, `judge` | which Gemini model per stage |
| `segmentation` | `target_clip_s 30`, `max_clip_s 40`, `min_tail_s 12`, `scene_threshold 27` | clip cutting (→ `plan_scene_windows`) |
| `windows` | `target_ms 15000`, `max_ms 20000`, `min_tail_ms 8000`, `context_ms 5000`, `cut_snap_tol_ms 1500`, `max_anchors_per_s 10` | HIGH proposer windows |
| `snap` | `assign_window_ms 400`, `sfx_snap_ms 250`, `bed_snap_ms 600`, `max_cost 0.85`, `w_t/w_c/w_s/w_stem` | how cues are bound to anchors |
| `perception.detector` | `min_prominence_db 3`, `nms_ms 80`, `max_per_s_per_role 4` | the event gate (the density dial) |
| `perception.fusion` | `intra_role_cluster_ms 30`, `visual_attach_ms 100`, `w_beat 0` | clustering and scoring |
| `levels.low/high` | `separation`, `per_window_proposer`, `audio_only_pass`, `llm_judge`, `sed_backend` | the level profiles |

**Any new knob that changes output must go into the cache key** (`config_fingerprint` for anchors),
or a stale cache is served silently.
## 12. Installation

Use Python 3.12 and this repository's `requirements.txt`. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install FFmpeg and FFprobe and ensure both are on `PATH`. Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in the process environment or in `.env` at the repository root (see `.env.example`). VideoMAE model weights are downloaded from Hugging Face on first use; `--device auto` selects CUDA when available and CPU otherwise. HIGH level also needs Demucs + faster-whisper for full fidelity (graceful fallbacks if missing).

---

## 13. Acquire a list of YouTube links

Put one URL per row in `Dataset/metadata/youtube_links.csv`. Leave `status` empty for a new link. A row whose `status` is `processed` is skipped. From this repository root:

```bash
python run.py
```

Or add a link and run it in one step:

```bash
python run.py --url "https://www.youtube.com/watch?v=XXXX"
```

Downloaded sources and clips land under `Dataset/raw_videos/<youtube_id>/`. The same clips are linked into `Dataset/videos/<youtube_id>_clip0.mp4`, … for grounding loaders. `Dataset/metadata/clip_index.csv` lists those files and source intervals.

After download, the same command runs feature extraction + cue annotation into `Dataset/extracted/features/<youtube_id>/<clip_id>/`, and merges cues into `Dataset/metadata/queries.json` as `label_source=gemini_pseudo` records named `<youtube_id>_clip0`.

- Empty `extract_status` → extract next run  
- `extract_status=extracted` → skipped  
- Download failure → `status=download_error` (run continues)  
- `--force` reprocesses `processed` + `extracted` rows  

```bash
python run.py --self-test
```

---

## 14. Acquire one video

```bash
python dataset_generating_pipepline/download_and_clip.py --url "https://www.youtube.com/watch?v=XXXX"
```

Optional: `--output-dir Dataset/raw_videos`, `--clip-duration 30`, `--force`.

```text
Dataset/raw_videos/<video_id>/
  source.mp4
  clip_000.mp4
  …
  video_metadata.json
  processing_status.json
```

Acquisition fails early if the source has no audio. `processing_status.json` is the builder resume ledger.

---

## 15. Build the dataset

```bash
python dataset_generating_pipepline/build_dataset.py --input-dir Dataset/raw_videos --output-dir Dataset/extracted
```

Useful filters:

```text
--video-id <youtube_id>
--clip-id clip_003
--processing-level low|high
--force
--device auto|cpu|cuda
--video-model MCG-NJU/videomae-base
--gemini-model gemini-3-flash-preview
--max-retries 3
--log-level INFO|DEBUG|WARNING|ERROR
```

Per clip the builder: validates A/V → VideoMAE tokens → Layer-0 anchors → Gemini annotate (see above) → atomic `record.json` + JSONL row. Gemini always receives the original unmuted media; no silent derivative is created. Feature/Gemini caches include the clip SHA-256 so replacing a clip invalidates stale artifacts.

Dataset tree:

```text
Dataset/extracted/
  dataset.jsonl
  dataset_metadata.json
  splits.json
  features/<video_id>/<clip_id>/…
```

Each JSONL record references the `[T,D]` VideoMAE tensor rather than duplicating it per cue. Splits are deterministic SHA-256 buckets by YouTube video ID (all clips of one source stay together). The per-video ledger skips valid `completed` entries, retries failures, and recovers stale `processing` after lock acquisition. Expensive stages cache separately so a failed later stage does not redo earlier work. `--force` recomputes selected clips without deleting the dataset tree.

---

## 16. Resume and retry

Interrupt with Ctrl+C at any time. The active clip returns to `pending`; already-written feature, perception, and Gemini artifacts are validated and reused. Exceptions mark that clip `failed` and allow subsequent clips to continue. Nonzero exit code means one or more clip failures.

---

## 17. Module map

| Path | Role |
| --- | --- |
| `build_dataset.py` | CLI only: args → config → discover → `process_clip` per clip |
| `build/process_clip.py` | the five per-clip steps + the resume ledger |
| `build/records.py`, `build/jsonl.py`, `build/splits.py` | `record.json`, `dataset.jsonl`, deterministic SHA-256 splits by video id |
| `core/config.py`, `core/schemas.py` | `pipeline_config.json` → frozen dataclasses |
| **`core/windowing.py`** | **`plan_scene_windows`: the one window planner (clips + proposer)** |
| `video_helpers/download_and_clip.py` | yt-dlp acquire |
| `video_helpers/segment_clips.py` | scene detection → `plan_scene_windows` → clip intervals |
| **`perception/earshot_io.py`** | **the only import boundary to `earshot`** (DSP tier required, CLAP+AST optional) |
| `perception/anchors.py` | `build_anchors` → v3 (default), v1/v2 kept for `--anchor-version` A/B |
| **`perception/roles.py`** | the seven roles, `role_confidence`, `compatible()` |
| `perception/separation.py` | htdemucs stems at native 44.1 kHz stereo, `shifts=0` |
| `perception/speech.py` | faster-whisper word spans → `speech_start` anchors |
| `perception/sed/` | PANNs backends + `gate_with_onsets` |
| `perception/video_cues.py`, `scenes.py` | cuts, flashes, motion, `intensity_change` |
| `perception/timebase.py`, `avsync.py` | PTS array, A/V offset estimate |
| `perception/onsets_v2.py` | **off the default path** — kept selectable for A/B only |
| `annotate/orchestrator.py` | explain → propose → verify → write, and all LLM logging |
| `annotate/proposer.py` | `build_windows`, the two passes, `merge_proposals`, `stitch_beds` |
| `annotate/prompts.py`, `annotate/schemas.py` | prompts + a JSON schema per stage |
| `annotate/snap.py` | snap v2 (Hungarian, role-constrained) |
| `annotate/verifier.py` | the rule chain + the Pro judge |
| `annotate/cues.py` | final cue schema validation, `build_match_query`, `lint_description` |
| `eval/` | gold I/O, metrics, `run_eval`, protocol in `eval/GOLD_PROTOCOL.md` |
| `tools/` | `inspect_clip`, `compare_levels`, `plot_anchors`, `diagnose_anchors`, `view_ui_log` |
| `docs/PIPELINE_REVIEW.md` | known defects + roadmap — read before redesigning a stage |

## 18. Known gaps

- `eval/gold/` is **empty**. All tuning so far is on synthetic signals plus one real clip, so "better"
  currently means "the specific defects I could name are gone", not a measured recall/precision gain.
  The 12 seeded templates in `eval/gold_templates/` still need hand-correcting; that is the
  bottleneck for everything downstream.
- **Frame-level SED is conservative on this material.** Wired in and working (10 ms frames,
  `probs (3001, 527)`), but at `on_thr 0.5 / off_thr 0.3` clip_003 yields only **10 events** —
  `Speech`, `Music`, `Explosion` — which after role gating become 81 hints on 80 of 262 non-visual
  anchors, and only **4** lines of the SFX naming prompt. No `Gunshot` event clears the threshold,
  though the 1 s windowed fallback did emit one. The thresholds in
  `perception/sed/ontology.py::class_thresholds` are untuned against gold.
- **`anchors.json` is not reproducible run to run.** Four rebuilds of clip_003 on one config gave
  **399 / 400 / 398 / 401** anchors (`speech_start` 91 / 92 / 94 / 89, ASR word count 16–17):
  faster-whisper's word spans vary, roles are assigned from those spans, and within-role clustering
  then shifts. Demucs *is* bit-identical with `shifts=0` — the non-determinism is downstream of it.
  Caches key on the config, not on the output, so this does not serve stale data; it does mean
  before/after anchor counts are only comparable to ±2.
- `beat_confidence` is `none` on clip_003 (`tempo_bpm 177.3`, `pulse_clarity 0.123`,
  `grid_source: stem:music`) even off the music stem, so beat-sync profiling is still untested on a
  genuinely beat-synced clip.
- `graphify-out/` (`GRAPH_REPORT.md`) was built from an older commit; refresh with `graphify update .`.
