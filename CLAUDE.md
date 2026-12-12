# YouTube sound-annotation dataset pipeline (VisualMellow)

## Goal

Given a YouTube video, produce a timeline of **every audible sound**: SFX (gunshot, door, punch),
ambience, music, dialogue. Each sound gets a precise start and end time and a description good enough
to regenerate it with a generative model. Beat-synced edits are in scope. Timing must come from
signal processing, not from the LLM: Gemini samples video at ~1–5 fps, so it only **names** sounds,
and DSP anchors own the timestamps.

## Commands

```bash
source .venv/bin/activate                      # Python 3.12, ffmpeg on PATH, GEMINI_API_KEY in .env
python -m pip install --no-deps -e ./earshot    # Layer-0 detector + audio judgement (--no-deps keeps the torch pin)
python run.py --url "https://www.youtube.com/watch?v=ID"   # add link → download → clip → extract
python run.py                                  # process pending rows in Dataset/metadata/youtube_links.csv
python run.py --processing-level high          # Demucs + per-window proposers + judge
python run.py --force | --self-test

cd dataset_generating_pipepline                # most modules use package-local imports (core.*, perception.*)
python build_dataset.py --video-id ID --clip-id clip_003 --processing-level low --force
python build_dataset.py ... --anchor-version 1|2          # A/B Layer-0
python -m tests.test_synthetic                 # side-by-side detector table (v1 / v2 / earshot)
python -m pytest tests/ -q                     # the gates; 2 precision gates fail by design (see below)
python -m eval.run_eval --features-dir ../Dataset/extracted/features --level high --cues --gate
python -m tools.diagnose_anchors --video ../Dataset/raw_videos/ID/clip_000.mp4
python -m tools.inspect_clip --features-dir ../Dataset/extracted/features --video-id ID --clip-id clip_000 --level low
python -m tools.compare_levels --features-dir ../Dataset/extracted/features --video-id ID --clip-id clip_000
python -m tools.plot_anchors   --features-dir ../Dataset/extracted/features --video-id ID --clip-id clip_000 --level high
python -m eval.run_eval --features-dir ../Dataset/extracted/features --gold-dir eval/gold --level high
```

`tests/test_synthetic.py` gates **precision as well as timing**, and compares all three detectors.
`GATE_DETECTOR = "earshot"` (anchors v3) passes 11/11 at 35-detections-for-35-true-events;
`onsets_v2` fails it with 378 detections for 35 (139 of them in a silent passage). Don't widen
the budget to make a detector pass.

## Pipeline (data flow)

```
run.py → run_youtube_links.py → orchestrator.process_links()
  video_helpers/download_and_clip.py   yt-dlp → Dataset/raw_videos/<id>/source.mp4
  video_helpers/segment_clips.py       PySceneDetect scenes packed to ~30 s clips (max 40 s) → clip_NNN.mp4 (re-encoded)
  video_helpers/video_extraction.py → build_dataset.py → build/process_clip.py, per clip:
    1. validate A/V                    video_helpers/media.py
    2. VideoMAE tokens                 features/videomae.py         → video_tokens.pt (visual features, not used for audio)
    3. Layer-0 perception              perception/anchors.py        → perception/<level>/anchors.json  (see perception/CLAUDE.md)
    4. annotate                        annotate/orchestrator.py     → annotations/<level>/*    (see annotate/CLAUDE.md)
         explanation (1 Gemini call) → proposer (LOW 1 call | HIGH per scene-snapped window, audio-only then A/V)
         → verifier rules + snap to anchors → (HIGH) Gemini Pro judge
    5. record                          build/records.py             → record.json, Dataset/extracted/dataset.jsonl
```

LOW vs HIGH flags are in `dataset_generating_pipepline/core/pipeline_config.json` (`levels.low|high`),
resolved by `core/config.py::load_pipeline_config()` into frozen dataclasses in `core/schemas.py`.

## Output layout (per clip)

`Dataset/extracted/features/<video_id>/<clip_id>/`
- `perception/anchors.json`, `perception/stems/*.wav` (HIGH, mono 48 kHz), `sed_probs_*.npz`, `frame_pts_s.npy`
- `annotations/<low|high>/`: `gemini_explanation.json`, `cue_annotations.json` (final cues),
  `rejected_cues.json`, `verifier_log.jsonl` (every rule action), `llm_calls.jsonl` + `llm/<stage>_NN.json`
  (raw Gemini responses: read these first when debugging), `pipeline.log`, `pipeline.ui.log`,
  `labels_<level>.txt` / `anchors_<level>.txt` (Audacity label tracks)

## Invariants

- **The LLM never owns timing.** Cue times are snapped onto anchors (`annotate/snap.py`). The judge may
  keep, drop or relabel, never retime. Don't add code paths that take Gemini timestamps as final.
- Every verifier action is logged and rejected cues are kept in `rejected_cues.json`. Nothing is dropped silently.
- Video timestamps go through the PTS array (`perception/timebase.py`), never `frame_index / fps`.
- Caches are keyed by `clip_sha256` plus config flags. When you add a knob that changes output, add it to the cache key.
- Every cue is a Gemini pseudo-label (`annotation_type: pseudo_ground_truth`, `human_verified: false`).

## Gotchas

- The package directory really is spelled `dataset_generating_pipepline` (typo). Don't "fix" it piecemeal.
- Root `.gitignore` has `build/`, which used to also ignore `dataset_generating_pipepline/build/`
  (process_clip, records, …) so a fresh clone could not run. Negations now un-ignore it; keep the
  `__pycache__` re-exclusion directly below them, since a negation outranks earlier rules.
- `earshot` (sibling repo, installed `-e`) is a dependency in two tiers. The DSP tier (`detect_events`,
  `level_envs`, `music_grid`, `sync`, `measure`) is model-free and required; the CLAP+AST tier
  (`match`, `describe`) pulls ~2.2 GB and is optional. Reach it only through
  [perception/earshot_io.py](dataset_generating_pipepline/perception/earshot_io.py) — never import
  `earshot` directly, so a missing install degrades instead of crashing.
- `perception/` is now **per level** (`perception/<level>/anchors.json`). It used to be shared, so
  running LOW after HIGH overwrote HIGH's anchors and broke the provenance of HIGH's cues (their
  `anchor_id`s pointed at anchors that no longer existed at those times). Read it through
  `features.paths.resolve_perception_dir()`, which falls back to the legacy shared path.
- `Utils/` (root, capital U) holds the Gemini client (`Utils/llm.py::query_gemini_multimodal`) and the
  production prompts. The dataset prompts live in `annotate/prompts.py`.
- **`drums` is the SFX stem.** htdemucs has no SFX class, so it files gunshots, punches and impacts
  into `drums` — which is why the old `effects = mixture − vocals − drums` was *worse than the raw
  mixture* for SFX. Separation now subtracts nothing; `residual` exists for inspection and is
  deliberately not detected on. Measured numbers are in `perception/separation.py`'s docstring.
- **SED gives v3 class hints, not anchors.** `_attach_sed_v3` attaches each SED event's class to every
  non-visual anchor inside its span (`sed=[...]`, top-3 by prob); it never creates a `sed_event`
  anchor, so `counts.sed_event` stays 0 on v3 by design — read `doc["sed"]` for what SED did.
  The frame-level backend needs `~/panns_data/Cnn14_DecisionLevelMax.pth`; without it PANNs falls back
  to 1 s windows, which is logged and recorded in `sed_backend`.
- `anchors.json` is **not** byte-reproducible: faster-whisper word spans vary, so three rebuilds of
  one clip gave 399/400/398 anchors. Demucs is bit-identical; the drift is downstream.
- `eval/gold/` is empty, so all tuning so far has used synthetic signals only.
- `graphify-out/` is a code graph (`GRAPH_REPORT.md`, god nodes: `load_pipeline_config`, `_build_anchors_v2`,
  `annotate_clip`, `process_clip`). It was built from an older commit. Refresh it with `graphify update .`.
- `docs/PIPELINE_REVIEW.md` lists known defects and the improvement roadmap. Check it before redesigning a stage.
