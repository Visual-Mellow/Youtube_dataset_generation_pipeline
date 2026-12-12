# perception/: Layer-0 DSP anchors

Entry point: `anchors.py::build_anchors()` → `_build_anchors_v3()` (default).
v1/v2 stay selectable via `--anchor-version 1|2` for A/B only.

## v3 (current): roles

Every anchor carries a **`role`** — `sfx | speech | music_percussive | music_tonal |
ambience_texture | music_gesture | visual` — plus a `role_confidence`. See `roles.py`.
Roles are what prompts and snapping filter on, and they fix three things:

- **Prompt noise.** `format_anchors_for_prompt(..., roles=…)` shows the naming prompt only
  what it can name. `annotate/proposer.py::NAMEABLE_ROLES` excludes `speech`, because a
  vocals stem yields ~100 syllable anchors per 30 s that would crowd out the SFX.
- **Wrong snapping.** `roles.compatible()` is a hard constraint, so a gunshot cannot land on
  a speech syllable. A role below `LOW_CONFIDENCE` (0.6) is permissive — on a mixture you
  genuinely cannot tell a snare from a door slam, and refusing would lose the cue.
- **Coincident sounds.** Clustering is scoped **within a role**, so an SFX hit on a kick drum
  stays two anchors linked by `cluster_id` / `coincident_with`. v2 merged everything within
  40 ms into one, which is exactly the beat-sync case.

Measured on `JKa05nyUmuQ/clip_003` (HIGH, after Stage 4): every audible role inside the
0.5–4/s target — `sfx` 0.80/s, `music_tonal` 2.83/s, `music_percussive` 1.70/s, `speech`
3.10/s, `ambience_texture` 0.23/s (beds are genuinely sparse). 399 anchors, 297 raw audio
events across 5 streams. The SFX prompt for a 6 s window went from a truncated 40 lines to 17.

Other v3 behaviour worth knowing:

- **48 kHz stereo** throughout, via `earshot_io.load_48k`. There is no separate decoder, and
  Demucs is fed that same signal — it is a 44.1 kHz stereo model, and the old 16 kHz mono round
  trip left every stem empty above 8 kHz (measured: old `effects.wav` 10–16 kHz = −200 dB).
- **`drums` is the SFX stem, not `effects`.** Measured with earshot `match` (z/p_vs_alts vs four
  fixed negatives) on clip_003: gunshot +0.90/0.90 on drums vs +0.77 on the mixture and −0.45 on
  the residual; machine-gun fire +3.20/1.00 on drums. htdemucs has no SFX class, so impacts land
  in drums — which `effects = mixture − vocals − drums` was subtracting away. A drums-stem hit
  **off the beat grid** therefore gets `role_confidence` 0.55 (`music_percussive?` in the prompt):
  it is as likely an impact as a kick, and the prompt must not assert otherwise. 17 of 25 SFX cues
  snapped to drums-stem anchors (and 12 to the mixture).
- **Demucs is called with `shifts=0`.** `apply_model` defaults to `shifts=1`, a *random* input
  offset that is not averaged away: two runs on one clip differed by up to 0.55 in sample value
  and gave 256 vs 240 detected events. With `shifts=0` two MPS runs are bit-identical and MPS vs
  CPU is 4e-6 apart with identical counts. Don't drop the argument.
- **Visual anchors are kept AND attached.** v2 attached a cut to any audio anchor within
  100 ms and dropped it as a standalone anchor; with an onset every 77 ms that absorbed
  27 of 28 cuts, leaving `counts["cut"] == 0`, so `build_windows` never snapped a window to
  a scene. v3 keeps 28 cuts *and* records `visual_support` on neighbours.
- **The density cap exempts `visual`** (`_UNCAPPED_ROLES`) because cuts are structurally
  required for windowing, and visual anchors have no `prominence_db` to rank by.
- **Beat grid comes from the music stem**, never the mixture (`grid_source` records which).
  `w_beat` is now 0: v2 used being-on-a-beat as a *penalty*, backwards for beat-synced video.
  `beat_dt_ms` / `downbeat_dt_ms` are recorded as data instead.
- **Cache key is one `config_fingerprint`** — a sha256 over the resolved perception config,
  so a newly added knob cannot be forgotten and silently serve stale anchors.
- **Per-level perception dir** (`perception/<level>/anchors.json`). Reading code should use
  `features.paths.resolve_perception_dir()`, which falls back to the legacy shared path.
- Every v3 anchor still carries its v2 fields (`kind`, `t_ms`, `snr_db` ← `prominence_db`,
  `strength` ← `contrast_db`, `bands`), so snap, eval and tools work untouched. The one new
  kind is **`audio_swell`** — v2 had no way to represent a slow-attack sound.
Output: `anchors.json` with a sorted `anchors[]` list. Each anchor has `id` (`a000`…), `kind`, `t_ms`,
`t_ms_f`, and optionally `t_end_ms_f`, `end_reliable`, `stem`, `bands`, `snr_db`, `sed[]`,
`visual_support`, `on_music_beat`, `tagger_topk`, `score`.

## Detectors

| Module | Produces | Notes |
|---|---|---|
| `earshot_io.py` | the earshot boundary | **all** earshot access goes through here. `detect_events` (model-free, 3.9/s and 0.5 ms median on real mixes, emits `shape="swell"`), `measure`, `music_grid`, `sync`, `level_envs`; optional `match_span`/`describe_span` need CLAP+AST |
| `audio_io.py` | mono PCM via ffmpeg | 16 kHz for models, 32 kHz (`decode_dsp`) for onsets. earshot wants **48 kHz stereo** (`earshot_io.load_48k`) |
| `separation.py` | Demucs htdemucs stems (HIGH) | native **44.1 kHz stereo**; no subtraction. Detection runs on mixture + drums + bass + other + vocals; `residual` is written for inspection only |
| `onsets_v2.py` | `audio_onset` | 4-band SuperFlux → median+MAD peaks → Hilbert rise-start refine (≤30 ms move) → decay offset (capped at the next onset) |
| `sed/` | **class hints, not anchors** | `_attach_sed_v3` runs `run_sed` once on the mixture and attaches each event's class to every non-visual anchor **inside its span** (`sed=[{class, prob, group, dt_ms}]`, top-3 per anchor by prob). v3 creates no `sed_event` anchors on purpose — 527 classes of overlapping spans is the v2 flood. Events with no anchor in range are counted (`sed.unmatched`), not created. Needs `~/panns_data/Cnn14_DecisionLevelMax.pth`, which `_ensure_panns_assets(include_sed=True)` fetches; without it the backend degrades to 1 s windows and logs a warning |
| `speech.py` | `speech_start` + ASR segments | faster-whisper `small`, word timestamps |
| `beats.py` | `beats_ms`, `on_music_beat` | `librosa.beat.beat_track`, ±50 ms |
| `anchors._music_boundaries` | `music_boundary` | MFCC frame diff at a 500 ms hop (coarse) |
| `video_cues.py` | `cut`, `motion_spike/stop`, `flash`, `intensity_change` | 160 px gray frames, Farneback flow, PTS-timed |
| `timebase.py`, `avsync.py` | PTS array, A/V offset estimate | the offset is warn-only unless `apply_av_offset` |

## Fusion (`_fuse_v2`)

All audio candidates from **all stems** are clustered within `fusion.audio_cluster_ms` (40 ms). The
highest `_rank` wins (speech > sed>0.5 > onset > sed > music_boundary > cut). Visual anchors attach as
`visual_support` within ±100 ms, and the rest become visual-only anchors. Side effect: two different
sounds within 40 ms (an SFX on a music beat, say) collapse into one anchor.

## Why onsets_v2 was replaced (measured)

Kept selectable via `--anchor-version 2` for A/B. Do not put it back on the default path.

- **Flood.** 360 events/30 s (12/s) against a 1–4/s target; 13.8x `onsets_v1` on identical audio.
  Four bands peak-pick independently at a 5 ms hop with only a 25 ms cross-band merge, `min_gap_ms=35`
  is *wider* than fusion's `audio_cluster_ms=40` so fusion cannot dedupe, and the median+MAD threshold
  is purely **local** (600 ms) so a quiet passage thresholds against its own noise floor.
- **Timing.** `refine_onset` ends with `if abs(t_ms_f - coarse_ms) > 30: t_ms_f = coarse_ms`, which
  discards **68 %** of its own refinement; of the rest, 106 move later and 41 earlier. So most anchor
  times are raw spectral-flux maxima, which are systematically late.
- **No slow-attack class.** Risers, whooshes and fade-in ambience have no sharp onset, so they produce
  no anchor and are structurally absent from the dataset.

## When changing things

- Add any new output-affecting knob to the `config_fingerprint` (v3) / `_try_load_cache` (v2), or stale caches get reused.
- The v3 doc **must** carry `sed_backend`: `_try_load_cache` compares it, so while v3 omitted the key
  a HIGH cache could never validate and every run paid the full 25 s rebuild.
- Run `python -m tests.test_synthetic` for the side-by-side table and `python -m pytest tests/ -q` for
  the gates. The suite now gates **precision**, not just timing on matched onsets — that gap is how the
  old suite passed while emitting 10x false positives.
- `tools/diagnose_anchors.py` runs each detector in isolation and writes Audacity label tracks.
