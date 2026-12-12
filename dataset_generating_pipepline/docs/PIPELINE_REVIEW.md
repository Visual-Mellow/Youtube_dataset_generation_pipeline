# Pipeline review (2026-11-29)

> **Status.** Stages 1–2 have landed.
>
> *Stage 1*: `build/` un-ignored (#1), `earshot` wired in behind `perception/earshot_io.py`, the
> synthetic suite gates precision, `eval/` measures coverage / hallucination / over-rejection with
> `--gate`, 12 gold templates seeded. Baseline: `onsets_v2` 378 detections for 35 true synthetic
> events (2/9 cases pass); earshot's model-free detector 35 for 35 (9/9), median error 0–5 ms.
>
> *Stage 2*: structured output + determinism + retry in `Utils/llm.py`, response schemas in
> `annotate/schemas.py`, audio-first proposer ordering, strict cue parsing, dedupe moved after snap,
> `anchor_id` honoured, speech-retype and description-lint rules. Verified on a real HIGH run of
> `JKa05nyUmuQ/clip_003`: #5, #6, #7, #8 and #11 below are closed.
>
> *Stage 3*: anchors **v3** (`_build_anchors_v3`, `perception/roles.py`) — earshot's model-free
> detector at 48 kHz, role-scoped clustering, per-role density cap, per-level perception dirs,
> one `config_fingerprint` cache key. Closes #1 (flood), #2 (timing), #4 (clobbering), #9
> (coincident sounds) and the visual-absorption link below. Measured on clip_003 HIGH: every
> audible role inside the 1–4/s target (`sfx` 0.97/s, `music_percussive` 1.43/s,
> `music_tonal` 2.33/s, `speech` 4.0/s), 28 cuts surviving (was 0), 72 swells (was
> unrepresentable), 97 cross-role coincident anchors (v2 merged these away). Proposer windows
> are now irregular and scene-snapped — `[10582,16296]`, `[21084,27251]` — where v2 produced a
> flat `[0,6000],[5000,11000]` grid.
>
> *Stage 4*: separation at native rate. Demucs now runs once on the 48 kHz **stereo** signal v3
> already decoded (it is a 44.1 kHz stereo model; the old 16 kHz mono round trip left every stem
> empty above 8 kHz — measured −200 dB in the 10–16 kHz band of the old `effects.wav`), with
> Demucs' own normalisation, on `mps` with a CPU fallback, and nothing is subtracted or clipped.
> Closes #2 and #3.
>
> Two findings changed the plan. **`drums` is the SFX stem**: scoring five SFX spans on every stem
> with earshot `match` (z/p_vs_alts vs four fixed negatives) gives gunshot +0.90/0.90 on drums vs
> +0.77 on the mixture and **−0.45 on the residual**, machine-gun fire +3.20/1.00 on drums. htdemucs
> has no SFX class, so impacts land in drums — the stem `effects = mixture − vocals − drums` was
> subtracting. The residual loses on 4 of 5 spans and is written for inspection only, never detected
> on. In the HIGH run after the change, **17 of 29 SFX cues snapped to drums-stem anchors**, which
> were not SFX candidates before (12 went to the mixture). That run: 56 cues, 39 rejected, 14 LLM
> calls, 640 s; description lint 4/89 problems (8/75 at Stage 3); judge kept 56/64; zero speech cues
> on non-speech anchors; every audible role inside 0.5–4/s. And **`apply_model` defaults to `shifts=1`** — a *random*
> input offset that is never averaged away: two runs on one clip differed by up to 0.55 in sample
> value and produced 256 vs 240 detected events, i.e. anchors that could not be reproduced.
> `shifts=0` makes MPS bit-identical across runs and MPS-vs-CPU 4e-6 apart (identical event counts),
> at no cost; MPS 2–3 s vs CPU 8 s per 30 s clip.
>
> One side effect, found and fixed: making off-grid drums hits low-confidence let a DIALOGUE cue
> snap onto a drum, because low confidence made `roles.compatible()` permissive in every direction.
> It no longer crosses the speech boundary — ASR word spans are the one role signal that is not a
> guess.
>
> Still open: #10 (SED window bias — moot while v3 skips SED) and every P1/P2 item.
>
> **A third bug found by reading v3's own output:** four unrelated cues (a percussion hit, a
> punch, rain, and a line of dialogue) all had `audio_class` overwritten with the same string.
> Cause: each window's proposer numbers its cues from `cue_001` independently, so several
> windows emitted `cue_005`; the judge keys verdicts by id, so **one verdict was applied to four
> cues**. Ids are now namespaced per window at creation, with a rename-and-warn backstop in the
> verifier and a re-type check after any judge relabel.
>
> **Two causal links found while verifying, both new:**
>
> 1. **The anchor flood is what breaks the windowing.** `video_cues_v2` does produce cuts (28 on
>    clip_003, verified standalone), but `_fuse_v2` attaches any visual anchor within ±100 ms to an
>    audio anchor as `visual_support`. With `audio_onset` every ~77 ms, 27 of 28 cuts get absorbed and
>    `counts["cut"]` is **0**. `build_windows` looks for `kind == "cut"`, finds none, and emits perfectly
>    regular 6 s windows that never snap to a scene. So fixing the flood (stage 3) also fixes window
>    snapping — they are one bug, not two.
> 2. **#4 reproduced live.** Running LOW after HIGH on the same clip overwrote
>    `perception/anchors.json` (409 anchors with separation → 353 without), which destroyed the
>    provenance of the HIGH cues: their `anchor_id`s now point at anchors that no longer exist at those
>    times. Per-level perception dirs are not cosmetic; without them a HIGH run cannot be audited after
>    a LOW run.

Goal: cover **every audible sound** in a YouTube video (SFX, ambience, music, dialogue), including
beat-synced edits, with precise start and end times and descriptions good enough to regenerate the sound.

Evidence comes from reading the code and from the sample run `Dataset/extracted/features/JKa05nyUmuQ/clip_003`
(LOW: 16 cues; HIGH: 53 cues, 36 rejected, 14 LLM calls, 392 s for a 30 s clip).

---

## P0: correctness bugs (fix first)

| # | Problem | Where | Evidence / effect | Fix |
|---|---|---|---|---|
| 1 | `build/` package not in git | root `.gitignore` line 12 `build/` | `git check-ignore` matches `build/process_clip.py`. A fresh clone cannot run. | Add `!dataset_generating_pipepline/build/` and commit the package |
| 2 | ~~"Effects" stem is mostly music~~ **CLOSED (Stage 4)** | `separation.py` | bass + other stayed in "effects" while **drums** — where htdemucs actually files gunshots, punches and impacts — was subtracted out. `clip_003/perception/stems/effects.wav`: AudioSet *Music* 0.70, genre "techno", peak +0.1 dBFS from `np.clip`. | No subtraction and no clipping. Stems are drums/bass/other/vocals plus `music` and a diagnostic `residual`. Measured per-stem with earshot `match`: **drums is the SFX stem** (gunshot +0.90/0.90 vs mixture +0.77, machine-gun fire +3.20/1.00), the residual loses to the mixture on 4 of 5 SFX spans and is not detected on. A DME model (BandIt / Divide-and-Remaster) is still the upgrade path, now benchmarkable against this. |
| 3 | ~~Separation and HIGH onsets run on 16 kHz audio~~ **CLOSED (Stage 4)** | `separation.py`, `_build_anchors_v3` | Demucs got 16 kHz mono upsampled to 44.1 kHz, so every stem was empty above 8 kHz — measured 10–16 kHz band energy of the old `effects.wav`: **−200 dB**, i.e. nothing, exactly where clicks and snaps live. | Separation now runs on the 48 kHz **stereo** signal v3 already decoded, with Demucs' own normalisation, on `mps` with a CPU fallback. New residual peaks at −17.1 dBFS and `mixture − (music+vocals+residual)` is 7e-9. |
| 4 | LOW and HIGH share `perception/anchors.json` | `features/paths.py` | Different `separation_used` means each level invalidates and overwrites the other. The sample's `anchors.json` is schema 2.0.0 (v1) although config says v2, and LOW's annotations point at anchors that no longer exist. | `perception/<config_hash>/` or `perception/<level>/` |
| 5 | Malformed LLM output silently drops a whole window | `Utils/llm.py` (no `response_schema`, no JSON mode, no retry) + `proposer._parse_cues` | `llm/proposer_av_06.json` returned one bare cue object (truncated JSON). `_parse_cues` looks for `"cues"`, gets `[]`, and the window is lost. HIGH has **no cues between 11.3 s and 15.7 s**, while LOW found an explosion (9.6 s), engine (10.1 s) and punches (13.5 s). | Set `response_mime_type="application/json"` and `response_schema`, `temperature≈0`, adequate `max_output_tokens`. Validate, retry once, and fail loudly when a window with many anchors returns 0 cues. |
| 6 | Audio-only prompt has no schema | `AUDIO_ONLY_PROPOSER_PROMPT` says "same schema" without giving it | `proposer_audio_only_03.json`: 19 cues with **no start_time_ms or audio_type**. They default to 0 and SFX. The clock-shift heuristic then moves them all to the window start, giving 6 cues at 0.070 s and 6 at 5.067 s, including `SFX \| man says "I don't like it"` and `SFX \| shift in cinematic background music`. | Inline the full schema. **Reject** cues with a missing start instead of defaulting to 0. |
| 7 | `anchor_id` from the LLM is ignored | `snap.snap_all_v2` and `_rule_audibility` use only `start_time_ms` | The prompt tells the model to pick an anchor_id and "let DSP own timing", but the anchor_id is thrown away. | If `anchor_id` resolves and its kind and stem fit the type, use it directly (cost 0). Fall back to Hungarian otherwise. |
| 8 | Dedupe runs before snap | verifier order: merge → snap | After snapping, `MUSIC \| heavy percussive beat` appears 3× at 2.000 s and `SFX \| Heavy rhythmic thud…` 2× at 19.23 s. | Run `_rule_merge` after snap. **Not** keyed by `(anchor_id, type)` — that was tried and was itself a bug (see the cue-level coincidence note in the status block): it kept one cue per anchor whatever the descriptions said. Keyed on the description instead. |
| 9 | Coincident sounds can't both survive | `_fuse_v2` clusters all stems within 40 ms; snap v2 is one cue per anchor | An SFX on a music beat, gunshot + shell, whoosh + hit: one is merged away in fusion or rejected as `not_audible` in snap. This is the **core** beat-sync case. | Keep per-stem anchors un-clustered across stems and cluster within a stem only (done, Stage 3: role-scoped clustering). Let snap assign several cues to one anchor when their stem or class differs — **still one-to-one in the Hungarian assignment**; dedupe no longer blocks coincidence, and a visually-grounded cue that loses the assignment falls back to its visual anchor. |
| 10 | LOW SED timestamps biased early by up to ~0.65 s | `sed/windowed_tagger.py`: frame *i* = window `[i·hop, i·hop+0.75 s]` timestamped at window start | The bias exceeds `gate_search_ms=250`, so SED labels attach to the wrong onset or fall back to a bad refine. | Timestamp windows at their centre, or use a frame-level SED model. |
| 11 | Speech typed as SFX passes through | proposer/verifier | `SFX \| man says "I don't like it"`, `SFX \| I can't avoid`, `SFX \| A man speaking in a deep voice` | Retype when the cue overlaps an ASR word span or the text quotes speech. Enum-constrained output (see #5). |

## P1: recall ("all sounds covered")

1. **Slow-attack sounds are rejected by design.** Risers, swells, reverse cymbals, whooshes, fade-in
   ambience and drones have no sharp onset, so snap finds no anchor, marks them `not_audible`, and rejects
   them. Add envelope anchors: per-stem RMS or loudness rise detection (start = where the level leaves the
   noise floor; end = return to floor), plus SED *region* starts. Allow `CONTINUOUS`/`EVENT` cues to snap
   to these as well as onsets.
2. **Music start and end snap to visual cuts** (`snap_cue` beds → `cut|music_boundary` ±600 ms), and
   `music_boundary` has 500 ms resolution. Use the music stem's own envelope onset/offset and downbeats
   for music entries, stops and drops.
3. **Beat-sync handling is inverted.** `on_music_beat` is a *penalty*, but beat-synced edits put SFX on
   the beat on purpose. Replace `librosa.beat_track` (assumes constant tempo; this clip came out at
   170 BPM) with a beat+downbeat tracker such as Beat This! or madmom. Record relations
   (`sfx_on_beat`, `cut_on_beat`, `beat_phase`) as data rather than using them to down-weight anchors.
   Tag drum-stem onsets as `MUSIC/percussion` and let effects-stem onsets that coincide stay as SFX.
4. **Prompt truncation in dense windows.** 40 anchors per window, prioritised by kind, puts
   `audio_onset` after SED and speech. A beat-sync window can hold 100+ onsets. Split windows by anchor
   density (not fixed 6 s) and list anchors grouped by stem.
5. **Clip-boundary truncation.** Hard 30 s cuts with no overlap cut sounds and music in half. Pad
   perception by ±2 s of context, annotate only the core, and describe music at **video** level.
6. **No "what's missing" pass.** Add a final step that lists strong *unclaimed* anchors (effects/drums
   stem, SNR > 10 dB) and asks the model to name each or mark it `none`. Report coverage per clip:
   share of strong onsets claimed, and share of effects-stem energy inside some cue.
7. **Durations are weak.** `estimate_offset` caps the end at the *next onset on any stem*, so a gunshot
   tail ends at the next music beat. Estimate ends per stem on the separated signal, and carry
   `end_reliable` into the final cue.
8. **Audio quality — measured, and not worth fixing (Stage 4).** The plan was to download `bestaudio`
   (Opus 251) separately and keep a lossless copy for perception. Measured instead: `source.mp4` on
   `JKa05nyUmuQ` is 44.1 kHz stereo AAC at 128 kbps, and the per-clip re-encode costs **≤0.8 dB in every
   audible band** (sub −0.77, low −0.50, mid −0.62, top −0.41, air **+0.07**), with the clip's audio
   sample-aligned to the source (xcorr lag 0.0 ms). The ~16 kHz lowpass is YouTube's own and a lossless
   local copy cannot undo it. So the second generation is free and the sidecar is dead code avoided.
   Revisit only if a video arrives whose `source.mp4` audio is a low-bitrate itag 18 track — then fix the
   **download ladder**, not the clipping step.

## P2: evaluation, reproducibility, cost

- **There is no gold set** (`eval/gold/` is empty), so every knob has been tuned blind. Label 20–30
  varied clips (action, vlog, beat-sync edit, dialogue scene) in Audacity using the existing
  `make_gold_template` → `import_audacity` flow. Measure onset error *and* event-F1 per audio_type.
- `tests/test_synthetic` passes with **10× false positives** (`impacts_snr10`: 3 truth, 60 predicted;
  `clicks_snr10`: 5 → 55) because only matched errors are asserted. Add a precision assertion.
- No `temperature` or seed, so annotations aren't reproducible run to run. Log the generation config with each call.
- Use LOW/HIGH (or 2-sample) agreement as a per-cue confidence instead of trusting either run alone.
  On clip_003 only about half of LOW's 8 SFX have a HIGH counterpart.
- Cost: HIGH is ~6.5 min and 14 calls per 30 s clip. With #5/#6 fixed, one audio-only pass on the full
  clip plus anchored windows only where anchor density is high would probably match HIGH recall at LOW cost.
- Gemini Files API uploads are never deleted. `graphify-out` is stale (built from `1c1eabc0`).

---

## Describing music so it is reproducible

Free-text `audio_class` ("CONTINUOUS: driving industrial-orchestral hybrid score…") is not enough to
regenerate music or check that you did. Store a **structured descriptor per music segment**, filled in
three layers by increasing subjectivity:

### 1. Measured (deterministic, from DSP/MIR; trust most)
- `bpm`, `tempo_stability`, `meter`, `downbeats_ms[]` (Beat This! / madmom)
- `key`, `mode`, `key_confidence` (Essentia KeyExtractor)
- `lufs`, `loudness_curve` per bar, `energy_curve` (RMS per bar, 0–1), `onset_density`
- `brightness_hz` (spectral centroid), `dynamic_range_lu`
- `sections[]`: `{start_ms, end_ms, label: intro|build|drop|breakdown|outro|sting}` from structural
  segmentation, snapped to downbeats
- `hit_points_ms[]`: braams, impacts and stops that belong to the score (trailer music is full of these;
  they are MUSIC, not SFX)

### 2. Classified (pretrained taggers; scores kept)
- `genre[]`, `style[]` with probabilities (e.g. Essentia Discogs-EffNet styles)
- `mood[]` / `theme[]` and `instruments[]` (MTG-Jamendo heads), `vocals: none|male|female|choir`
- `valence`, `arousal` per section (emotional arc as numbers, not adjectives)
- `clap_embedding` (LAION-CLAP or a music-text model such as MuQ-MuLan), stored as a vector for retrieval and evaluation

### 3. Described (LLM, constrained by layers 1–2)
Give Gemini the measured and classified values and ask for:
- `caption`: a MusicCaps-style sentence that must state the measured BPM and key
- `emotional_tone`: 1–3 words per section
- `role`: `underscore | source_music | song | stinger | riser | transition`
- `production`: `orchestral-hybrid, distorted, sidechained, lo-fi, …`
- `generation_prompt`: rendered from a fixed template so it is identical across runs, e.g.
  `"{genre}, {style}, {mood}, {instruments}, {bpm} BPM, {key} {mode}, {section arc}, {production}"`

### Round-trip validation (what makes it "reproducible")
Generate music from `generation_prompt` (MusicGen / Stable Audio / ACE-Step / Lyria, at the same duration
and BPM), then score the result against the original segment:
- BPM within ±3 %, same key or relative key
- CLAP cosine to the original vs to random tracks (z-score)
- genre/mood tagger agreement
- energy-curve correlation per section

A descriptor is "good" when its round-trip score is high. Use that score to tune the prompt template
and to flag weak descriptions. The same round-trip works for SFX and ambience (text-to-audio model,
then CLAP similarity, duration and attack time against the cut-out stem segment).

---

## Architecture references

Not everything here should be earshot. What each outside system contributes, and what to read.

**The design principle, stated by someone else.** Dense audio-visual event localization frames the task
as *joint classification + boundary regression*: per timestep, a class probability plus start/end
offsets. That is exactly this pipeline's split (DSP owns onset/offset, the LLM owns the class), which is
reassuring — and it says the right upgrade path is to regress boundaries, not to peak-pick harder.
[UnAV-100 / CVPR 2023](https://arxiv.org/pdf/2303.12930) ·
[DEL](https://arxiv.org/pdf/2506.23196) · [ESG-Net](https://arxiv.org/pdf/2507.09945)

**Audible vs visible — the helicopter problem, named.** Audio-Visual Video Parsing labels each event as
audio-only, visual-only, or both. That is precisely the distinction the `audible` flag and
`visual_only_claim` encode. Worth reading before designing stage 6's grades.
[UWAV, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Lai_UWAV_Uncertainty-weighted_Weakly-supervised_Audio-Visual_Video_Parsing_CVPR_2025_paper.pdf)
· [EAR](https://arxiv.org/html/2605.08723) · [E-CMANet](https://arxiv.org/pdf/2509.14097)

**Lip-sync architecture, and what transfers.** SyncNet-family models embed audio and video separately,
then score `cosine(audio_emb, video_emb)` as P(in sync) and slide the offset to find the peak. Two
things transfer directly: a **per-cue** A/V correspondence score (the mechanism is offset-agnostic), and
the practical trick LatentSync uses — it *filters its training data* by discarding clips with sync
confidence < 3. That is the same move as grading a cue instead of trusting it.
[LatentSync](https://arxiv.org/pdf/2412.09262) · [code](https://github.com/bytedance/LatentSync) ·
[Wav2Lip](https://www.emergentmind.com/topics/wav2lip) ·
[Synchformer](https://arxiv.org/abs/2401.16423) · [SparseSync](https://arxiv.org/pdf/2210.07055)

**Better audio encoders than PANNs CNN14** (currently used for `tagger_topk` and the SED backend).
Dasheng is the strongest general-purpose encoder; **CED is the best for sound-event classification**
(ESC-50 0.97, UrbanSound8k 0.91); ATST-Frame and fPaSST give frame-level output, and BEATs has an
AudioSet-Strong frame head. Any of these would beat CNN14 for the SED hints the proposer sees.
[X-ARES comparison](https://arxiv.org/pdf/2505.16369) · [Dasheng](https://arxiv.org/pdf/2406.06992) ·
[OpenBEATs](https://arxiv.org/pdf/2507.14129) ·
[frame-level SED fine-tuning](https://arxiv.org/pdf/2407.12997)

**Text-queried separation — the better answer than Demucs for SFX.** Ask for "gunshot" and get the
gunshot, instead of taking a 4-stem decomposition and hoping the effects land in one. This is the real
fix for P0 #2 and would make the stage-6 audibility check far cleaner than scoring against a mixture.
[AudioSep](https://arxiv.org/html/2409.07614) (discriminative, fast) ·
[FlowSep, ICASSP 2025](https://personalpages.surrey.ac.uk/w.wang/papers/Yuan%20et%20al_ICASSP_2025.pdf)
· [code](https://github.com/Audio-AGI/FlowSep) · [FlowSep 2](https://arxiv.org/pdf/2608.22111)

**Shot boundary detection.** The pipeline uses PySceneDetect. One manual comparison over 200 videos put
**TransNetV2 at 87.0 % vs PySceneDetect's 65.5 %**. `video_cues_v2.use_transnet` already exists as a
config flag and its implementation is a stub — finishing it is cheap and directly improves windowing.
[TransNetV2 / AutoShot](https://arxiv.org/pdf/2304.06116) · [PERSIST](https://arxiv.org/pdf/2608.29287)

**Beat and downbeat tracking.** `librosa.beat_track` assumes constant tempo and gives no downbeats.
Beat This! is the current reference; note that routing its output through madmom's DBN *hurts* F-measure
while helping AMLt, so pick by metric.
[Beat This! Live](https://arxiv.org/pdf/2611.34277) ·
[SMC failure analysis](https://arxiv.org/html/2605.12287v1)

**Music structure, drops and build-ups** (stage 7). SongFormer is the current structure model;
EDMFormer is the only one that labels **drops and build-ups** specifically, with a 98-track annotated
set. Yadati's ISMIR 2014 paper is still the clearest statement of what a drop *is*.
[SongFormer](https://arxiv.org/abs/2510.02797) · [EDMFormer](https://arxiv.org/pdf/2603.08759) ·
[Detecting Drops in EDM](https://archives.ismir.net/ismir2014/paper/000297.pdf) ·
[temporal adaptation](https://arxiv.org/pdf/2507.13572)

**Music captioning** (for gesture descriptions). FUTGA is the relevant one: it targets full tracks and
temporal structure rather than 10 s clips.
[FUTGA](https://arxiv.org/pdf/2407.20445) · [LP-MusicCaps](https://arxiv.org/pdf/2307.16372) ·
[SonicVerse](https://arxiv.org/pdf/2506.15154)

**Timestamped audio LLMs — why the LLM still must not own time.** Current audio LLMs describe at clip
level and cannot reliably assign timestamps; TEMPO's authors say so explicitly, and SpotSound exists
specifically to fix hallucinated timestamps. This is the evidence for the invariant in CLAUDE.md.
[TEMPO](https://arxiv.org/abs/2608.29999v1) · [SpotSound](https://arxiv.org/abs/2604.13023) ·
[Auto-AEG](https://arxiv.org/pdf/2607.04383)

**Reasoning V2A**, for where this dataset gets used downstream:
[ThinkSound](https://arxiv.org/html/2506.21448) · [code](https://github.com/QwenAudio/ThinkSound)

## Suggested order of work

1. P0 #1, #5, #6, #7, #8 (small code changes, large quality gain)
2. Gold set of 20–30 clips + precision in the synthetic tests, so every later change can be measured
3. P0 #2–#4 (separation at full rate with a real DME model, per-level perception dirs)
4. P0 #9 + P1 #1–#3 (coincident sounds, envelope anchors, downbeat-aware beat-sync)
5. Music descriptor layers 1–2, then 3, then round-trip validation
6. P1 #4–#8, P2 cost work
