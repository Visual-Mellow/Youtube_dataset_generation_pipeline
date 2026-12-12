# annotate/: Gemini naming + rule-based verification

`orchestrator.annotate_clip()` runs explanation → `proposer.propose_cues()` → `verifier.verify_cues()`.
Every Gemini call goes through `_logged_llm_call`, which writes `llm_calls.jsonl` and `llm/<stage>_NN.json`.

## Stages

- **Explanation** (`EXPLANATION_PROMPT`): whole clip at 5 fps. Returns `video_content` (beat sheet),
  `scene_gravity`, `scene_interpretation`, `audio_asthetics` (sic, the key is misspelled and the code
  depends on it), `video_type`.
- **Proposer windows** (`build_windows` → `core.windowing.plan_scene_windows`): HIGH cuts the clip
  into `windows.target_ms` cores snapped to `cut` anchors, each with `context_ms` of preceding media
  marked context-only in the prompt. 15 s cores mean **4 Gemini calls per 30 s clip, not 12**, and a
  cue outside the core is dropped (`outside_core`) instead of being left for the judge — 6 of its 8
  drops on clip_003 were cross-window duplicates of one sound. A bed continuing across a window edge
  extends the earlier cue (`proposer.stitch_beds`) rather than shipping as two fragments. The anchor
  budget is `max_anchors_per_s`, not a flat per-window cap, so a longer window shows more lines
  instead of truncating.
- **Proposer** — **audio first**. The audio-only pass runs *before* the A/V pass and owns the naming,
  because it cannot be misled by what is on screen; the A/V pass only adds `cue_trigger` /
  `visual_evidence` and any cue the audio pass missed, which is kept but tagged `visual_only_claim`.
  Running A/V first (the old order) is how a visible helicopter with no rotor noise became a cue.
  Anchors are filtered by role: `NAMEABLE_ROLES` excludes `speech`, since a vocals stem yields ~100
  syllable anchors per 30 s. ASR segments are seeded as DIALOGUE cues afterwards.
- **Self-consistency.** `flags.audio_only_votes` (HIGH: 3) samples the audio-only pass that many
  times at `temperature=0.7`, `seed=7+k`, and `proposer.vote_cues` unions the samples with a
  `consensus_votes` count (one vote per sample, so two near-identical cues in one reply cannot vote
  for each other). This is the only hallucination check that needs no extra model: nothing else in
  the loop can verify a name against the audio — the judge reads the same evidence as the proposer.
  Set it to 1 to go back to one deterministic call.
- **Verifier** rule order (note dedupe moved **after** snap, consensus **before** it):
  `_rule_audibility` → `_rule_retype_speech` → `_rule_description_lint` → `_rule_consensus` →
  `_rule_split` → `snap.snap_all` → `_rule_merge` → reject `not_audible` SFX/DIALOGUE → CLAP stub
  → HIGH judge.
  Dedupe has to follow snap: two cues 300 ms apart look distinct until snap puts both on the same
  anchor, which is how one clip shipped `MUSIC | heavy percussive beat` three times at 2.000 s.
  Consensus has to precede it, so a cue only one sample named cannot win a one-to-one anchor
  assignment away from one every sample named.
- **`_rule_merge` keys on the description, never the anchor.** It used to key on
  `(anchor_id, audio_type)`, which kept exactly one cue per anchor whatever the descriptions said:
  a real `rapid machine gun fire` at 17.12 s (muzzle flash visible in the frames) was dropped in
  favour of a coincident `electronic synthesizer whoosh` on the same anchor. Two different sounds
  can start on the same instant — the beat-sync case roles protect at the anchor level has to
  survive at the cue level too. Identical text at the same time still merges.
- **The picture counts as evidence, twice.** `_rule_consensus` treats `confirmed_by_av` as a vote,
  so a visible muzzle flash keeps a cue only one audio sample heard; and `snap_all_v2` falls back to
  the nearest **visual** anchor (cut/flash/intensity change, ±`assign_window_ms`) for a rejected SFX
  cue carrying `visual_evidence`, marking it `audibility="visual_support"` instead of `not_audible`.
  A cut time comes from the PTS array, so DSP still owns the timestamp. `visual_evidence` is the
  discriminating field because the audio-only prompt is told to leave it empty; `cue_trigger` is
  required on every cue and says nothing. A cue with no visual evidence is still rejected, so the
  visible-helicopter-with-no-rotor-noise hole stays shut.

## Cue ids must be unique at creation

Every window's proposer numbers its cues from `cue_001` independently, so several windows emit
`cue_005`. The judge keys verdicts by id and `_attach_actions` indexes cues by id, so a collision
applied **one verdict to four unrelated cues** — a percussion hit, a punch, rain and a line of
dialogue all had `audio_class` overwritten with the same string. `_propose_window` now namespaces
ids per window (`w010av_cue_005_03`); `verify_cues` renames collisions with a warning as a backstop.
A judge `relabel` is re-checked for speech text, because that runs after `_rule_retype_speech`.
- **Snap v2** (`snap.snap_all_v2`): SFX get a Hungarian one-to-one assignment to `audio_onset`/`sed_event`
  within ±400 ms using cost = time + SED class match + strength + stem. Unassigned SFX are marked
  `not_audible` and rejected. Beds snap to `cut`/`music_boundary` within ±600 ms. Dialogue snaps to `speech_start`.

## Cue schema (final)

`cue_id, anchor_id, audio_type ∈ {SFX, AMBIENCE, MUSIC, MOVIE_BGM, DIALOGUE, NARRATOR},
event_type ∈ {INSTANT, EVENT, CONTINUOUS, SEGMENT, GLOBAL}, alignment_relation, audio_class (= audio_prompt),
start_time_ms, duration_ms, end_time_ms, impact_times_ms[], transcript, audibility, snap_delta_ms,
timing_source, uncertainty_ms, end_source, proposed{…}, verifier_actions[]`.
`annotate/cues.py::validate_cues` enforces it.

## Structured output

`annotate/schemas.py` holds a JSON schema per stage, passed as `response_schema` so Gemini cannot
return prose, a markdown fence or a truncated object. `Utils/llm.py::query_gemini_multimodal` returns
`(parsed, raw_text, generation_config)` and takes `temperature=0`, `seed=7`, one retry and an optional
`validate` callable — a window showing ≥10 anchors that comes back with 0 cues is retried, not
accepted as silence. The generation config is written to `llm_calls.jsonl` so a run is reproducible.

Four required description fields (`sound_source`, `material`, `action`, `character`) are assembled
into the CLAP query by `cues.build_match_query`, never taken from free text, and purpose words are
stripped. Measured: "an impactful hit to build tension" scores z=2.28 on a span whose truthful
description scores 0.64 — purpose language beats truth, so it has to be removed mechanically.
`cues.lint_description` reports violations; it never rejects.

Note `sound_source` is the *description* field. `source` is the pipeline's existing **provenance**
field (`gemini+dsp`) and the verifier overwrites it — don't reuse that name.

## Tests

Inject a fake Gemini via `annotate_clip(query_fn=...)`. It receives
`(model, prompt, video_bytes=, audio_bytes=, mime_type=, video_fps=, response_schema=, validate=)`;
`_logged_llm_call` inspects the callable's signature and only passes the newer kwargs if it accepts
them, so older stubs keep working.
