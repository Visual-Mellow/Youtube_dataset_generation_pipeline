"""Layer 1 — Gemini cue proposer (anchored slot-filling).

LOW: one A/V call over the whole clip with the full anchor list injected.
HIGH: per scene-snapped window (``core.windowing``), A/V call + optional
audio-only call; proposals are merged afterward. Windows tile the clip and only
their *core* span is annotated, so one sound cannot be proposed twice.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from core.schemas import PipelineConfig
from core.windowing import Window, plan_scene_windows
from perception.anchors import format_anchors_for_prompt
from annotate.prompts import PROPOSER_PROMPT, AUDIO_ONLY_PROPOSER_PROMPT
from annotate.schemas import PROPOSER_SCHEMA

#: Roles worth showing a proposer. ``speech`` is deliberately absent: a vocals
#: stem yields ~100 syllable anchors per 30 s, which would crowd the SFX out of
#: the 40-line budget, and dialogue cues are seeded from ASR segments anyway
#: (`_seed_dialogue_from_asr`). The syllable anchors still exist in anchors.json
#: so snap can refuse to put a gunshot on one.
NAMEABLE_ROLES = {
    "sfx", "ambience_texture", "music_percussive", "music_tonal", "music_gesture",
}

#: The A/V pass also gets picture events, which the prompt uses for grounding
#: (``intensity_change`` marks a real cut; it must not invent audio by itself).
AV_ROLES = NAMEABLE_ROLES | {"visual"}

LOG = logging.getLogger("visualmellow.annotate.proposer")

_AUDIO_TYPES = {"SFX", "AMBIENCE", "MUSIC", "MOVIE_BGM", "NARRATOR", "DIALOGUE"}
_EVENT_TYPES = {"INSTANT", "EVENT", "CONTINUOUS", "SEGMENT", "GLOBAL"}
_ALIGN = {"SYNCHRONOUS", "ANTICIPATORY", "REACTIVE", "CONTEXTUAL", "TRANSITIONAL"}
_STOP = {"a", "an", "the", "of", "on", "in", "with", "and", "continuous", "close", "mid", "distant", "not", "none"}


def build_windows(
    duration_ms: int,
    cfg: PipelineConfig,
    anchors: list[dict[str, Any]],
) -> list[Window]:
    """Return the HIGH proposer's windows, snapped to the clip's visual cuts.

    ``cut`` anchors are the clip's scene boundaries (``perception/video_cues.py``);
    v2 absorbed 27 of 28 of them into audio onsets, which is why windows used to
    land mid-scene.
    """
    cuts = [int(a["t_ms"]) for a in anchors if a.get("kind") == "cut"]
    windows = plan_scene_windows(
        duration_ms,
        cuts,
        target_ms=cfg.windows.target_ms,
        max_ms=cfg.windows.max_ms,
        min_tail_ms=cfg.windows.min_tail_ms,
        context_ms=cfg.windows.context_ms,
        snap_tol_ms=cfg.windows.cut_snap_tol_ms,
    )
    LOG.info("Proposer windows (%d cuts): %s", len(cuts), windows)
    return windows


_BED_EVENT_TYPES = {"CONTINUOUS", "SEGMENT", "GLOBAL"}


def _context_note(context_ms: int, core_start_ms: int) -> str:
    """The one paragraph that makes the lead-in context rather than more window."""
    if context_ms <= 0:
        return ""
    return (
        f"The first {context_ms} ms of the attached media is CONTEXT ONLY, so you can "
        f"hear what a sound continues from. Do NOT annotate it: every cue must start "
        f"at or after {core_start_ms} ms, and a cue starting earlier is discarded. "
        f"A bed (AMBIENCE/MUSIC) already running when the context begins is still "
        f"wanted — emit it starting at {core_start_ms} ms with "
        f"alignment_relation = CONTEXTUAL.\n"
    )


def _cue_end_ms(cue: dict[str, Any]) -> int:
    start = int(cue.get("start_time_ms") or 0)
    end = cue.get("end_time_ms")
    if end is not None:
        try:
            return max(start, int(round(float(end))))
        except (TypeError, ValueError):
            pass
    try:
        return start + max(0, int(round(float(cue.get("duration_ms") or 0))))
    except (TypeError, ValueError):
        return start


def stitch_beds(
    earlier: list[dict[str, Any]],
    new_cues: list[dict[str, Any]],
    *,
    join_tol_ms: int = 600,
) -> list[dict[str, Any]]:
    """Extend a bed from a previous window instead of starting a second one.

    Windows tile the clip, so a rain bed spanning it is proposed once per window
    and would ship as N fragments of one sound. A new bed that starts where an
    earlier bed ends (same type, same naming) **extends that cue in place** and is
    dropped from the returned list. Times stay proposals — snap still owns them.
    """
    kept: list[dict[str, Any]] = []
    for cue in new_cues:
        if str(cue.get("event_type") or "").upper() not in _BED_EVENT_TYPES:
            kept.append(cue)
            continue
        start = int(cue.get("start_time_ms") or 0)
        match = None
        for prev in earlier:
            if str(prev.get("event_type") or "").upper() not in _BED_EVENT_TYPES:
                continue
            if str(prev.get("audio_type") or "").upper() != str(cue.get("audio_type") or "").upper():
                continue
            if abs(_cue_end_ms(prev) - start) > join_tol_ms:
                continue
            if _text_sim(str(prev.get("audio_class") or ""), str(cue.get("audio_class") or "")) < 0.4:
                continue
            match = prev
            break
        if match is None:
            kept.append(cue)
            continue
        end = _cue_end_ms(cue)
        if end > _cue_end_ms(match):
            match["end_time_ms"] = end
            match["duration_ms"] = end - int(match.get("start_time_ms") or 0)
        match["stitched_windows"] = int(match.get("stitched_windows") or 1) + 1
        LOG.info(
            "stitch_beds: extended %s (%s) to %d ms instead of a new cue at %d ms",
            match.get("cue_id"), match.get("audio_type"), _cue_end_ms(match), start,
        )
    return kept


def propose_cues(
    *,
    clip_path,
    clip_bytes: bytes,
    duration_ms: int,
    explanation: dict[str, Any],
    anchors_doc: dict[str, Any],
    cfg: PipelineConfig,
    llm_call,
) -> list[dict[str, Any]]:
    """Run LOW or HIGH proposer and return raw cue dicts (pre-verifier).

    ``llm_call(stage, model, prompt, *, video_bytes=None, audio_bytes=None,
    mime_type=..., video_fps=...) -> Any`` is injected by the orchestrator so
    every call is logged centrally.
    """
    anchors = list(anchors_doc.get("anchors") or [])
    story = json.dumps(explanation, ensure_ascii=False)

    if cfg.flags.per_window_proposer:
        windows = build_windows(duration_ms, cfg, anchors)
        all_cues: list[dict[str, Any]] = []
        for window in windows:
            # Audio FIRST, and it owns the naming. The audio-only pass cannot see
            # the picture, so it cannot name a sound because something is visible.
            # Running A/V first and merging audio-only in as a second opinion (the
            # old order) is how a visible helicopter with no rotor noise became a
            # cue: the A/V pass had already committed to the label.
            primary: list[dict[str, Any]] = []
            if cfg.flags.audio_only_pass:
                # Self-consistency. One sample cannot tell an invented name from a
                # real one; several at temperature>0 can, because a hallucination
                # rarely recurs. Costs `votes` audio calls, the cheapest in the run.
                votes = max(1, int(getattr(cfg.flags, "audio_only_votes", 1) or 1))
                runs = [
                    _propose_window(
                        clip_path=clip_path,
                        duration_ms=duration_ms,
                        window=window,
                        story=story,
                        anchors=anchors,
                        cfg=cfg,
                        llm_call=llm_call,
                        audio_only=True,
                        full_clip_bytes=None,
                        temperature=None if votes == 1 else 0.7,
                        seed=None if votes == 1 else 7 + k,
                    )
                    for k in range(votes)
                ]
                primary = runs[0] if votes == 1 else vote_cues(runs)
            av = _propose_window(
                clip_path=clip_path,
                duration_ms=duration_ms,
                window=window,
                story=story,
                anchors=anchors,
                cfg=cfg,
                llm_call=llm_call,
                audio_only=False,
                full_clip_bytes=(
                    clip_bytes
                    if (window.context_start_ms == 0 and window.end_ms >= duration_ms)
                    else None
                ),
            )
            merged = merge_proposals(primary, av) if primary else av
            all_cues.extend(stitch_beds(all_cues, merged))
        # Also seed dialogue cues directly from ASR so we never miss speech.
        all_cues = _seed_dialogue_from_asr(all_cues, anchors_doc)
        return all_cues

    # LOW: single whole-clip call.
    cues = _propose_window(
        clip_path=clip_path,
        duration_ms=duration_ms,
        window=Window(0, 0, duration_ms),
        story=story,
        anchors=anchors,
        cfg=cfg,
        llm_call=llm_call,
        audio_only=False,
        full_clip_bytes=clip_bytes,
    )
    return _seed_dialogue_from_asr(cues, anchors_doc)


def _propose_window(
    *,
    clip_path,
    duration_ms: int,
    window: Window,
    story: str,
    anchors: list[dict[str, Any]],
    cfg: PipelineConfig,
    llm_call,
    audio_only: bool,
    full_clip_bytes: bytes | None,
    temperature: float | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    from perception.audio_io import extract_audio_bytes, extract_video_bytes

    window_start_ms, window_end_ms = window.start_ms, window.end_ms
    # Media covers the context lead-in as well; only the core is annotated.
    clip_origin_ms = window.context_start_ms
    clip_duration_ms = window_end_ms - clip_origin_ms
    context_ms = window_start_ms - clip_origin_ms
    # The audio-only pass has no picture, so visual anchors are noise to it — and
    # excluding them keeps its list inside the 40-anchor cap instead of truncating.
    # Anchors for the core only, at a fixed density, so a longer window shows
    # more lines instead of truncating its list.
    anchor_text = format_anchors_for_prompt(
        anchors, window_start_ms, window_end_ms,
        limit=max(10, int(round(cfg.windows.max_anchors_per_s * (window_end_ms - window_start_ms) / 1000.0))),
        roles=NAMEABLE_ROLES if audio_only else AV_ROLES,
    )
    template = AUDIO_ONLY_PROPOSER_PROMPT if audio_only else PROPOSER_PROMPT
    prompt = template.format(
        video_duration_ms=duration_ms,
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        clip_origin_ms=clip_origin_ms,
        clip_duration_ms=clip_duration_ms,
        context_note=_context_note(context_ms, window_start_ms),
        visual_story=story,
        anchors=anchor_text,
    )

    stage = "proposer_audio_only" if audio_only else "proposer_av"
    # A window showing many anchors should not come back empty; retry once if it does.
    n_anchor_lines = anchor_text.count("\n") + 1 if "(none" not in anchor_text else 0

    def _validate(parsed: Any) -> bool:
        if n_anchor_lines < 10:
            return True
        cues, _ = _parse_cues(parsed)
        return bool(cues)

    if audio_only:
        audio_bytes = extract_audio_bytes(
            clip_path, start_ms=clip_origin_ms, duration_ms=clip_duration_ms,
            sample_rate=cfg.perception.sample_rate,
        )
        result = llm_call(
            stage, cfg.models.proposer, prompt,
            audio_bytes=audio_bytes, mime_type="audio/wav",
            response_schema=PROPOSER_SCHEMA, validate=_validate,
            temperature=temperature, seed=seed,
        )
    else:
        if full_clip_bytes is not None:
            video_bytes = full_clip_bytes
        else:
            video_bytes = extract_video_bytes(
                clip_path, start_ms=clip_origin_ms, duration_ms=clip_duration_ms,
            )
        result = llm_call(
            stage, cfg.models.proposer, prompt,
            video_bytes=video_bytes, mime_type="video/mp4",
            video_fps=cfg.perception.gemini_video_fps,
            response_schema=PROPOSER_SCHEMA, validate=_validate,
            temperature=temperature, seed=seed,
        )

    raw, malformed = _parse_cues(result)
    if malformed:
        # Loud, because a silently dropped cue is indistinguishable from silence.
        LOG.warning(
            "%s [%d,%d]: discarded %d malformed cues: %s",
            stage, window_start_ms, window_end_ms, len(malformed),
            "; ".join(malformed[:5]),
        )

    # No clock-shift heuristic. It used to guess that a window's cues were
    # clip-relative and add the origin to all of them, which is how six cues ended
    # up stacked on a window's first frame. The prompt now states the origin and
    # the schema requires an absolute time, so a cue outside the window is simply
    # wrong and is dropped with a reason.
    out = []
    n_outside = 0
    tag = "ao" if audio_only else "av"
    # Repeated samples of the same window must not emit the same cue_id: the
    # judge keys verdicts by id and one collision applied one verdict to four
    # unrelated cues.
    if seed is not None:
        tag = f"{tag}s{int(seed)}"
    for i, c in enumerate(raw):
        start = int(c["start_time_ms"])
        # outside_core: a cue in the context lead-in belongs to the window that
        # owns that span. Dropping it structurally is what removes the
        # cross-window duplicates the judge used to catch (6 of its 8 drops).
        if not (window_start_ms - 200 <= start <= window_end_ms + 200):
            n_outside += 1
            continue
        c["source"] = "audio_only_agent" if audio_only else "foley_agent"
        # Make the id unique at creation. Every window numbers its cues from
        # cue_001 independently, so several windows emit "cue_005"; the judge keys
        # its verdicts by id, and a collision applied ONE verdict to FOUR different
        # cues (a percussion hit, a punch, rain and a line of dialogue all had their
        # audio_class overwritten with the same string). Suffixing at the end of the
        # verifier was too late to prevent that.
        c["cue_id"] = f"w{window_start_ms // 1000:03d}{tag}_{c.get('cue_id') or 'cue'}_{i:02d}"
        out.append(c)
    if n_outside:
        LOG.warning(
            "%s [%d,%d]: outside_core — dropped %d cues timed outside the window core",
            stage, window_start_ms, window_end_ms, n_outside,
        )

    n_shown = anchor_text.count("\n") + 1 if anchor_text.strip() and "(none" not in anchor_text else 0
    if n_shown >= 10 and not out:
        # An empty result for a window full of anchors is a failure, not silence.
        LOG.error(
            "%s [%d,%d]: 0 cues returned for a window showing %d anchors — "
            "treat this window as UNANNOTATED, not silent",
            stage, window_start_ms, window_end_ms, n_shown,
        )
    LOG.info("%s [%d,%d]: %d cues (%d shown anchors)", stage, window_start_ms, window_end_ms, len(out), n_shown)
    return out


def _unwrap_cues(result: Any) -> list[Any]:
    """Find the cue list in whatever shape came back.

    A bare cue object used to be read as "no cues", which is how one truncated
    reply silently cost a 4.4 s window of annotations. Accept it as a
    one-element list instead.
    """
    if result is None:
        return []
    if isinstance(result, list):
        return result
    if not isinstance(result, dict):
        return []
    for key in ("cues", "audio_cues", "results"):
        value = result.get(key)
        if isinstance(value, list):
            return value
    # A single cue returned unwrapped: it has cue fields at the top level.
    if any(k in result for k in ("audio_class", "start_time_ms", "source_audio_context")):
        LOG.warning("Gemini returned a bare cue object; treating it as a 1-cue list")
        return [result]
    return []


def _parse_cues(result: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalise cues, returning ``(valid, reasons_for_discarded)``.

    A cue with no usable ``start_time_ms`` is **discarded**, not defaulted to 0.
    The old code defaulted, which combined with the clock-shift heuristic to
    stack six cues on a window's first frame and label them all SFX.
    """
    raw = _unwrap_cues(result)
    out: list[dict[str, Any]] = []
    bad: list[str] = []

    for i, c in enumerate(raw, start=1):
        if not isinstance(c, dict):
            bad.append(f"#{i} not an object")
            continue
        cue_id = str(c.get("cue_id") or f"cue_{i:03d}")

        audio_class = str(c.get("audio_class") or "").strip()
        if not audio_class or audio_class.lower() == "none":
            # "none" is the model correctly declining an anchor, not an error.
            continue

        start_raw = c.get("start_time_ms")
        if start_raw is None or (isinstance(start_raw, str) and not start_raw.strip()):
            bad.append(f"{cue_id} has no start_time_ms")
            continue
        try:
            start = int(round(float(start_raw)))
        except (TypeError, ValueError):
            bad.append(f"{cue_id} start_time_ms={start_raw!r} is not a number")
            continue
        if start < 0:
            bad.append(f"{cue_id} start_time_ms={start} is negative")
            continue

        typ = str(c.get("audio_type") or "").upper()
        if typ not in _AUDIO_TYPES:
            bad.append(f"{cue_id} audio_type={typ!r} invalid")
            continue

        # A quoted phrase is speech, whatever the model called it.
        if typ == "SFX" and (c.get("transcript") or _looks_like_speech(audio_class)):
            typ = "DIALOGUE"

        try:
            dur = max(50, int(round(float(c.get("duration_ms") or 500))))
        except (TypeError, ValueError):
            dur = 500
        end_raw = c.get("end_time_ms")
        try:
            end = int(round(float(end_raw))) if end_raw is not None else start + dur
        except (TypeError, ValueError):
            end = start + dur
        if end <= start:
            end = start + dur

        event_type = str(c.get("event_type") or "EVENT").upper()
        if event_type not in _EVENT_TYPES:
            event_type = "EVENT"
        align = str(c.get("alignment_relation") or "SYNCHRONOUS").upper()
        if align not in _ALIGN:
            align = "SYNCHRONOUS"

        impacts = c.get("impact_times_ms") or []
        if not isinstance(impacts, list):
            impacts = []
        try:
            impacts = [int(round(float(t))) for t in impacts]
        except (TypeError, ValueError):
            impacts = []

        alts = c.get("alt_hypotheses") or []
        if not isinstance(alts, list):
            alts = [str(alts)]
        alts = [str(a).strip() for a in alts if str(a).strip()][:3]

        anchor_id = c.get("anchor_id")
        anchor_id = str(anchor_id).strip() or None if anchor_id else None

        out.append({
            "cue_id": cue_id,
            "anchor_id": anchor_id,
            "audio_type": typ,
            "audio_class": audio_class,
            "audio_prompt": audio_class,
            # The four measured-vocabulary description fields. Kept separate from
            # audio_class because the CLAP query is assembled from these, and
            # free text reliably drifts into purpose language.
            "sound_source": str(c.get("sound_source") or c.get("source") or "").strip(),
            "material": str(c.get("material") or "").strip(),
            "action": str(c.get("action") or "").strip(),
            "character": str(c.get("character") or "").strip(),
            "alt_hypotheses": alts,
            "cue_trigger": str(c.get("cue_trigger") or "").strip(),
            "alignment_relation": align,
            "event_type": event_type,
            "start_time_ms": start,
            "duration_ms": end - start,
            "end_time_ms": end,
            "visual_evidence": str(c.get("visual_evidence") or "").strip(),
            "source_audio_context": str(c.get("source_audio_context") or "").strip(),
            "impact_times_ms": impacts,
            "transcript": c.get("transcript"),
            # The model's own claim. A visible-but-silent source arrives here as
            # False and is kept as a labelled hypothesis rather than deleted.
            "model_audible": bool(c.get("audible", True)),
        })
    return out, bad


_SPEECH_MARKERS = (
    "says", "saying", "speaks", "speaking", "voice saying", "dialogue",
    "whispers", "shouts", "yells", "asks", "replies",
)


def _looks_like_speech(text: str) -> bool:
    """A cue whose description quotes or reports speech is dialogue, not an effect.

    Catches the observed failures `SFX | man says "I don't like it"`,
    `SFX | I can't avoid` and `SFX | A man speaking in a deep voice`.
    """
    low = (text or "").lower()
    if any(m in low for m in _SPEECH_MARKERS):
        return True
    return ('"' in text or "'" in text) and any(
        w in low for w in ("man", "woman", "male", "female", "he ", "she ", "voice")
    )


def _stem(t: str) -> str:
    for suf in ("ing", "es", "s"):
        if len(t) > 4 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def _tokens(text: str) -> set[str]:
    return {_stem(t) for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOP}


def _text_sim(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def vote_cues(
    runs: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Union repeated proposer samples, recording how many agreed on each *place*.

    Self-consistency is the only hallucination check here that needs no extra
    model: nothing else in the loop can verify a cue against the audio, because
    the judge reads the same evidence the proposer did.

    The vote is on **where**, not on what. Measured on three samples of
    clip_003's two windows: the same sound is re-worded every time (``"heavy
    synth bass thud"`` vs ``"heavy drum hit"``, token similarity 0.33) and
    re-timed by 1.6-10 s, so keying on text + start time matched *nothing* — 39
    cues from samples of 15/11/13 gave 39 distinct groups. Keying on the
    ``anchor_id`` the model names, plus ``audio_type``, gave 8 groups at >=2
    votes in the same data. That is also the only key consistent with the
    architecture: DSP owns the location, so the location is the part two samples
    can actually agree on. Checking the *name* needs audio embeddings, not votes.

    All distinct names in a group are kept and share the group's vote count, so
    two coincident sounds on one anchor (the machine gun and the whoosh at
    17.12 s) are not collapsed back into one. Cues with no ``anchor_id`` — beds,
    ASR-less dialogue — are grouped by ``audio_type`` alone within the window.

    Nothing is dropped here. Every cue carries ``consensus_votes`` and
    ``consensus_runs``; ``verifier._rule_consensus`` decides and logs, so a
    one-off still lands in ``rejected_cues.json``. ``consensus_runs`` counts only
    samples that returned cues at all: one empty reply (seen once in three) must
    not make every other cue look unconfirmed.
    """
    def _key(c: dict[str, Any]) -> tuple[str, str]:
        return (str(c.get("anchor_id") or ""), str(c.get("audio_type") or "").upper())

    answered = [r for r in runs if r]
    votes: dict[tuple[str, str], int] = {}
    for run in answered:
        for k in {_key(c) for c in run}:
            votes[k] = votes.get(k, 0) + 1

    out: list[dict[str, Any]] = []
    for run in answered:
        for c in run:
            item = dict(c)
            item["consensus_votes"] = votes[_key(c)]
            item["consensus_runs"] = len(answered)
            out.append(item)
    if len(answered) < len(runs):
        LOG.warning(
            "Self-consistency: %d of %d samples returned no cues; voting over %d",
            len(runs) - len(answered), len(runs), len(answered),
        )
    LOG.info(
        "Self-consistency over %d samples: %d cues on %d places, %d places confirmed by >=2",
        len(answered), len(out), len(votes), sum(1 for v in votes.values() if v >= 2),
    )
    return out


def merge_proposals(
    audio_cues: list[dict[str, Any]],
    av_cues: list[dict[str, Any]],
    *,
    time_tol_ms: int = 400,
) -> list[dict[str, Any]]:
    """Merge the audio-only naming with the A/V pass's visual grounding.

    ``audio_cues`` is authoritative for *what the sound is*, because that pass had
    no picture to be misled by. The A/V pass contributes:

    - ``cue_trigger`` / ``visual_evidence`` on cues both passes found,
    - cues the audio pass missed, kept but marked ``visual_only_claim`` so the
      audibility stage can grade them instead of them entering as fact.

    Nothing is deleted here. A sound only the picture suggests is a labelled
    hypothesis, which is useful data; silently promoting it to a cue is not.
    """
    out = [dict(p) for p in audio_cues]
    grounded = 0
    visual_only = 0

    for e in av_cues:
        e_start = int(e.get("start_time_ms") or 0)
        e_type = str(e.get("audio_type") or "").upper()
        match = None
        for p in out:
            if str(p.get("audio_type") or "").upper() != e_type:
                continue
            if abs(int(p.get("start_time_ms") or 0) - e_start) > time_tol_ms:
                continue
            if _text_sim(str(p.get("audio_class") or ""), str(e.get("audio_class") or "")) >= 0.4:
                match = p
                break

        if match is not None:
            # Keep the audio naming and timing; take only what needs eyes.
            for key in ("cue_trigger", "visual_evidence"):
                if e.get(key) and not match.get(key):
                    match[key] = e[key]
            match["confirmed_by_av"] = True
            if _text_sim(str(match.get("audio_class") or ""), str(e.get("audio_class") or "")) < 0.85:
                match["av_class"] = e.get("audio_class")
                match["av_audio_only_disagree"] = True
            grounded += 1
            continue

        item = dict(e)
        item["visual_only_claim"] = True
        if not item.get("model_audible", True):
            item["model_said_inaudible"] = True
        out.append(item)
        visual_only += 1

    LOG.info(
        "Merge: %d audio-named (%d confirmed by picture), %d A/V-only claims kept for grading",
        len(audio_cues), grounded, visual_only,
    )
    return out


def _seed_dialogue_from_asr(
    cues: list[dict[str, Any]],
    anchors_doc: dict[str, Any],
) -> list[dict[str, Any]]:
    """Ensure every ASR segment has a DIALOGUE cue (timing from Whisper)."""
    segments = (anchors_doc.get("asr") or {}).get("segments") or []
    if not segments:
        return cues
    existing = [
        (int(c["start_time_ms"]), int(c["end_time_ms"]))
        for c in cues
        if str(c.get("audio_type") or "").upper() in {"DIALOGUE", "NARRATOR"}
    ]
    out = list(cues)
    for i, seg in enumerate(segments):
        start = int(seg["start_ms"])
        end = int(seg["end_ms"])
        text = (seg.get("text") or "").strip()
        if not text or end <= start:
            continue
        # Skip if an existing dialogue cue already covers this span.
        if any(abs(s - start) < 400 or (s <= start < e) for s, e in existing):
            continue
        out.append({
            "cue_id": f"dlg_{i:03d}",
            "anchor_id": None,
            "audio_type": "DIALOGUE",
            "audio_class": f"spoken dialogue: {text[:120]}",
            "audio_prompt": f"spoken dialogue: {text[:120]}",
            "cue_trigger": "ASR speech segment",
            "alignment_relation": "SYNCHRONOUS",
            "event_type": "EVENT",
            "start_time_ms": start,
            "duration_ms": end - start,
            "end_time_ms": end,
            "visual_evidence": "",
            "source_audio_context": "whisper word timestamps",
            "impact_times_ms": [],
            "transcript": text,
            "source": "asr",
        })
    return out
