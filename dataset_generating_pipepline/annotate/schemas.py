"""Gemini response schemas — the contract each LLM stage must satisfy.

Plain JSON-Schema dicts rather than Pydantic models, because ``google-genai``
accepts them directly and they double as documentation inside the prompt.

Why these exist
---------------
Without a schema the pipeline lost a whole 4.4 s window of annotations when one
reply came back truncated: the proposer looked for a ``cues`` key, found a bare
cue object instead, and read the window as silent. Separately, the audio-only
prompt said "same schema" without ever stating it, so its cues arrived with no
``start_time_ms`` and no ``audio_type``, defaulted to 0 and ``SFX``, and a
clock-shift heuristic then stacked six of them on the window's first frame.

``propertyOrdering`` matters: Gemini emits fields in the order given, so putting
the evidence fields (``source_audio_context``) before the conclusion fields
encourages the model to commit to what it heard before naming it.
"""
from __future__ import annotations

from typing import Any

AUDIO_TYPES = ["SFX", "AMBIENCE", "MUSIC", "MOVIE_BGM", "DIALOGUE", "NARRATOR"]
EVENT_TYPES = ["INSTANT", "EVENT", "CONTINUOUS", "SEGMENT", "GLOBAL"]
ALIGNMENT_RELATIONS = ["SYNCHRONOUS", "ANTICIPATORY", "REACTIVE", "CONTEXTUAL", "TRANSITIONAL"]
VIDEO_TYPES = [
    "ACTION", "DIALOGUE", "ESTABLISHING", "CHASE", "FIGHT",
    "REVEAL", "EMOTIONAL", "HORROR_TENSION", "TRAVEL", "OTHER",
]
GESTURE_KINDS = [
    "drop_hit", "drop_out", "stop", "build_up", "swell", "stinger", "mood_turn",
]
GESTURE_FUNCTIONS = [
    "accent_reveal", "land_scare", "release_tension", "mark_transition",
    "underline_emotion", "punctuate_cut", "none",
]

# ---------------------------------------------------------------------------
# Explanation
# ---------------------------------------------------------------------------

EXPLANATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "video_content": {"type": "string", "description": "Timestamped beat sheet, ms ranges"},
        "scene_gravity": {"type": "string"},
        "scene_interpretation": {"type": "string"},
        "audio_asthetics": {"type": "string", "description": "What is actually audible"},
        "video_type": {"type": "string", "enum": VIDEO_TYPES},
    },
    "required": [
        "video_content", "scene_gravity", "scene_interpretation",
        "audio_asthetics", "video_type",
    ],
    "propertyOrdering": [
        "video_content", "audio_asthetics", "scene_gravity",
        "scene_interpretation", "video_type",
    ],
}

# ---------------------------------------------------------------------------
# Cue proposer
# ---------------------------------------------------------------------------

#: The four description fields. Assembled into the CLAP query by
#: ``annotate.cues.build_match_query``; never taken from free text, because a
#: purpose phrase ("an impactful hit to build tension") measured z=2.28 on a span
#: whose truthful description measured 0.64 — the model's own words about intent
#: score better than its words about the sound.
_DESCRIPTION_FIELDS: dict[str, Any] = {
    "sound_source": {"type": "string", "description": "What makes the sound: a rifle, a car door, a crowd"},
    "material": {"type": "string", "description": "What it is made of or hits: steel, wood, glass, gravel"},
    "action": {"type": "string", "description": "What happens: slams, scrapes, fires, revs"},
    "character": {"type": "string", "description": "How it sounds: dry, boomy, bright, muffled, close, distant"},
}

CUE_PROPERTIES: dict[str, Any] = {
    "cue_id": {"type": "string"},
    "anchor_id": {
        "type": "string",
        "description": "The listed anchor this cue names, e.g. a041. Empty only for a cue you added.",
    },
    "source_audio_context": {
        "type": "string",
        "description": "What you HEAR at this time, before naming it. Required.",
    },
    "audio_type": {"type": "string", "enum": AUDIO_TYPES},
    "event_type": {"type": "string", "enum": EVENT_TYPES},
    "alignment_relation": {"type": "string", "enum": ALIGNMENT_RELATIONS},
    "audio_class": {"type": "string", "description": "One-line human-readable caption"},
    **_DESCRIPTION_FIELDS,
    "alt_hypotheses": {
        "type": "array",
        "items": {"type": "string"},
        "description": "1-2 other sounds this could plausibly be. Used to test the naming.",
    },
    "start_time_ms": {"type": "integer", "description": "ORIGINAL timeline, never window-relative"},
    "duration_ms": {"type": "integer"},
    "end_time_ms": {"type": "integer"},
    "impact_times_ms": {
        "type": "array",
        "items": {"type": "integer"},
        "description": "Every hit inside a dense CONTINUOUS burst",
    },
    "cue_trigger": {"type": "string", "description": "The on-screen event that motivates it"},
    "visual_evidence": {"type": "string"},
    "transcript": {"type": "string", "description": "Spoken words, for DIALOGUE/NARRATOR only"},
    "audible": {
        "type": "boolean",
        "description": "True only if you can hear it. False = visible but silent; still return it.",
    },
}

_CUE_REQUIRED = [
    "cue_id", "source_audio_context", "audio_type", "event_type",
    "alignment_relation", "audio_class", "sound_source", "action", "character",
    "start_time_ms", "duration_ms", "audible",
]

CUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": CUE_PROPERTIES,
    "required": _CUE_REQUIRED,
    # Evidence first, naming second, timing third.
    "propertyOrdering": [
        "cue_id", "anchor_id", "source_audio_context", "audible", "audio_type",
        "event_type", "alignment_relation", "sound_source", "material", "action",
        "character", "audio_class", "alt_hypotheses", "start_time_ms",
        "duration_ms", "end_time_ms", "impact_times_ms", "cue_trigger",
        "visual_evidence", "transcript",
    ],
}

PROPOSER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"cues": {"type": "array", "items": CUE_SCHEMA}},
    "required": ["cues"],
}

# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "grounded": {"type": "boolean"},
                    "verdict": {"type": "string", "enum": ["keep", "drop", "relabel"]},
                    "reason": {"type": "string"},
                    "audio_class": {"type": "string", "description": "Only when verdict=relabel"},
                },
                "required": ["id", "verdict", "grounded", "reason"],
                "propertyOrdering": ["id", "grounded", "verdict", "reason", "audio_class"],
            },
        }
    },
    "required": ["verdicts"],
}

# ---------------------------------------------------------------------------
# Music gestures (plan stage 7; schema defined here so the contract is one file)
# ---------------------------------------------------------------------------

MUSIC_GESTURE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "gestures": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "gesture_id": {"type": "string"},
                    "kind": {"type": "string", "enum": GESTURE_KINDS},
                    "musical": {
                        "type": "string",
                        "description": "Must restate the measured BPM, key and delta_db",
                    },
                    "emotional": {"type": "string", "description": "1-3 words, before -> after"},
                    "function": {"type": "string", "enum": GESTURE_FUNCTIONS},
                    "generation_prompt": {"type": "string"},
                    "confidence": {
                        "type": "string",
                        "enum": ["clear", "plausible", "uncertain"],
                    },
                },
                "required": ["gesture_id", "kind", "musical", "emotional", "function", "confidence"],
                "propertyOrdering": [
                    "gesture_id", "kind", "musical", "emotional", "function",
                    "generation_prompt", "confidence",
                ],
            },
        }
    },
    "required": ["gestures"],
}


def schema_as_prompt_block(schema: dict[str, Any]) -> str:
    """Render a schema as compact JSON for inlining in a prompt.

    The schema is enforced by the API, but stating it in the prompt as well
    measurably improves field quality — and it is the only way the model learns
    what ``character`` or ``alt_hypotheses`` are actually for.
    """
    import json

    return json.dumps(schema, indent=2)
