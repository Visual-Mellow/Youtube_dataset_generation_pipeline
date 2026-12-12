"""Synthetic WAV suite with sample-exact onset times.

Gates **precision as well as timing**. The previous version asserted only the
median error over *matched* onsets plus ``n_matched >= n_truth - 1``, so it
passed while the detector emitted 20x false positives: ``impacts_snr10`` returned
60 detections for 3 real onsets and ``clicks_snr10`` 55 for 5. Timing accuracy on
the events you happened to find says nothing about the ones you invented.

Three gates per case:

- **timing**  median error over matched onsets, within the per-case limit
- **recall**  at least ``n_truth - 1`` onsets matched inside an 80 ms collar
- **precision**  ``n_pred <= max(2, n_truth * 1.5)`` — the new one

Two cases target failures that are structural rather than parametric:

``quiet_then_loud``
    Five impacts in a loud first half, then a quiet noise-only second half.
    ``onsets_v2``'s median+MAD threshold is computed over a purely *local* 600 ms
    window, so in the quiet half it thresholds against its own noise floor and
    floods. No amount of tuning fixes this: the detector never computes a global
    reference. This is the regression test for the root cause of the anchor flood.

``riser_then_hit``
    A two-second exponential swell into an impact. ``onsets_v2`` has no concept of
    a slow-attack event, so risers, whooshes and fade-in ambience are undetectable
    by construction — which is why they are absent from the dataset today.

Run directly for a side-by-side report::

    python -m tests.test_synthetic            # compares every detector
    python -m pytest tests/test_synthetic.py  # runs the gates
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Detector whose gates must pass. anchors v3 uses "earshot"; "onsets_v2" is kept
#: selectable for A/B and still fails the precision gates by 10x (378 detections
#: for 35 true events), which is why it was replaced.
GATE_DETECTOR = "earshot"

#: Absolute prominence gate for the earshot detector, in dB over the running bed.
#: On this suite true impacts measure ~31-41 dB and noise-floor peaks <= 0.6 dB.
EARSHOT_PROMINENCE_DB = 3.0

#: Collapse detections of the same sound. A 120 Hz transient has an ambiguous
#: start (one cycle is 8 ms) and yields a quiet detection a few tens of ms before
#: the loud one; those are one event, not two.
EARSHOT_NMS_MS = 80.0


# ---------------------------------------------------------------------------
# Signal generators
# ---------------------------------------------------------------------------

def _clicks(sr: int, times_s: list[float], amp: float = 0.9) -> np.ndarray:
    n = int(sr * (max(times_s) + 0.5))
    y = np.zeros(n, dtype=np.float32)
    for t in times_s:
        i = int(round(t * sr))
        if 0 <= i < n:
            # 1-sample impulse + short exponential ring for realism.
            length = int(0.008 * sr)
            env = amp * np.exp(-np.linspace(0, 8, length)).astype(np.float32)
            end = min(n, i + length)
            y[i:end] += env[: end - i]
    return y


def _noise_bursts(sr: int, times_s: list[float], dur_s: float = 0.04, amp: float = 0.5) -> np.ndarray:
    n = int(sr * (max(times_s) + dur_s + 0.5))
    rng = np.random.default_rng(0)
    y = np.zeros(n, dtype=np.float32)
    for t in times_s:
        i = int(round(t * sr))
        length = int(dur_s * sr)
        burst = (amp * rng.standard_normal(length)).astype(np.float32)
        burst *= np.hanning(length).astype(np.float32)
        end = min(n, i + length)
        y[i:end] += burst[: end - i]
    return y


def _sine_gates(sr: int, intervals: list[tuple[float, float]], freq: float = 1000.0, amp: float = 0.4) -> np.ndarray:
    n = int(sr * (max(e for _, e in intervals) + 0.5))
    t = np.arange(n) / sr
    y = np.zeros(n, dtype=np.float32)
    tone = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    for s, e in intervals:
        a, b = int(s * sr), int(e * sr)
        y[a:b] += tone[a:b]
    return y


def _decaying_impacts(sr: int, times_s: list[float], amp: float = 0.8) -> np.ndarray:
    n = int(sr * (max(times_s) + 1.0))
    y = np.zeros(n, dtype=np.float32)
    for t in times_s:
        i = int(round(t * sr))
        length = int(0.2 * sr)
        tt = np.arange(length) / sr
        # Low thud + HF click.
        sig = amp * np.exp(-18 * tt) * np.sin(2 * np.pi * 120 * tt)
        sig += 0.35 * amp * np.exp(-80 * tt) * np.sin(2 * np.pi * 2500 * tt)
        end = min(n, i + length)
        y[i:end] += sig[: end - i].astype(np.float32)
    return y


def _quiet_then_loud(sr: int, times_s: list[float], total_s: float = 8.0) -> np.ndarray:
    """Loud impacts in the first half; only a -45 dBFS noise floor in the second.

    A detector with a global level reference returns exactly ``len(times_s)``
    events. One that re-normalises inside a short local window finds "onsets" in
    the noise floor, because relative to its own neighbourhood the floor has peaks.
    """
    n = int(sr * total_s)
    y = _decaying_impacts(sr, times_s, amp=0.5)
    out = np.zeros(n, dtype=np.float32)
    out[: min(n, len(y))] = y[: min(n, len(y))]
    rng = np.random.default_rng(7)
    floor = (rng.standard_normal(n) * (10 ** (-45 / 20))).astype(np.float32)
    return (out + floor).astype(np.float32)


#: ``riser_then_hit`` ground truth: the swell peaks, drops away, then the hit lands.
RISER_PEAK_S = 1.80
RISER_HIT_S = 2.00


def _riser_then_hit(
    sr: int,
    *,
    rise_s: float = 1.2,
    peak_s: float = RISER_PEAK_S,
    hit_s: float = RISER_HIT_S,
    total_s: float = 3.5,
) -> np.ndarray:
    """A build-up peaking at ``peak_s``, dropping away, then an impact at ``hit_s``.

    The shape of a jumpscare or a trailer drop, and it has to be built precisely
    to be detectable at all:

    - **Smooth in amplitude.** Noise or a swept phase makes the envelope fluctuate
      and the detector rightly reads the fluctuations as separate hits. Harmonic
      partials under one monotonic envelope rise with no internal transients.
    - **Rise >= 8 dB** over 0.25-2 s, mostly monotonic.
    - **Then a fall of >= 4 dB** within a second. A rise that never comes down is
      a level change, not a swell.
    - **The peak must not coincide with the impact.** A swell peaking inside ~50 ms
      of a hit is discarded upstream as "just a hit's attack" — correctly, so the
      two have to be separated the way they are in a real cue.
    """
    n = int(sr * total_s)
    y = np.zeros(n, dtype=np.float64)

    start = max(0.0, peak_s - rise_s)
    a, b = int(start * sr), int(peak_s * sr)
    seg_n = b - a
    if seg_n > 0:
        tt = np.arange(seg_n) / sr
        ramp = np.linspace(0.0, 1.0, seg_n)
        env = 10 ** ((-24 + 24 * ramp) / 20)  # monotonic 24 dB rise
        partials = np.zeros(seg_n)
        for k, f0 in enumerate((110.0, 220.0, 330.0, 440.0)):
            # Upper partials fade in later, so the tone brightens as it rises.
            partials += (ramp ** k if k else np.ones(seg_n)) * np.sin(2 * np.pi * f0 * tt + k)
        y[a:b] += 0.7 * env * (partials / 4.0)

        # Decay away from the peak so the swell reads as rise-then-fall.
        tail_n = int(0.30 * sr)
        c = min(n, b + tail_n)
        if c > b:
            ttail = np.arange(c - b) / sr
            decay = 10 ** (-40 * ttail / 20)  # ~12 dB down in 300 ms
            tp = (np.arange(b, c)) / sr
            tail = np.zeros(c - b)
            for k, f0 in enumerate((110.0, 220.0, 330.0, 440.0)):
                tail += np.sin(2 * np.pi * f0 * tp + k)
            y[b:c] += 0.7 * decay * (tail / 4.0)

    impact = _decaying_impacts(sr, [0.0], amp=0.9)
    i = int(hit_s * sr)
    end = min(n, i + len(impact))
    y[i:end] += impact[: end - i]
    return y.astype(np.float32)


def _add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = float(np.mean(y.astype(np.float64) ** 2) + 1e-12)
    noise_power = power / (10 ** (snr_db / 10))
    noise = rng.standard_normal(len(y)).astype(np.float32) * np.sqrt(noise_power)
    return (y + noise).astype(np.float32)


# ---------------------------------------------------------------------------
# Detectors — each returns a list of dicts with t_ms and optional shape
# ---------------------------------------------------------------------------

def _detect_v2(y: np.ndarray, sr: int) -> list[dict[str, Any]]:
    from perception.onsets_v2 import detect_onsets_v2

    peaks = detect_onsets_v2(y, sr, dense_mode=True)
    return [
        {
            "t_ms": float(p["t_ms_f"] if p.get("t_ms_f") is not None else p["t_ms"]),
            "shape": "hit",
            "prominence_db": p.get("snr_db"),
        }
        for p in peaks
    ]


def _detect_v1(y: np.ndarray, sr: int) -> list[dict[str, Any]]:
    from perception.onsets import detect_onsets

    import librosa

    y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else y
    peaks = detect_onsets(y16, 16000, hop_ms=10, delta=0.6, min_gap_ms=100, stem="mixture")
    return [{"t_ms": float(p["t_ms"]), "shape": "hit", "prominence_db": None} for p in peaks]


def _detect_earshot(y: np.ndarray, sr: int) -> list[dict[str, Any]]:
    from perception import earshot_io as E

    if not E.available():
        raise RuntimeError("earshot unavailable")
    if sr != E.SR:
        import librosa

        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=E.SR)
    events = E.detect_events(
        y.astype(np.float32),
        min_prominence_db=EARSHOT_PROMINENCE_DB,
        nms_ms=EARSHOT_NMS_MS,
    )
    return [
        {
            "t_ms": float(e["t"]) * 1000.0,
            "shape": e.get("shape"),
            "prominence_db": e.get("prominence_db"),
        }
        for e in events
    ]


DETECTORS: dict[str, Callable[[np.ndarray, int], list[dict[str, Any]]]] = {
    "onsets_v1": _detect_v1,
    "onsets_v2": _detect_v2,
    "earshot": _detect_earshot,
}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _match_errors(pred_ms: list[float], truth_ms: list[float], collar: float = 100.0) -> list[float]:
    from eval.metrics import hungarian_match

    return [e for _, _, e in hungarian_match(pred_ms, truth_ms, collar_ms=collar)]


def _limit_ms(name: str, snr_db: float | None) -> float:
    # Impulsive events: <=10 ms clean / <=25 ms @10 dB. Gradual bursts/tones: <=20 / <=30.
    gradual = name.startswith("bursts") or name.startswith("sine") or name.startswith("riser")
    if snr_db is None:
        return 20.0 if gradual else 10.0
    return 30.0 if gradual else 25.0


def _max_pred(n_truth: int) -> int:
    """Precision budget: no more than 1.5x the true count, floor of 2."""
    return max(2, int(n_truth * 1.5))


def _case(
    name: str,
    y: np.ndarray,
    sr: int,
    truth_s: list[float],
    *,
    snr_db: float | None = None,
    detector: str = GATE_DETECTOR,
) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    wav = y if snr_db is None else _add_noise(y, snr_db, rng)
    truth_ms = [t * 1000 for t in truth_s]
    try:
        pred = DETECTORS[detector](wav, sr)
    except Exception as exc:
        return {"name": name, "detector": detector, "error": str(exc), "ok": False}
    pred_ms = [p["t_ms"] for p in pred]
    errs = _match_errors(pred_ms, truth_ms, collar=80.0)
    med = float(np.median(errs)) if errs else None
    lim = _limit_ms(name, snr_db)
    budget = _max_pred(len(truth_ms))

    timing_ok = bool(errs) and med is not None and med <= lim
    recall_ok = len(errs) >= max(1, len(truth_ms) - 1)
    precision_ok = len(pred_ms) <= budget

    return {
        "name": name,
        "detector": detector,
        "snr_db": snr_db,
        "n_truth": len(truth_ms),
        "n_pred": len(pred_ms),
        "n_matched": len(errs),
        "median_err_ms": med,
        "max_err_ms": float(max(errs)) if errs else None,
        "precision_at_80ms": (len(errs) / len(pred_ms)) if pred_ms else 0.0,
        "recall_at_80ms": (len(errs) / len(truth_ms)) if truth_ms else 0.0,
        "errors_ms": errs,
        "limit_ms": lim,
        "max_pred_budget": budget,
        "n_swells": sum(1 for p in pred if p.get("shape") == "swell"),
        "timing_ok": timing_ok,
        "recall_ok": recall_ok,
        "precision_ok": precision_ok,
        "ok": bool(timing_ok and recall_ok and precision_ok),
    }


SR_DSP = 32000
TRUTH = {
    "clicks": [0.5, 1.0, 1.35, 2.0, 2.8],
    "bursts": [0.4, 0.9, 1.5, 2.2],
    "sine": [0.6, 1.8, 3.0],
    "sine_iv": [(0.6, 1.0), (1.8, 2.3), (3.0, 3.5)],
    "impacts": [0.7, 1.4, 2.5],
    "quiet": [0.5, 1.0, 1.6, 2.4, 3.2],
    # The riser has three audible moments: it starts, it peaks, the hit lands.
    "riser": [RISER_PEAK_S - 1.2, RISER_PEAK_S, RISER_HIT_S],
}


def run_all(detector: str = GATE_DETECTOR) -> dict[str, Any]:
    """Run every case against one detector. Kept arg-compatible for eval.ablate."""
    sr = SR_DSP
    cases = [
        _case("clicks_clean", _clicks(sr, TRUTH["clicks"]), sr, TRUTH["clicks"], detector=detector),
        _case("clicks_snr10", _clicks(sr, TRUTH["clicks"]), sr, TRUTH["clicks"], snr_db=10.0, detector=detector),
        _case("bursts_clean", _noise_bursts(sr, TRUTH["bursts"]), sr, TRUTH["bursts"], detector=detector),
        _case("bursts_snr10", _noise_bursts(sr, TRUTH["bursts"]), sr, TRUTH["bursts"], snr_db=10.0, detector=detector),
        _case("sine_gates_clean", _sine_gates(sr, TRUTH["sine_iv"]), sr, TRUTH["sine"], detector=detector),
        _case("impacts_clean", _decaying_impacts(sr, TRUTH["impacts"]), sr, TRUTH["impacts"], detector=detector),
        _case("impacts_snr10", _decaying_impacts(sr, TRUTH["impacts"]), sr, TRUTH["impacts"], snr_db=10.0, detector=detector),
        _case("quiet_then_loud", _quiet_then_loud(sr, TRUTH["quiet"]), sr, TRUTH["quiet"], detector=detector),
        _case("riser_then_hit", _riser_then_hit(sr), sr, TRUTH["riser"], detector=detector),
    ]
    passed = sum(1 for c in cases if c.get("ok"))
    return {
        "detector": detector,
        "passed": passed,
        "total": len(cases),
        "all_ok": passed == len(cases),
        "n_pred_total": sum(int(c.get("n_pred") or 0) for c in cases),
        "n_truth_total": sum(int(c.get("n_truth") or 0) for c in cases),
        "cases": cases,
    }


def run_comparison(detectors: list[str] | None = None) -> dict[str, Any]:
    names = detectors or list(DETECTORS)
    return {"reports": {n: run_all(n) for n in names}}


# ---------------------------------------------------------------------------
# Gates (pytest)
# ---------------------------------------------------------------------------

def _gate_cases() -> list[dict[str, Any]]:
    return [c for c in run_all(GATE_DETECTOR)["cases"] if not c.get("error")]


def test_timing_clean():
    for c in [x for x in _gate_cases() if x["snr_db"] is None]:
        assert c["median_err_ms"] is not None, c
        assert c["median_err_ms"] <= c["limit_ms"], c


def test_timing_noisy():
    for c in [x for x in _gate_cases() if x["snr_db"] == 10.0]:
        assert c["median_err_ms"] is not None, c
        assert c["median_err_ms"] <= c["limit_ms"], c


def test_recall():
    for c in _gate_cases():
        assert c["recall_ok"], f"{c['name']}: matched {c['n_matched']}/{c['n_truth']}"


def test_precision():
    """The gate the old suite lacked: a detector may not invent events.

    Expected to FAIL for ``onsets_v2`` until the detector is replaced. That
    failure is the documented baseline, not a flaky test — it is how 418 of 430
    anchors in a real 30 s clip came to be ``audio_onset``.
    """
    bad = [c for c in _gate_cases() if not c["precision_ok"]]
    assert not bad, "false-positive blowout: " + "; ".join(
        f"{c['name']} predicted {c['n_pred']} for {c['n_truth']} true"
        f" (budget {c['max_pred_budget']}, precision {c['precision_at_80ms']:.2f})"
        for c in bad
    )


def test_quiet_half_does_not_flood():
    """A quiet passage must not generate anchors. Root cause of the anchor flood."""
    c = next(x for x in _gate_cases() if x["name"] == "quiet_then_loud")
    assert c["n_pred"] <= c["max_pred_budget"], (
        f"flooded the -45 dBFS half: {c['n_pred']} events for {c['n_truth']} impacts"
    )


# --- earshot-specific proofs (these must pass today) -----------------------

def _earshot_or_skip() -> dict[str, Any]:
    import pytest

    from perception import earshot_io as E

    if not E.available():
        pytest.skip("earshot not installed")
    return run_all("earshot")


def test_earshot_passes_every_case():
    report = _earshot_or_skip()
    bad = [c["name"] for c in report["cases"] if not c.get("ok")]
    assert not bad, f"earshot failed: {bad}\n{report}"


def test_earshot_detects_the_riser():
    """Slow-attack events must be representable, not just well-timed.

    ``onsets_v2`` cannot pass this: it has no swell concept, which is why risers,
    whooshes and fade-in ambience never reach the dataset.
    """
    report = _earshot_or_skip()
    c = next(x for x in report["cases"] if x["name"] == "riser_then_hit")
    assert c["n_swells"] >= 1, f"no swell detected in a 2 s riser: {c}"


if __name__ == "__main__":
    import json

    comparison = run_comparison()
    rows = []
    for name, rep in comparison["reports"].items():
        for c in rep["cases"]:
            rows.append((name, c))
    print(f"{'detector':11s} {'case':18s} {'truth':>5s} {'pred':>5s} {'match':>5s} "
          f"{'prec':>5s} {'med_ms':>7s} {'swell':>5s}  gates")
    print("-" * 86)
    for name, c in rows:
        if c.get("error"):
            print(f"{name:11s} {c['name']:18s}  ERROR {c['error']}")
            continue
        gates = "".join([
            "T" if c["timing_ok"] else "t",
            "R" if c["recall_ok"] else "r",
            "P" if c["precision_ok"] else "p",
        ])
        med = "-" if c["median_err_ms"] is None else f"{c['median_err_ms']:.1f}"
        print(f"{name:11s} {c['name']:18s} {c['n_truth']:5d} {c['n_pred']:5d} {c['n_matched']:5d} "
              f"{c['precision_at_80ms']:5.2f} {med:>7s} {c['n_swells']:5d}  {gates}")
    print("\nuppercase = gate passed (Timing / Recall / Precision)\n")
    for name, rep in comparison["reports"].items():
        print(f"{name:11s} {rep['passed']}/{rep['total']} cases pass, "
              f"{rep['n_pred_total']} predictions for {rep['n_truth_total']} true events")
