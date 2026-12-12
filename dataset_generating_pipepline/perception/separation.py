"""Demucs source separation (HIGH level only).

``htdemucs`` gives four stems: drums / bass / other / vocals. We add two derived
streams and no longer fabricate an "effects" one by subtraction:

  - ``music``    = drums + bass + other
  - ``residual`` = mixture - (drums + bass + other + vocals)   -- diagnostic only
  - ``dialogue`` / ``effects`` = aliases of ``vocals`` / ``residual``, kept so the
    v1/v2 anchor paths and ``tools/diagnose_anchors.py`` still run

The old ``effects = mixture - vocals - drums`` was measured to be *worse than the
raw mixture* for SFX: it keeps bass and synths while subtracting **drums**, which
is where htdemucs actually puts gunshots, punches and impacts. earshot ``match``
on ``JKa05nyUmuQ/clip_003``, query vs four fixed negatives, z / p_vs_alts:

| span        | original | mixture | drums | other | residual | vocals |
|-------------|----------|---------|-------|-------|----------|--------|
| gunshot     | +0.97    | +0.77   | **+0.90/0.90** | -0.48 | -0.45 | +0.64 |
| machine gun | +1.98    | +1.96   | **+3.20/1.00** | +1.96 | +1.82 | +2.55 |
| explosion   | +3.84    | +3.85   | +2.41 | +2.69 | +1.22 | -0.21 |
| car         | +2.12    | +1.99   | +1.99 | +2.05 | +1.47 | +1.68 |
| speech      | +3.89    | +3.99   | +0.88 | +1.13 | +0.82 | **+3.05/0.96** |

So: **drums is the SFX stem**, the mixture is the fallback, vocals is the speech
test, and the residual is separation leftovers (peak -17 dBFS, 30 dB under the
mixture) that lose to the mixture on 4 of 5 SFX spans. ``anchors._build_anchors_v3``
therefore detects on mixture + drums + bass + other + vocals and never on the
residual. A quiet small sound ("metallic clink") scores +-0.1 on every stem --
CLAP cannot resolve it in a dense mix, and no stem choice fixes that.

Separation runs at Demucs' own 44.1 kHz **in stereo**. Feeding it 16 kHz mono
(the previous behaviour) left every stem empty above 8 kHz -- where clicks, snaps
and consonants live -- before the detector ever saw them. Measured on the old
16 kHz ``effects.wav``: 10-16 kHz band energy -200 dB, i.e. nothing, and a peak of
exactly 0.00 dBFS from an ``np.clip`` that is also gone now (the new residual
peaks at -17.1 dBFS and ``mixture - (music + vocals + residual)`` is 7e-9).

If Demucs is missing or fails we return ``None`` and the caller falls back to
mixture-only anchors with a logged warning.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

LOG = logging.getLogger("visualmellow.perception.separation")

#: Streams a caller may ask for. ``effects`` is a legacy alias of ``residual``.
STEM_NAMES = ("mixture", "drums", "bass", "other", "vocals", "music", "residual", "dialogue", "effects")

#: What `save_stems` writes for debugging — mono, enough to listen to.
_SAVE = ("mixture", "vocals", "drums", "other", "music", "residual")


def separate_stems(
    audio: np.ndarray,
    sample_rate: int = 16000,
) -> dict[str, np.ndarray] | None:
    """Separate ``audio`` and return every stream at its rate and channel count.

    ``audio`` is ``(T,)`` mono or ``(T, C)``; the result matches that shape, so
    the 48 kHz stereo v3 path gets 48 kHz stereo stems and the legacy 16 kHz
    mono paths get what they always got.
    """
    try:
        import torch
        import torchaudio
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as exc:
        LOG.warning("Demucs not available (%s); skipping separation", exc)
        return None

    try:
        mixture = np.asarray(audio, dtype=np.float32)
        was_mono = mixture.ndim == 1

        model = get_model("htdemucs")
        model.eval()

        wav = torch.from_numpy(mixture if was_mono else mixture.T)  # (T,) | (C, T)
        if was_mono:
            wav = wav.unsqueeze(0)
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)          # Demucs is trained on stereo
        if sample_rate != model.samplerate:
            wav = torchaudio.functional.resample(wav, sample_rate, model.samplerate)

        # Demucs' own normalisation; without it loud or quiet material separates
        # noticeably worse (demucs/separate.py does the same).
        ref = wav.mean(0)
        mean, std = float(ref.mean()), float(ref.std()) or 1.0
        wav = (wav - mean) / std

        device = _pick_device(torch)
        try:
            sources = _apply(apply_model, model, wav, device)
        except Exception as exc:                      # MPS kernel gaps are common
            if device == "cpu":
                raise
            LOG.warning("Demucs on %s failed (%s); retrying on CPU", device, exc)
            sources = _apply(apply_model, model, wav, "cpu")

        sources = sources * std + mean
        n_in = mixture.shape[0]
        stems: dict[str, np.ndarray] = {}
        for i, name in enumerate(model.sources):      # drums, bass, other, vocals
            s = sources[i].cpu()
            if sample_rate != model.samplerate:
                s = torchaudio.functional.resample(s, model.samplerate, sample_rate)
            s = s[:, :n_in]
            arr = s.mean(0) if was_mono else s.T      # (T,) | (T, C)
            stems[name] = arr.numpy().astype(np.float32, copy=False)

        n = min(n_in, *(v.shape[0] for v in stems.values()))
        mixture = mixture[:n]
        for k in list(stems):
            stems[k] = stems[k][:n]

        stems["mixture"] = mixture
        stems["music"] = stems["drums"] + stems["bass"] + stems["other"]
        # What Demucs could not place: non-musical, non-vocal energy. No clipping —
        # the residual legitimately exceeds the mixture nowhere, and clamping it
        # was what made the old effects stem read as "distorted".
        stems["residual"] = mixture - (stems["music"] + stems["vocals"])
        stems["dialogue"] = stems["vocals"]
        stems["effects"] = stems["residual"]

        LOG.info(
            "Demucs OK on %s: %.1fs @ %d Hz %s, residual peak %.1f dBFS",
            device, n / sample_rate, sample_rate, "mono" if was_mono else "stereo",
            20 * np.log10(max(float(np.abs(stems["residual"]).max()), 1e-9)),
        )
        return stems
    except Exception as exc:
        LOG.warning("Demucs separation failed (%s); falling back to mixture-only", exc)
        return None


def _pick_device(torch) -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _apply(apply_model, model, wav, device: str):
    import torch

    model.to(device)
    with torch.inference_mode():
        # shifts=0 matters: apply_model defaults to shifts=1, which offsets the
        # input by a *random* amount and does not average it away. Two runs on the
        # same clip then differ by up to 0.55 in sample value and give 256 vs 240
        # detected events — anchors that are not reproducible. Costs nothing.
        return apply_model(
            model, wav.unsqueeze(0).to(device), device=device, shifts=0,
        )[0]


def save_stems(stems: dict[str, np.ndarray], out_dir: Path, sample_rate: int = 16000) -> dict[str, str]:
    """Write mono stem WAVs for debugging; return {name: path}."""
    import soundfile as sf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name in _SAVE:
        arr = stems.get(name)
        if arr is None:
            continue
        mono = arr if arr.ndim == 1 else arr.mean(axis=1)
        path = out_dir / f"{name}.wav"
        sf.write(str(path), mono.astype(np.float32), sample_rate)
        paths[name] = str(path)
    return paths
