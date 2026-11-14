"""VideoMAE token extraction and token-cache loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.constants import DATASET_LOG as LOG
from core.constants import TOKEN_FRAMES, TOKEN_WINDOW_S, VIDEO_MODEL_DEFAULT
from utils.io import load_json, utc_now

_VIDEOMAE_CACHE: dict[tuple[str, str], tuple[Any, Any, Any]] = {}


def load_cached_tokens(
    paths: dict[str, Path],
    torch: Any,
    clip_sha256: str,
) -> tuple[Any, list[dict[str, int]], dict[str, Any]] | None:
    """Load cached VideoMAE tensors only when shape and source fingerprint match."""
    if not all(paths[k].is_file() for k in ("tokens", "times", "token_meta")):
        return None
    try:
        tokens = torch.load(paths["tokens"], map_location="cpu", weights_only=True)
        times = load_json(paths["times"])
        meta = load_json(paths["token_meta"])
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.shape[0] != len(times):
            return None
        if list(tokens.shape) != meta.get("tensor_shape") or meta.get("clip_sha256") != clip_sha256:
            return None
        return tokens, times, meta
    except Exception:
        return None


def extract_videomae(
    path: Path,
    meta: dict[str, Any],
    model_name: str,
    device: str,
) -> tuple[Any, list[dict[str, int]], dict[str, Any]]:
    """Sample temporal windows and return pooled VideoMAE tokens with timestamps."""
    import cv2
    import numpy as np
    import torch
    from transformers import VideoMAEImageProcessorPil as VideoMAEImageProcessor, VideoMAEModel

    if device == "auto":
        if torch.cuda.is_available():
            resolved_device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            resolved_device = "mps"
        else:
            resolved_device = "cpu"
    else:
        resolved_device = device
    cache_key = (model_name, resolved_device)
    cached = _VIDEOMAE_CACHE.get(cache_key)
    if cached is None:
        processor = VideoMAEImageProcessor.from_pretrained(model_name)
        model = VideoMAEModel.from_pretrained(model_name).eval().to(resolved_device)
        _VIDEOMAE_CACHE[cache_key] = (torch, processor, model)
    else:
        _, processor, model = cached
    cfg = model.config
    tubelet = int(getattr(cfg, "tubelet_size", 2))
    frames_n = TOKEN_FRAMES
    temporal_n = frames_n // tubelet
    patch_size = getattr(cfg, "patch_size", 16)
    image_size = getattr(cfg, "image_size", 224)
    patch_size = int(patch_size if isinstance(patch_size, int) else patch_size[0])
    image_size = int(image_size if isinstance(image_size, int) else image_size[0])
    patches_side = image_size // patch_size
    spatial_n = patches_side * patches_side
    hidden_dim = int(getattr(cfg, "hidden_size", 0))
    if not hidden_dim:
        hidden_dim = int(getattr(model, "num_features", 0))

    duration_s = meta["duration_ms"] / 1000.0
    window = TOKEN_WINDOW_S
    starts = [float(s) for s in np.arange(0.0, max(duration_s, 0.001), window)]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not reopen clip for token extraction")
    tensors = []
    timestamps: list[dict[str, int]] = []
    try:
        for win_start in starts:
            win_end = min(duration_s, win_start + window)
            if win_end <= win_start:
                continue
            # Stay before the final frame interval. Seeking at duration-1ms often
            # requests a timestamp for which no decoded frame exists.
            frame_period = 1.0 / max(float(meta.get("fps") or 25.0), 1.0)
            sample_end = max(win_start, win_end - frame_period)
            sample_times = np.linspace(win_start, sample_end, frames_n)
            frames = []
            for t in sample_times:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(t * 1000))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"VideoMAE frame decode failed at {t:.3f}s")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            inputs = processor(list(frames), return_tensors="pt")
            inputs = {k: v.to(resolved_device) for k, v in inputs.items()}
            with torch.inference_mode():
                hidden = model(**inputs).last_hidden_state
            if hidden.ndim != 3 or hidden.shape[0] != 1:
                raise RuntimeError(f"Unexpected VideoMAE output layout {tuple(hidden.shape)}")
            tokens_n = hidden.shape[1]
            if tokens_n != temporal_n * spatial_n:
                if tokens_n % temporal_n:
                    raise RuntimeError(
                        f"Cannot map {tokens_n} hidden tokens to {temporal_n} temporal tubelets"
                    )
                actual_spatial = tokens_n // temporal_n
            else:
                actual_spatial = spatial_n
            pooled = hidden[0].reshape(temporal_n, actual_spatial, hidden.shape[-1]).mean(dim=1).float().cpu()
            tensors.append(pooled)
            for ti in range(temporal_n):
                lo_i, hi_i = ti * tubelet, min((ti + 1) * tubelet, frames_n) - 1
                left = win_start if ti == 0 else (float(sample_times[lo_i - 1]) + float(sample_times[lo_i])) / 2
                right = win_end if ti == temporal_n - 1 else (float(sample_times[hi_i]) + float(sample_times[hi_i + 1])) / 2
                timestamps.append({
                    "token_index": len(timestamps),
                    "start_ms": max(0, round(left * 1000)),
                    "end_ms": min(meta["duration_ms"], round(right * 1000)),
                })
    finally:
        cap.release()
    if not tensors:
        raise RuntimeError("VideoMAE produced no temporal tokens")
    result = torch.cat(tensors, dim=0).contiguous()
    if result.shape[1] != 768 and model_name == VIDEO_MODEL_DEFAULT:
        LOG.warning(
            "Default VideoMAE hidden size is %s (expected 768 for videomae-base)",
            result.shape[1],
        )
    token_meta = {
        "model_name": model_name,
        "hidden_dimension": int(result.shape[1]),
        "number_of_tokens": int(result.shape[0]),
        "tensor_shape": list(result.shape),
        "sampling": {
            "window_seconds": window,
            "frames_per_window": frames_n,
            "tubelet_size": tubelet,
            "temporal_tokens_per_window": temporal_n,
            "spatial_patches_mean_pooled": actual_spatial,
            "window_starts_seconds": starts,
            "mapping": "sampled-frame tubelet spans; approximate; clip-relative",
        },
        "fps": meta["fps"],
        "clip_duration_ms": meta["duration_ms"],
        "device": resolved_device,
        "transformers_model_type": getattr(cfg, "model_type", None),
        "transformers_config": cfg.to_dict() if hasattr(cfg, "to_dict") else str(cfg),
        "created_at": utc_now(),
    }
    return result, timestamps, token_meta
