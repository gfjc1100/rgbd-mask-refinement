"""Relative inverse-depth preprocessing, independent of metric sensor depth."""
from pathlib import Path

import numpy as np


PSEUDO_DEFAULTS = {
    "depth_source": "pseudo_relative",
    "pseudo_normalization": "percentile",
    "pseudo_percentiles": [2.0, 98.0],
    "pseudo_direction": "near_high",
}


def validate_pseudo_config(data):
    if data.get("pseudo_normalization") != "percentile":
        raise ValueError("pseudo_normalization must be percentile")
    percentiles = data.get("pseudo_percentiles", [])
    if len(percentiles) != 2 or not 0 <= float(percentiles[0]) < float(percentiles[1]) <= 100:
        raise ValueError("pseudo_percentiles must satisfy 0 <= low < high <= 100")
    if data.get("pseudo_direction") not in {"near_high", "far_high"}:
        raise ValueError("pseudo_direction must be near_high or far_high")
    if data.get("depth_ext", ".npy") != ".npy":
        raise ValueError("Relative pseudo depth must use floating-point .npy files")


def normalize_pseudo_depth(raw, data):
    """Normalize raw DAV2 inverse depth before geometric augmentation; zero is valid.

    Flat predictions return all zeros (no relative structure). Invalid predictions
    fail loudly rather than being confused with valid minimum-depth features.
    """
    validate_pseudo_config(data)
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.size == 0 or raw.dtype.kind != "f":
        raise ValueError("Expected a nonempty floating-point HxW pseudo-depth array")
    if not np.isfinite(raw).all():
        raise ValueError("Pseudo-depth array contains NaN or Inf; regenerate the file")
    low, high = np.percentile(raw, data["pseudo_percentiles"])
    if high - low <= max(1e-8, 1e-6 * max(abs(low), abs(high))):
        return np.zeros(raw.shape, dtype=np.float32)
    normalized = np.clip((raw.astype(np.float64) - low) / (high - low), 0, 1)
    if data["pseudo_direction"] == "far_high":
        normalized = 1.0 - normalized
    return normalized.astype(np.float32)


def load_pseudo_depth(path, data):
    path = Path(path)
    if path.suffix.lower() != ".npy":
        raise ValueError("Pseudo depth requires .npy, not a visualization image")
    return normalize_pseudo_depth(np.load(path, allow_pickle=False), data)
