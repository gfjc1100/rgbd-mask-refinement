"""Shared measured-depth input and portable checkpoint contract for early fusion."""
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))

import torch
import torch.nn.functional as F
import yaml
from ultralytics.data.pseudo_depth import PSEUDO_DEFAULTS, validate_pseudo_config

DEPTH_DEFAULTS = {"depth_scale":1000., "depth_max_m":2.5, "depth_dir":"depth", "depth_suffix":"_median",
    "depth_ext":".npy", "depth_valid_mask_dir":"depth_valid_mask_clean", "depth_valid_mask_suffix":"_valid_mask",
    "depth_size_policy":"strict", "depth_nan_policy":"zero", "depth_invalid_values_m":[65.535]}


def dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def resolved_data(path, mode):
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = Path(data.get("path", "."))
    data["path"] = str(base if base.is_absolute() else (path.parent / base).resolve())
    if not Path(data["path"]).is_dir(): raise FileNotFoundError(data["path"])
    for key, value in DEPTH_DEFAULTS.items(): data.setdefault(key, value)
    source = data.get("depth_source", "measured_sensor_depth")
    if source not in {"measured_sensor_depth", "pseudo_relative"}:
        raise ValueError(f"Unknown depth_source: {source}")
    if source == "pseudo_relative":
        for key, value in PSEUDO_DEFAULTS.items(): data.setdefault(key, value)
        validate_pseudo_config(data)
        if data["depth_dir"] == "depth":
            raise ValueError("Use a separate depth_dir for pseudo depth")
    for key in ("depth_scale", "depth_max_m"):
        if not math.isfinite(float(data[key])) or float(data[key]) <= 0:
            raise ValueError(f"{key} must be positive and finite")
    data.update(channels=3 if mode == "rgb" else 4, rgbd=mode == "rgbd", g_replace=False, nc=len(data["names"]))
    return data


def depth_contract(data):
    result = {key:data[key] for key in DEPTH_DEFAULTS}
    if data.get("depth_source") == "pseudo_relative":
        result.update({key:data[key] for key in PSEUDO_DEFAULTS})
    return result


def pack_input(batch, data):
    image = batch["img"]
    if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
        raise ValueError("Expected normalized Bx3xHxW RGB before early fusion")
    if data["channels"] == 3: return batch
    depth = batch.get("depth")
    if depth is None or depth.ndim != 4 or depth.shape[:2] != (image.shape[0],1):
        raise ValueError("Paired depth is required; no RGB fallback")
    depth = depth.to(device=image.device, dtype=image.dtype)
    if not torch.isfinite(depth).all() or (depth < 0).any():
        raise ValueError("Sanitize negative/nonfinite measured depth in the paired loader")
    if depth.shape[-2:] != image.shape[-2:]:
        depth = F.interpolate(depth, image.shape[-2:], mode="nearest")
    if data.get("depth_source") == "pseudo_relative":
        if (depth > 1).any():
            raise ValueError("Pseudo depth must be normalized to [0,1] by the paired loader")
    else:
        depth = (depth / float(data["depth_max_m"])).clamp(0,1)
    batch["img"] = torch.cat((image, depth), dim=1)
    return batch


def validate_checkpoint(model, data, mode, family, scale):
    meta = model.yaml.get("rgbd_early")
    if not meta or meta.get("version") != 1:
        raise ValueError("Expected an early-fusion checkpoint from this entry point")
    for key, value in (("mode", mode), ("family", family), ("scale", scale)):
        if meta.get(key) != value: raise ValueError(f"Checkpoint {key} mismatch")
    if model.model[0].conv.in_channels != data["channels"] or model.model[-1].nc != data["nc"]:
        raise ValueError("Checkpoint input/class dimensions mismatch")
    if meta.get("preprocessing") != depth_contract(data):
        raise ValueError("Checkpoint depth preprocessing mismatch")
    return meta
