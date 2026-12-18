"""Shared RGB-D input encoding for segmentation training and evaluation."""

import math

import torch
import torch.nn.functional as F


def replace_g_channel(img: torch.Tensor, depth: torch.Tensor, depth_max_m: float) -> torch.Tensor:
    """Encode normalized RGB as [R, clip(D_metres / depth_max_m, 0, 1), B].

    Call after RGB photometric augmentation and /255 normalization. Paired depth
    must already have undergone the same spatial transforms and invalid-pixel
    masking as the RGB image. Never divide float/metric depth by depth_scale here.
    """
    scale = float(depth_max_m)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("depth_max_m must be positive and finite")
    if img.ndim != 4 or img.shape[1] != 3 or not img.is_floating_point():
        raise ValueError("G replacement requires normalized floating-point Bx3xHxW RGB images")
    if depth is None:
        raise ValueError("G replacement requires paired metric depth; refusing to fall back to RGB")
    if depth.ndim != 4 or depth.shape[1] != 1 or depth.shape[0] != img.shape[0]:
        raise ValueError("Paired depth must have shape Bx1xHxW with the same batch size as RGB")
    depth = depth.to(device=img.device, dtype=img.dtype)
    if not torch.isfinite(depth).all() or (depth < 0).any():
        raise ValueError("Paired depth contains non-finite or negative values; sanitize it in the dataset loader")
    if depth.shape[-2:] != img.shape[-2:]:
        depth = F.interpolate(depth, size=img.shape[-2:], mode="nearest")
    out = img.clone()
    out[:, 1:2] = (depth / scale).clamp(0.0, 1.0)
    return out


def apply_g_replace(batch: dict, data: dict) -> dict:
    """Apply the explicitly selected dataset encoding, leaving RGB mode unchanged."""
    if data.get("g_replace", False):
        if not data.get("rgbd", False) or data.get("channels", 3) != 3:
            raise ValueError("g_replace requires rgbd=true and channels=3 in the dataset configuration")
        batch["img"] = replace_g_channel(batch["img"], batch.get("depth"), data.get("depth_max_m", 2.5))
    return batch
