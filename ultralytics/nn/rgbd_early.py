"""YOLO-Depth-style four-channel early fusion, using measured metric depth.

Reference: DOI 10.1016/j.aei.2025.104048, sections 3.3-3.4.
One stock segmentation backbone/neck/head; only the first convolution expands.
"""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch
from torch import nn

from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import YAML


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def stock_config(family="v8", scale="n", nc=1):
    if family not in {"v8", "11"} or scale not in {"n", "s", "m", "l", "x"}:
        raise ValueError("Expected family v8/11 and scale n/s/m/l/x")
    name = "v8/yolov8-seg.yaml" if family == "v8" else "11/yolo11-seg.yaml"
    cfg = YAML.load(Path(__file__).resolve().parents[1] / "cfg/models" / name)
    cfg.update(scale=scale, nc=nc, channels=3)
    return cfg


def load_rgb_pretrained(model, path, family):
    """Load shape-compatible RGB tensors; require the complete backbone to match."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing RGB pretrained weights: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    source = checkpoint.get("ema") or checkpoint.get("model")
    if type(source) is not SegmentationModel or source.model[0].conv.in_channels != 3:
        raise ValueError("Initialization requires a stock 3-channel segmentation checkpoint, not a trained RGB-D/aux/CMAF model")
    backbone_end, nodes, kind = (10, 23, "C2f") if family == "v8" else (11, 24, "C3k2")
    if len(source.model) != nodes or type(source.model[2]).__name__ != kind:
        raise ValueError(f"Pretrained model family does not match {family}")
    if "rgbd_early" in source.yaml:
        raise ValueError("Use the original RGB pretraining file, not an early-fusion experiment checkpoint")
    source_state = source.float().state_dict()
    target_state = model.state_dict()
    prefixes = tuple(f"model.{i}." for i in range(backbone_end))
    source_backbone = {k: v.shape for k, v in source_state.items() if k.startswith(prefixes)}
    target_backbone = {k: v.shape for k, v in target_state.items() if k.startswith(prefixes)}
    if source_backbone != target_backbone:
        raise ValueError("Pretrained backbone scale/topology mismatch; refusing partial backbone initialization")
    compatible = {k: v for k, v in source_state.items() if k in target_state and target_state[k].shape == v.shape}
    if "model.0.conv.weight" not in compatible:
        raise RuntimeError("The RGB first convolution was not inherited")
    target_state.update(compatible)
    model.load_state_dict(target_state, strict=True)
    return {"path": str(path.resolve()), "sha256": file_hash(path),
            "loaded_tensors": len(compatible),
            "target_random_tensors": [k for k in target_state if k not in compatible],
            "source_skipped_tensors": [k for k in source_state if k not in compatible],
            "first_rgb_convolution_loaded": True, "entire_backbone_loaded": True}


def expand_input(model, depth_init="zero", seed=0):
    """Section 3.4 progressive channel adaptation: preserve W_RGB, append W_D."""
    if depth_init not in {"zero", "random"}:
        raise ValueError("depth_init must be zero or random")
    old = model.model[0].conv
    if old.in_channels != 3 or old.groups != 1:
        raise ValueError("Expected a standard RGB first convolution")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 10000)
        expanded = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding,
            old.dilation, old.groups, bias=old.bias is not None, padding_mode=old.padding_mode)
        expanded = expanded.to(device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            if depth_init == "zero": expanded.weight.zero_()
            expanded.weight[:, :3].copy_(old.weight)
            if old.bias is not None: expanded.bias.copy_(old.bias)
    model.model[0].conv = expanded
    model.yaml.update(channels=4, ch=4)
    return model


def build_early_model(mode="rgbd", seed=0, nc=1, family="v8", scale="n", init="pretrained",
                      weights=None, depth_init="zero", depth_preprocessing=None):
    """Build a common RGB state first, then change just one convolution for RGB-D."""
    if mode not in {"rgb", "rgbd"} or init not in {"pretrained", "scratch"}:
        raise ValueError("Unknown mode/init")
    if init == "pretrained" and weights is None:
        filename = f"yolov8{scale}-seg.pt" if family == "v8" else f"yolo11{scale}-seg.pt"
        weights = Path(__file__).resolve().parents[2] / "weights" / filename
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = SegmentationModel(stock_config(family, scale, nc), ch=3, nc=nc, verbose=False)
        transfer = load_rgb_pretrained(model, weights, family) if init == "pretrained" else None
        shared_hash = state_hash(model.state_dict())
        rgb_channels_hash = state_hash({"RGB_first_conv": model.model[0].conv.weight})
        original_params = sum(p.numel() for p in model.parameters())
        if mode == "rgbd": expand_input(model, depth_init, seed)
    metadata = {"version": 1, "mode": mode, "family": family, "scale": scale,
                "structure": "four-channel single-backbone input-level fusion" if mode == "rgbd" else "matched RGB baseline",
                "reference_doi": "10.1016/j.aei.2025.104048",
                "depth_source": (depth_preprocessing or {}).get("depth_source", "measured_sensor_depth") if mode == "rgbd" else "none",
                "adaptation": "preserve_RGB_weights_append_D", "depth_init": depth_init if mode == "rgbd" else None,
                "preprocessing": deepcopy(depth_preprocessing or {})}
    model.yaml.update(rgbd_early=metadata, input_mode="rgbd4_early" if mode == "rgbd" else "rgb")
    report = {"mode": mode, "seed": seed, "family": family, "scale": scale, "init": init,
              "pretrained": transfer, "shared_rgb_state_sha256": shared_hash,
              "rgb_first_conv_sha256": rgb_channels_hash,
              "initial_state_sha256": state_hash(model.state_dict()),
              "rgb_parameters": original_params, "parameters": sum(p.numel() for p in model.parameters()),
              "first_conv_shape": list(model.model[0].conv.weight.shape),
              "added_parameters": sum(p.numel() for p in model.parameters()) - original_params,
              "architecture": metadata}
    return model, report
