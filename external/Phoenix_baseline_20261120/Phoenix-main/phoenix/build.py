# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Construction helpers for the Phoenix mask refiner."""
import os
import torch

from .modeling.custom import build_refiner_network, CustomModel


def build_phoenix(
    checkpoint: str = None,
    encoder: str = "efficientvit_xl1",
    deep_mask_prompt: int = 3,
    low_res_masks_sigmoid: bool = True,
    device: str = "cuda",
    strict: bool = True,
) -> CustomModel:
    """Build a Phoenix refiner and (optionally) load trained weights.

    Args:
        checkpoint: path to a ``*.pt`` file. Accepts either a raw ``state_dict``
            or a training checkpoint dict with a ``"model_state"`` entry.
        encoder: image-encoder variant (``efficientvit_xl1`` for the release,
            ``vit_h`` for the ViT-H model reported in the paper).
        deep_mask_prompt: depth of the mask-prompt MLP (3 in all releases).
        low_res_masks_sigmoid: whether the decoder's low-res mask is sigmoided
            before being fed back as the next-iteration prompt.
        device: torch device to move the model to.
        strict: enforce an exact key match when loading the checkpoint.

    Returns:
        The model in ``eval`` mode on ``device``.
    """
    net = build_refiner_network(
        encoder=encoder,
        deep_mask_prompt=deep_mask_prompt,
        low_res_masks_sigmoid=low_res_masks_sigmoid,
    )

    if checkpoint is not None:
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}\n"
                "Download the weights from the Phoenix HuggingFace repo "
                "(see README) and point --checkpoint at the .pt file."
            )
        ckpt = torch.load(checkpoint, map_location="cpu")
        state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = net.load_state_dict(state, strict=strict)
        if not strict and (missing or unexpected):
            print(f"[Phoenix] loaded with {len(missing)} missing / "
                  f"{len(unexpected)} unexpected keys")

    net.eval()
    if device is not None and ("cuda" not in device or torch.cuda.is_available()):
        net.to(device)
    return net
