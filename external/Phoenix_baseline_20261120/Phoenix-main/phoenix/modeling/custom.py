# Copyright (c) 2026-present Naver Cloud Corp.
# This source code is based on code from the Segment Anything Model (SAM)
# (https://github.com/facebookresearch/segment-anything).

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Phoenix mask-refiner network.

A thin SAM-style wrapper that pairs a frozen image encoder (EfficientViT or
ViT) with a lightweight, fine-tuned SAM decoder. The decoder consumes a noisy
mask (as a dense prompt) plus point/box prompts derived from it and predicts a
refined mask. Only the encoder/decoder variants actually used by the public
release are registered here.
"""
import torch
from torch import nn
from torch.nn import functional as F

from typing import Any, Dict, List

from .encoder.vit import VisionTransformer
from .decoder.base import SAMDecoder
from .encoder.efficientvit.models.efficientvit.sam import EfficientViTSamImageEncoder, SamNeck
from .encoder.efficientvit.models.efficientvit.backbone import EfficientViTLargeBackbone

from ..utils.utils import mask_smoothing

PROMPT_ID = {"point": 0, "bbox": 1}


class CustomModel(nn.Module):
    """SAM-style encoder/decoder wrapper used as the Phoenix mask refiner."""

    def __init__(
        self,
        task: str,
        encoder: nn.Module,
        decoder: nn.Module,
        enable_input_mask: bool = True,
        low_res_masks_sigmoid: bool = True,
        prompt_type: list = None,
        *,
        image_size: int = 1024,
        pixel_mean: List[float] = [123.675, 116.28, 103.53],
        pixel_std: List[float] = [58.395, 57.12, 57.375],
        num_mask_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.task = task

        self.image_size = image_size
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

        self.mask_threshold: float = 0.0
        self.image_format: str = "RGB"
        self.prompt_type = prompt_type
        self.num_mask_tokens = num_mask_tokens
        self.enable_input_mask = enable_input_mask
        self.low_res_masks_sigmoid = low_res_masks_sigmoid
        self.training_resolution_stride = 1

    @property
    def device(self) -> Any:
        return self.pixel_mean.device

    def forward(
        self,
        batched_input: Dict[str, torch.Tensor],
        multimask_output: bool,
        smooth_kernel: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """Predict refined masks from images and per-image prompts.

        ``batched_input`` mirrors the SAM convention with keys ``images``,
        ``prompt_types`` and the prompt tensors (``points``/``bboxes``/
        ``input_masks``). Returns a dict of mask / iou / low-res
        outputs. For interactive use prefer :class:`phoenix.predictor.Predictor`.
        """
        outputs: Dict[str, List[torch.Tensor]] = {
            "masks": [], "iou_predictions": [], "low_res_masks": [],
        }
        input_images = batched_input["images"]
        image_embeddings, _ = self.encoder(input_images, return_feats=False)
        outputs["image_embeddings"] = image_embeddings

        for idx, embedding in enumerate(image_embeddings):
            prompt = batched_input["prompt_types"][idx]
            points = bbox = input_mask = None

            if prompt == 0:  # point prompt
                points = batched_input["points"][idx]
                points = points[points[:, 2] >= 0]
                points = (points[:, :2].unsqueeze(0), points[:, 2].unsqueeze(0))
            if prompt == 1:  # box prompt
                bbox = batched_input["bboxes"][idx].unsqueeze(0)
            if self.enable_input_mask:
                input_mask = batched_input["input_masks"][idx].unsqueeze(0)

            out_dict = self.decoder(
                image_embeddings=embedding.unsqueeze(0),
                points=points, boxes=bbox,
                input_masks=input_mask,
            )

            output_slice = slice(0, self.num_mask_tokens) if multimask_output else slice(0, 1)
            input_size = input_images[idx].shape[-2:]

            outputs["iou_predictions"].append(out_dict["iou_predictions"][:, output_slice])
            low_res_masks = []
            for n in range(len(out_dict["masks"])):
                m = out_dict["masks"][n][:, output_slice]
                if smooth_kernel > 1:
                    m = mask_smoothing(m, smooth_kernel)
                low_res_masks.append(m)
                out_dict["masks"][n] = F.interpolate(m, input_size, mode="bilinear", align_corners=False)
            masks = torch.cat(out_dict["masks"], dim=0).unsqueeze(0)
            low_res_masks = torch.cat(low_res_masks, dim=0).unsqueeze(0)

            if self.task == "segment" and not self.training:
                masks = torch.sigmoid(masks)
            if self.low_res_masks_sigmoid:
                low_res_masks = torch.sigmoid(low_res_masks)

            outputs["masks"].append(masks)
            outputs["low_res_masks"].append(low_res_masks)

        for k, v in outputs.items():
            if len(v) > 0 and k != "image_embeddings":
                outputs[k] = torch.cat(v, dim=0)
                if k != "iou_predictions":
                    outputs[k] = [t.squeeze(1) for t in list(outputs[k].split(1, dim=1))]
        return outputs

    def postprocess_masks(self, masks, input_size, original_size):
        """Remove padding and upscale low-res masks to the original size."""
        masks = F.interpolate(masks, (self.image_size, self.image_size), mode="bilinear", align_corners=False)
        masks = masks[..., : input_size[0], : input_size[1]]
        masks = F.interpolate(masks, original_size, mode="bilinear", align_corners=False)
        return masks

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise pixels and zero-pad to a square ``image_size`` input."""
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        x = F.pad(x, (0, self.image_size - w, 0, self.image_size - h))
        return x

    def mask_preprocess(self, x: torch.Tensor, mask_size=None) -> torch.Tensor:
        """Zero-pad a mask to a square shape (``mask_size`` or ``image_size``)."""
        h, w = x.shape[-2:]
        size = self.image_size if mask_size is None else mask_size
        x = F.pad(x, (0, size - w, 0, size - h))
        return x

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False


# --- backbone registry -------------------------------------------------------

encoder_factory = {
    "vit_b": (VisionTransformer, {
        "depth": 12, "embed_dim": 768, "num_heads": 12,
        "global_attn_indexes": [2, 5, 8, 11], "out_chans": 256,
    }),
    "vit_l": (VisionTransformer, {
        "depth": 24, "embed_dim": 1024, "num_heads": 16,
        "global_attn_indexes": [5, 11, 17, 23], "out_chans": 256,
    }),
    "vit_h": (VisionTransformer, {
        "depth": 32, "embed_dim": 1280, "num_heads": 16,
        "global_attn_indexes": [7, 15, 23, 31], "out_chans": 256,
    }),
    "efficientvit_xl0": (EfficientViTSamImageEncoder, {
        "backbone": lambda: EfficientViTLargeBackbone(
            width_list=[32, 64, 128, 256, 512, 1024],
            depth_list=[0, 1, 1, 2, 3, 3],
            block_list=["res", "fmb", "fmb", "fmb", "att@3", "att@3"],
            expand_list=[1, 4, 4, 4, 4, 6],
            fewer_norm_list=[False, False, False, False, True, True],
        ),
        "neck": lambda: SamNeck(
            fid_list=["stage5", "stage4", "stage3"],
            in_channel_list=[1024, 512, 256],
            head_width=256, head_depth=6, expand_ratio=4, middle_op="fmb",
        ),
    }),
    "efficientvit_xl1": (EfficientViTSamImageEncoder, {
        "backbone": lambda: EfficientViTLargeBackbone(
            width_list=[32, 64, 128, 256, 512, 1024],
            depth_list=[1, 2, 2, 4, 6, 6],
            block_list=["res", "fmb", "fmb", "fmb", "att@3", "att@3"],
            expand_list=[1, 4, 4, 4, 4, 6],
            fewer_norm_list=[False, False, False, False, True, True],
        ),
        "neck": lambda: SamNeck(
            fid_list=["stage5", "stage4", "stage3"],
            in_channel_list=[1024, 512, 256],
            head_width=256, head_depth=12, expand_ratio=4, middle_op="fmb",
        ),
    }),
}

def build_encoder(name: str) -> nn.Module:
    arch, cfg = encoder_factory[name]
    if arch is EfficientViTSamImageEncoder:
        # The backbone/neck are wrapped in lambdas so each call builds a fresh
        # module instance (the registry can otherwise be reused only once).
        cfg = {"backbone": cfg["backbone"](), "neck": cfg["neck"]()}
    return arch(**cfg)


def build_refiner_network(
    encoder: str = "efficientvit_xl1",
    deep_mask_prompt: int = 3,
    low_res_masks_sigmoid: bool = True,
    num_multimask_outputs: int = 3,
) -> CustomModel:
    """Construct the Phoenix refiner network (randomly initialised).

    Use :func:`phoenix.build.build_phoenix` to also load a checkpoint.
    """
    enc = build_encoder(encoder)
    decoder = SAMDecoder(
        num_multimask_outputs=num_multimask_outputs,
        deep_mask_prompt=deep_mask_prompt,
    )
    net = CustomModel(
        task="segment",
        encoder=enc,
        decoder=decoder,
        enable_input_mask=True,
        low_res_masks_sigmoid=low_res_masks_sigmoid,
        prompt_type=["bbox"],
        num_mask_tokens=num_multimask_outputs + 1,
    )
    net.freeze_encoder()
    return net
