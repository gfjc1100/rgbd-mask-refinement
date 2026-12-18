# Copyright (c) 2026-present Naver Cloud Corp.
# This source code is based on code from the Segment Anything Model (SAM)
# (https://github.com/facebookresearch/segment-anything).

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Image-conditioned mask predictor.

Wraps a :class:`~phoenix.modeling.custom.CustomModel`: the (heavy) encoder is
run once per image with :meth:`set_image`, after which masks can be predicted
repeatedly and cheaply from prompts via :meth:`predict_torch`.
"""
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import resize, to_pil_image, InterpolationMode

from copy import deepcopy
from typing import Optional, Tuple

from .utils.utils import mask_smoothing


class ResizeLongestSide:
    """Resize an image/box/coords/mask so its longest side equals ``target_length``."""

    def __init__(self, target_length: int) -> None:
        self.target_length = target_length

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        target_size = self.get_preprocess_shape(image.shape[0], image.shape[1], self.target_length)
        return np.array(resize(to_pil_image(image), target_size))

    def apply_coords(self, coords: np.ndarray, original_size: Tuple[int, ...]) -> np.ndarray:
        old_h, old_w = original_size
        new_h, new_w = self.get_preprocess_shape(original_size[0], original_size[1], self.target_length)
        coords = deepcopy(coords).astype(float)
        coords[..., 0] = coords[..., 0] * (new_w / old_w)
        coords[..., 1] = coords[..., 1] * (new_h / old_h)
        return coords

    def apply_boxes(self, boxes: np.ndarray, original_size: Tuple[int, ...]) -> np.ndarray:
        return self.apply_coords(boxes.reshape(-1, 2, 2), original_size).reshape(-1, 4)

    def apply_coords_torch(self, coords: torch.Tensor, original_size: Tuple[int, ...]) -> torch.Tensor:
        old_h, old_w = original_size
        new_h, new_w = self.get_preprocess_shape(original_size[0], original_size[1], self.target_length)
        coords = deepcopy(coords).to(torch.float)
        coords[..., 0] = coords[..., 0] * (new_w / old_w)
        coords[..., 1] = coords[..., 1] * (new_h / old_h)
        return coords

    def apply_boxes_torch(self, boxes: torch.Tensor, original_size: Tuple[int, ...]) -> torch.Tensor:
        return self.apply_coords_torch(boxes.reshape(-1, 2, 2), original_size).reshape(-1, 4)

    def apply_mask(self, mask: np.ndarray, mask_size=None) -> np.ndarray:
        target_length = self.target_length if mask_size is None else mask_size
        target_size = self.get_preprocess_shape(mask.shape[0], mask.shape[1], target_length)
        return np.array(
            resize(to_pil_image(mask), target_size, interpolation=InterpolationMode.BILINEAR),
            dtype=np.float32,
        ) / 255.0

    def apply_mask_torch(self, mask: torch.Tensor, mask_size=None) -> torch.Tensor:
        target_length = self.target_length if mask_size is None else mask_size
        target_size = self.get_preprocess_shape(mask.shape[2], mask.shape[3], target_length)
        return F.interpolate(mask, target_size, mode="bilinear", align_corners=False, antialias=True)

    @staticmethod
    def get_preprocess_shape(oldh: int, oldw: int, long_side_length: int) -> Tuple[int, int]:
        scale = long_side_length * 1.0 / max(oldh, oldw)
        newh, neww = oldh * scale, oldw * scale
        return (int(newh + 0.5), int(neww + 0.5))


class Predictor:
    """Low-level mask predictor used by :class:`phoenix.refiner.PhoenixRefiner`."""

    def __init__(self, model) -> None:
        self.model = model
        self.transform = ResizeLongestSide(self.model.encoder.img_size)
        self.input_mask_size = self.model.encoder.img_size // 4
        self.reset_image()

    @property
    def device(self) -> torch.device:
        return self.model.device

    def reset_image(self) -> None:
        self.is_image_set = False
        self.features = None
        self.original_size = None
        self.input_size = None
        self.input_image = None

    def set_image(self, image: np.ndarray, image_format: str = "RGB") -> None:
        """Compute and cache the image embedding for ``image`` (HWC uint8)."""
        assert image_format in ("RGB", "BGR")
        if image_format != self.model.image_format:
            image = image[..., ::-1]
        input_image = self.transform.apply_image(image)
        input_image_torch = torch.as_tensor(input_image, device=self.device)
        input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]
        self.set_torch_image(input_image_torch, image.shape[:2])

    @torch.no_grad()
    def set_torch_image(self, transformed_image: torch.Tensor, original_image_size: Tuple[int, ...]) -> None:
        assert (
            len(transformed_image.shape) == 4
            and transformed_image.shape[1] == 3
            and max(*transformed_image.shape[2:]) == self.model.encoder.img_size
        )
        self.reset_image()
        self.original_size = original_image_size
        self.input_size = tuple(transformed_image.shape[-2:])
        self.input_image = self.model.preprocess(transformed_image)
        self.features, _ = self.model.encoder(self.input_image, return_feats=False)
        self.is_image_set = True

    @torch.no_grad()
    def predict_torch(
        self,
        point_coords: Optional[torch.Tensor] = None,
        point_labels: Optional[torch.Tensor] = None,
        boxes: Optional[torch.Tensor] = None,
        input_masks: Optional[torch.Tensor] = None,
        multimask_output: bool = True,
        return_logits: bool = False,
        smooth_kernel: int = 1,
    ) -> dict:
        """Predict masks for the current image given (already-transformed) prompts.

        Returns a dict with ``masks`` (binary, original resolution),
        ``iou_predictions``, ``low_res_masks`` (for feeding the next iteration)
        and ``logits`` (sigmoid probabilities).
        """
        if not self.is_image_set:
            raise RuntimeError("Call set_image(...) before predicting.")

        points = (point_coords, point_labels) if point_coords is not None else None

        if input_masks is not None and input_masks.shape[-2:] != (self.input_mask_size, self.input_mask_size):
            input_masks = self.transform.apply_mask_torch(input_masks.unsqueeze(0), self.input_mask_size).squeeze(0)
            input_masks = self.model.mask_preprocess(input_masks, self.input_mask_size)

        out_dict = self.model.decoder(
            image_embeddings=self.features,
            points=points, boxes=boxes,
            input_masks=input_masks,
        )

        output_slice = slice(0, self.model.num_mask_tokens) if multimask_output else slice(0, 1)
        out_dict["iou_predictions"] = out_dict["iou_predictions"][:, output_slice]

        masks = out_dict["masks"][-1][:, output_slice]
        if smooth_kernel > 1:
            masks = mask_smoothing(masks, smooth_kernel)
        out_dict["low_res_masks"] = masks
        masks = self.model.postprocess_masks(masks, self.input_size, self.original_size)
        out_dict["logits"] = torch.sigmoid(masks.clone())

        if not return_logits:
            masks = masks > self.model.mask_threshold
        out_dict["masks"] = masks
        if self.model.low_res_masks_sigmoid:
            out_dict["low_res_masks"] = torch.sigmoid(out_dict["low_res_masks"])
        return out_dict

    def get_image_embedding(self) -> torch.Tensor:
        if not self.is_image_set:
            raise RuntimeError("Call set_image(...) first.")
        return self.features
