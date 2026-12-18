# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


"""Adversarial Mask Perturbation (AMP).

Generates semantic-aware noisy masks from a clean target mask by injecting
learnable perturbation embeddings into the *frozen* decoder and updating them
with an FGSM-style sign step until the perturbed prediction reaches a target
IoU with the clean mask. See Sec. "Adversarial Mask Perturbation" of the paper.

A *guidance mask* controls the semantic direction of the perturbation:
  - ``dilate``    -> Expansion guide  (M_g = 1): false-positive errors
  - ``erode``     -> Contraction guide (M_g = 0): false-negative errors
  - ``inversion`` -> Inversion guide   (M_g = 1 - M_t): a balanced mix
"""
import numpy as np
import torch
from torch.nn import functional as F

from typing import Tuple

from .predictor import ResizeLongestSide
from .utils.samrefiner import extract_points_torch
from .utils.utils import mask_smoothing, init_param, transfer_tensor_with_grad
from .loss import ADV_LOSS


def compute_iou_multimask(preds, labels, eps=1e-7, mode="none"):
    """IoU between each of N candidate masks and a single label mask.

    ``mode`` in {"min", "harmonic"} also accounts for the background IoU,
    yielding a stricter score that is robust to trivial all-fg/all-bg masks.
    """
    bs, n_mask = preds.shape[:2]
    preds = preds.view(bs, n_mask, -1)
    labels = labels.view(bs, 1, -1).repeat_interleave(n_mask, dim=1)

    intersection = torch.sum(preds * labels, dim=-1)
    union = torch.sum((preds + labels) > 0, dim=-1)
    iou = intersection / (union + eps)

    if mode in ("min", "harmonic"):
        preds_f, labels_f = 1.0 - preds, 1.0 - labels
        inter_f = torch.sum(preds_f * labels_f, dim=-1)
        union_f = torch.sum((preds_f + labels_f) > 0, dim=-1)
        iou_f = inter_f / (union_f + eps)
        if mode == "min":
            return torch.min(iou, iou_f)
        return 2 * iou * iou_f / (iou + iou_f + eps)
    return iou


class NoiseGenerator:
    """Adversarial noisy-mask generator (AMP)."""

    def __init__(self, model) -> None:
        self.model = model
        self.transform = ResizeLongestSide(self.model.encoder.img_size)
        self.input_mask_size = self.model.encoder.img_size
        self.original_size = (1024, 1024)
        self.input_size = (1024, 1024)
        self.reset_image()

    @property
    def device(self) -> torch.device:
        return self.model.device

    def reset_image(self) -> None:
        self.is_image_set = False
        self.features = None

    def set_image(self, image: np.ndarray, image_format: str = "RGB") -> None:
        """Cache the encoder embedding for ``image`` (HWC uint8 RGB)."""
        assert image_format in ("RGB", "BGR")
        if image_format != self.model.image_format:
            image = image[..., ::-1]
        input_image = self.transform.apply_image(image)
        input_image_torch = torch.as_tensor(input_image, device=self.device)
        input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]
        self.set_torch_image(input_image_torch, image.shape[:2])

    @torch.no_grad()
    def set_torch_image(self, transformed_image: torch.Tensor, original_image_size: Tuple[int, ...]) -> None:
        self.reset_image()
        self.original_size = original_image_size
        self.input_size = tuple(transformed_image.shape[-2:])
        self.input_image = self.model.preprocess(transformed_image)
        self.features, _ = self.model.encoder(self.input_image, return_feats=False)
        self.features = self.features.detach()
        self.is_image_set = True

    def generate(
        self,
        gt_mask: np.ndarray,
        iou_thresh: float = 0.7,
        adv_iters: int = 10,
        iou_thresh_margin: float = 0.02,
        iou_thresh_mode: str = "min",
        smooth_kernel: int = 3,
        guidance: str = "dilate",
        adv_criterion: str = "dice_loss",
        adv_alpha: float = 0.01,
        use_box: bool = True,
        use_point: bool = True,
    ) -> np.ndarray:
        """Return an HxW float noisy mask whose IoU with ``gt_mask`` ~= ``iou_thresh``.

        ``guidance`` selects the perturbation direction: ``dilate`` (expansion),
        ``erode`` (contraction) or ``inversion`` (balanced). Lower ``iou_thresh``
        produces more aggressive noise; higher values produce subtle noise.
        """
        if not self.is_image_set:
            raise RuntimeError("Call set_image(...) before generating noise.")

        gt_masks = torch.as_tensor(gt_mask, dtype=torch.float, device=self.device)
        features = self.features
        input_size = self.input_size

        if gt_masks.dim() == 2:
            gt_masks = gt_masks[None, None, ...]
        elif gt_masks.dim() == 3:
            gt_masks = gt_masks[None, ...]

        boxes = self.mask_to_bbox(gt_masks) if use_box else None
        points = None
        if use_point:
            coords, labels, _ = extract_points_torch((gt_masks.squeeze(0) > 0.5).byte(), use_mask=False)
            points = (coords, labels)

        if gt_masks.shape[-2:] != (self.input_mask_size, self.input_mask_size):
            gt_masks = self.transform.apply_mask_torch(gt_masks, self.input_mask_size)
            gt_masks = self.model.mask_preprocess(gt_masks, self.input_mask_size).squeeze(1)

        adv_target = gt_masks.squeeze(1)

        attack_tokens = torch.nn.Parameter(torch.zeros(50, 256, device=self.device, requires_grad=True))
        attack_embeds = torch.nn.Parameter(torch.zeros(1, 256, 64, 64, device=self.device, requires_grad=True))
        init_param(attack_tokens, random_noise=True)
        init_param(attack_embeds)
        prev_attack_tokens = attack_tokens.clone()
        prev_attack_embeds = attack_embeds.clone()

        # Guidance mask M_g: the constant target the perturbation is pushed toward.
        if guidance in ("dilate", "black", "expansion"):
            target_mask = torch.ones_like(gt_masks.squeeze(1))
        elif guidance in ("erode", "white", "contraction"):
            target_mask = torch.zeros_like(gt_masks.squeeze(1))
        else:  # inversion / balanced
            target_mask = 1.0 - gt_masks.squeeze(1)

        cur_adv_alpha = adv_alpha
        best_dist, best_noisy_mask = 100.0, None
        iou = 0.0

        for _ in range(4):  # up to 4 step-size decay rounds
            is_success = False
            for _ in range(adv_iters):
                self.model.decoder.zero_grad()
                noisy_masks_grad, _ = self.run_decoder(
                    features, points, boxes, gt_masks, attack_tokens, attack_embeds, smooth_kernel,
                )
                noisy_masks = noisy_masks_grad.detach().clone()
                # zero out the padded region of the (square) prediction
                if input_size[0] < input_size[1]:
                    noisy_masks[:, :, input_size[0]:, :].fill_(0)
                else:
                    noisy_masks[:, :, :, input_size[1]:].fill_(0)

                ious = compute_iou_multimask(
                    (noisy_masks > 0.5).float(), (adv_target > 0.5).float(), mode=iou_thresh_mode,
                ).cpu().numpy()[0]
                # pick the candidate whose IoU sits just above the threshold
                iou_dist = np.where((ious - iou_thresh) > 0, ious - iou_thresh, 1.0)
                min_idx = int(np.argmin(iou_dist))
                iou = ious[min_idx]
                noisy_mask = noisy_masks[:, min_idx]
                noisy_mask_grad = noisy_masks_grad[:, min_idx]

                if abs(iou - iou_thresh) < best_dist:
                    best_dist = abs(iou - iou_thresh)
                    best_noisy_mask = noisy_mask
                if iou < iou_thresh + iou_thresh_margin:
                    is_success = True
                    break

                # FGSM-style sign ascent on the perturbation embeddings.
                adv_loss = -ADV_LOSS[adv_criterion](noisy_mask_grad, target_mask)
                grads = torch.autograd.grad(adv_loss, [attack_tokens, attack_embeds])
                transfer_tensor_with_grad(prev_attack_tokens, attack_tokens)
                transfer_tensor_with_grad(prev_attack_embeds, attack_embeds)
                with torch.no_grad():
                    attack_tokens += cur_adv_alpha * grads[0].sign()
                    attack_embeds += cur_adv_alpha * grads[1].sign()

            if is_success and iou >= iou_thresh:
                break
            cur_adv_alpha /= 10.0
            transfer_tensor_with_grad(attack_tokens, prev_attack_tokens)
            transfer_tensor_with_grad(attack_embeds, prev_attack_embeds)

        if iou < iou_thresh:
            noisy_mask = best_noisy_mask

        noisy_mask = self.model.postprocess_masks(
            noisy_mask.unsqueeze(0), input_size=input_size, original_size=self.original_size,
        ).squeeze(0)
        return noisy_mask[0].detach().cpu().numpy()

    def run_decoder(self, features, points, boxes, gt_masks, attack_tokens, attack_embeds, smooth_kernel):
        if gt_masks is not None and gt_masks.dim() == 4:
            gt_masks = gt_masks.squeeze(1)
        out = self.model.decoder(
            image_embeddings=features,
            points=points, boxes=boxes,
            input_masks=gt_masks, attack_tokens=attack_tokens, attack_embeds=attack_embeds,
        )
        noisy_masks = out["masks"][0].sigmoid()
        noisy_masks = mask_smoothing(noisy_masks, smooth_kernel)
        noisy_masks = F.interpolate(
            noisy_masks, (self.input_mask_size, self.input_mask_size), mode="bilinear", align_corners=False,
        )
        return noisy_masks, out["iou_predictions"]

    def mask_to_bbox(self, mask):
        coords = torch.nonzero(mask.squeeze() > 0.5, as_tuple=False)
        if coords.numel() > 0:
            y1, x1 = coords.min(dim=0).values
            y2, x2 = coords.max(dim=0).values
            bbox = [int(x1), int(y1), int(x2), int(y2)]
        else:
            bbox = [0, 0, 0, 0]
        bbox = self.transform.apply_boxes(np.array(bbox), self.original_size)
        return torch.as_tensor(bbox, dtype=torch.float, device=self.device)
