# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Adversarial objectives used by the Adversarial Mask Perturbation (AMP).

These criteria are minimised (with a sign flip) during AMP to push the
prediction of the frozen decoder away from the target mask, producing the
semantic-aware noisy masks described in the Phoenix paper.
"""
import torch
from torch.nn import functional as F


def bce_loss(pred_mask, gt_mask):
    with torch.cuda.amp.autocast(enabled=False):
        loss = F.binary_cross_entropy(pred_mask.float(), gt_mask.float())
    return loss.to(pred_mask.dtype)


def dice_loss(pred_mask, gt_mask, smooth=1e-6):
    intersection = torch.sum(pred_mask * gt_mask)
    union = torch.sum(pred_mask) + torch.sum(gt_mask)
    return 1 - (2.0 * intersection + smooth) / (union + smooth)


def mse_loss(pred_mask, gt_mask):
    return F.mse_loss(pred_mask, gt_mask)


def mae_loss(pred_mask, gt_mask):
    return F.l1_loss(pred_mask, gt_mask)


def iou_loss(pred_mask, gt_mask, smooth=1e-6):
    intersection = torch.sum(pred_mask * gt_mask)
    union = torch.sum(pred_mask) + torch.sum(gt_mask) - intersection
    return 1 - (intersection + smooth) / (union + smooth)


def focal_loss(pred_mask, gt_mask, gamma=2.0):
    with torch.cuda.amp.autocast(enabled=False):
        ce = F.binary_cross_entropy(pred_mask.float(), gt_mask.float(), reduction="none")
    ce = ce.to(pred_mask.dtype)
    p_t = pred_mask * gt_mask + (1 - pred_mask) * (1 - gt_mask)
    return torch.mean((1 - p_t) ** gamma * ce)


def dicefocal_loss(pred_mask, gt_mask, gamma=2.0):
    return dice_loss(pred_mask, gt_mask) + focal_loss(pred_mask, gt_mask) * 20


# Dispatch table consumed by the noise generator (`adv_criterion`).
ADV_LOSS = {
    "bce_loss": bce_loss,
    "dice_loss": dice_loss,
    "mse_loss": mse_loss,
    "mae_loss": mae_loss,
    "iou_loss": iou_loss,
    "focal_loss": focal_loss,
    "dicefocal_loss": dicefocal_loss,
}
