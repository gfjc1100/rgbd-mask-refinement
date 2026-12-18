"""Two-class supervision for the existing B+ target-score branch."""

import torch
from torch.nn import functional as F


SUPERVISION = {
    'outputs': ['target', 'non_target'],
    'labels': {'target': [0], 'non_target': [1, 2], 'ignore': 255},
    'class_weights': 'retain original per-pixel weights from the source label',
    'hard_loss': 'retain source-label strata and their normalization; use binary NLL in every stratum',
    'target_score': 'unchanged B+ residual target logit; no loss on the conditional negative-class logit',
}


def objective(target, _logits, labels, support, coarse, detail, config, weights):
    """Use binary BCE in place of the original three-class cross-entropy."""
    valid = support & (labels != 255)
    goal = (labels == 0) & valid
    truth = goal[valid].to(target.dtype)
    score = target[valid]
    pixel_weight = weights[labels[valid]]
    bce = F.binary_cross_entropy_with_logits(score, truth, weight=pixel_weight, reduction='sum')
    bce = bce / pixel_weight.sum()

    # Match the original target Dice and keeping terms, including denominators.
    probability = score.sigmoid()
    dice = 1 - (2 * (probability * truth).sum() + 1) / (probability.sum() + truth.sum() + 1)
    keep = goal & coarse
    detail_keep = keep & detail
    nll = F.softplus(-target)
    keep_loss = nll[keep].sum() / keep.sum().clamp_min(1)
    detail_loss = nll[detail_keep].sum() / detail_keep.sum().clamp_min(1)
    terms = torch.stack((bce, dice, keep_loss, detail_loss))
    total = bce + config['dice_weight'] * dice + config['keep_weight'] * keep_loss
    return total + config['detail_keep_weight'] * detail_loss, terms


def hard_region_loss(logits, labels, region):
    """Preserve hard-pixel weighting without supervising a split within the negative class."""
    target = logits[0]
    loss = target.sum() * 0
    mass = region.sum() * 0.0
    nll = F.binary_cross_entropy_with_logits(target, (labels == 0).to(target.dtype), reduction='none')
    for source_label, weight in enumerate((0.50, 0.25, 0.25)):
        selected = region & (labels == source_label)
        count = selected.sum()
        loss = loss + weight * nll[selected].sum() / count.clamp_min(1)
        mass = mass + weight * (count > 0)
    return loss / mass.clamp_min(1e-6)
