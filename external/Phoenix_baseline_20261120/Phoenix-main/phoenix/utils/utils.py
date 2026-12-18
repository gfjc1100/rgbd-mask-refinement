# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Lightweight tensor/mask utilities used across Phoenix.

Only the helpers required for inference, mask refinement and adversarial
noise generation are kept here; the distributed-training utilities from the
original research codebase have been removed.
"""
import torch


def mask_smoothing(mask, kernel_size):
    """Average-pool smooth a mask, supporting both (B, H, W) and (B, C, H, W)."""
    m_dim = mask.dim()
    if m_dim == 3:
        mask = mask.unsqueeze(1)
    mask = torch.nn.functional.avg_pool2d(
        mask, kernel_size=kernel_size, stride=1, padding=(kernel_size - 1) // 2,
    )
    if m_dim == 3:
        mask = mask.squeeze(1)
    return mask


def init_param(tensor, random_noise=False):
    """Initialise an adversarial perturbation tensor (and zero its gradient)."""
    if random_noise:
        torch.nn.init.normal_(tensor, mean=0.0, std=0.1)
    else:
        torch.nn.init.zeros_(tensor)
    if tensor.grad is not None:
        torch.nn.init.zeros_(tensor.grad)


def copy_tensor_with_grad(tensor):
    new_tensor = tensor.clone().requires_grad_(tensor.requires_grad)
    if tensor.grad is not None:
        new_tensor.grad = tensor.grad.clone()
    return new_tensor


def transfer_tensor_with_grad(tensor_to, tensor_from):
    """Copy both values and gradients from ``tensor_from`` into ``tensor_to``."""
    tensor_to.data.copy_(tensor_from.data)
    if tensor_from.grad is not None:
        if tensor_to.grad is None:
            tensor_to.grad = torch.zeros_like(tensor_to)
        tensor_to.grad.data.copy_(tensor_from.grad.data)
    else:
        tensor_to.grad = None


def sigmoid_to_logit(x, strength=15):
    """Map a probability mask in [0, 1] back to a scaled logit space."""
    is_tensor = isinstance(x, torch.Tensor)
    if not is_tensor:
        x = torch.tensor(x, dtype=torch.float32)
    x_logit = torch.logit(x, eps=1e-6)
    value = min(abs(x_logit.min().item()), abs(x_logit.max().item()))
    value = max(1, value)
    x_logit = x_logit / value * strength
    if not is_tensor:
        x_logit = x_logit.numpy()
    return x_logit


class AverageMeter(object):
    """Computes and stores the running average of a scalar metric."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0.0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / (self.count + 1e-5)
