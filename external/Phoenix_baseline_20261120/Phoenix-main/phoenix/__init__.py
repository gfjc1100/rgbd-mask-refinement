# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Phoenix: adversarial, contrastive mask refinement (ECCV 2026).

Public API
----------
    build_phoenix     - construct the refiner network and load a checkpoint
    PhoenixRefiner    - high-level "refine a noisy mask" interface
    NoiseGenerator    - Adversarial Mask Perturbation (AMP) noisy-mask generator
    Predictor         - low-level image-conditioned mask predictor
"""
from .build import build_phoenix
from .refiner import PhoenixRefiner
from .noise_generator import NoiseGenerator
from .predictor import Predictor

__all__ = ["build_phoenix", "PhoenixRefiner", "NoiseGenerator", "Predictor"]
