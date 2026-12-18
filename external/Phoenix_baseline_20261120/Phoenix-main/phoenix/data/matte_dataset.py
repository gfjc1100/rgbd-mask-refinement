# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Evaluation dataset for fine-grained (DIS) and semantic (VOC) benchmarks.

Both tasks share a simple on-disk layout rooted at ``<root>/<dataset_name>``.
Original images and ground truth live once under ``<root>/_shared`` while each
model-specific directory contains its coarse predictions and a list file
(``val_matte_list.txt`` by default). Each line holds three space-separated
paths, relative to the model-specific dataset root:

    <image>  <gt_mask>  <noisy_mask>

  * ``image``      RGB image.
  * ``gt_mask``    ground-truth mask. For DIS this is a binary/alpha matte; for
                   VOC semantic it is a paletted class-id map.
  * ``noisy_mask`` the coarse mask to be refined (DIS) or the coarse class-id
                   map (VOC semantic).

For example, a DIS manifest line can be::

    ../_shared/VD/im/sample.jpg ../_shared/VD/gt/sample.png input/sample.png

This keeps the original image and target mask shared across all coarse-mask
sources instead of duplicating them inside every model directory.

This is a slimmed, inference-only replacement for the training dataset used in
the research code; it carries no augmentation / sampler dependencies.
"""
import os
import numpy as np
import torch
from PIL import Image, ImageFile
import torch.utils.data as data

ImageFile.LOAD_TRUNCATED_IMAGES = True


class MatteEvalDataset(data.Dataset):
    def __init__(self, root, dataset_name, list_file="val_matte_list.txt"):
        self.root = os.path.join(root, dataset_name)
        with open(os.path.join(self.root, list_file), "r") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]

        self.images, self.gts, self.noisy = [], [], []
        for ln in lines:
            img_path, gt_path, noisy_path = ln.split(" ")[:3]
            self.images.append(os.path.join(self.root, img_path))
            self.gts.append(os.path.join(self.root, gt_path))
            self.noisy.append(os.path.join(self.root, noisy_path))

    @property
    def sample_costs(self):
        """Per-image work estimate (image area) for multi-GPU load balancing.

        DIS/VOC images vary widely in resolution; balancing by area keeps the
        ranks' wall-clock even. Uses PIL's lazy header read (no full decode).
        """
        if not hasattr(self, "_sample_costs"):
            costs = []
            for pth in self.images:
                try:
                    w, h = Image.open(pth).size
                    costs.append(float(w * h))
                except Exception:
                    costs.append(1.0)
            self._sample_costs = costs
        return self._sample_costs

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img = np.float32(Image.open(self.images[index]).convert("RGB"))
        gt = np.float32(Image.open(self.gts[index]).convert("L")) / 255.0
        noisy = np.float32(Image.open(self.noisy[index]).convert("L")) / 255.0
        return {
            "images": torch.tensor(img, dtype=torch.float),
            "mattes": torch.tensor(gt, dtype=torch.float),
            "input_masks": torch.tensor(noisy, dtype=torch.float),
            "fname": os.path.basename(self.gts[index]),
        }
