"""Training-only neighbor weighting for the fixed-fusion study."""
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ultralytics.data import augment, build
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask
from er_boundary_data import PairedMixUp, SceneRGBDDataset
from ultralytics.nn.rgbd_spatial_fusion import SpatialFusionModel

TARGET_IDS = (1, 2, 5, 40, 59, 60, 69, 72)


class NeighborDataset(SceneRGBDDataset):
    def get_image_and_label(self, index):
        labels = super().get_image_and_label(index)
        image = Path(labels["im_file"])
        if image.parents[2].name == "train":
            path = image.parent.parent / "label" / image.name
            ids = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
            assert ids.dtype == np.uint8 and ids.shape == labels["ori_shape"]
            labels["semantic_mask"] = cv2.resize(ids, labels["img"].shape[1::-1], interpolation=cv2.INTER_NEAREST)
        return labels

    def __getitem__(self, index):
        labels = super().__getitem__(index)
        if "semantic_mask" in labels:
            h, w = labels["masks"].shape[-2:]
            ids = cv2.resize(labels["semantic_mask"], (w, h), interpolation=cv2.INTER_NEAREST)
            labels["semantic_mask"] = torch.from_numpy(ids.copy())
            labels.setdefault("neighbor_mixup", False)
        return labels


class NeighborMixUp(PairedMixUp):
    def apply_semantic(self, labels, params=None):
        if "semantic_mask" in labels:
            labels["semantic_mask"] = np.full(labels["img"].shape[:2], 255, np.uint8)
            labels["neighbor_mixup"] = True
        return labels


def neighbor_masks(gt, ids):
    """Map post-Format, post-assignment GT masks to source IDs; ignore uncertain matches."""
    candidates = torch.tensor(TARGET_IDS, device=gt.device)
    hits = torch.stack([(gt * (ids == k)).sum((-2, -1)) for k in TARGET_IDS], 1)
    count, index = hits.max(1)
    valid = (count > 0) & (count >= 0.8 * gt.sum((-2, -1)))
    other = (ids != 0) & (ids != 255) & (ids != candidates[index, None, None])
    return other & ~gt.bool() & valid[:, None, None]


class NeighborLoss(v8SegmentationLoss):
    def __init__(self, model):
        super().__init__(model)
        self.weight = model.yaml["neighbor_lambda"]
        self.log_path = model.yaml.get("neighbor_log")
        self.inspect = False

    def loss(self, preds, batch):
        self.ids = batch.get("semantic_mask")
        self.batch_image = 0
        self.entries = []
        self.records = []
        self.mixed = batch.get("neighbor_mixup", ())
        self.image_files = batch.get("im_file", ())
        self.foregrounds = []
        try:
            result = super().loss(preds, batch)
            if self.ids is not None and self.log_path:
                with open(self.log_path, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(dict(images=len(self.ids), mixed=sum(self.mixed), eligible=sum(self.entries),
                                                 weighted=sum(self.entries) if self.weight else 0)) + "\n")
            return result
        finally:
            self.ids = None

    def calculate_segmentation_loss(self, fg_mask, masks, target_gt_idx, *rest):
        self.foregrounds = [(i, target_gt_idx[i][fg]) for i, fg in enumerate(fg_mask) if fg.any()]
        return super().calculate_segmentation_loss(fg_mask, masks, target_gt_idx, *rest)

    def single_mask_loss(self, gt, pred, proto, boxes, area):
        if self.ids is None:
            return super().single_mask_loss(gt, pred, proto, boxes, area)
        i, assigned = self.foregrounds[self.batch_image]
        self.batch_image += 1
        unique, inverse = assigned.unique(return_inverse=True)
        first = torch.stack([(assigned == k).nonzero()[0, 0] for k in unique])
        region = neighbor_masks(gt[first], self.ids[i])[inverse]
        eligible = crop_mask(region.float(), boxes).bool()
        self.entries.append(assigned[eligible.any((-2, -1))].unique().numel())
        logits = torch.einsum("in,nhw->ihw", pred, proto)
        pixel_loss = F.binary_cross_entropy_with_logits(logits, gt, reduction="none")
        if self.inspect:
            self.records.append((i, assigned, gt, logits, eligible))
        weighted = pixel_loss * (1 + self.weight * region)
        return (crop_mask(weighted, boxes).mean((1, 2)) / area).sum()


def make_criterion(model):
    return NeighborLoss(model)


def install():
    build.RGBDDataset = NeighborDataset
    augment.MixUp = NeighborMixUp
    SpatialFusionModel.init_criterion = make_criterion
