"""
Copyright (c) 2026-present Naver Cloud Corp.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""

"""Evaluation dataset registry and factory.

``build_eval_dataset(valset, data_root)`` returns the right dataset for a given
benchmark name, following the naming convention of the original research code:

  * ``lvis_*``        -> LVISDataset        (instance seg, LVIS annotations)
  * ``coco_*``        -> COCODataset        (instance seg, COCO annotations)
  * ``cityscapes_*``  -> CityscapesDataset  (instance seg, Cityscapes)
  * ``DIS-*``         -> MatteEvalDataset   (DIS fine-grained segmentation)
  * ``VOC2012-*``     -> MatteEvalDataset   (PASCAL VOC semantic segmentation)
"""
from .lvis_dataset import LVISDataset, LVIS_DATASET_MATCHER
from .coco_dataset import COCODataset, COCO_DATASET_MATCHER
from .cityscapes_dataset import CityscapesDataset, CITYSCAPES_DATASET_MATCHER
from .matte_dataset import MatteEvalDataset


def dataset_kind(valset: str) -> str:
    if valset.startswith("lvis_"):
        return "lvis"
    if valset.startswith("coco_"):
        return "coco"
    if valset.startswith("cityscapes_"):
        return "cityscapes"
    if valset.startswith("DIS-"):
        return "dis"
    if valset.startswith("VOC2012-"):
        return "semantic"
    raise ValueError(f"Unknown valset: {valset}")


def build_eval_dataset(valset: str, data_root: str):
    """Instantiate the dataset for ``valset`` rooted at ``data_root``."""
    kind = dataset_kind(valset)

    if kind in ("lvis", "coco", "cityscapes"):
        matcher = {"lvis": LVIS_DATASET_MATCHER, "coco": COCO_DATASET_MATCHER,
                   "cityscapes": CITYSCAPES_DATASET_MATCHER}[kind]
        cls = {"lvis": LVISDataset, "coco": COCODataset, "cityscapes": CityscapesDataset}[kind]
        meta = matcher[valset]
        return cls(data_root, meta["img_dir"], meta["gt_json"], meta["pred_json"]), kind

    # DIS / VOC share the slim matte dataset; the dataset name doubles as the
    # sub-directory under data_root.
    return MatteEvalDataset(data_root, valset), kind
