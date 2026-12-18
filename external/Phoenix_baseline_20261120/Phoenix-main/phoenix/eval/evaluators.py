# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Single- or multi-GPU evaluators reproducing the Phoenix benchmark tables.

All evaluators use the "Refine" configuration reported in the paper: point and
box prompts are derived from the noisy mask and fed to the decoder together
with the noisy mask itself.

Two efficiency properties are exploited:

  * **Embedding reuse** — the (heavy) encoder is run once per image via
    ``set_image``; every mask of that image is then refined by running only the
    lightweight decoder (``refine_current``). Crucial for instance / semantic
    segmentation where an image has many masks.
  * **Data parallelism** — when launched with ``torchrun`` each rank refines a
    disjoint shard of the images; results are merged on rank 0 for scoring.

Covered settings:
  * evaluate_instance  - LVIS / COCO / Cityscapes instance segmentation (AP, Boundary-AP)
  * evaluate_dis       - DIS fine-grained segmentation (IoU, Boundary-F)
  * evaluate_semantic  - PASCAL VOC semantic segmentation (mIoU)
"""
import json
from copy import deepcopy

import cv2
import numpy as np
import torch
from pycocotools import mask as maskUtils
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from ..refiner import PhoenixRefiner
from ..utils.samrefiner import get_iu, db_eval_boundary, merge_regions, compute_boundary_acc
from .metric import StreamSegMetrics
from . import dist


_BAR = "{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"


def _balanced_indices(dataset, rank, world):
    """Assign image indices to this rank, balancing total work across ranks.

    If the dataset exposes ``sample_costs`` (per-image cost, e.g. #masks or image
    area), use Longest-Processing-Time greedy assignment so every rank gets a
    similar total cost — this removes the straggler that plain ``rank::world``
    striping suffers when per-image cost is uneven (many-mask images in LVIS,
    large images in DIS). Falls back to striding when no costs are available.
    """
    costs = getattr(dataset, "sample_costs", None)
    if costs is None:
        return list(range(rank, len(dataset), world))
    order = sorted(range(len(costs)), key=lambda i: -costs[i])  # heaviest first
    loads = [0.0] * world
    buckets = [[] for _ in range(world)]
    for i in order:
        r = min(range(world), key=lambda r: loads[r])
        buckets[r].append(i)
        loads[r] += costs[i] + 1.0          # +1 amortises fixed per-image cost
    return sorted(buckets[rank])


def _shard_loader(dataset, num_workers=4):
    """A prefetching loader over this rank's (cost-balanced) shard."""
    rank, world = dist.get_rank(), dist.get_world_size()
    indices = _balanced_indices(dataset, rank, world)
    subset = Subset(dataset, indices)
    # batch_size=1 with an identity collate: datasets return heterogeneous
    # (img, meta) tuples / dicts that the default collate cannot stack.
    return DataLoader(subset, batch_size=1, num_workers=num_workers,
                      collate_fn=lambda b: b[0]), len(indices)


def _pbar(loader, n, disable, desc):
    return tqdm(loader, total=n, disable=disable, desc=f"  {desc:<22}",
                unit="img", dynamic_ncols=True, bar_format=_BAR, leave=True)


def _scoring(msg):
    if dist.is_main():
        print(f"  ↳ scoring  {msg} ...", flush=True)


# --- instance segmentation (LVIS / COCO / Cityscapes) -----------------------

def _encode_rle(mask_np: np.ndarray) -> dict:
    rle = maskUtils.encode(np.asfortranarray(mask_np.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


@torch.no_grad()
def evaluate_instance(refiner: PhoenixRefiner, dataset, eval_kind="lvis", desc=None,
                      refine_iters=5, smooth_kernel=1, num_workers=4, tqdm_disable=None):
    """Refine every predicted instance mask and score with (Boundary-)AP."""
    if tqdm_disable is None:
        tqdm_disable = not dist.is_main()
    loader, n = _shard_loader(dataset, num_workers)

    # Tiny-mask policy, matching the original repo exactly:
    #   - LVIS  : always refine (only skip a degenerate all-empty mask)
    #   - COCO / Cityscapes : keep masks whose foreground ratio < 0.01 unrefined
    skip_ratio = 0.01 if eval_kind in ("coco", "cityscapes") else 0.0

    refined_annotations = []
    noisy_annotations = []               # the un-refined input masks, for the baseline
    n_mask = 0
    pbar = _pbar(loader, n, tqdm_disable, desc or eval_kind)
    for img, meta in pbar:
        img = np.asarray(img).astype(np.uint8)
        refiner.set_image(img)               # encode the image ONCE ...
        n_mask += len(meta)
        pbar.set_postfix_str(f"{n_mask} masks")

        # Gather this image's masks; refine them all in one batched decoder pass.
        bases, segs = [], []
        to_refine, refined_masks = [], [None] * len(meta)
        for j, m in enumerate(meta):
            base = {
                "image_id": int(m["image_id"]), "category_id": int(m["category_id"]),
                "score": float(m["score"]), "bbox": [int(b) for b in m["bbox"]],
                "iscrowd": bool(m["iscrowd"]), "area": int(m["area"]), "id": 0,
            }
            seg = m["segmentation"]
            seg = seg.cpu().numpy() if torch.is_tensor(seg) else np.asarray(seg)
            seg = seg.astype(np.uint8)
            bases.append(base)

            noisy = deepcopy(base)
            noisy["area"] = int(seg.sum())
            noisy["segmentation"] = _encode_rle(seg)
            noisy_annotations.append(noisy)

            if seg.mean() <= skip_ratio:     # too small to refine -> keep as is
                refined_masks[j] = seg
            else:
                to_refine.append(j)
                segs.append(seg)

        if segs:                              # ... then decode all masks batched
            out = refiner.refine_batch(
                segs, refine_iters=refine_iters, smooth_kernel=smooth_kernel,
                binarize_input=True,
            )
            for k, j in enumerate(to_refine):
                refined_masks[j] = out[k].astype(np.uint8)

        for base, refined in zip(bases, refined_masks):
            anno = deepcopy(base)
            anno["area"] = int(refined.sum())
            anno["segmentation"] = _encode_rle(refined)
            refined_annotations.append(anno)

    refined_annotations = dist.gather_lists(refined_annotations)
    noisy_annotations = dist.gather_lists(noisy_annotations)
    if not dist.is_main():
        return None
    _scoring(f"{eval_kind.upper()} AP (segm + boundary) for noisy & refined "
             f"over {len(refined_annotations)} masks")
    out = {}
    for k, v in _score_instance(dataset, noisy_annotations, eval_kind).items():
        out[f"Noisy {k}"] = v
    for k, v in _score_instance(dataset, refined_annotations, eval_kind).items():
        out[f"Refine {k}"] = v
    return out


def _score_instance(dataset, pred_annotations, eval_kind):
    for i, a in enumerate(pred_annotations):
        a["id"] = i + 1
    result = {}

    if eval_kind == "lvis":
        from lvis import LVISEval
        gt_tmp, pred_tmp = "/tmp/phoenix_gt.json", "/tmp/phoenix_pred.json"
        with open(gt_tmp, "w") as f:
            json.dump(dataset.gt_annotations.dataset, f)
        with open(pred_tmp, "w") as f:
            json.dump(pred_annotations, f)
        for iou_type in ("segm", "boundary"):
            ev = LVISEval(gt_tmp, pred_tmp, iou_type)
            ev.run()
            res = ev.get_results()
            tag = "" if iou_type == "segm" else "Boundary-"
            result[f"{tag}AP"] = res["AP"]
            result[f"{tag}AP50"] = res["AP50"]
            result[f"{tag}AP75"] = res["AP75"]
    else:  # coco / cityscapes
        from boundary_iou.coco_instance_api.cocoeval import COCOeval
        from boundary_iou.coco_instance_api.coco import COCO
        gt = dataset.gt_annotations
        pred = COCO()
        pred.dataset["categories"] = gt.dataset["categories"]
        pred.dataset["annotations"] = pred_annotations
        pred.dataset["images"] = gt.dataset["images"]
        pred.createIndex()
        for iou_type in ("segm", "boundary"):
            ev = COCOeval(gt, pred, iou_type)
            ev.evaluate(); ev.accumulate(); ev.summarize()
            if iou_type == "segm":
                result.update({"AP": ev.stats[0], "AP50": ev.stats[1], "AP75": ev.stats[2]})
            else:
                result["Boundary-AP"] = ev.stats[0]
    return result


# --- DIS fine-grained segmentation ------------------------------------------

@torch.no_grad()
def evaluate_dis(refiner: PhoenixRefiner, dataset, desc=None, refine_iters=1,
                 smooth_kernel=1, num_workers=4, tqdm_disable=None):
    """Refine coarse masks and report IoU and Boundary-F against the GT matte."""
    if tqdm_disable is None:
        tqdm_disable = not dist.is_main()
    loader, n = _shard_loader(dataset, num_workers)

    # local accumulators: [base_i, base_u, refine_i, refine_u, base_F, refine_F, count]
    acc = np.zeros(7, dtype=np.float64)
    pbar = _pbar(loader, n, tqdm_disable, desc or "DIS")
    for sample in pbar:
        img = sample["images"].cpu().numpy().astype(np.uint8)
        gt = sample["mattes"].cpu().numpy() >= 0.5
        noisy = sample["input_masks"].cpu().numpy()

        refined = refiner.refine(
            img, noisy, refine_iters=refine_iters, smooth_kernel=smooth_kernel,
            binarize_input=False,
        )
        bi, bu = get_iu(gt, noisy >= 0.5)
        ri, ru = get_iu(gt, refined >= 0.5)
        acc += [bi, bu, ri, ru,
                db_eval_boundary(gt[None], (noisy[None] >= 0.5))[0],
                db_eval_boundary(gt[None], (refined[None] >= 0.5))[0], 1]
        if acc[1] > 0 and acc[3] > 0:
            pbar.set_postfix_str(f"IoU {acc[0]/acc[1]:.3f}->{acc[2]/acc[3]:.3f}")

    acc = dist.all_reduce_sum(acc)
    if not dist.is_main():
        return None
    return {
        "Noisy IoU": acc[0] / acc[1],
        "Noisy Boundary-F": acc[4] / acc[6],
        "Refine IoU": acc[2] / acc[3],
        "Refine Boundary-F": acc[5] / acc[6],
    }


# --- VOC semantic segmentation ----------------------------------------------

@torch.no_grad()
def evaluate_semantic(refiner: PhoenixRefiner, dataset, desc=None, refine_iters=5,
                      smooth_kernel=1, n_classes=21, num_workers=4, tqdm_disable=None):
    """Refine per-class connected components and report semantic mIoU."""
    if tqdm_disable is None:
        tqdm_disable = not dist.is_main()
    loader, n = _shard_loader(dataset, num_workers)
    metric = StreamSegMetrics(n_classes=n_classes)         # refined
    metric_noisy = StreamSegMetrics(n_classes=n_classes)   # raw input class map

    mba = np.zeros(2, dtype=np.float64)        # [sum, count] refined boundary acc
    mba_noisy = np.zeros(2, dtype=np.float64)  # [sum, count] noisy boundary acc
    pbar = _pbar(loader, n, tqdm_disable, desc or "VOC")
    for sample in pbar:
        img = sample["images"].cpu().numpy().astype(np.uint8)
        gt = (sample["mattes"].cpu().numpy() * 255).astype(np.uint8)
        cls_labels = (sample["input_masks"].cpu().numpy() * 255).astype(np.uint8)
        refiner.set_image(img)               # encode once per image

        # baseline: the raw (un-refined) input class map (void/255 -> background)
        noisy_sem = np.where(cls_labels < n_classes, cls_labels, 0).astype(np.uint8)
        metric_noisy.update(gt, noisy_sem)

        # Compose the semantic map by per-class confidence: each refined region
        # writes its probability into its class channel, then argmax over classes
        # resolves overlaps (the original repo's "iou_l" metric).
        H, W = cls_labels.shape
        logits = np.zeros((H, W, n_classes), dtype=np.float32)
        # collect every per-class connected component, refine them all batched
        insts, inst_cls = [], []
        for cate_id in np.unique(cls_labels):
            if cate_id == 0 or cate_id >= n_classes:
                continue
            cate_mask = (cls_labels == cate_id).astype(np.uint8)
            num, labels, stats, centroids = cv2.connectedComponentsWithStats(cate_mask, connectivity=8)
            num_m, _, mask_merge = merge_regions(num - 1, stats[1:], centroids[1:], labels)
            comps = list(mask_merge) if mask_merge is not None else \
                [labels == k for k in range(1, num_m + 1)]
            for inst in comps:
                insts.append(inst.astype(np.uint8))
                inst_cls.append(int(cate_id))
        if insts:
            ref_masks, ref_probs = refiner.refine_batch(
                insts, refine_iters=refine_iters, smooth_kernel=smooth_kernel,
                binarize_input=True, return_logits=True,
            )
            for cate_id, refined, prob in zip(inst_cls, ref_masks, ref_probs):
                logits[:, :, cate_id] = np.where(refined == 1, prob, logits[:, :, cate_id])
        semantic = logits.argmax(2).astype(np.uint8)
        metric.update(gt, semantic)
        # mean boundary accuracy, averaged over (image, class) pairs
        for cid in np.unique(gt):
            if cid > 200:                    # skip the 255 void label
                continue
            ba = compute_boundary_acc(gt == cid, [semantic == cid, noisy_sem == cid])
            if np.isfinite(ba[0]):
                mba += [ba[0], 1]
            if np.isfinite(ba[1]):
                mba_noisy += [ba[1], 1]

    confusion = dist.all_reduce_sum(metric.confusion_matrix)
    confusion_noisy = dist.all_reduce_sum(metric_noisy.confusion_matrix)
    mba = dist.all_reduce_sum(mba)
    mba_noisy = dist.all_reduce_sum(mba_noisy)
    if not dist.is_main():
        return None
    metric.confusion_matrix = confusion
    metric_noisy.confusion_matrix = confusion_noisy
    return {
        "Noisy mIoU": metric_noisy.get_results()["Mean IoU"],
        "Noisy mBA": mba_noisy[0] / mba_noisy[1],
        "Refine mIoU": metric.get_results()["Mean IoU"],
        "Refine mBA": mba[0] / mba[1],
    }
