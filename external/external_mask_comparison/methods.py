"""Adapters for the pinned author implementations. One method per process."""

import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F


REPOS = {'cascadepsp': 'CascadePSP', 'segrefiner_lr': 'SegRefiner', 'samrefiner': 'SAMRefiner'}
REVISIONS = {'cascadepsp': '481847c8f20d11e036c2b29d0be290aa8fa26071',
             'segrefiner_lr': '53419a2d38ea3da0b6e2be77e5b45e139195a0b3',
             'samrefiner': '4bb7f95738c7a2e805f189210fb09e02a2197557'}
CHECKPOINTS = {'cascadepsp': 'cascade/model', 'segrefiner_lr': 'segrefiner_lr_latest.pth',
               'samrefiner': 'sam_vit_h_4b8939.pth'}
NAMES = {'cascadepsp': 'CascadePSP', 'segrefiner_lr': 'SegRefiner-LR', 'samrefiner': 'SAMRefiner'}
ADAPTED = {'cascadepsp': 'CascadePSP (target-adapted)',
           'segrefiner_lr': 'SegRefiner-LR (target-adapted)',
           'samrefiner': 'SAMRefiner++ (target-adapted)'}


def rgb_tensor(rgb, device):
    return torch.as_tensor(np.ascontiguousarray(rgb.transpose(2, 0, 1)), device=device,
                           dtype=torch.float32).unsqueeze(0)


def standard_rgb(rgb, device):
    array = rgb_tensor(rgb, device)
    mean = array.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    std = array.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
    return (array - mean) / std


def object_crop(mask, padding):
    y, x = np.nonzero(mask)
    h, w = mask.shape
    return (slice(max(0, y.min() - padding), min(h, y.max() + padding + 1)),
            slice(max(0, x.min() - padding), min(w, x.max() + padding + 1)))


def raw_mask(mask, device):
    return torch.as_tensor(np.ascontiguousarray(mask), dtype=torch.float32, device=device)[None, None]


def sobel(mask):
    weights = mask.new_tensor([[[[1, 0, -1], [2, 0, -2], [1, 0, -1]]],
                               [[[1, 2, 1], [0, 0, 0], [-1, -2, -1]]]]) / 4
    gradients = F.conv2d(F.avg_pool2d(mask, 3, stride=1, padding=1), weights, padding=1)
    return (gradients.square().sum(1, keepdim=True) + 1e-4).sqrt()


class Cascade:
    def __init__(self, repo, checkpoint, device, adapted):
        sys.path[:0] = [str(repo / 'segmentation-refinement'), str(repo)]
        from segmentation_refinement import Refiner
        from util.metrics_compute import compute_loss_and_metrics

        self.refiner = Refiner(device=str(device), model_folder=str(checkpoint.parent),
                               download_and_check_model=False)
        self.model = self.refiner.model
        self.loss_fn = compute_loss_and_metrics
        self.device = device
        self.settings = dict(ce_weight=[0, 1, .5, 1, 1, .5], l1_weight=[1, 0, .25, 0, 0, .25],
                             l2_weight=[1, 0, .25, 0, 0, .25], grad_weight=5)

    def predict(self, path, rgb, masks, boxes, scores):
        # The package example passes an OpenCV BGR array and a 0/255 mask.
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        return np.asarray([self.refiner.refine(bgr, m.astype('uint8') * 255, fast=False, L=900) > 127
                           if m.any() else m for m in masks])

    def train_loss(self, path, rgb, coarse, target):
        roi = object_crop(coarse | target, padding=32)
        image = cv2.resize(np.ascontiguousarray(rgb[roi][..., ::-1]), (224, 224), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(coarse[roi].astype('uint8'), (224, 224), interpolation=cv2.INTER_NEAREST)
        gt = cv2.resize(target[roi].astype('uint8'), (224, 224), interpolation=cv2.INTER_NEAREST)
        image = self.refiner.im_transform(image)[None].to(self.device)
        seg, gt = 2 * raw_mask(mask, self.device) - 1, raw_mask(gt, self.device)
        # Single-instance updates use the pretrained running statistics in BN.
        self.model.eval()
        outputs = self.model(image, seg)
        outputs.update(im=image, gt=gt, seg=seg, gt_sobel=sobel(gt), pred_sobel=sobel(outputs['pred_224']))
        return self.loss_fn(outputs, self.settings)['total_loss']

    def optimizer(self, lr):
        return torch.optim.Adam(self.model.parameters(), lr=lr or 1e-5, weight_decay=1e-4)


class SegRefiner:
    def __init__(self, repo, checkpoint, device, adapted):
        sys.path.insert(0, str(repo))
        from mmcv import Config
        from mmcv.runner import load_checkpoint
        from mmdet.core.mask import BitmapMasks
        from mmdet.models import build_detector

        config = Config.fromfile(str(repo / 'configs/segrefiner/segrefiner_coco.py'))
        self.model = build_detector(config.model)
        load_checkpoint(self.model, str(checkpoint), map_location='cpu', strict=True)
        self.model.to(device).eval()
        self.bitmap = BitmapMasks
        self.device = device
        self.area_min = config.model.test_cfg.area_thr
        self.padding = config.model.test_cfg.pad_width
        self.resolution = config.model.test_cfg.model_size

    def predict(self, path, rgb, masks, boxes, scores):
        selected = masks.sum(axis=(1, 2)) >= self.area_min
        # The upstream adapter groups tiny masks at the end. Keep frozen prediction order here.
        output = masks.copy()
        if selected.any():
            height, width = rgb.shape[:2]
            dt = np.column_stack((boxes, scores, np.zeros(len(scores))))[selected].astype(np.float32)
            result = self.model.simple_test_instance(
                [{'img_shape': rgb.shape, 'ori_shape': rgb.shape}], standard_rgb(rgb, self.device),
                [self.bitmap(masks[selected].astype(np.uint8), height, width)], [dt],
            )
            output[selected] = np.asarray(result[0][1][0], dtype=bool)
        return output

    def train_loss(self, path, rgb, coarse, target):
        roi = object_crop(coarse, padding=self.padding)
        size = (self.resolution, self.resolution)
        image = cv2.resize(rgb[roi], size, interpolation=cv2.INTER_LINEAR)
        last = cv2.resize(coarse[roi].astype('float32'), size, interpolation=cv2.INTER_LINEAR) >= 0.5
        gt = cv2.resize(target[roi].astype('uint8'), size, interpolation=cv2.INTER_NEAREST)
        losses = self.model.forward_train(object_img=standard_rgb(image, self.device),
                                          object_gt_masks=[self.bitmap(gt[None], *size)],
                                          object_coarse_masks=[self.bitmap(last[None].astype('uint8'), *size)])
        return losses['loss_mask'] + losses['loss_texture']

    def optimizer(self, lr):
        return torch.optim.AdamW(self.model.parameters(), lr=lr or 1e-5, weight_decay=0.)


class SAMRefiner:
    def __init__(self, repo, checkpoint, device, adapted):
        implementation = repo / 'SAMRefiner_plus' if adapted else repo
        sys.path[:0] = [str(implementation), str(implementation / 'segment-anything')]
        from sam_refiner import sam_refiner
        from segment_anything import sam_model_registry

        self.refine = sam_refiner
        self.model = sam_model_registry['vit_h'](checkpoint=str(checkpoint)).to(device).eval()
        self.adapted = adapted
        if adapted:
            for name, parameter in self.model.named_parameters():
                parameter.requires_grad_('lora' in name)
            if not any(p.requires_grad for p in self.model.parameters()):
                raise RuntimeError('Official SAMRefiner++ IoU-LoRA parameters were not found')

    def predict(self, path, rgb, masks, boxes, scores):
        keep = masks.any(axis=(1, 2))
        output = masks.copy()
        if keep.any():
            output[keep] = self.refine(str(path), masks[keep], self.model)[0].astype(bool)
        return output

    def train_loss(self, path, rgb, coarse, target):
        masks, scores, _ = self.refine(str(path), [coarse], self.model, iters=1, is_train=True,
                                       use_point=False, use_box=True, use_mask=False, add_neg=False)
        # The authors' IoU adaptation ranks candidates against the input pseudo mask.
        pred = masks.detach()[0] > 0
        pseudo = torch.as_tensor(coarse, device=pred.device)
        iou = (pred & pseudo).sum((-1, -2)) / (pred | pseudo).sum((-1, -2)).clamp(min=1)
        best = int(iou.argmax().item())
        others = [i for i in range(scores.shape[1]) if i != best]
        return F.relu(0.02 - scores[0, best] + scores[0, others]).sum()

    def optimizer(self, lr):
        params = (p for p in self.model.parameters() if p.requires_grad)
        return torch.optim.SGD(params, lr=lr or .01, momentum=.9, weight_decay=5e-4)


def build(method, assets, device, adapted):
    repo = assets / 'repos' / REPOS[method]
    checkpoint = assets / 'weights' / CHECKPOINTS[method]
    for path in (repo, checkpoint):
        if not path.exists():
            raise FileNotFoundError(f'{path} is missing. Run setup_cloud.sh {method} first.')
    constructors = dict(cascadepsp=Cascade, segrefiner_lr=SegRefiner, samrefiner=SAMRefiner)
    return constructors[method](repo, checkpoint, device, adapted)
