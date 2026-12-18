# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import torch.utils.data as data
import numpy as np
import json
from PIL import Image
from copy import deepcopy

from boundary_iou.coco_instance_api.coco import COCO
from pycocotools import mask as maskUtils

COCO_DATASET_MATCHER = {
    "coco_wssis_1p_5k": {
        "img_dir": "train2017",
        "gt_json": "instances_train2017_5K_samrefiner.json",
        "pred_json": "refiner_pointwssis_1p_5k_coco.json",
    },
    "coco_wssis_10p_5k": {
        "img_dir": "train2017",
        "gt_json": "instances_train2017_5K_samrefiner.json",
        "pred_json": "refiner_pointwssis_10p_5k_coco.json",
    },
    "coco_wssis_5p_5k": {
        "img_dir": "train2017",
        "gt_json": "instances_train2017_5K_samrefiner.json",
        "pred_json": "refiner_pointwssis_5p_5k_coco.json",
    },
    "coco_solo_val5k": {
        "img_dir": "val2017",
        "gt_json": "instances_val2017.json",
        "pred_json": "refiner_solo_cocoval_5k.json",
    },
    "coco_mrcnn50_val5k": {
        "img_dir": "val2017",
        "gt_json": "instances_val2017.json",
        "pred_json": "refiner_mrcnn50_cocoval_5k.json",
    },
    "coco_mask2former_val5k": {
        "img_dir": "val2017",
        "gt_json": "instances_val2017.json",
        "pred_json": "refiner_mask2former_cocoval_5k.json",
    },
    "coco_nb_1p_5k": {
        "img_dir": "train2017",
        "gt_json": "instances_train2017_5K_samrefiner.json",
        "pred_json": "refiner_nb_1p_5k_coco.json",
    },
    "coco_nb_5p_5k": {
        "img_dir": "train2017",
        "gt_json": "instances_train2017_5K_samrefiner.json",
        "pred_json": "refiner_nb_5p_5k_coco.json",
    },
    "coco_nb_10p_5k": {
        "img_dir": "train2017",
        "gt_json": "instances_train2017_5K_samrefiner.json",
        "pred_json": "refiner_nb_10p_5k_coco.json",
    },
    "coco_vitdet_h_coco": {
        "img_dir": "val2017",
        "gt_json": "instances_val2017.json",
        "pred_json": "vitdet_h_cocoval.json",
    },
}


def coco_sample_in_memory(coco, img_ids):
    new_coco_dict = {
        "images": [img for img in coco.dataset["images"] if img["id"] in img_ids],
        "annotations": coco.loadAnns(coco.getAnnIds(imgIds=img_ids)),
        "categories": coco.dataset["categories"]  # Keep all categories
    }
    
    new_coco = COCO(get_boundary=True)
    new_coco.dataset = new_coco_dict
    new_coco.createIndex()
    
    return new_coco

class COCODataset(data.Dataset):
    def __init__(self, root, img_dir, gt_json, pred_json):
        self.img_dir = os.path.join(root, img_dir)
        
        try:
            self.pred_annotations = COCO(os.path.join(root, pred_json))
            
            self.image_ids = [p['id'] for p in self.pred_annotations.dataset['images']]

            self.gt_annotations = coco_sample_in_memory(
                COCO(os.path.join(root, gt_json)), 
                self.image_ids
            )
        except:
            self.gt_annotations = COCO(os.path.join(root, gt_json), get_boundary=True)
            self.pred_annotations = deepcopy(self.gt_annotations)
            with open(pred_json, "r") as f:
                pred_annos = json.load(f)
                
            for n, anno in enumerate(pred_annos):
                anno['id'] = n+1
                
            self.pred_annotations.dataset['annotations'] = pred_annos
            self.pred_annotations.createIndex()
            self.image_ids = [p['id'] for p in self.pred_annotations.dataset['images']]
        
    @property
    def sample_costs(self):
        """Per-image work estimate (# predicted instances) for load balancing."""
        if not hasattr(self, "_sample_costs"):
            self._sample_costs = [
                len(self.pred_annotations.getAnnIds(imgIds=i)) for i in self.image_ids
            ]
        return self._sample_costs

    def __getitem__(self, index):
        image_id = self.image_ids[index]

        image_info = self.pred_annotations.loadImgs(image_id)[0]
        h, w = image_info["height"], image_info["width"]
        # {'id': 1, 'file_name': 'image1.jpg', 'width': 640, 'height': 480}
        
        ann_ids = self.pred_annotations.getAnnIds(imgIds=image_id)
        annotations = self.pred_annotations.loadAnns(ann_ids)
        # [{'id': 1, 'image_id': 1, 'category_id': 1, 'segmentation': [[...]], 'bbox': [10, 20, 100, 150], 'area': 5000}]

        meta = []
        for anno in  annotations:
            if type(anno['segmentation']) == list:
                binary_mask = maskUtils.decode(
                    maskUtils.merge(maskUtils.frPyObjects(anno['segmentation'], h, w))
                )
            elif type(anno['segmentation']) == dict:
                binary_mask = maskUtils.decode(anno['segmentation'])
            elif type(anno['segmentation']['counts']) == list:
                binary_mask = maskUtils.decode(
                    maskUtils.frPyObjects(anno['segmentation'], h, w)
                )
            else:
                binary_mask = np.zeros((h, w), dtype=np.uint8)
                
            gt_mask = np.zeros((h, w), dtype=np.uint8)
            if 'gt_segmentation' in anno:
                if type(anno['gt_segmentation']) == list:
                    gt_mask = maskUtils.decode(
                        maskUtils.merge(maskUtils.frPyObjects(anno['gt_segmentation'], h, w))
                    )
                elif type(anno['gt_segmentation']['counts']) == list:
                    gt_mask = maskUtils.decode(
                        maskUtils.frPyObjects(anno['gt_segmentation'], h, w)
                    )
                elif type(anno['gt_segmentation']) == dict:
                    gt_mask = maskUtils.decode(anno['gt_segmentation'])
                    
            score = anno['score'] if 'score' in anno else 1.0
            area = anno['area'] if 'area' in anno else int(binary_mask.sum())
            bbox = anno['bbox'] if 'bbox' in anno else [0, 0, 0, 0]
            iscrowd = anno['iscrowd'] if 'iscrowd' in anno else False
            
            meta.append(
                {
                    'image_id': anno['image_id'], 
                    'category_id': anno['category_id'], 
                    'segmentation': binary_mask,
                    'gt_segmentation': gt_mask,
                    'ori_size': (h, w),
                    'score': score, 
                    'area': area,
                    'bbox': bbox,
                    'iscrowd': iscrowd,
                }
            )
            
        img_path = os.path.join(self.img_dir, image_info['file_name'])
        img = np.uint8( Image.open(img_path).convert('RGB') )
        
        return img, meta

    def __len__(self):
        return len(self.image_ids)
