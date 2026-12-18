# Copyright (c) 2026-present Naver Cloud Corp.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import torch.utils.data as data
import numpy as np
import json
from PIL import Image
from copy import deepcopy

from lvis import LVIS
from pycocotools import mask as maskUtils


LVIS_DATASET_MATCHER = {
    "lvis_wssis_1p_5k": {
        "img_dir": "train2017",
        "gt_json": "lvis_v1_train_5K_cocofied.json",
        "pred_json": "refiner_pointwssis_1p_5k_lvis.json",
    },
    "lvis_wssis_10p_5k": {
        "img_dir": "train2017",
        "gt_json": "lvis_v1_train_5K_cocofied.json",
        "pred_json": "refiner_pointwssis_10p_5k_lvis.json",
    },
    "lvis_wssis_5p_5k": {
        "img_dir": "train2017",
        "gt_json": "lvis_v1_train_5K_cocofied.json",
        "pred_json": "refiner_pointwssis_5p_5k_lvis.json",
    },
    "lvis_solo_val5k": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "refiner_solo_cocoval_5k_lvis.json",
    },
    "lvis_mrcnn50_val5k": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "refiner_mrcnn50_cocoval_5k_lvis.json",
    },
    "lvis_mask2former_val5k": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "refiner_mask2former_cocoval_5k_lvis.json",
    },
    "lvis_condinst_val5k": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "refiner_condinst_cocoval_5k_lvis.json",
    },
    "lvis_mrcnn101_val5k": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "refiner_mrcnn101_cocoval_5k_lvis.json",
    },
    "lvis_pointrend_val5k": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "refiner_pointrend_cocoval_5k_lvis.json",
    },
    "lvis_queryinst_val5k": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "refiner_queryinst_cocoval_5k_lvis.json",
    },
    "lvis_refinemask_val5k": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "refiner_refinemask_cocoval_5k_lvis.json",
    },
    "lvis_transfiner_val5k": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "refiner_transfiner_cocoval_5k_lvis.json",
    },
    
    "lvis_nb_1p_5k": {
        "img_dir": "train2017",
        "gt_json": "lvis_v1_train_5K_cocofied.json",
        "pred_json": "refiner_nb_1p_5k_lvis.json",
    },
    "lvis_nb_5p_5k": {
        "img_dir": "train2017",
        "gt_json": "lvis_v1_train_5K_cocofied.json",
        "pred_json": "refiner_nb_5p_5k_lvis.json",
    },
    "lvis_nb_10p_5k": {
        "img_dir": "train2017",
        "gt_json": "lvis_v1_train_5K_cocofied.json",
        "pred_json": "refiner_nb_10p_5k_lvis.json",
    },
    "lvis_vitdet_h_coco": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "vitdet_h_cocoval.json",
    },
    "lvis_vitdet_h_lvis": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val.json",
        "pred_json": "ckpt/vitdet_h_lvisval.json",
    },
    "lvis_maskdino_r50_coco": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "maskdino_r50_cocoval.json",
    },
    "lvis_maskdino_swinl_coco": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "maskdino_swinl_cocoval.json",
    },
    
    "lvis_coco_val": {
        "img_dir": "val2017",
        "gt_json": "lvis_v1_val_cocofied.json",
        "pred_json": "coarse_gt_coco_val2017.json",
    },
}


def lvis_sample_in_memory(lvis, img_ids):
    new_lvis_dict = {
        "images": [img for img in lvis.dataset["images"] if img["id"] in img_ids],
        "annotations": lvis.load_anns(lvis.get_ann_ids(img_ids=img_ids)),
        "categories": lvis.dataset["categories"]  # Keep all categories
    }
    lvis.dataset = new_lvis_dict
    lvis._create_index()
    
    return lvis

class LVISDataset(data.Dataset):
    def __init__(self, root, img_dir, gt_json, pred_json):
        self.img_dir = os.path.join(root, img_dir)
        self.gt_annotations = LVIS(os.path.join(root, gt_json))
        
        try:
            self.pred_annotations = LVIS(os.path.join(root, pred_json))
            self.image_ids = [p['id'] for p in self.pred_annotations.dataset['images']]
            self.gt_annotations = lvis_sample_in_memory(
                self.gt_annotations, 
                self.image_ids
            )
        except:
            self.pred_annotations = deepcopy(self.gt_annotations)
            with open(os.path.join(root, pred_json), "r") as f:
                pred_annos = json.load(f)
                
            for n, anno in enumerate(pred_annos):
                anno['id'] = n+1
                
            self.pred_annotations.dataset['annotations'] = pred_annos
            self.pred_annotations._create_index()
            self.image_ids = [p['id'] for p in self.pred_annotations.dataset['images']]
        
    @property
    def sample_costs(self):
        """Per-image work estimate (# predicted instances) for load balancing."""
        if not hasattr(self, "_sample_costs"):
            self._sample_costs = [
                len(self.pred_annotations.get_ann_ids(img_ids=[i])) for i in self.image_ids
            ]
        return self._sample_costs

    def __getitem__(self, index):
        image_id = self.image_ids[index]

        image_info = self.pred_annotations.load_imgs([image_id])[0]
        h, w = image_info["height"], image_info["width"]
        image_info["file_name"] = os.path.basename(image_info['coco_url'])
        # {'id': 1, 'file_name': 'image1.jpg', 'width': 640, 'height': 480}
        
        ann_ids = self.pred_annotations.get_ann_ids(img_ids=[image_id])
        annotations = self.pred_annotations.load_anns(ann_ids)
        # [{'id': 1, 'image_id': 1, 'category_id': 1, 'segmentation': [[...]], 'bbox': [10, 20, 100, 150], 'area': 5000}]

        meta = []
        for anno in  annotations:
            if type(anno['segmentation']) == list:
                binary_mask = maskUtils.decode(
                    maskUtils.merge(maskUtils.frPyObjects(anno['segmentation'], h, w))
                )
            elif type(anno['segmentation']['counts']) == list:
                binary_mask = maskUtils.decode(
                    maskUtils.frPyObjects(anno['segmentation'], h, w)
                )
            elif type(anno['segmentation']) == dict:
                binary_mask = maskUtils.decode(anno['segmentation'])
            else:
                binary_mask = np.zeros((h, w), dtype=np.uint8)
            
            score = anno['score'] if 'score' in anno else 1.0
            area = anno['area'] if 'area' in anno else int(binary_mask.sum())
            bbox = anno['bbox'] if 'bbox' in anno else [0, 0, 0, 0]
            iscrowd = anno['iscrowd'] if 'iscrowd' in anno else False
            
            meta.append(
                {
                    'image_id': anno['image_id'], 
                    'category_id': anno['category_id'], 
                    'segmentation': binary_mask,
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
