"""Same audited RGB-D geometry/MixUp as basic fusion; isolate label caches."""
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from ultralytics.data import augment, build
from ultralytics.data.dataset import RGBDDataset
from ultralytics.data.utils import get_hash


class StrictRGBDFormat(augment.RGBDFormat):
    def apply_depth(self, labels, params=None):
        depth = labels.get("depth")
        if depth is None or depth.shape != tuple(labels["img"].shape[-2:]):
            raise ValueError("RGB/depth shape mismatch after geometry; refusing silent resize")
        return super().apply_depth(labels, params)


class SceneRGBDDataset(RGBDDataset):
    format_class = StrictRGBDFormat

    def _load_or_scan_cache(self, cache_path, cache_hash):
        # Stock loaders cache beside labels; keep new writes in run-modify.
        folder = Path(self.data['_er_cache_dir'])
        folder.mkdir(parents=True, exist_ok=True)
        return super()._load_or_scan_cache(folder / (cache_hash + '.cache'), cache_hash)
    def get_label_files(self):
        if self.data.get("graspnet_layout") != "scene_rgb_label_txt_v1":
            raise ValueError("Expected scene/rgb + scene/depth + scene/label-txt")
        self.label_files, self.depth_files, self.meta_files = [], [], []
        self.depth_files_by_image, self.meta_files_by_image = {}, {}
        self.valid_mask_files, self.valid_mask_files_by_image = [], {}
        for filename in self.im_files:
            image = Path(filename)
            if image.parent.name != "rgb":
                raise ValueError(f"Unexpected RGB path: {image}")
            scene = image.parent.parent
            label = scene / "label-txt" / f"{image.stem}.txt"
            depth = scene / "depth" / f"{image.stem}.png"
            meta = scene / "meta" / f"{image.stem}.mat"
            for path in (label, depth, meta):
                if not path.is_file():
                    raise FileNotFoundError(path)
            self.label_files.append(str(label))
            self.depth_files.append(str(depth))
            self.meta_files.append(str(meta))
            self.depth_files_by_image[filename] = str(depth)
            self.meta_files_by_image[filename] = str(meta)
        return self.label_files

    def get_cache_hash(self):
        return get_hash(self.im_files + self.label_files + self.depth_files + self.meta_files
                        + ["scene104_raw_sensor_depth_v1", str(self.data["depth_scale"])])

    def _load_depth_and_mask(self, image_file):
        raw = cv2.imdecode(np.fromfile(self.depth_files_by_image[image_file], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 2 or raw.dtype != np.uint16:
            raise ValueError(f"Expected uint16 native sensor depth PNG: {image_file}")
        factor = float(loadmat(self.meta_files_by_image[image_file])["factor_depth"].item())
        if not np.isfinite(factor) or factor != float(self.data["depth_scale"]):
            raise ValueError(f"Unexpected factor_depth={factor}: {image_file}")
        valid = (raw > 0) & (raw != 65535)
        depth = raw.astype(np.float32) / factor
        depth[~valid] = 0
        return depth, valid

    def build_transforms(self, hyp):
        if hyp.copy_paste != 0 or hyp.cutmix != 0 or hyp.multi_scale != 0:
            raise ValueError("Frozen baseline requires copy_paste=cutmix=multi_scale=0")
        transforms = super().build_transforms(hyp)

        def visit(transform):
            if isinstance(transform, augment.Albumentations) and getattr(transform, "contains_spatial", False):
                raise ValueError("Custom spatial Albumentations are outside the frozen protocol")
            for child in getattr(transform, "transforms", []):
                visit(child)
        visit(transforms)
        return transforms


class PairedMixUp(augment.MixUp):
    def apply_depth(self, labels, params=None):
        first, second = labels.get("depth"), labels["mix_labels"][0].get("depth")
        if first is None or second is None or first.shape != second.shape:
            raise ValueError("MixUp requires both aligned depth maps, with identical shapes")
        # Same sample pair, same geometry, same beta coefficient as RGB.
        # Zero denotes invalid/padding; this is a synthetic augmented input,
        # not a new physical depth measurement or an auxiliary depth target.
        ratio = params["r"]
        labels["depth"] = (first * ratio + second * (1 - ratio)).astype(np.float32)
        return labels


def install():
    build.RGBDDataset = SceneRGBDDataset
    augment.MixUp = PairedMixUp
