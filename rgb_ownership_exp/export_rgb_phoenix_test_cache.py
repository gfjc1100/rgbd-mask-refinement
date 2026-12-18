"""Export original-size RGB masks on one frozen split (test by default)."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


RGB_WEIGHT = 'run-new/scene104_aug_e50_v1/rgb_lr001_m08_mix01_wd001_seed0/weights/best.pt'
RGB_SHA256 = '3fa954d13b500a7b11441e64595f27f0a120f6adaf8fcc113fd21f5c80f371ba'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--helpers', type=Path)
    parser.add_argument('--limit', type=int, default=0, help='Smoke only; 0 uses the entire split')
    args = parser.parse_args()
    if args.limit < 0 or args.threads < 1 or args.out.exists():
        parser.error('Invalid limit/threads or output already exists')
    root, out = args.root.resolve(), args.out.resolve()
    data = root / 'datasets-new'
    weight = root / RGB_WEIGHT
    if sha(weight) != RGB_SHA256:
        raise ValueError('RGB checkpoint differs from the existing seed-0 epoch-26 best.pt')
    helpers = args.helpers or root / 'external/phoenix_a_iter2_test'
    if not (helpers / 'refine_common_source.py').is_file():
        raise FileNotFoundError('Use --helpers to locate the existing Phoenix evaluator folder')
    sys.path[:0] = [str(root), str(helpers.resolve())]
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(out / '.yolo'))

    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import nms, ops
    from refine_common_source import imread, match, polygons

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; RGB-only export also supports --device cpu')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = YOLO(str(weight)).model.to(args.device).eval()
    first_layer = next(layer for layer in model.modules() if isinstance(layer, torch.nn.Conv2d))
    if first_layer.in_channels != 3:
        raise ValueError('Expected a three-channel RGB model')
    cache_root = root / ('run-modify/instance_diagnostics_seed0_v3/test_cache' if args.split == 'test'
                         else 'run-modify/instance_ownership_seed0_v1/cache')
    reference_list = cache_root / f'{args.split}_frames.json'
    reference = json.loads(reference_list.read_text(encoding='utf-8-sig'))
    paths = [str(Path(frame['image']).as_posix()) for frame in reference]
    disk_paths = {p.relative_to(data).as_posix() for p in (data / args.split).glob('*/rgb/*.png')}
    expected = 4200 if args.split == 'train' else 500
    if len(paths) != expected or len(set(paths)) != expected or set(paths) != disk_paths:
        raise ValueError(f'The RGB files do not match the frozen {args.split} split')
    if args.limit:
        # Prefer a frame with a target, so smoke checks exercise both NMS and masks.
        index = next(i for i, f in enumerate(reference) if f['gt_count'])
        paths = ([paths[index]] + paths[:index] + paths[index+1:])[:args.limit]
    shapes = {f['image']: tuple(f['shape']) for f in reference}
    protocol = dict(split=args.split, rgb_checkpoint=str(weight), rgb_checkpoint_sha256=RGB_SHA256,
                    selected_epoch=26, channels=3, input_side=640, conf=.25, nms_iou=.70,
                    box_pair_iou=.50, max_det=300, mask_decode='process_mask then nearest to original resolution',
                    source_frames_sha256=sha(reference_list), smoke=bool(args.limit),
                    device=args.device, torch_version=str(torch.__version__),
                    script_sha256=sha(Path(__file__)))
    cache = out / 'frames'
    cache.mkdir()
    rows = []
    for number, rel in enumerate(paths, 1):
        image_path = data / rel
        label_path = image_path.parent.parent / 'label-txt' / (image_path.stem + '.txt')
        bgr = imread(image_path, cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        if (h, w) != shapes[rel]:
            raise ValueError(f'Original image shape changed: {image_path}')
        scale = 640 / max(h, w)
        nh, nw = min(math.ceil(h*scale), 640), min(math.ceil(w*scale), 640)
        padded = (math.ceil(nh/32+.5)*32, math.ceil(nw/32+.5)*32)
        transform = LetterBox(new_shape=padded, scaleup=False)
        source = {'img': cv2.resize(bgr, (nw, nh))}
        params = transform.get_params(source)
        padded_rgb = transform.apply_image(source, params)['img']
        x = torch.from_numpy(np.ascontiguousarray(padded_rgb[..., ::-1].transpose(2, 0, 1)))
        x = x[None].to(device=args.device, dtype=torch.float32).div_(255)
        with torch.inference_mode():
            logits, proto = model(x)[0]
            detected = nms.non_max_suppression(logits, .25, .7, nc=1, max_det=300, max_time_img=10)[0]
            decoded = ops.process_mask(proto[0], detected[:, 6:], detected[:, :4], x.shape[-2:],
                                       upsample=True).cpu().numpy()
        top, left = params['top'], params['left']
        masks = np.stack([cv2.resize(m[top:top+nh, left:left+nw], (w, h), interpolation=cv2.INTER_NEAREST)
                          for m in decoded]) if len(detected) else np.empty((0, h, w), dtype=np.uint8)
        boxes = detected[:, :4].detach().cpu().numpy().copy()
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]]-left)*w/nw, 0, w)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]]-top)*h/nh, 0, h)
        gt, gt_boxes = polygons(label_path, (h, w))
        key = f'{image_path.parent.parent.name}_{image_path.stem}'
        file = cache / f'{key}.npz'
        np.savez_compressed(file, coarse=np.packbits(masks, axis=-1), gt=np.packbits(gt, axis=-1))
        rows.append(dict(key=key, image=rel, shape=[h, w], gt_count=len(gt),
                         gt_polygon_sha256=sha(label_path), rgb_sha256=sha(image_path),
                         pairs=match(gt_boxes, boxes), boxes=boxes.tolist(), scores=detected[:, 4].cpu().tolist(),
                         cache_sha256=sha(file)))
        if number == 1 or number % 25 == 0 or number == len(paths):
            print(f'RGB cache: {number}/{len(paths)}', flush=True)
    index = out / f'{args.split}_frames.json'
    write_json(index, rows)
    write_json(out / 'protocol.json', {**protocol, 'frames': len(rows),
                                       'gt': sum(r['gt_count'] for r in rows),
                                       'predictions': sum(len(r['scores']) for r in rows),
                                       'cache_index_sha256': sha(index)})
    print(f'COMPLETE: {out}', flush=True)


if __name__ == '__main__':
    main()
