"""Read the frozen RGB-D cache and implement the manuscript's scoring protocol."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as rle
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.ndimage import binary_erosion


HERE = Path(__file__).resolve().parent
TRAIN_CACHE = Path('run-modify/instance_ownership_seed0_v1/cache')
TEST_CACHE = Path('run-modify/instance_diagnostics_seed0_v3/test_cache')
TEST_HASH = '1bf6642a77b7f30f9af2999238248cc99d05662263bbb8f1e24689aca617c322'
FRONTEND_HASH = '13c0b02cfcd44e511d7b25b8f2cd8e4f8772540528428a3218a95128f673b2ae'
ARCHIVE_HASHES = {
    'coco_gt.json': 'caff5c75594858726f7aa439e62ef50d9e679973ca084eeae51c91e04bc3f2e7',
    'coco_0.json': 'b7f3be264871b94d53c846b5fde44c5f738d252bdca020ed61c7e1474d8f889c',
    'coco_outside_rescore.json': 'f6a43b2a7f2e0341833662114f153af7fedc75a89a246ec08dbc6837bdf8edf2',
}
COUNTS = {'train': (4200, 84), 'val': (500, 10), 'test': (500, 10)}
METRICS = ['Mask AP50-95 (%)', 'Boundary IoU (%)', 'FP (pixels)', 'FN (pixels)']
STRUCTURE = np.ones((3, 3), dtype=bool)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_csv(path, columns, rows):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def cache(root, split):
    return root / (TEST_CACHE if split == 'test' else TRAIN_CACHE)


def manifest(root, split):
    return cache(root, split) / f'{split}_frames.json'


def pairs(frame):
    return {int(gi): int(pi) for gi, pi in frame['pairs'].items()}


def load_split(root, split):
    path = manifest(root, split)
    protocol = read(path.with_name('protocol.json'))
    if protocol['baseline_sha256'] != FRONTEND_HASH or protocol.get('smoke'):
        raise ValueError(f'Unexpected frozen frontend identity: {path}')
    if split == 'test' and sha(path) != TEST_HASH:
        raise ValueError(f'Test manifest differs from the manuscript: {path}')
    frames = read(path)
    scenes = set()
    for frame in frames:
        image = Path(frame['image'])
        match = pairs(frame)
        if image.parts[0] != split or len(frame['boxes']) != len(frame['scores']):
            raise ValueError(f'Wrong split or detection count: {frame["key"]}')
        if (len(set(match.values())) != len(match) or
            any(not (0 <= g < frame['gt_count'] and 0 <= p < len(frame['scores'])) for g, p in match.items())):
            raise ValueError(f'Invalid cached pairing: {frame["key"]}')
        scenes.add(image.parts[1])
    if (len(frames), len(scenes)) != COUNTS[split] or len({f['key'] for f in frames}) != len(frames):
        raise ValueError(f'Unexpected number of frames or scenes: {path}')
    return frames, scenes


def image_path(root, frame):
    return root / 'datasets-new' / frame['image']


def decode_mask(segmentation):
    return rle.decode(segmentation).astype(bool)


def encode_mask(mask):
    encoded = rle.encode(np.asfortranarray(mask, dtype=np.uint8))
    encoded['counts'] = encoded['counts'].decode('ascii')
    return encoded


def coarse_masks(root, split, frame):
    height, width = frame['shape']
    source = cache(root, split) / split / f'{frame["key"]}_baseline.npz'
    with np.load(source, allow_pickle=False) as stored:
        masks = np.unpackbits(stored['masks'], axis=-1, count=width).astype(bool)
    if masks.shape != (len(frame['scores']), height, width):
        raise ValueError(f'Original mask dimensions differ from the cache: {source}')
    return masks


def polygons(path, shape):
    # Same YOLO polygon rasterization as the existing Phoenix evaluator.
    import cv2

    masks = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        values = np.asarray(line.split(), dtype=float)
        if values[0] != 0 or len(values) < 7 or (len(values) - 1) % 2:
            raise ValueError(f'Invalid single-class polygon: {path}')
        mask = np.zeros(shape, dtype=np.uint8)
        points = np.rint(values[1:].reshape(-1, 2) * list(reversed(shape))).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
        masks.append(mask.astype(bool))
    return masks


def target_masks(root, frame):
    image = image_path(root, frame)
    labels = image.parent.parent / 'label-txt' / f'{image.stem}.txt'
    masks = polygons(labels, tuple(frame['shape']))
    if len(masks) != frame['gt_count'] or any(not mask.any() for mask in masks):
        raise ValueError(f'GT differs from the frame manifest: {labels}')
    return masks


def boundary(mask):
    width = max(1, round(0.02 * np.hypot(*mask.shape)))
    return mask & ~binary_erosion(mask, structure=STRUCTURE, iterations=width, border_value=0)


def boundary_iou(gt, pred):
    if not pred.any():
        return 0.0
    gt_band, pred_band = boundary(gt), boundary(pred)
    return float((gt_band & pred_band).sum() / max(1, (gt_band | pred_band).sum()))


def read_archive(name):
    path = HERE / 'reference' / name
    if sha(path) != ARCHIVE_HASHES[name]:
        raise ValueError(f'Manuscript reference bytes changed: {path}')
    return read(path)


def frame_index(frames, dataset):
    index = {x['file_name']: x for x in dataset['images']}
    if len(index) != len(frames):
        raise ValueError('GT image count differs from frozen frames')
    for frame in frames:
        image = index[frame['image']]
        if tuple(frame['shape']) != (image['height'], image['width']):
            raise ValueError(f'GT frame dimensions differ: {frame["key"]}')
    return index


def prediction_groups(frames, index, records):
    grouped = defaultdict(list)
    expected = [(index[f['image']]['id'], float(score)) for f in frames for score in f['scores']]
    actual = [(p['image_id'], p['score']) for p in records]
    if actual != expected or any(p['category_id'] != 1 for p in records):
        raise ValueError('Prediction IDs, order, classes or confidence scores changed')
    for record in records:
        grouped[record['image_id']].append(record)
    return grouped


def measure(frames, dataset, records):
    index = frame_index(frames, dataset)
    predictions = prediction_groups(frames, index, records)
    annotations = defaultdict(list)
    for target in dataset['annotations']:
        annotations[target['image_id']].append(target)

    gt_api = COCO()
    gt_api.dataset = dataset
    gt_api.createIndex()
    clean = [{k: p[k] for k in ('image_id', 'category_id', 'score', 'segmentation')} for p in records]
    evaluation = COCOeval(gt_api, gt_api.loadRes(clean), 'segm')
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()

    rows = []
    for frame in frames:
        image_id = index[frame['image']]['id']
        matches = pairs(frame)
        targets = annotations[image_id]
        if len(targets) != frame['gt_count']:
            raise ValueError(f'GT instance count changed: {frame["key"]}')
        for gi, item in enumerate(targets):
            gt = decode_mask(item['segmentation'])
            pi = matches.get(gi)
            pred = np.zeros_like(gt) if pi is None else decode_mask(predictions[image_id][pi]['segmentation'])
            rows.append(dict(frame=frame['key'], gt_index=gi, pred_index=pi,
                             boundary_iou=boundary_iou(gt, pred), fp=int((pred & ~gt).sum()),
                             fn=int((gt & ~pred).sum())))
    summary = dict(AP=float(evaluation.stats[0]), boundary_iou=float(np.mean([r['boundary_iou'] for r in rows])),
                   fp=sum(r['fp'] for r in rows), fn=sum(r['fn'] for r in rows))
    return summary, rows


def paper_row(method, result):
    return dict(zip(['method', *METRICS],
                    [method, f'{100 * result["AP"]:.4f}', f'{100 * result["boundary_iou"]:.4f}',
                     result['fp'], result['fn']]))
