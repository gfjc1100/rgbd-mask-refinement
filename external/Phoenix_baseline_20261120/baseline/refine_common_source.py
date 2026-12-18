"""Shared, instance-relative supervision. Original dataset files are read-only."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def imread(path, flag=cv2.IMREAD_UNCHANGED):
    a = cv2.imdecode(np.fromfile(path, np.uint8), flag)
    if a is None:
        raise ValueError(f'Cannot read {path}')
    return a


def polygons(path, shape):
    h, w = shape
    masks, boxes = [], []
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        v = np.asarray(line.split(), float)
        if v[0] != 0 or len(v) < 7 or (len(v)-1) % 2:
            raise ValueError(f'Invalid single-class polygon: {path}')
        p = v[1:].reshape(-1, 2) * [w, h]
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [np.rint(p).astype(np.int32)], 1)
        masks.append(m)
        boxes.append([*p.min(0), *p.max(0)])
    return (np.asarray(masks, np.uint8).reshape(-1, h, w),
            np.asarray(boxes, float).reshape(-1, 4))


def match(gtboxes, boxes):
    lo = np.maximum(gtboxes[:, None, :2], boxes[None, :, :2])
    hi = np.minimum(gtboxes[:, None, 2:], boxes[None, :, 2:])
    inter = np.maximum(hi-lo, 0).prod(-1)
    area = lambda b: np.maximum(b[:, 2:]-b[:, :2], 0).prod(-1)
    iou = inter / np.maximum(area(gtboxes)[:, None]+area(boxes)[None, :]-inter, 1e-9)
    rr, cc = linear_sum_assignment(-((iou >= .5)*(min(iou.shape)+1)+iou))
    return {int(g): int(p) for g, p in zip(rr, cc) if iou[g, p] >= .5}


def target_id(src, g):
    ids, n = np.unique(src[g.astype(bool)], return_counts=True)
    good = (ids > 0) & (ids != 255)
    return int(ids[good][n[good].argmax()]) if good.any() else None


def labels3(src, masks, index):
    """0 target, 1 other object, 2 background, 255 ambiguous/conflicting.

    Same-source-ID pixels outside the selected polygon are ignored: object ID
    is NOT asserted to be a unique instance ID. All polygon/source conflicts
    and overlapping instance polygons are ignored for BOTH experiments.
    """
    g = masks[index].astype(bool)
    sid = target_id(src, g)
    y = np.full(src.shape, 255, np.uint8)
    if sid is None:
        return y, dict(source_id=None, agreement=0., eligible=False)
    agree = float((g & (src == sid)).sum()/max(1, g.sum()))
    if agree < .8:
        return y, dict(source_id=sid, agreement=agree, eligible=False)
    overlap = masks.sum(0) > 1
    y[(src == 0) & ~masks.any(0)] = 2
    y[(src > 0) & (src != sid) & ~g] = 1
    y[g & (src == sid)] = 0
    # Ignore conflicts of ANY annotated instance, not just the current one.
    for m in masks:
        mid = target_id(src, m)
        if mid is not None:
            y[m.astype(bool) & (src != mid)] = 255
    y[overlap] = 255
    y[(src < 0) | (src == 255)] = 255
    return y, dict(source_id=sid, agreement=agree, eligible=True)


def binary_labels(y):
    return np.where(y == 255, 255, np.where(y == 0, 0, 1)).astype(np.uint8)


def roi_box(box, shape, margin=.2):
    h, w = shape
    x0, y0, x1, y1 = box
    dx, dy = max(1., x1-x0)*margin, max(1., y1-y0)*margin
    a, b = max(0, int(np.floor(x0-dx))), max(0, int(np.floor(y0-dy)))
    c, d = min(w, int(np.ceil(x1+dx))), min(h, int(np.ceil(y1+dy)))
    if c <= a or d <= b:
        raise ValueError(f'Degenerate predicted box: {box}')
    return [a, b, c, d]


def crop(a, roi):
    x0, y0, x1, y1 = roi
    return a[y0:y1, x0:x1]


def inputs(rgb, depth, prob, roi, size):
    """Native RGB crop before resizing; relative depth uses prediction only."""
    d = crop(depth, roi).copy()
    p = crop(prob, roi)
    valid = (d > 0) & np.isfinite(d)
    reference = valid & (p > .5)
    center = np.median(d[reference]) if reference.any() else (np.median(d[valid]) if valid.any() else 0.)
    d = np.where(valid, np.clip((d-center)/.1, -1, 1), 0)
    resize = lambda a, mode: cv2.resize(a, (size, size), interpolation=mode)
    r = resize(crop(rgb, roi), cv2.INTER_LINEAR).astype(np.float32)/255
    return np.concatenate((r, resize(p, cv2.INTER_LINEAR)[..., None],
                           resize(d, cv2.INTER_NEAREST)[..., None],
                           resize(valid.astype(np.float32), cv2.INTER_NEAREST)[..., None]), -1).transpose(2, 0, 1).astype(np.float32)


def native_prediction(probabilities, roi, shape, mode='argmax'):
    x0, y0, x1, y1 = roi
    p = np.stack([cv2.resize(x, (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
                  for x in probabilities])
    cls = p.argmax(0).astype(np.uint8)
    local = cls == 0 if mode == 'argmax' else p[0] > .5
    mask = np.zeros(shape, bool)
    mask[y0:y1, x0:x1] = local
    return mask, cls
