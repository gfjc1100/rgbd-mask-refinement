"""Train and evaluate a local, add-only recovery head on frozen B+ predictions."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from pycocotools import mask as rle
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.ndimage import binary_erosion, binary_opening, distance_transform_edt, uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


CACHE = Path('run-modify/instance_ownership_seed0_v1/cache')
TEST_CACHE = Path('run-modify/instance_diagnostics_seed0_v3/test_cache')
RGB_TRAIN = Path('run-phoenix-test/RGB_ownership/train_cache')
RUNS = Path('run-phoenix-test')
VAL_REF = RUNS / 'Bplus_original_cmrl_pair_v2/val'
TEST_REF = RUNS / 'A_ownership_v2_hardneg/eval/test'
RADIUS = 4
STRUCTURE = np.ones((3, 3), bool)
FP_BUDGETS = (5000, 12500, 25000, 50000)
METHODS = ('inside_rgb', 'inside_outside_rgb', 'inside_outside_rgbd')
OUTSIDE_METHODS = ('outside_rgb', 'outside_rgbd')
METRICS = ('AP', 'AP75', 'AP90', 'AP95', 'iou', 'boundary_iou', 'precision', 'recall', 'detail_recall')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def grouped(records):
    result = defaultdict(list)
    for row in records:
        result[row['image_id']].append(row)
    return result


def open_image(path):
    with Image.open(path) as image:
        return np.asarray(image)


def unpack(path, key, width):
    with np.load(path) as data:
        return np.unpackbits(data[key], axis=-1, count=width).astype(bool)


def encode(mask):
    out = rle.encode(np.asfortranarray(mask, dtype=np.uint8))
    out['counts'] = out['counts'].decode('ascii')
    return out


def local_crop(anchor, box):
    yy, xx = np.nonzero(anchor)
    if not len(yy):
        return None
    h, w = anchor.shape
    x0, y0, x1, y1 = box
    dx, dy = .1 * max(1., x1 - x0), .1 * max(1., y1 - y0)
    crop = (slice(max(0, yy.min()-10), min(h, yy.max()+11)),
            slice(max(0, xx.min()-10), min(w, xx.max()+11)))
    bounds = (max(0, int(np.floor(y0-dy))), min(h, int(np.ceil(y1+dy))),
              max(0, int(np.floor(x0-dx))), min(w, int(np.ceil(x1+dx))))
    return crop, bounds


def local_features(anchor, base, coarse, rgb, depth, box):
    region = local_crop(anchor, box)
    if region is None:
        return None
    crop, (top, bottom, left, right) = region
    local = anchor[crop]
    dist, indices = distance_transform_edt(~local, return_indices=True)
    y, x = np.where(~base[crop] & (dist <= RADIUS))
    yi, xi = y + crop[0].start, x + crop[1].start
    keep = (top <= yi) & (yi < bottom) & (left <= xi) & (xi < right)
    y, x, yi, xi = y[keep], x[keep], yi[keep], xi[keep]
    if not len(y):
        return None
    its_y, its_x = indices[:, y, x]
    inner = binary_erosion(local, structure=STRUCTURE, iterations=2)
    if inner.any():
        deep_y, deep_x = distance_transform_edt(~inner, return_distances=False, return_indices=True)[:, y, x]
    else:
        deep_y, deep_x = its_y, its_x
    image = rgb[crop]
    z = depth[crop]
    candidate_rgb = image[y, x].astype(np.float32) / 255
    near_rgb = image[its_y, its_x].astype(np.float32) / 255
    deep_rgb = image[deep_y, deep_x].astype(np.float32) / 255
    dr = candidate_rgb - near_rgb
    dr_deep = candidate_rgb - deep_rgb
    inside = coarse[yi, xi]
    n = len(y)
    fields = [dist[y, x], inside, np.hypot(deep_y-y, deep_x-x)]
    for mask in (local, coarse[crop]):
        for radius in (1, 3, 6):
            padded = np.pad(mask, radius)
            yy, xx = y + radius, x + radius
            occupancy = np.zeros(n, np.float32)
            for oy in (-radius, 0, radius):
                for ox in (-radius, 0, radius):
                    occupancy += padded[yy+oy, xx+ox]
            fields.append(occupancy / 9)
    fields.extend([*candidate_rgb.T, *near_rgb.T, *deep_rgb.T,
                   *np.abs(dr).T, *np.abs(dr_deep).T, np.linalg.norm(near_rgb-deep_rgb, axis=1)])
    z0, z1, z2 = (z[a, b].astype(np.float32) for a, b in ((y, x), (its_y, its_x), (deep_y, deep_x)))
    depth_fields = [z0 > 0, z1 > 0, z2 > 0]
    for a, b in ((z0, z1), (z0, z2), (z1, z2)):
        difference = np.full(n, np.nan, np.float32)
        np.divide(a-b, np.maximum(b, 1), out=difference, where=(a > 0) & (b > 0))
        depth_fields.extend((difference, np.abs(difference)))
    rgb_features = np.column_stack(fields).astype(np.float32)
    depth_features = np.column_stack(depth_fields).astype(np.float32)
    return yi, xi, inside, rgb_features, depth_features


def semantic_labels(source, targets, gi, trusted_id=None):
    target = targets[gi]
    label = np.full(target.shape, 255, np.uint8)
    if trusted_id is None:
        counts = np.bincount(source[target].astype(int), minlength=256)
        counts[0] = counts[255] = 0
        trusted_id = int(counts.argmax())
        if counts[trusted_id] < .8 * target.sum():
            return label
    label[(source == 0) & ~targets.any(axis=0)] = 2
    label[(source > 0) & (source != trusted_id) & ~target] = 1
    label[target & (source == trusted_id)] = 0
    for other in targets:
        counts = np.bincount(source[other].astype(int), minlength=256)
        counts[0] = counts[255] = 0
        if counts.max():
            label[other & (source != counts.argmax())] = 255
    label[(targets.sum(axis=0) > 1) | (source == 255)] = 255
    return label


def load_pixels(root, frame):
    image = root / 'datasets-new' / frame['image']
    rgb = open_image(image)
    depth = open_image(image.parent.parent / 'depth' / image.name)
    if rgb.shape[:2] != tuple(frame['shape']) or depth.shape != rgb.shape[:2]:
        raise ValueError(f'Image/depth geometry mismatch: {image}')
    return image, rgb, depth


def training_frame(root, frame, seed):
    cached_gt = root / RGB_TRAIN / 'frames' / f"{frame['key']}.npz"
    targets = unpack(cached_gt, 'gt', frame['shape'][1])
    if targets.shape[0] != frame['gt_count']:
        raise ValueError(f"Training GT count mismatch: {frame['key']}")
    image, rgb, depth = load_pixels(root, frame)
    source = open_image(image.parent.parent / 'label' / image.name)
    coarse = unpack(root / CACHE / 'train' / f"{frame['key']}_baseline.npz", 'masks', frame['shape'][1])
    rng = np.random.default_rng(seed)
    outputs = []
    for sample in frame['samples']:
        if not sample['eligible']:
            continue
        pi, gi = sample['pred'], sample['gt']
        original = coarse[pi]
        labels = semantic_labels(source, targets, gi, sample['source_id'])
        # Train without the held-out A/B+ outputs. Simulate local inward contour errors on measured coarse masks.
        radius = rng.choice((0, 0, 1, 2, 3))
        anchor = binary_erosion(original, structure=STRUCTURE, iterations=int(radius)) if radius else original
        pack = local_features(anchor, anchor, original, rgb, depth, frame['boxes'][pi])
        if pack is None:
            continue
        y, x, inside, features, geometry = pack
        yy = labels[y, x]
        chosen = []
        for source_kind in (False, True):
            for kind in (0, 1, 2):
                ix = np.flatnonzero((inside == source_kind) & (yy == kind))
                if len(ix):
                    chosen.extend(rng.choice(ix, size=min(64, len(ix)), replace=False))
        outputs.append((features[chosen], geometry[chosen], yy[chosen]))
    return outputs


def fit(args):
    root, out = args.root, args.out
    index = root / CACHE / 'train_frames.json'
    frames = [f for f in read(index) if any(s['eligible'] for s in f.get('samples', ()))]
    if any(not f['image'].startswith('train/') for f in frames):
        raise ValueError('Training must use only the train split')
    rgb_index = {f['key']: f for f in read(root / RGB_TRAIN / 'train_frames.json')}
    if any(any(rgb_index[f['key']][key] != f[key] for key in ('image', 'shape', 'gt_count')) for f in frames):
        raise ValueError('Packed training GT and RGB-D index are not aligned')
    def has_inputs(frame):
        image = root / 'datasets-new' / frame['image']
        key = frame['key']
        paths = (image, image.parent.parent / 'label' / image.name, image.parent.parent / 'depth' / image.name,
                 root / CACHE / 'train' / f'{key}_baseline.npz', root / RGB_TRAIN / 'frames' / f'{key}.npz')
        return all(p.is_file() and p.stat().st_size > 0 for p in paths)
    eligible_frames = len(frames)
    frames = [f for f in frames if has_inputs(f)]
    missing_frames = eligible_frames - len(frames)
    if missing_frames:
        print(f'Skipping {missing_frames} eligible train frames with missing or zero-byte inputs', flush=True)
    rng = np.random.default_rng(args.seed)
    ids = sorted(rng.choice(len(frames), size=min(args.train_frames, len(frames)), replace=False))
    with ThreadPoolExecutor(args.workers) as pool:
        blocks = []
        data = pool.map(lambda i: training_frame(root, frames[i], args.seed + i), ids)
        for n, block in enumerate(data, 1):
            blocks.extend(block)
            if n % 200 == 0:
                print(f'Train features {n}/{len(ids)}', flush=True)
    x, d, y = (np.concatenate(v) for v in zip(*blocks))
    models = {}
    for name, features in (('rgb', x), ('rgbd', np.column_stack((x, d)))):
        counts = np.bincount(y, minlength=3)
        model = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=23,
                                               learning_rate=.10, l2_regularization=2, random_state=args.seed)
        with threadpool_limits(limits=args.workers):
            model.fit(features, y, sample_weight=(len(y) / (3 * counts))[y])
        models[name] = model
        print(f'Trained {name} on {len(y):,} pixels from {len(ids)} train frames', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, out / 'local_heads.joblib')
    write(out / 'training.json', dict(seed=args.seed, train_frames=len(ids), rows=len(y), class_counts=counts.tolist(),
                                     index_sha256=fingerprint(index), skipped_missing_train_frames=missing_frames,
                                     train_frame_keys=[frames[i]['key'] for i in ids],
                                     anchor='RGB-D coarse mask with random 0–3 iterations of 3x3 erosion'))


def scores(models, features, geometry):
    result = {}
    for name, model in models.items():
        xx = features if name == 'rgb' else np.column_stack((features, geometry))
        p = model.predict_proba(xx)
        result[name] = p[:, 0] - np.maximum(p[:, 1], p[:, 2])
    return result


def boundary(mask, radius):
    return mask & ~binary_erosion(mask, structure=STRUCTURE, iterations=radius)


def metric_row(gt, g_band, detail, mask, radius):
    tp = int((gt & mask).sum())
    area = int(mask.sum())
    true_area = int(gt.sum())
    pb = boundary(mask, radius)
    return (tp / (true_area+area-tp), float((g_band & pb).sum()/max(1, (g_band | pb).sum())),
            tp / area if area else 0., tp / true_area,
            float((detail & mask).sum()/detail.sum()) if detail.any() else np.nan, area-tp, true_area-tp)


def coco_metrics(gt, records):
    with redirect_stdout(io.StringIO()):
        dataset = COCO()
        dataset.dataset = gt
        dataset.createIndex()
        ev = COCOeval(dataset, dataset.loadRes([dict(r) for r in records]), 'segm')
        ev.evaluate()
        ev.accumulate()
    p = ev.eval['precision'][:, :, 0, 0, -1]
    return {k: float(x[x >= 0].mean()) for k, x in
            (('AP', p), ('AP75', p[5]), ('AP90', p[8]), ('AP95', p[9]))}


def load_eval(root, split):
    is_val = split == 'val'
    cache = root / (CACHE if is_val else TEST_CACHE)
    ref = root / (VAL_REF if is_val else TEST_REF)
    a_ref = root / ('run-phoenix/A_iter2_val_v1' if is_val else RUNS / 'A_iter2_test_v1')
    frame_path = cache / f'{split}_frames.json'
    protocol = read(ref / 'protocol.json')
    if protocol['cache_frames_sha256'] != fingerprint(frame_path):
        raise ValueError('Saved B+ and evaluator frame lists differ')
    det_path = ref / ('coco_Bplus.json' if is_val else 'coco_B.json')
    return (read(frame_path), read(ref / 'coco_gt.json'), grouped(read(det_path)),
            grouped(read(a_ref / 'coco_after.json')))


def candidate_frame(root, split, frame, annotations, ref, aa, models, score_candidates=scores):
    shape = tuple(frame['shape'])
    gt = np.asarray([rle.decode(a['segmentation']) for a in annotations], dtype=bool).reshape(-1, *shape)
    pairs = {int(pi): int(gi) for gi, pi in frame['pairs'].items()}
    cache = root / (CACHE if split == 'val' else TEST_CACHE)
    coarse = unpack(cache / split / f"{frame['key']}_baseline.npz", 'masks', shape[1])
    if (len(gt) != frame['gt_count'] or len(coarse) != len(ref) or len(ref) != len(aa)
            or len(ref) != len(frame['scores']) or len(pairs) != len(frame['pairs'])):
        raise ValueError(f"Prediction/GT alignment failed: {frame['key']}")
    if not len(ref):
        return [], pairs
    image, rgb, depth = load_pixels(root, frame)
    source = open_image(image.parent.parent / 'label' / image.name) if pairs else None
    records = []
    for i, (detection, a_record, original, box, confidence) in enumerate(zip(ref, aa, coarse, frame['boxes'], frame['scores'])):
        if detection['score'] != confidence or a_record['score'] != confidence:
            raise ValueError(f"Detection order differs: {frame['key']}, {i}")
        anchor = rle.decode(a_record['segmentation']).astype(bool)
        base = rle.decode(detection['segmentation']).astype(bool)
        if np.any(anchor & ~base):
            raise ValueError(f"B+ does not preserve A: {frame['key']}, {i}")
        pack = local_features(anchor, base, original, rgb, depth, box)
        if pack is None:
            records.append(None)
            continue
        y, x, inside, features, geometry = pack
        gi = pairs.get(i)
        if gi is None:
            kind = np.full(len(y), 4, np.uint8)
        else:
            label = semantic_labels(source, gt, gi)[y, x]
            kind = np.where(gt[gi, y, x], 0, np.where(label == 1, 1, np.where(label == 2, 2, 3))).astype(np.uint8)
        records.append((y.astype(np.int16), x.astype(np.int16), inside, kind,
                        score_candidates(models, features, geometry)))
    return records, pairs


def cache_scores(args, split, frames, gt, ref, a_ref):
    if args.outside_only_from is not None:
        return joblib.load(args.outside_only_from / f'{split}_scores.joblib')
    if args.consensus_from is not None:
        original = joblib.load(args.consensus_from / f'{split}_scores.joblib')
        return [([neighbor_consensus(entry) for entry in predictions], pairs) for predictions, pairs in original]
    path = args.out / f'{split}_scores.joblib'
    if path.exists():
        return joblib.load(path)
    models = joblib.load(args.out / 'local_heads.joblib')
    annotations = grouped(gt['annotations'])
    def one(item):
        i, frame = item
        return candidate_frame(args.root, split, frame, annotations[i], ref[i], a_ref[i], models)
    with threadpool_limits(limits=1), ThreadPoolExecutor(args.workers) as pool:
        rows = []
        for i, item in enumerate(pool.map(one, enumerate(frames, 1)), 1):
            rows.append(item)
            if i % 100 == 0:
                print(f'{split} features {i}/{len(frames)}', flush=True)
    joblib.dump(rows, path)
    return rows


def neighbor_consensus(entry):
    """Average within each candidate source, preserving evidence at the pixel itself."""
    if entry is None:
        return None
    y, x, inside, kind, predictions = entry
    yy, xx = y-y.min(), x-x.min()
    shape = (int(yy.max())+1, int(xx.max())+1)
    adjusted = {name: p.copy() for name, p in predictions.items()}
    for source in (inside, ~inside):
        sy, sx = yy[source], xx[source]
        support = np.zeros(shape, np.float32)
        support[sy, sx] = 1.
        density = uniform_filter(support, size=3, mode='constant')[sy, sx]
        for name, p in predictions.items():
            local = np.zeros(shape, np.float32)
            local[sy, sx] = p[source]
            surrounding = uniform_filter(local, size=3, mode='constant')[sy, sx] / density
            adjusted[name][source] = np.clip((p[source]+surrounding)/2, -1, 1)
    return y, x, inside, kind, adjusted


def verify_baseline(root, split, observed):
    reference = root / (VAL_REF if split == 'val' else TEST_REF)
    summary = read(reference / 'summary.json')['comparison']
    name = 'Bplus' if split == 'val' else 'B'
    expected = next(row for row in summary if row['method'] == name)
    for metric, source in (('AP', 'AP'), ('iou', 'iou'), ('boundary_iou', 'boundary_iou'),
                           ('precision', 'precision'), ('detail_recall', 'detail_proxy_recall')):
        if not np.isclose(observed[metric], expected[source], rtol=0, atol=1e-10):
            raise ValueError(f'Frozen B+ did not reproduce the recorded {metric}: {observed[metric]}')


def paired_scene_intervals(rows, names):
    scenes = sorted({r['scene'] for r in rows})
    draws = np.random.default_rng(20261128).integers(0, len(scenes), size=(2000, len(scenes)))
    bins = np.searchsorted(scenes, [r['scene'] for r in rows])
    result = {}
    for method in names:
        result[method] = {}
        for k in ('iou', 'boundary_iou', 'precision', 'recall', 'detail_recall'):
            deltas = np.array([r[f'{method}_{k}']-r[f'Bplus_{k}'] for r in rows])
            valid = np.isfinite(deltas)
            sums = np.bincount(bins[valid], deltas[valid], minlength=len(scenes))
            counts = np.bincount(bins[valid], minlength=len(scenes))
            sizes = counts[draws].sum(axis=1)
            values = sums[draws].sum(axis=1)[sizes > 0] / sizes[sizes > 0]
            result[method][k] = dict(delta_pp=100*float(deltas[valid].mean()),
                                     ci95_pp=(100*np.quantile(values, [.025, .975])).tolist())
    return dict(scenes=len(scenes), draws=len(draws), metrics=result)


def choose_policies(cache, methods=METHODS):
    edges = np.linspace(-1, 1, 401)
    tables = {}
    for model in ('rgb', 'rgbd'):
        tally = np.zeros((2, 2, len(edges)), dtype=np.int64)
        for predictions, _ in cache:
            for entry in predictions:
                if entry is None:
                    continue
                _, _, inside, kind, pred = entry
                bins = np.minimum(len(edges)-2, np.searchsorted(edges, pred[model], side='right')-1)
                for axis, source in enumerate((inside, ~inside)):
                    for t, cls in enumerate((kind == 0, kind != 0)):
                        tally[axis, t] += np.bincount(bins[source & cls], minlength=len(edges))
        tables[model] = tally[..., ::-1].cumsum(axis=-1)[..., ::-1]
    policies = []
    for method in methods:
        name = 'rgbd' if method.endswith('rgbd') else 'rgb'
        inside, outside = tables[name]
        for budget in FP_BUDGETS:
            if method == 'inside_rgb':
                i = int(np.flatnonzero(inside[1] <= budget)[0])
                j = len(edges)-1
            elif method in OUTSIDE_METHODS:
                i = len(edges)-1
                j = int(np.flatnonzero(outside[1] <= budget)[0])
            else:
                fp = inside[1, :, None] + outside[1, None, :]
                tp = inside[0, :, None] + outside[0, None, :]
                i, j = np.unravel_index(np.argmax(np.where(fp <= budget, tp - fp * 1e-7, -1)), tp.shape)
            policies.append(dict(method=method, model=name, budget=budget, inside=float(edges[i]),
                                 outside=float(edges[j]), expected_tp=int(inside[0, i]+outside[0, j]),
                                 expected_fp=int(inside[1, i]+outside[1, j])))
    return policies


def policy_name(policy):
    return f"{policy['method']}_{policy['budget']}"


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args, split, frames, gt, refs, cache, policies, image_ids=None):
    full_split = image_ids is None
    if not full_split:
        gt = {**gt, 'images': [r for r in gt['images'] if r['id'] in image_ids],
              'annotations': [r for r in gt['annotations'] if r['image_id'] in image_ids]}
    stats = grouped(gt['annotations'])
    columns = ('iou', 'boundary_iou', 'precision', 'recall', 'detail_recall', 'fp', 'fn')
    names = ['Bplus', *(policy_name(pol) for pol in policies)]
    count_fields = ('restored_target', 'added_neighbor', 'added_background', 'added_ambiguous', 'unmatched_added',
                    'restored_inside_coarse', 'restored_outside_coarse')
    out_counts = {m: np.zeros(len(count_fields), dtype=np.int64) for m in names}
    predictions = {m: [] for m in names}
    rows = []
    for i, (frame, (candidates, pairs)) in enumerate(zip(frames, cache), 1):
        if not full_split and i not in image_ids:
            continue
        shape = tuple(frame['shape'])
        band_radius = max(1, int(round(.02 * np.hypot(*shape))))
        targets = [rle.decode(r['segmentation']).astype(bool) for r in stats[i]]
        if len(refs[i]) != len(candidates):
            raise ValueError(f"Score cache and reference detection counts differ: {frame['key']}")
        matches = {}
        for pi, (det, candidates_p) in enumerate(zip(refs[i], candidates)):
            g = pairs.get(pi)
            base = rle.decode(det['segmentation']).astype(bool)
            outputs = {'Bplus': base}
            predictions['Bplus'].append(det)
            for pol in policies:
                key = policy_name(pol)
                updated = base
                if candidates_p is not None:
                    y, x, inner, kind, pred = candidates_p
                    p = pred[pol['model']]
                    keep = ((inner & (p >= pol['inside'])) | (~inner & (p >= pol['outside']))) & (p < 1)
                    if np.any(keep):
                        updated = base.copy()
                        updated[y[keep], x[keep]] = True
                        out_counts[key][:5] += np.bincount(kind[keep], minlength=5)
                        out_counts[key][5:] += ((keep & (kind == 0) & inner).sum(),
                                                (keep & (kind == 0) & ~inner).sum())
                outputs[key] = updated
                predictions[key].append(det if updated is base else {**det, 'segmentation': encode(updated)})
            if g is not None:
                target = targets[g]
                support = target | base
                yy, xx = np.flatnonzero(support.any(1)), np.flatnonzero(support.any(0))
                crop = (slice(max(0, yy[0]-RADIUS), min(shape[0], yy[-1]+RADIUS+1)),
                        slice(max(0, xx[0]-RADIUS), min(shape[1], xx[-1]+RADIUS+1)))
                target = target[crop]
                detail = target & ~binary_opening(target, structure=np.ones((5, 5), bool))
                gt_metric = (target, boundary(target, band_radius), detail)
                baseline = metric_row(*gt_metric, base[crop], band_radius)
                matches[g] = {m: baseline if outputs[m] is base
                              else metric_row(*gt_metric, outputs[m][crop], band_radius) for m in names}
        for gi, target in enumerate(targets):
            entry = matches.get(gi)
            if entry is None:
                detail = target & ~binary_opening(target, structure=np.ones((5, 5), bool))
                empty = (0., 0., 0., 0., 0. if detail.any() else np.nan, 0, int(target.sum()))
                entry = dict.fromkeys(names, empty)
            rows.append(dict(id=f"{frame['key']}_g{gi:03d}", scene=Path(frame['image']).parts[1],
                             **{f'{m}_{k}': float(v) for m in names for k, v in zip(columns, entry[m])}))
        if i % 100 == 0:
            print(f'{split} sweep {i}/{len(frames)}', flush=True)
    table = []
    for m in names:
        ps = next((p for p in policies if policy_name(p) == m), {})
        paired = np.asarray([[row[f'{m}_{k}'] for k in columns] for row in rows])
        values = [*map(float, np.nanmean(paired[:, :5], axis=0)), *map(int, paired[:, 5:].sum(0))]
        table.append(dict(name=m, method=ps.get('method', m), budget=ps.get('budget', 0),
                          inside=ps.get('inside', 1.), outside=ps.get('outside', 1.),
                          **dict(zip(columns, values)), **coco_metrics(gt, predictions[m]),
                          **dict(zip(count_fields, map(int, out_counts[m])))))
    baseline = table[0]
    if full_split:
        verify_baseline(args.root, split, baseline)
    for row in table:
        added_fp = row['added_neighbor'] + row['added_background'] + row['added_ambiguous']
        if (row['fp']-baseline['fp'] != added_fp or baseline['fn']-row['fn'] != row['restored_target']
                or row['restored_target'] != row['restored_inside_coarse'] + row['restored_outside_coarse']):
            raise ValueError('Edit ledger does not match paired pixel differences')
        if row['method'] in OUTSIDE_METHODS and row['restored_inside_coarse']:
            raise ValueError('An outside-only policy restored a coarse-mask pixel')
        row['total_added_fp'] = added_fp + row['unmatched_added']
        if split == 'val' and row['total_added_fp'] > row['budget']:
            raise ValueError('Validation operating point exceeds its false-addition budget')
        row.update({f'delta_{k}_pp': 100*(row[k]-baseline[k]) for k in METRICS})
    path = args.out / split
    path.mkdir(exist_ok=True)
    write_csv(path / 'paper_comparison.csv', table)
    write_csv(path / 'instance_metrics.csv', rows)
    write(path / 'summary.json', table)
    if split == 'test':
        write(path / 'paired_scene_intervals.json', paired_scene_intervals(rows, names[1:]))
        for m in names[1:]:
            write(path / f'coco_{m}.json', predictions[m])
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'val', 'test'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train-frames', type=int, default=1200)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--consensus-from', type=Path, help='Reuse scores for a neighborhood-consensus experiment')
    variants.add_argument('--outside-only-from', type=Path, help='Reuse scores and forbid all additions inside the coarse mask')
    args = parser.parse_args()
    if args.stage == 'fit':
        if (args.out / 'local_heads.joblib').exists():
            raise ValueError('Use a new output directory to fit another checkpoint')
        fit(args)
        return
    frames, gt, refs, a_ref = load_eval(args.root, args.stage)
    training_dir = args.consensus_from or args.outside_only_from or args.out
    train_scenes = {key.rsplit('_', 1)[0] for key in read(training_dir / 'training.json')['train_frame_keys']}
    if train_scenes & {f['key'].rsplit('_', 1)[0] for f in frames}:
        raise ValueError('Training and evaluation scenes overlap')
    selection = args.out / 'selection.json'
    if args.stage == 'test':
        selected = read(selection)
        if selected.get('consensus_source') != (str(args.consensus_from.resolve()) if args.consensus_from else None):
            raise ValueError('Test scoring must match the frozen validation variant')
        if selected.get('outside_only_source') != (str(args.outside_only_from.resolve()) if args.outside_only_from else None):
            raise ValueError('Test candidate sources must match the frozen validation variant')
        policies = selected['policies']
        if not policies:
            raise ValueError('No validation candidate passed the selection gates')
    cache = cache_scores(args, args.stage, frames, gt, refs, a_ref)
    methods = OUTSIDE_METHODS if args.outside_only_from is not None else METHODS
    if args.stage == 'val':
        policies = choose_policies(cache, methods)
        if args.consensus_from is not None:
            policies = [pol for pol in policies if pol['method'] == 'inside_outside_rgbd']
    args.out.mkdir(parents=True, exist_ok=True)
    table = evaluate(args, args.stage, frames, gt, refs, cache, policies)
    if args.stage == 'val':
        finalists = []
        for method in methods:
            eligible = [r for r in table if r['method'] == method and r['delta_AP_pp'] >= 0
                        and r['delta_boundary_iou_pp'] > 0 and r['delta_precision_pp'] >= -.2
                        and r['restored_target'] > 0]
            if eligible:
                finalists.append(max(eligible, key=lambda r: (r['AP'], r['boundary_iou'], r['recall'])))
        best = max(finalists, key=lambda r: (r['AP'], r['boundary_iou'], r['recall']), default=None)
        if args.consensus_from is not None and best is not None:
            earlier = read(args.consensus_from / 'selection.json')['validation']
            if best['AP'] <= max(r['AP'] for r in earlier):
                finalists, best = [], None
        passed_validation = best is not None
        if args.outside_only_from is not None and best is None:
            eligible = [r for r in table if r['method'] in methods and r['delta_boundary_iou_pp'] > 0
                        and r['delta_precision_pp'] >= -.2 and r['restored_target'] > 0]
            if eligible:
                best = max(eligible, key=lambda r: (r['AP'], r['boundary_iou'], r['recall']))
                finalists = [best]
        write(selection, dict(policies=[p for p in policies if policy_name(p) in {r['name'] for r in finalists}],
                              chosen=best['name'] if best else None, validation=finalists,
                              passed_validation=passed_validation,
                              consensus_source=str(args.consensus_from.resolve()) if args.consensus_from else None,
                              outside_only_source=str(args.outside_only_from.resolve()) if args.outside_only_from else None,
                              gates='AP >= baseline, Boundary IoU improves, precision loss <= 0.2 pp'))
        print(f"Validation-selected primary: {best['name'] if best else 'none'}", flush=True)


if __name__ == '__main__':
    main()
