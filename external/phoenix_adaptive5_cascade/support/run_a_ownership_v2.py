"""Select an A-anchored detail restoration rule on val, then evaluate it on test."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch

from train_a_ownership import CLASSES, ITERATIONS, OwnershipHead, detail_region, open_a, output_support
from evaluate_a_ownership import METRICS, aggregate, instance_evidence, read_json, recorded_reference


@dataclass(frozen=True)
class Rule:
    radius: int
    threshold: float

    @property
    def name(self):
        return f'r{self.radius}_p{round(self.threshold * 100):02d}'


GRID = tuple(Rule(radius, threshold) for radius in (2, 4) for threshold in (0.65, 0.75, 0.85))


def make_masks(a_mask, coarse, probabilities, box, config, rules):
    from refine_common_source import roi_box

    support = output_support(coarse, box, config['box_margin'])
    masks = {'A': a_mask, 'B0': (probabilities > config['target_threshold']) & support}
    # Only A-rejected coarse pixels inside the expanded predicted box can be restored.
    x0, y0, x1, y1 = roi_box(box, coarse.shape, config['box_margin'])
    candidate = (coarse & ~a_mask)[y0:y1, x0:x1]
    candidate &= probabilities[y0:y1, x0:x1] >= min(r.threshold for r in rules)
    ys, xs = np.nonzero(candidate)
    if not a_mask.any() or not len(ys):
        return masks | {r.name: a_mask for r in rules}, support
    ys, xs = ys + y0, xs + x0
    pad = max(r.radius for r in rules)
    ylo, yhi = max(0, int(ys.min()) - pad), min(coarse.shape[0], int(ys.max()) + pad + 1)
    xlo, xhi = max(0, int(xs.min()) - pad), min(coarse.shape[1], int(xs.max()) + pad + 1)
    local_a = a_mask[ylo:yhi, xlo:xhi]
    if not local_a.any():
        return masks | {r.name: a_mask for r in rules}, support
    distance = distance_transform_edt(~local_a)[ys - ylo, xs - xlo]
    scores = probabilities[ys, xs]
    for rule in rules:
        take = (distance <= rule.radius) & (scores >= rule.threshold)
        restored = a_mask.copy()
        restored[ys[take], xs[take]] = True
        masks[rule.name] = restored
    return masks, support


@torch.no_grad()
def predict(a, head, coarse, box, config, rules):
    if not coarse.any():
        return {k: coarse for k in ('A', 'B0', *(r.name for r in rules))}, None, None
    a_mask, inputs, base, n = a.extract(coarse)
    target, logits = head(a, inputs, base, n, config)
    probabilities = target.sigmoid().cpu().numpy()
    masks, support = make_masks(a_mask, coarse, probabilities, box, config, rules)
    ownership = (1 + logits[1:].argmax(dim=0)).byte().cpu().numpy()
    ownership[~(support | a_mask)] = 255
    return masks, probabilities, ownership


def validation_row(gt, coarse_detail, labels, predictions):
    area = int(gt.sum())
    detail_area = int(coarse_detail.sum())
    other = labels == 1 if labels is not None else None
    background = labels == 2 if labels is not None else None
    row = {}
    for name, prediction in predictions.items():
        tp = int((prediction & gt).sum())
        pixels = int(prediction.sum())
        row.update({
            f'{name}_precision': tp / pixels if pixels else 0.0,
            f'{name}_miss_rate': 1 - tp / area,
            f'{name}_coarse_detail_retention': (
                int((coarse_detail & prediction).sum()) / detail_area if detail_area else None),
            f'{name}_other_fp': int((prediction & other & ~gt).sum()) if other is not None else None,
            f'{name}_background_fp': (
                int((prediction & background & ~gt).sum()) if background is not None else None),
        })
    return row


def mean_available(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def validation_table(evidence, rows, coco, predictions, rules, precision_pp, ap_pp):
    table = []
    for name, records in predictions.items():
        stats = {'method': name}
        for key in ('precision', 'miss_rate', 'coarse_detail_retention'):
            stats[key] = mean_available(rows, f'{name}_{key}')
        for key in ('other_fp', 'background_fp'):
            values = [r[f'{name}_{key}'] for r in rows if r[f'{name}_{key}'] is not None]
            stats[key] = sum(values) if values else None
        stats['AP'] = evidence.coco_score(coco, records)['AP']
        table.append(stats)
    a = table[0]
    if a['method'] != 'A' or any(a[k] is None for k in ('precision', 'AP', 'coarse_detail_retention')):
        raise ValueError('Validation lacks an A precision/AP/detail reference')
    rules_by_name = {r.name: r for r in rules}
    candidates = []
    for stats in table:
        for key in ('precision', 'miss_rate', 'coarse_detail_retention', 'AP', 'other_fp', 'background_fp'):
            stats[f'delta_{key}'] = (stats[key] - a[key]
                                     if stats[key] is not None and a[key] is not None else None)
        rule = rules_by_name.get(stats['method'])
        stats['radius'] = rule.radius if rule else None
        stats['threshold'] = rule.threshold if rule else None
        eligible = rule is not None and (
            stats['delta_precision'] >= -precision_pp / 100 - 1e-12
            and stats['delta_AP'] >= -ap_pp / 100 - 1e-12
            and stats['delta_miss_rate'] <= 1e-12
            and stats['delta_coarse_detail_retention'] > 0)
        stats['eligible'] = eligible if rule else None
        if eligible:
            candidates.append(stats)
    best = max(candidates, key=lambda s: (
        s['coarse_detail_retention'], s['AP'], s['precision'], -s['radius'], s['threshold']), default=None)
    return table, best


def full_rows(evidence, g, n, masks, labels, rule):
    """Reuse the existing paired evaluator for A, B0 and the locked gated B."""
    result = instance_evidence(evidence, g, n, masks['A'], masks[rule.name], labels)
    baseline = instance_evidence(evidence, g, n, masks['A'], masks['B0'], labels)
    result.update({f'B0_{k[2:]}': v for k, v in baseline.items() if k.startswith('B_')})
    return result


def run_split(args, split, rules, evidence, a, head, trained, identity, out):
    from pycocotools import mask as mu
    from refine_common_source import imread, labels3, polygons

    root = args.root
    cache = root / ('run-modify/instance_ownership_seed0_v1/cache' if split == 'val'
                    else 'run-modify/instance_diagnostics_seed0_v3/test_cache')
    frame_file = cache / f'{split}_frames.json'
    frame_sha = evidence.sha(frame_file)
    cache_protocol = read_json(cache / 'protocol.json')
    if cache_protocol.get('smoke') or cache_protocol['baseline_sha256'] != trained['frontend_sha256']:
        raise ValueError('Evaluation cache uses a different frontend or is a smoke cache')
    reference = recorded_reference(root, split, getattr(args, f'{split}_a'), identity['a_sha256'], frame_sha)
    frames = read_json(frame_file)
    full = split == 'test'
    out.mkdir(parents=True, exist_ok=False)
    if full:
        (out / 'masks').mkdir()
        (out / 'ownership_masks').mkdir()
    if args.save_probabilities:
        (out / 'target_probability').mkdir()
    coco = {'info': {}, 'images': [], 'annotations': [], 'categories': [{'id': 1, 'name': 'object'}]}
    names = ('A', 'B0', *(r.name for r in rules))
    predictions = {name: [] for name in names}
    rows = []
    checked = 0
    for image_id, frame in enumerate(frames, 1):
        key = frame['key']
        path = root / 'datasets-new' / frame['image']
        with Image.open(path) as image:
            rgb = np.array(image.convert('RGB'))
        shape = tuple(frame['shape'])
        with np.load(cache / split / f'{key}_baseline.npz') as data:
            packed = data['masks']
            if packed.shape[1:] != (shape[0], (shape[1] + 7) // 8):
                raise ValueError(f'Unexpected packed mask shape: {key}')
            coarse = np.unpackbits(packed, axis=-1, count=shape[1]).astype(bool)
        if rgb.shape[:2] != shape or not len(coarse) == len(frame['boxes']) == len(frame['scores']):
            raise ValueError(f'Frame/cache mismatch: {key}')
        coco['images'].append(dict(id=image_id, file_name=frame['image'], height=shape[0], width=shape[1]))
        all_masks = []
        if len(coarse):
            a.set_image(rgb)
        for pi, (n, box, score) in enumerate(zip(coarse, frame['boxes'], frame['scores'])):
            masks, prob, ownership = predict(a, head, n, box, trained['head'], rules)
            name = f'{key}_p{pi:03d}.png'
            if reference is not None:
                with Image.open(reference / 'masks' / name) as saved:
                    if not np.array_equal(np.asarray(saved) > 0, masks['A']):
                        raise ValueError(f'Frozen two-round A differs from saved A: {name}')
                checked += 1
            for method, binary in masks.items():
                predictions[method].append(dict(image_id=image_id, category_id=1, score=float(score),
                                                segmentation=evidence.encode(binary)))
            if full:
                selected = masks[rules[0].name]
                Image.fromarray(selected.astype(np.uint8) * 255).save(out / 'masks' / name)
                if ownership is None:
                    ownership = np.full(shape, 255, dtype=np.uint8)
                ownership[selected] = 0
                Image.fromarray(ownership).save(out / 'ownership_masks' / name)
            if args.save_probabilities and prob is not None:
                np.savez_compressed(out / 'target_probability' / f'{key}_p{pi:03d}.npz', target=prob)
            all_masks.append(masks)

        # GT and source IDs are read only after the frame's predictions are fixed.
        scene = path.parent.parent
        gt, _ = polygons(scene / 'label-txt' / (path.stem + '.txt'), shape)
        raw_labels = imread(scene / 'label' / path.name) if len(gt) else None
        if len(gt) != frame['gt_count'] or (raw_labels is not None and raw_labels.shape != shape):
            raise ValueError(f'Ground-truth or source-label mismatch: {key}')
        pairs = {int(gi): int(pi) for gi, pi in frame['pairs'].items()}
        if len(set(pairs.values())) != len(pairs) or any(not (0 <= g < len(gt) and 0 <= p < len(coarse))
                                                       for g, p in pairs.items()):
            raise ValueError(f'Invalid cached pairing: {key}')
        empty = np.zeros(shape, dtype=bool)
        for gi, g in enumerate(gt.astype(bool)):
            if not g.any():
                raise ValueError(f'Empty target polygon: {key}, {gi}')
            enc = evidence.encode(g)
            coco['annotations'].append(dict(id=len(coco['annotations']) + 1, image_id=image_id,
                category_id=1, segmentation=enc, area=int(g.sum()), bbox=mu.toBbox(enc).tolist(), iscrowd=0))
            pi = pairs.get(gi)
            labels = None
            if pi is not None:
                candidate_labels, info = labels3(raw_labels, gt, gi)
                labels = candidate_labels if info['eligible'] else None
                n, masks = coarse[pi], all_masks[pi]
            else:
                n, masks = empty, dict.fromkeys(names, empty)
            metrics = (full_rows(evidence, g, n, masks, labels, rules[0]) if full
                       else validation_row(g, n & detail_region(g), labels, masks))
            rows.append(dict(id=f'{key}_g{gi:03d}', scene=scene.name, unmatched_gt=int(pi is None), **metrics))
        if image_id == 1 or image_id % 20 == 0 or image_id == len(frames):
            print(f'{split}: {image_id}/{len(frames)} frames; {len(rows)} GT', flush=True)
    if not rows:
        raise ValueError(f'No GT in {split}')

    evidence.write_csv(out / 'instance_metrics.csv', rows)
    evidence.write_json(out / 'protocol.json', {**identity, 'split': split, 'frames': len(frames),
        'gt_instances': len(rows), 'cache_frames_sha256': frame_sha, 'a_masks_verified': checked,
        'reference_a': str(reference) if reference is not None else None,
        'rules': [asdict(r) for r in rules], 'original_head': trained['head'],
        'head_sha256': args.head_sha, 'runner_sha256': args.runner_sha,
        'gated_output': 'A plus high-confidence coarse pixels near A inside expanded predicted box',
        'comparison_methods': list(names), 'ownership_ignore': 255})
    if not full:
        return validation_table(evidence, rows, coco, predictions, rules, args.precision_pp, args.ap_pp)

    table = []
    evidence.write_json(out / 'coco_gt.json', coco)
    for prefix, key in [('A', 'A'), ('B0', 'B0'), ('B', rules[0].name)]:
        evidence.write_json(out / f'coco_{prefix}.json', predictions[key])
        table.append(dict(method=prefix, **aggregate(rows, prefix), **evidence.coco_score(coco, predictions[key])))
    evidence.write_csv(out / 'paper_comparison.csv', table)
    scenes = {s: [r for r in rows if r['scene'] == s] for s in sorted({r['scene'] for r in rows})}
    evidence.write_csv(out / 'per_scene.csv', [dict(scene=s, method=m, **aggregate(group, m))
        for s, group in scenes.items() for m in ('A', 'B0', 'B')])
    deltas = {x: table[-1][x] - table[0][x] if table[-1][x] is not None and table[0][x] is not None else None
              for x in table[0] if x != 'method'}
    out_data = {'comparison': table, 'B_minus_A': deltas, 'rule': asdict(rules[0]),
        'typed_gt': sum(r['typed_label_available'] for r in rows),
        'unmatched_gt': sum(r['unmatched_gt'] for r in rows),
        'validation_tolerances_pp': {'precision': args.precision_pp, 'AP': args.ap_pp},
        'test_directions': {
            'precision_within_tolerance': deltas['precision'] >= -args.precision_pp / 100 - 1e-12,
            'AP_within_tolerance': deltas['AP'] >= -args.ap_pp / 100 - 1e-12,
            'no_higher_miss_rate': deltas['miss_rate'] <= 1e-12,
            'higher_coarse_detail_retention': deltas['coarse_detail_retention'] > 0
                if deltas['coarse_detail_retention'] is not None else None,
        },
        'scene_bootstrap': {k: evidence.scene_bootstrap(rows, f'delta_{k}') for k in METRICS}}
    evidence.write_json(out / 'summary.json', out_data)
    return out_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--head', type=Path, required=True, help='Existing B ownership head or the hard-negative head')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('all', 'val', 'test'), default='all')
    parser.add_argument('--precision-pp', type=float, default=0.20, help='Maximum validation precision loss in pp')
    parser.add_argument('--ap-pp', type=float, default=0.20, help='Maximum validation Mask AP loss in pp')
    parser.add_argument('--helpers', type=Path)
    parser.add_argument('--phoenix-source', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--val-a', type=Path)
    parser.add_argument('--test-a', type=Path)
    parser.add_argument('--save-probabilities', action='store_true')
    args = parser.parse_args()
    if not (0 <= args.precision_pp <= 100 and 0 <= args.ap_pp <= 100):
        parser.error('Precision/AP tolerances must be between 0 and 100 pp')
    args.root = args.root.resolve()
    checkpoint = torch.load(args.head, map_location='cpu', weights_only=True)
    trained = checkpoint['record']
    if trained.get('smoke') or tuple(trained['classes']) != CLASSES or trained['iterations'] != ITERATIONS:
        raise ValueError('Use a full three-class head trained on the two-round Phoenix A')
    evidence, a, identity = open_a(args.root, args.device, args.helpers, args.phoenix_source)
    if any(trained[k] != identity[k] for k in ('a_sha256', 'refiner_sha256', 'iterations')):
        raise ValueError('Head and evaluator use different Phoenix A identities')
    args.head_sha = evidence.sha(args.head)
    args.runner_sha = evidence.sha(Path(__file__))
    head = OwnershipHead().to(args.device)
    head.load_state_dict(checkpoint['head_state'])
    head.eval()
    lock_path = args.out / 'selection.json'
    val_dir = args.out / 'val'
    test_dir = args.out / 'test'
    if args.stage in ('all', 'val'):
        if lock_path.exists() or val_dir.exists() or (args.stage == 'all' and test_dir.exists()):
            raise FileExistsError('Choose a new output directory for a fresh validation run')
        table, best = run_split(args, 'val', GRID, evidence, a, head, trained, identity, val_dir)
        evidence.write_csv(val_dir / 'validation_grid.csv', table)
        selected = next((asdict(r) for r in GRID if best is not None and r.name == best['method']), None)
        validation_sha = evidence.sha(val_dir / 'validation_grid.csv')
        evidence.write_json(lock_path, {'status': 'selected' if selected else 'no_eligible_candidate',
            'rule': selected, 'validation_metrics': best, 'head_sha256': args.head_sha,
            'a_sha256': identity['a_sha256'], 'runner_sha256': args.runner_sha,
            'validation_grid_sha256': validation_sha, 'precision_tolerance_pp': args.precision_pp,
            'ap_tolerance_pp': args.ap_pp, 'split_used_for_selection': 'val'})
        if selected is None:
            print(f'NO_ELIGIBLE_CANDIDATE: {val_dir / "validation_grid.csv"}; test not run', flush=True)
            return
        print(f'SELECTED_ON_VAL: {selected}', flush=True)
    if args.stage in ('all', 'test'):
        lock = read_json(lock_path)
        if (lock['status'] != 'selected' or lock['split_used_for_selection'] != 'val'
                or lock['head_sha256'] != args.head_sha or lock['a_sha256'] != identity['a_sha256']
                or lock['runner_sha256'] != args.runner_sha
                or lock['validation_grid_sha256'] != evidence.sha(val_dir / 'validation_grid.csv')):
            raise ValueError('Test requires an unmodified validation selection for this exact head and script')
        args.precision_pp = lock['precision_tolerance_pp']
        args.ap_pp = lock['ap_tolerance_pp']
        summary = run_split(args, 'test', (Rule(**lock['rule']),), evidence, a, head, trained, identity, test_dir)
        evidence.write_json(test_dir / 'baseline_record.json', {'name': 'A-anchored gated ownership B',
            'head_sha256': args.head_sha, 'a_sha256': identity['a_sha256'], 'selection_sha256': evidence.sha(lock_path),
            'rule': lock['rule'], 'comparison': summary['comparison']})
        print(f'COMPLETE: {test_dir}', flush=True)


if __name__ == '__main__':
    main()
