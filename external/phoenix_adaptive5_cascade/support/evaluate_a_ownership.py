"""Evaluate frozen Phoenix A versus the complete ownership/keep/support add-on."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from train_a_ownership import CLASSES, ITERATIONS, OwnershipHead, detail_region, open_a, output_support


METRICS = ('iou', 'dice', 'completeness', 'precision', 'boundary_iou', 'detail_proxy_recall',
           'coarse_correct_retention', 'coarse_detail_retention', 'other_fp_per_gt_area',
           'background_fp_per_gt_area')
COUNTS = ('fp', 'fn', 'other_fp', 'background_fp', 'unassigned_fp', 'coarse_new_fn',
          'coarse_new_detail_fn', 'coarse_recovered_fn')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def recorded_reference(root, split, explicit, a_sha, frame_sha):
    candidates = [explicit] if explicit else ([root / 'run-phoenix/A_iter2_val_v1'] if split == 'val'
        else [root / 'run-phoenix-test/A_iter2_test_v1', root / 'run-phoenix/A_iter2_test_v1'])
    directory = next((p for p in candidates if (p / 'protocol.json').is_file()), None)
    if directory is None:
        if explicit:
            raise FileNotFoundError(explicit / 'protocol.json')
        return None
    protocol = read_json(directory / 'protocol.json')
    signature = (protocol['split'], protocol['iterations'], protocol['checkpoint_sha256'],
                 protocol['cache_frames_sha256'])
    if signature != (split, ITERATIONS, a_sha, frame_sha) or protocol.get('smoke'):
        raise ValueError(f'Recorded A does not match this split/checkpoint/cache: {directory}')
    return directory


@torch.no_grad()
def predict(a, head, coarse, box, config):
    if not coarse.any():
        return coarse.copy(), coarse.copy(), np.full(coarse.shape, 255, dtype=np.uint8)
    a_mask, inputs, base, n = a.extract(coarse)
    target, logits = head(a, inputs, base, n, config)
    classes = (1 + logits[1:].argmax(dim=0)).byte().cpu().numpy()
    support = output_support(coarse, box, config['box_margin'])
    b_mask = (target.sigmoid().cpu().numpy() > config['target_threshold']) & support
    classes[~support] = 255
    classes[b_mask] = 0
    return a_mask, b_mask, classes


def instance_evidence(evidence, gt, coarse, a_mask, b_mask, labels):
    stages = evidence.paired(gt, a_mask, b_mask)
    old_correct = gt & coarse
    old_detail = old_correct & detail_region(gt)
    count_correct, count_detail = int(old_correct.sum()), int(old_detail.sum())
    row = {'gt_area': int(gt.sum()), 'coarse_correct_pixels': count_correct,
           'coarse_correct_detail_pixels': count_detail, 'typed_label_available': int(labels is not None)}
    for prefix, stage, mask in [('A', 'before', a_mask), ('B', 'after', b_mask)]:
        row.update({f'{prefix}_{k}': stages[f'{stage}_{k}'] for k in METRICS[:6]})
        fp = mask & ~gt
        row[f'{prefix}_fp'] = stages[f'{stage}_fp']
        row[f'{prefix}_fn'] = stages[f'{stage}_fn']
        row[f'{prefix}_coarse_new_fn'] = int((old_correct & ~mask).sum())
        row[f'{prefix}_coarse_new_detail_fn'] = int((old_detail & ~mask).sum())
        row[f'{prefix}_coarse_recovered_fn'] = int((gt & ~coarse & mask).sum())
        row[f'{prefix}_coarse_correct_retention'] = (
            1 - row[f'{prefix}_coarse_new_fn'] / count_correct if count_correct else None)
        row[f'{prefix}_coarse_detail_retention'] = (
            1 - row[f'{prefix}_coarse_new_detail_fn'] / count_detail if count_detail else None)
        other = int((fp & (labels == 1)).sum()) if labels is not None else None
        background = int((fp & (labels == 2)).sum()) if labels is not None else None
        row[f'{prefix}_other_fp'] = other
        row[f'{prefix}_background_fp'] = background
        row[f'{prefix}_unassigned_fp'] = int(fp.sum()) - other - background if other is not None else None
        row[f'{prefix}_other_fp_per_gt_area'] = other / row['gt_area'] if other is not None else None
        row[f'{prefix}_background_fp_per_gt_area'] = background / row['gt_area'] if background is not None else None
    for k in METRICS:
        x, y = row[f'A_{k}'], row[f'B_{k}']
        row[f'delta_{k}'] = y - x if x is not None and y is not None else None
    return row


def aggregate(rows, prefix):
    numbers = {}
    for k in METRICS + COUNTS:
        values = [row[f'{prefix}_{k}'] for row in rows if row[f'{prefix}_{k}'] is not None]
        numbers[k] = (float(np.mean(values)) if k in METRICS else sum(values)) if values else None
    numbers['miss_rate'] = 1 - numbers['completeness']
    return numbers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], required=True)
    parser.add_argument('--reference-a', type=Path, help='Existing two-round A output directory')
    parser.add_argument('--helpers', type=Path)
    parser.add_argument('--phoenix-source', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit-frames', type=int, default=0, help='For smoke tests only')
    args = parser.parse_args()
    if args.limit_frames < 0 or args.out.exists():
        parser.error('Frame limit must be nonnegative and output directory must be new')
    root = args.root.resolve()
    checkpoint = torch.load(args.head, map_location='cpu', weights_only=True)
    trained = checkpoint['record']
    if trained.get('smoke') and not args.limit_frames:
        raise ValueError('A smoke head cannot produce a full evaluation')
    if trained['iterations'] != ITERATIONS or tuple(trained['classes']) != CLASSES:
        raise ValueError('Head uses a different iteration count or ownership definition')
    evidence, a, identity = open_a(root, args.device, args.helpers, args.phoenix_source)
    from pycocotools import mask as mu
    from refine_common_source import imread, polygons, labels3

    if any(trained[k] != identity[k] for k in ('a_sha256', 'refiner_sha256', 'iterations')):
        raise ValueError('Head and evaluator use different Phoenix A identities')
    head = OwnershipHead().to(args.device)
    head.load_state_dict(checkpoint['head_state'])
    head.eval()
    config = trained['head']

    cache = root / ('run-modify/instance_ownership_seed0_v1/cache' if args.split == 'val'
                    else 'run-modify/instance_diagnostics_seed0_v3/test_cache')
    cache_protocol = read_json(cache / 'protocol.json')
    frame_list = cache / f'{args.split}_frames.json'
    frame_sha = evidence.sha(frame_list)
    if (cache_protocol.get('smoke') or cache_protocol['baseline_sha256'] != trained['frontend_sha256']):
        raise ValueError('Frame cache does not match the frozen frontend')
    reference = recorded_reference(root, args.split, args.reference_a, identity['a_sha256'], frame_sha)
    frames = read_json(frame_list)
    if args.limit_frames:
        frames = frames[:args.limit_frames]
    args.out.mkdir(parents=True, exist_ok=False)
    for name in ('masks', 'ownership_masks'):
        (args.out / name).mkdir()

    rows, sources = [], []
    coco = {'info': {}, 'images': [], 'annotations': [], 'categories': [{'id': 1, 'name': 'object'}]}
    predictions = {'A': [], 'B': []}
    checked = 0
    for image_id, frame in enumerate(frames, 1):
        image_path = root / 'datasets-new' / frame['image']
        rgb = np.asarray(Image.open(image_path).convert('RGB'))
        shape = tuple(frame['shape'])
        if rgb.shape[:2] != shape:
            raise ValueError(f'Unexpected RGB size: {image_path}')
        key = frame['key']
        cache_file = cache / args.split / (key + '_baseline.npz')
        with np.load(cache_file) as data:
            packed = data['masks']
            if packed.shape[1:] != (shape[0], (shape[1] + 7) // 8):
                raise ValueError(f'Unexpected packed mask shape: {key}')
            coarse = np.unpackbits(packed, axis=-1, count=shape[1]).astype(bool)
        if len(coarse) != len(frame['boxes']) or len(coarse) != len(frame['scores']):
            raise ValueError(f'Prediction count mismatch: {key}')
        coco['images'].append(dict(id=image_id, file_name=frame['image'], height=shape[0], width=shape[1]))
        if len(coarse):
            a.set_image(rgb)
        a_masks, b_masks = [], []
        for pi, (n, box, score) in enumerate(zip(coarse, frame['boxes'], frame['scores'])):
            a_mask, b_mask, classes = predict(a, head, n, box, config)
            name = f'{key}_p{pi:03d}.png'
            if reference is not None:
                with Image.open(reference / 'masks' / name) as saved:
                    if not np.array_equal(a_mask, np.asarray(saved) > 0):
                        raise ValueError(f'Native two-round A does not reproduce the saved mask: {name}')
                checked += 1
            Image.fromarray(b_mask.astype(np.uint8) * 255).save(args.out / 'masks' / name)
            Image.fromarray(classes).save(args.out / 'ownership_masks' / name)
            for prefix, mask in [('A', a_mask), ('B', b_mask)]:
                predictions[prefix].append(dict(image_id=image_id, category_id=1, score=float(score),
                                                segmentation=evidence.encode(mask)))
            a_masks.append(a_mask)
            b_masks.append(b_mask)

        # Ground-truth files are used only after all predictions for the frame are produced.
        scene_dir = image_path.parent.parent
        polygon_path = scene_dir / 'label-txt' / (image_path.stem + '.txt')
        label_path = scene_dir / 'label' / image_path.name
        gt, _ = polygons(polygon_path, shape)
        source_labels = imread(label_path)
        if len(gt) != frame['gt_count'] or source_labels.shape != shape:
            raise ValueError(f'Ground truth count or native label size mismatch: {key}')
        pairs = {int(g): int(p) for g, p in frame['pairs'].items()}
        if len(set(pairs.values())) != len(pairs) or any(
                g < 0 or g >= len(gt) or p < 0 or p >= len(coarse) for g, p in pairs.items()):
            raise ValueError(f'Invalid cached pairing: {key}')
        empty = np.zeros(shape, dtype=bool)
        for gi, g in enumerate(gt.astype(bool)):
            enc = evidence.encode(g)
            coco['annotations'].append(dict(id=len(coco['annotations']) + 1, image_id=image_id,
                category_id=1, segmentation=enc, area=int(g.sum()), bbox=mu.toBbox(enc).tolist(), iscrowd=0))
            pi = pairs.get(gi)
            typed = None
            if pi is not None:
                labels, info = labels3(source_labels, gt, gi)
                if info['eligible']:
                    typed = labels
                masks = coarse[pi], a_masks[pi], b_masks[pi]
            else:
                masks = empty, empty, empty
            rows.append(dict(id=f'{key}_g{gi:03d}', scene=scene_dir.name,
                             unmatched_gt=int(pi is None), **instance_evidence(evidence, g, *masks, typed)))
        sources.append(dict(frame=key, rgb_sha256=evidence.sha(image_path),
                            polygon_sha256=evidence.sha(polygon_path), label_sha256=evidence.sha(label_path),
                            coarse_cache_sha256=evidence.sha(cache_file)))
        if image_id == 1 or image_id % 10 == 0 or image_id == len(frames):
            print(f'{args.split}: {image_id}/{len(frames)} frames, {len(rows)} GT', flush=True)
    if not rows:
        raise ValueError('The evaluation subset has no GT')
    evidence.write_json(args.out / 'coco_gt.json', coco)
    table = []
    for prefix in ('A', 'B'):
        evidence.write_json(args.out / f'coco_{prefix}.json', predictions[prefix])
        table.append(dict(method=prefix, **aggregate(rows, prefix),
                          **evidence.coco_score(coco, predictions[prefix])))
    evidence.write_csv(args.out / 'instance_metrics.csv', rows)
    evidence.write_csv(args.out / 'paper_comparison.csv', table)
    scene_groups = {name: [row for row in rows if row['scene'] == name]
                    for name in sorted({row['scene'] for row in rows})}
    evidence.write_csv(args.out / 'per_scene.csv', [dict(scene=name, method=prefix, **aggregate(subset, prefix))
        for name, subset in scene_groups.items() for prefix in ('A', 'B')])
    delta = {k: table[1][k] - table[0][k] if table[0][k] is not None and table[1][k] is not None else None
             for k in table[0] if k != 'method'}
    checks = {'fewer_neighbor_fp': delta['other_fp'] < 0 if delta['other_fp'] is not None else None,
              'fewer_background_fp': delta['background_fp'] < 0 if delta['background_fp'] is not None else None,
              'better_coarse_detail_retention': delta['coarse_detail_retention'] > 0
                  if delta['coarse_detail_retention'] is not None else None,
              'no_increase_in_total_miss_rate': delta['miss_rate'] <= 0}
    evidence.write_json(args.out / 'source_manifest.json', sources)
    evidence.write_json(args.out / 'summary.json', dict(comparison=table, delta_B_minus_A=delta,
        scene_bootstrap={k: evidence.scene_bootstrap(rows, f'delta_{k}') for k in METRICS},
        directional_checks=checks, typed_gt=sum(r['typed_label_available'] for r in rows),
        unmatched_gt=sum(r['unmatched_gt'] for r in rows)))
    evidence.write_json(args.out / 'protocol.json', {**identity, 'split': args.split,
        'frames': len(frames), 'gt_instances': len(rows), 'predictions': len(predictions['A']),
        'head_sha256': evidence.sha(args.head), 'smoke': bool(args.limit_frames),
        'cache_frames_sha256': frame_sha, 'head_training': trained,
        'reference_a': str(reference) if reference is not None else None, 'a_masks_verified': checked,
        'classes': list(CLASSES), 'ownership_mask_ignore': 255,
        'support': 'coarse foreground union expanded cached predicted box',
        'typed_fp': 'full-resolution FP by reliable source-ID-derived labels3, matched eligible GT only',
        'coarse_detail_retention': 'intersection of coarse foreground and GT 5x5 opening residual',
        'mask_ap': 'all cached detections, unchanged detector scores, original resolution'})
    print(f'COMPLETE: {args.out}', flush=True)


if __name__ == '__main__':
    main()
