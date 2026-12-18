"""Evaluate adaptive Phoenix A and the two restoration stages on the frozen test split."""

import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'support'))

import joblib
import numpy as np
from PIL import Image
from pycocotools import mask as rle
from threadpoolctl import threadpool_limits
import torch

from adaptive_round import run_adaptive
import evaluate_iterations as evidence
from evaluate_a_ownership import METRICS, aggregate, instance_evidence, read_json
from evidence_metrics import scene_bootstrap
from gate import Gate
from refine_common_source import polygons
from run_a_ownership_v2 import Rule, make_masks
from run_bplus_local_recovery import (CACHE, TEST_CACHE, load_pixels, local_features,
                                      open_image, semantic_labels, unpack)
from train_a_ownership import CLASSES, OwnershipHead, open_a
from calibrate_bplus_background_gate import score_candidates


WEIGHTS = HERE / 'weights'
CHECKPOINT = Path('run-phoenix/phoenix_baseline_v1/ft_seed0_s3484/step_001000.pt')
FRONTEND = Path('run-modify/neighbor_pair_seed0_v1/runs/neighbor0_seed0/weights/best.pt')
RULE = Rule(radius=4, threshold=0.85)
ABLATORS = ('0', 'A', 'B', 'B0', 'B+')
OUTSIDE = ('outside_RGBD', 'outside_rescore')
EDIT_KINDS = ('restored_target', 'added_other_instance', 'added_background',
              'added_ambiguous', 'added_unmatched_prediction')


def load_test(root, gate, source, limit, full):
    folders = {'train': CACHE, 'val': CACHE, 'test': TEST_CACHE}
    lists = {split: root / folder / f'{split}_frames.json' for split, folder in folders.items()}
    frames = {split: read_json(path) for split, path in lists.items()}
    scenes = {split: {Path(row['image']).parent.parent.name for row in entries}
              for split, entries in frames.items()}
    if (scenes['train'] & (scenes['val'] | scenes['test'])
            or scenes['val'] & scenes['test']):
        raise ValueError('Training, validation and test scenes must be disjoint')
    protocol = read_json(root / TEST_CACHE / 'protocol.json')
    model_sha = evidence.sha(root / CHECKPOINT)
    frontend_sha = protocol['baseline_sha256']
    meta = gate.metadata
    if (protocol.get('smoke') or model_sha != evidence.EXPECTED
            or evidence.sha(root / FRONTEND) != frontend_sha):
        raise ValueError('The frozen Phoenix/frontend checkpoint or cache differs from the project reference')
    if (gate.max_rounds != 5 or meta['training_split'] != 'val'
            or meta['checkpoint_sha256'] != model_sha
            or meta['frontend_sha256'] != frontend_sha
            or not meta['fit_scenes'] or not set(meta['fit_scenes']) <= scenes['val']):
        raise ValueError('Expected the five-round gate trained only on this validation split')
    data = frames['test'][:limit] if limit else frames['test']
    if not data or len({row['key'] for row in data}) != len(data):
        raise ValueError('Expected a nonempty test list with unique frame keys')
    for frame in data:
        ip = root / 'datasets-new' / frame['image']
        required = [ip, ip.parent.parent / 'label-txt' / f'{ip.stem}.txt',
                    root / TEST_CACHE / 'test' / f"{frame['key']}_baseline.npz"]
        if frame['gt_count']:
            required.append(ip.parent.parent / 'label' / ip.name)
        if full and frame['scores']:
            required.append(ip.parent.parent / 'depth' / ip.name)
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
    return data, scenes, {
        'a_sha256': model_sha, 'frontend_sha256': frontend_sha,
        'refiner_sha256': evidence.sha(source / 'phoenix/refiner.py'),
        'cache_frames_sha256': evidence.sha(lists['test']),
    }


def head_pair(root, args, identity):
    """Prefer the actual original parent, otherwise use the shipped matched pair."""
    old_hard = Path(args.hard_head) if args.hard_head else WEIGHTS / 'hardneg_original.pt'
    hard_state = torch.load(old_hard, map_location='cpu', weights_only=True)
    if args.base_head:
        base = args.base_head
        hard = old_hard
        source = 'explicit'
    else:
        bases = [root / group / 'A_ownership_v1/train/head.pt'
                 for group in ('run-phoenix-test', 'run-phoenix')]
        original = next((p for p in bases if p.is_file() and
                         evidence.sha(p) == hard_state['record']['parent_head_sha256']), None)
        if original:
            base, hard, source = original, old_hard, 'original'
        elif args.hard_head:
            raise ValueError('An explicit hard head requires its actual --base-head checkpoint')
        else:
            base = WEIGHTS / 'base_with_keep.pt'
            hard = WEIGHTS / 'hardneg_with_keep.pt'
            source = 'archived_keep_ablation_with_keep_pair'
            hard_state = torch.load(hard, map_location='cpu', weights_only=True)
    base_state = torch.load(base, map_location='cpu', weights_only=True)
    base_sha, hard_sha = evidence.sha(base), evidence.sha(hard)
    if hard_state['record']['parent_head_sha256'] != base_sha:
        raise ValueError('The B0 checkpoint was not fine-tuned from the B checkpoint provided')
    for state in (base_state, hard_state):
        record = state['record']
        if (record.get('smoke') or tuple(record['classes']) != CLASSES
                or any(record[k] != identity[k] for k in ('a_sha256', 'refiner_sha256', 'frontend_sha256'))
                or record['head']['box_margin'] != 0.1 or record['head']['target_threshold'] != 0.5):
            raise ValueError('Ownership checkpoint uses incompatible weights, classes or inference settings')
    provenance = {'source': source, 'base_path': str(base.resolve()), 'hard_path': str(hard.resolve()),
                  'base_sha256': base_sha, 'hard_sha256': hard_sha,
                  'base_training_iterations': base_state['record'].get('iterations'),
                  'hard_training_iterations': hard_state['record'].get('iterations'),
                  'inference_strategy': 'reuse frozen ownership heads on the adaptive accepted round'}
    return (base_state, hard_state), provenance


def load_outer(test_scenes):
    training = read_json(WEIGHTS / 'outside_training.json')
    selection = read_json(WEIGHTS / 'outside_selection.json')
    model_file = WEIGHTS / 'outside_heads.joblib'
    digest = evidence.sha(model_file)
    if digest != selection['model_sha256']:
        raise ValueError('Outside-classifier weights differ from the locked operating points')
    if test_scenes & set(training['mining_scenes'] + training['calibration_scenes']):
        raise ValueError('Outside classifier development data overlap this test split')
    try:
        models = joblib.load(model_file)
    except (ImportError, AttributeError, ValueError) as error:
        import sklearn
        raise RuntimeError(f'Cannot load the archived outside classifiers with scikit-learn '
                           f'{sklearn.__version__}; use the archive-tested version 1.5.1') from error
    for name, dim in [('rgbd', 34), ('hard_background', 35)]:
        model = models[name]
        if model.n_features_in_ != dim or tuple(model.classes_) != (0, 1, 2):
            raise ValueError(f'Outside classifier has incompatible dimensions or labels: {name}')
    locked = {p['model']: p['outside'] for p in selection['policies']
              if (p['model'], p['budget']) in {('original', 25000), ('blend_10', 100)}}
    thresholds = dict(zip(OUTSIDE, (locked['original'], locked['blend_10'])))
    return models, thresholds, {'model_sha256': digest, 'thresholds': thresholds,
                                'training': training, 'score': '0.9*q0 + 0.1*qh for outside_rescore'}


def restore_outside(anchor, base, coarse, rgb, depth, box, models, thresholds):
    outputs = dict.fromkeys(OUTSIDE, base)
    candidates = local_features(anchor, base, coarse, rgb, depth, box)
    if candidates is None:
        return outputs
    y, x, inside, color, depth_features = candidates
    outside = ~inside
    if not outside.any():
        return outputs
    scores = score_candidates(models, color[outside], depth_features[outside])
    yy, xx = y[outside], x[outside]
    for name, key in zip(OUTSIDE, ('original', 'blend_10')):
        score = scores[key]
        keep = (score >= thresholds[name]) & (score < 1)
        mask = base.copy()
        mask[yy[keep], xx[keep]] = True
        outputs[name] = mask
    return outputs


@torch.no_grad()
def predict(refiner, gate, coarse, score, box, heads, image_depth, outer, fixed, verify):
    route = run_adaptive(refiner, coarse, score, gate,
                         need_features=heads is not None, verify_native=verify)
    masks = {'0': coarse, 'A': route.mask}
    if heads is not None:
        if coarse.any():
            a = argparse.Namespace(refiner=refiner)
            base_head, base_cfg, hard_head, hard_cfg = heads
            base_prob = base_head(a, *route.ownership_inputs, base_cfg)[0].sigmoid().cpu().numpy()
            hard_prob = hard_head(a, *route.ownership_inputs, hard_cfg)[0].sigmoid().cpu().numpy()
            b, _ = make_masks(route.mask, coarse, base_prob, box, base_cfg, (RULE,))
            hard, _ = make_masks(route.mask, coarse, hard_prob, box, hard_cfg, (RULE,))
            masks.update({'B': b['B0'], 'B0': hard['B0'], 'B+': hard[RULE.name]})
        else:
            masks.update(dict.fromkeys(ABLATORS[2:], coarse))
    if outer is not None:
        rgb, depth = image_depth
        masks.update(restore_outside(route.mask, masks['B+'], coarse, rgb, depth, box, *outer))
    for rounds in fixed:
        masks[f'fixed{rounds}'] = (refiner.refine_current(coarse.astype(np.float32), refine_iters=rounds)
                                   if coarse.any() else coarse)
    return masks, route


def count_additions(before, after, kind, target, labels):
    if (before & ~after).any():
        raise ValueError(f'{kind}: add-only restoration removed accepted foreground')
    added = after & ~before
    if target is None:
        return (0, 0, 0, 0, int(added.sum()))
    restored = int((added & target).sum())
    fp = added & ~target
    other = int((fp & (labels == 1)).sum())
    background = int((fp & (labels == 2)).sum())
    return (restored, other, background, int(fp.sum()) - other - background, 0)


def evaluate_frames(args, frames, methods, refiner, gate, heads, outer):
    coco = {'info': {}, 'images': [], 'annotations': [], 'categories': [{'id': 1, 'name': 'object'}]}
    predictions = {name: [] for name in methods}
    routing, rows = [], []
    links = [('A', 'B+')] if heads is not None else []
    if outer is not None:
        links.extend(('B+', name) for name in OUTSIDE)
    edits = {end: np.zeros(len(EDIT_KINDS), np.int64) for _, end in links}
    for image_id, frame in enumerate(frames, 1):
        key, shape = frame['key'], tuple(frame['shape'])
        p = args.root / 'datasets-new' / frame['image']
        if outer is not None and frame['scores']:
            _, rgb, depth = load_pixels(args.root, frame)
        else:
            with Image.open(p) as image:
                rgb = np.array(image.convert('RGB'))
            depth = None
        original = unpack(args.root / TEST_CACHE / 'test' / f'{key}_baseline.npz', 'masks', shape[1])
        if rgb.shape[:2] != shape or original.shape != (len(frame['scores']), *shape) or len(frame['boxes']) != len(original):
            raise ValueError(f'Image and frozen frontend data differ at {key}')
        scene = p.parent.parent
        coco['images'].append(dict(id=image_id, file_name=frame['image'], height=shape[0], width=shape[1]))
        masks_by_pred = []
        if len(original):
            refiner.set_image(rgb)
        for pi, (coarse, box, score) in enumerate(zip(original, frame['boxes'], frame['scores'], strict=True)):
            masks, route = predict(refiner, gate, coarse, float(score), box, heads,
                                   (rgb, depth), outer, args.fixed_rounds, args.verify_native)
            if set(masks) != set(methods) or any(mask.shape != shape for mask in masks.values()):
                raise ValueError(f'Unexpected method outputs at {key}, prediction {pi}')
            for label, mask in masks.items():
                predictions[label].append(dict(image_id=image_id, category_id=1,
                                               score=float(score), segmentation=evidence.encode(mask)))
            masks_by_pred.append(masks)
            routing.append(dict(frame=key, scene=scene.name, pred_index=pi, score=float(score),
                                attempted=route.attempted, selected=route.selected,
                                head_round=route.selected if route.ownership_inputs is not None else None,
                                stop_reason=('empty_coarse' if not route.attempted else
                                             'rollback' if route.selected < route.attempted else 'max_accepted'),
                                **{f'gain_round{k}': route.gains[k-2] if len(route.gains) >= k-1 else None
                                   for k in range(2, 6)}))

        # Load GT only after every prediction in this frame is fixed.
        target, _ = polygons(scene / 'label-txt' / f'{p.stem}.txt', shape)
        target = target.astype(bool)
        source = open_image(scene / 'label' / p.name) if len(target) else None
        if len(target) != frame['gt_count'] or (source is not None and source.shape != shape):
            raise ValueError(f'GT/cache or source-label mismatch at {key}')
        pairs = {int(gi): int(pi) for gi, pi in frame['pairs'].items()}
        if (len(set(pairs.values())) != len(pairs)
                or any(not (0 <= gi < len(target) and 0 <= pi < len(original)) for gi, pi in pairs.items())):
            raise ValueError(f'Invalid cached GT pairing at {key}')
        for gi, gt in enumerate(target):
            if not gt.any():
                raise ValueError(f'Empty GT instance at {key}, index {gi}')
            seg = evidence.encode(gt)
            coco['annotations'].append(dict(id=len(coco['annotations'])+1, image_id=image_id,
                category_id=1, segmentation=seg, area=int(gt.sum()), bbox=rle.toBbox(seg).tolist(), iscrowd=0))
            pi = pairs.get(gi)
            blank = np.zeros(shape, dtype=bool)
            coarse = blank if pi is None else original[pi]
            masks = dict.fromkeys(methods, blank) if pi is None else masks_by_pred[pi]
            labels = None if pi is None else semantic_labels(source, target, gi)
            row = dict(id=f'{key}_g{gi:03d}', scene=scene.name, frame=key, pred_index=pi,
                       unmatched_gt=int(pi is None))
            for name, mask in masks.items():
                record = instance_evidence(evidence, gt, coarse, coarse, mask, labels)
                row.update({f'{name}_{k[2:]}': v for k, v in record.items() if k.startswith('B_')})
            rows.append(row)
            for start, end in links:
                edits[end] += count_additions(masks[start], masks[end], end, gt, labels)
        matched = set(pairs.values())
        for pi, masks in enumerate(masks_by_pred):
            if pi not in matched:
                for start, end in links:
                    edits[end] += count_additions(masks[start], masks[end], end, None, None)
        if image_id == 1 or image_id % 25 == 0 or image_id == len(frames):
            print(f'Test {image_id}/{len(frames)} frames, {len(routing)} predictions', flush=True)
    if not routing or not rows:
        raise ValueError('No test predictions or no GT; use additional frames for the smoke run')
    return coco, predictions, routing, rows, links, edits


def write_results(out, data, methods):
    coco, predictions, routing, rows, links, edits = data
    evidence.write_csv(out / 'routing.csv', routing)
    evidence.write_csv(out / 'instance_metrics.csv', rows)
    evidence.write_json(out / 'coco_gt.json', coco)
    metrics = {}
    for name in methods:
        print(f'COCO evaluation: {name}', flush=True)
        evidence.write_json(out / f'coco_{name}.json', predictions[name])
        metrics[name] = {**aggregate(rows, name), **evidence.coco_score(coco, predictions[name])}
    evidence.write_csv(out / 'paper_comparison.csv', [dict(group=n, **r) for n, r in metrics.items()])
    table = []
    for name in filter(metrics.__contains__, ABLATORS):
        i = ABLATORS.index(name)
        row = {'group': name, **{f'C{k}': int(i >= k) for k in range(1, 5)}}
        row.update({f'{k}_pct': 100 * metrics[name][k] for k in ('iou', 'precision', 'boundary_iou', 'AP')})
        table.append(row)
    evidence.write_csv(out / 'table2_ablation.csv', table)

    routes = Counter(str(r['selected']) for r in routing)
    for round_no in range(6):
        routes.setdefault(str(round_no), 0)
    calls = sum(r['attempted'] for r in routing)
    selected = sum(r['selected'] for r in routing)
    rounds = []
    round_summary = dict(predictions=len(routing), decoder_calls=calls, selected_by_round=dict(sorted(routes.items())),
                         attempted_fifth_round=sum(r['attempted'] == 5 for r in routing))
    for name in ('A', *(m for m in methods if m.startswith('fixed'))):
        count = calls if name == 'A' else int(name[5:]) * (len(routing) - routes['0'])
        use = selected if name == 'A' else count
        rounds.append(dict(group=name, **{f'{k}_pct': 100 * metrics[name][k]
                          if metrics[name][k] is not None else None
                          for k in ('iou', 'boundary_iou', 'AP', 'detail_proxy_recall')},
                          mean_attempted=count/len(routing), mean_selected=use/len(routing),
                          decoder_calls=count))
    evidence.write_csv(out / 'round_comparison.csv', rounds)
    evidence.write_json(out / 'round_summary.json', round_summary)
    contrasts = [(a, b) for a, b in zip(ABLATORS, ABLATORS[1:]) if a in metrics and b in metrics]
    contrasts += [('A', 'B+')] if 'B+' in metrics else []
    contrasts += [(a, b) for a, b in links if a == 'B+']
    contrasts += [(m, 'A') for m in methods if m.startswith('fixed')]
    paired = {}
    for start, end in contrasts:
        differences = []
        for row in rows:
            c = {'scene': row['scene']}
            for k in METRICS:
                a, b = row[f'{start}_{k}'], row[f'{end}_{k}']
                c[k] = b-a if a is not None and b is not None else None
            differences.append(c)
        paired[f'{start}_to_{end}'] = {
            'AP_delta_pp': (metrics[end]['AP']-metrics[start]['AP'])*100,
            'delta_fp': metrics[end]['fp']-metrics[start]['fp'],
            'delta_fn': metrics[end]['fn']-metrics[start]['fn'],
            'scene_bootstrap': {k: scene_bootstrap(differences, k) for k in METRICS},
        }
    evidence.write_json(out / 'paired_deltas.json', paired)
    if links:
        ledger = []
        for start, end in links:
            true, other, background, ambiguous, unmatched = map(int, edits[end])
            if (metrics[start]['fn']-metrics[end]['fn'] != true
                    or metrics[end]['fp']-metrics[start]['fp'] != other + background + ambiguous):
                raise ValueError(f'Mask metrics disagree with the pixel ledger: {start} → {end}')
            ledger.append(dict(before=start, after=end, **dict(zip(EDIT_KINDS, map(int, edits[end]))),
                               total_added_fp=other+background+ambiguous+unmatched))
        evidence.write_csv(out / 'restoration_pixels.csv', ledger)
        rows_out = []
        for name in ('A', 'B', 'B0', 'B+'):
            fp, fn = metrics[name]['fp'], metrics[name]['fn']
            cost, recovered = fp-metrics['A']['fp'], metrics['A']['fn']-fn
            rows_out.append(dict(group=name, fp_pixels=fp, fn_pixels=fn, net_fp=cost,
                                 net_fn_reduction=recovered, recovery_per_100_fp=(100*recovered/cost if cost > 0 else None)))
        evidence.write_csv(out / 'recovery_tradeoff.csv', rows_out)
    evidence.write_json(out / 'summary.json', dict(metrics=metrics, rounds=round_summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--mode', choices=('refine', 'inner', 'full'), default='full')
    parser.add_argument('--phoenix-source', type=Path)
    parser.add_argument('--base-head', type=Path)
    parser.add_argument('--hard-head', type=Path)
    parser.add_argument('--fixed-rounds', nargs='*', type=int, choices=range(1, 6), default=[5])
    parser.add_argument('--limit-frames', type=int, default=0)
    parser.add_argument('--verify-native', action='store_true', help='Small smoke run only')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.out = (args.root / args.out).resolve()
    for field in ('base_head', 'hard_head', 'phoenix_source'):
        path = getattr(args, field)
        if path is not None:
            setattr(args, field, (args.root / path).resolve())
    args.fixed_rounds = sorted(set(args.fixed_rounds))
    if args.limit_frames < 0 or (args.verify_native and not 0 < args.limit_frames <= 10):
        parser.error('Use --verify-native with a frame limit between 1 and 10')
    if args.out.exists():
        parser.error(f'Output directory already exists: {args.out}')
    mode = args.mode
    gate_path = WEIGHTS / 'rollback_gate_val5.json'
    gate = Gate(gate_path)
    source = evidence.locate_phoenix(args.root, args.phoenix_source)
    frames, scenes, identity = load_test(args.root, gate, source, args.limit_frames, mode == 'full')
    states, head_source = head_pair(args.root, args, identity) if mode != 'refine' else (None, None)
    models, thresholds, outer_source = load_outer(scenes['test']) if mode == 'full' else (None, None, None)
    print(f'Preflight OK: {len(frames)} test frames, {sum(len(f["scores"]) for f in frames)} predictions, '
          f'head pair: {head_source["source"] if head_source else "none"}', flush=True)
    if args.preflight:
        return
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in the active Python environment')
    _, extractor, _ = open_a(args.root, args.device, helpers=HERE / 'support', phoenix_source=source)
    heads = None
    if states is not None:
        objects = []
        for state in states:
            head = OwnershipHead().to(args.device)
            head.load_state_dict(state['head_state'])
            objects.extend((head.eval(), state['record']['head']))
        heads = tuple(objects)
    methods = list(ABLATORS if heads is not None else ABLATORS[:2])
    if mode == 'full':
        methods.extend(OUTSIDE)
    methods.extend(f'fixed{r}' for r in args.fixed_rounds)
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = {**identity, 'split': 'test', 'smoke': bool(args.limit_frames), 'mode': mode,
                'frames': len(frames), 'gt_instances': sum(f['gt_count'] for f in frames),
                'scenes': sorted(scenes['test']), 'phoenix_source': str(source),
                'strategy': 'adaptive_rollback5', 'gate_sha256': evidence.sha(gate_path),
                'gate': gate.metadata, 'fixed_controls': args.fixed_rounds,
                'ownership_heads': head_source, 'inner_rule': {'radius': 4, 'target_threshold': .85},
                'outside_heads': outer_source, 'groups': methods,
                'script_sha256': {p.name: evidence.sha(p) for p in
                    (Path(__file__), HERE / 'adaptive_round.py', HERE / 'support/gate.py')}}
    evidence.write_json(args.out / 'protocol.json', protocol)
    with threadpool_limits(limits=1) if outer_source else nullcontext():
        data = evaluate_frames(args, frames, methods, extractor.refiner, gate, heads,
                               (models, thresholds) if outer_source else None)
    write_results(args.out, data, methods)
    (args.out / 'COMPLETE').write_text('ok\n', encoding='utf-8')
    print(f'COMPLETE: {args.out}', flush=True)


if __name__ == '__main__':
    main()
