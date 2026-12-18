"""Compare the original adaptive B+ with three mechanism ablations and a binary ownership head."""

import argparse
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
from uuid import uuid4


BINARY_GROUP = 'B+_binary'
GROUPS = ('B+', 'without_keep', 'without_hard_loss', 'without_conservative_screen', BINARY_GROUP)
KEEP_KEYS = ('keep_weight', 'detail_keep_weight')
IDENTITY_KEYS = ('a_sha256', 'refiner_sha256', 'frontend_sha256')
TRAIN_KEYS = ('seed', 'epochs', 'lr', 'accum', 'train_frames', 'train_instances')
DISPLAY_SCORES = ('iou', 'boundary_iou', 'AP', 'detail_proxy_recall', 'coarse_correct_retention',
                  'coarse_detail_retention')
DISPLAY_COUNTS = ('fp', 'fn', 'restored_target', 'added_other_instance', 'added_background',
                  'added_ambiguous', 'added_unmatched_prediction')
TRAIN_DATA = Path('run-phoenix/phoenix_baseline_v1/data')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def require_values(given, expected, name):
    for key, value in expected.items():
        if given.get(key) != value:
            raise ValueError(f'{name}: {key} expected {value!r}, got {given.get(key)!r}')


def find_checkpoint(paths, digest, sha):
    for path in paths:
        if path.is_file() and sha(path) == digest:
            return path
    raise FileNotFoundError(f'Original checkpoint with SHA-256 {digest} not found in: {paths}')


def load_inputs(args, cascade):
    sha = cascade.evidence.sha
    reference_file = args.reference / 'protocol.json'
    reference = read(reference_file)
    require_values(reference, {'split': 'test', 'smoke': False, 'strategy': 'adaptive_rollback5',
                               'inner_rule': {'radius': 4, 'target_threshold': .85}}, 'previous run')
    if not (args.reference / 'COMPLETE').is_file() or not {'A', 'B+'} <= set(reference['groups']):
        raise ValueError('The reference must be the completed adaptive test run containing A and B+.')
    for filename in ('coco_gt.json', 'coco_A.json', 'coco_B+.json'):
        if not (args.reference / filename).is_file():
            raise FileNotFoundError(args.reference / filename)

    gate_path = args.cascade / 'weights/rollback_gate_val5.json'
    require_values(reference, {'gate_sha256': sha(gate_path)}, 'five-round gate')
    gate = cascade.Gate(gate_path)
    source = cascade.evidence.locate_phoenix(args.root, args.phoenix_source)
    frames, scenes, identity = cascade.load_test(args.root, gate, source, 0, False)
    require_values(reference, {**identity, 'scenes': sorted(scenes['test']), 'frames': len(frames),
                               'gt_instances': sum(f['gt_count'] for f in frames)}, 'test inputs')

    old_heads = reference['ownership_heads']
    runs = ('run-phoenix-test', 'run-phoenix')
    base_paths = [args.base_head] if args.base_head else [
        Path(old_heads['base_path']), *(args.root / r / 'A_ownership_v1/train/head.pt' for r in runs),
        args.cascade / 'weights/base_with_keep.pt',
    ]
    full_paths = [args.full_head] if args.full_head else [
        Path(old_heads['hard_path']), args.cascade / 'weights/hardneg_original.pt',
        *(args.root / r / 'A_ownership_v2_hardneg/train/head.pt' for r in runs),
        args.cascade / 'weights/hardneg_with_keep.pt',
    ]
    base_path = find_checkpoint(base_paths, old_heads['base_sha256'], sha)
    full_path = find_checkpoint(full_paths, old_heads['hard_sha256'], sha)
    base, full = (cascade.torch.load(p, map_location='cpu', weights_only=True)['record']
                  for p in (base_path, full_path))
    common = {k: identity[k] for k in IDENTITY_KEYS} | {
        'classes': list(cascade.CLASSES), 'iterations': 2, 'smoke': False,
        'train_manifest_sha256': sha(args.root / TRAIN_DATA / 'data.jsonl'),
    }
    require_values(base, common, 'original B')
    require_values(full, common | {'parent_head_sha256': old_heads['base_sha256']}, 'original B+')
    require_values(full['training'], {'hard_weight': .5}, 'original B+ hard loss')
    require_values(full['head'], {'box_margin': .10, 'target_threshold': .50}, 'original B+ settings')

    protocol = {**identity, 'split': 'test', 'smoke': False, 'strategy': reference['strategy'],
                'gate_sha256': sha(gate_path), 'frames': len(frames), 'gt_instances': reference['gt_instances'],
                'reference': str(args.reference), 'reference_protocol_sha256': sha(reference_file),
                'original_base_head_sha256': old_heads['base_sha256'],
                'original_full_head_sha256': old_heads['hard_sha256'], 'groups': list(GROUPS),
                'inner_rule': reference['inner_rule'], 'relaxed_rule': {'radius': None, 'target_threshold': .50}}
    return frames, gate, source, base_path, full_path, base, full, common, protocol


def budget(record):
    return {key: record['training'][key] for key in TRAIN_KEYS}


def run_training_stage(trainer, args, source, directory, recipe, expected_record, overrides, parent=None,
                       supervision=None):
    def check(path):
        state = trainer.torch.load(path / 'head.pt', map_location='cpu', weights_only=True)
        require_values(state['record'], expected_record, str(path))
        require_values(state['record']['training'], recipe, str(path))
        if supervision is not None:
            require_values(read(path / 'supervision.json'), supervision, str(path))

    if directory.is_dir():
        check(directory)
        return directory / 'head.pt'
    if args.stage == 'eval':
        raise FileNotFoundError(f'Run --stage train first. Missing {directory}')
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.with_name(f'{directory.name}.partial-{uuid4().hex[:8]}')
    cli = [trainer.__file__, '--root', args.root, '--out', staging, '--device', args.device,
           '--helpers', args.cascade / 'support', '--phoenix-source', source]
    for key in ('seed', 'epochs', 'lr', 'accum'):
        cli.extend((f'--{key}', recipe[key]))
    if parent is not None:
        cli.extend(('--head', parent))
    print(f'Training {directory.name}', flush=True)
    with patch.multiple(trainer, **overrides), patch.object(sys, 'argv', list(map(str, cli))):
        trainer.main()
    if supervision is not None:
        (staging / 'supervision.json').write_text(json.dumps(supervision, indent=2) + '\n', encoding='utf-8')
    check(staging)
    staging.rename(directory)
    return directory / 'head.pt'


def get_ablation_heads(args, cascade, locked):
    import binary_ownership

    _, _, source, base_path, full_path, base, full, common, _ = locked
    sha = cascade.evidence.sha
    base_trainer = importlib.import_module('train_a_ownership')
    hard_trainer = importlib.import_module(args.hard_trainer.stem)
    if Path(hard_trainer.__file__).resolve() != args.hard_trainer.resolve():
        raise ValueError(f'Unexpected fine-tuning script: {hard_trainer.__file__}')
    hard_defaults = {'hard_region': full['training']['hard_region'], 'hard_weight': .5}
    zero_keep = dict.fromkeys(KEEP_KEYS, 0.0)
    base_config = dict(base['head'], **zero_keep)
    without_keep_base = run_training_stage(
        base_trainer, args, source, args.out / 'train/without_keep_base', budget(base),
        common | {'head': base_config}, {'DEFAULTS': base_config},
    )
    without_keep = run_training_stage(
        hard_trainer, args, source, args.out / 'train/without_keep_hard', budget(full) | hard_defaults,
        common | {'head': dict(full['head'], **zero_keep), 'parent_head_sha256': sha(without_keep_base)},
        {'KEEP_WEIGHT': 0.0, 'DETAIL_WEIGHT': 0.0, 'HARD_WEIGHT': .5}, parent=without_keep_base,
    )
    without_hard = run_training_stage(
        hard_trainer, args, source, args.out / 'train/without_hard_loss',
        budget(full) | hard_defaults | {'hard_weight': 0.0},
        common | {'head': full['head'], 'parent_head_sha256': sha(base_path)},
        {'KEEP_WEIGHT': full['head']['keep_weight'], 'DETAIL_WEIGHT': full['head']['detail_keep_weight'],
         'HARD_WEIGHT': 0.0}, parent=base_path,
    )
    binary_supervision = binary_ownership.SUPERVISION | {'source_sha256': sha(Path(binary_ownership.__file__))}
    binary_base = run_training_stage(
        base_trainer, args, source, args.out / 'train/binary_base', budget(base),
        common | {'head': base['head']}, {'DEFAULTS': base['head'], 'objective': binary_ownership.objective},
        supervision=binary_supervision,
    )
    binary = run_training_stage(
        hard_trainer, args, source, args.out / 'train/binary_hard', budget(full) | hard_defaults,
        common | {'head': full['head'], 'parent_head_sha256': sha(binary_base)},
        {'KEEP_WEIGHT': full['head']['keep_weight'], 'DETAIL_WEIGHT': full['head']['detail_keep_weight'],
         'HARD_WEIGHT': full['training']['hard_weight'], 'objective': binary_ownership.objective,
         'hard_region_loss': binary_ownership.hard_region_loss},
        parent=binary_base, supervision=binary_supervision,
    )
    return {'B+': full_path, 'without_keep': without_keep, 'without_hard_loss': without_hard,
            'without_conservative_screen': full_path, BINARY_GROUP: binary}


def relaxed_union(anchor, coarse, probabilities, roi):
    """Same candidate domain and anchor as B+, with no distance and a 0.50 score cutoff."""
    if not anchor.any():
        return anchor
    x0, y0, x1, y1 = roi
    region = (slice(y0, y1), slice(x0, x1))
    mask = anchor.copy()
    mask[region] |= coarse[region] & (probabilities[region] >= .50)
    return mask


def predict_all(cascade, roi_box, refiner, gate, coarse, score, box, heads):
    route = cascade.run_adaptive(refiner, coarse, score, gate, need_features=True)
    masks = dict.fromkeys(('A', *GROUPS), route.mask)
    if not coarse.any():
        return masks, route
    host = argparse.Namespace(refiner=refiner)
    for group, (head, config) in heads.items():
        probability = head(host, *route.ownership_inputs, config)[0].sigmoid().cpu().numpy()
        strict, _ = cascade.make_masks(route.mask, coarse, probability, box, config, (cascade.RULE,))
        masks[group] = strict[cascade.RULE.name]
        if group == 'B+':
            roi = roi_box(box, coarse.shape, config['box_margin'])
            relaxed = relaxed_union(route.mask, coarse, probability, roi)
            if (masks[group] & ~relaxed).any():
                raise ValueError('Relaxing the candidate screen removed accepted pixels')
            masks['without_conservative_screen'] = relaxed
    return masks, route


def replay_reference(reference, coco, predictions):
    if coco != read(reference / 'coco_gt.json'):
        raise ValueError('Test annotations differ from the original result.')
    replay = {}
    for group in ('A', 'B+'):
        old, new = read(reference / f'coco_{group}.json'), predictions[group]
        if len(old) != len(new):
            raise ValueError(f'{group}: detection count changed from the original result.')
        for left, right in zip(old, new):
            require_values(right, {k: left[k] for k in ('image_id', 'category_id', 'score')}, group)
        mismatches = sum(left['segmentation'] != right['segmentation'] for left, right in zip(old, new))
        replay[group] = {'predictions': len(new), 'mask_mismatches': mismatches, 'exact': mismatches == 0}
    return replay


def difference(full, variant):
    return None if full is None or variant is None else full - variant


def write_results(cascade, out, data, reference):
    coco, predictions, routes, rows, _, _ = data
    evidence = cascade.evidence
    replay = replay_reference(reference, coco, predictions)
    evidence.write_json(out / 'reference_replay.json', replay)
    evidence.write_csv(out / 'routing.csv', routes)
    evidence.write_csv(out / 'instance_metrics.csv', rows)
    evidence.write_json(out / 'coco_gt.json', coco)
    metrics = {}
    for group, preds in predictions.items():
        metrics[group] = cascade.aggregate(rows, group) | evidence.coco_score(coco, preds)
        evidence.write_json(out / f'coco_{group}.json', preds)
    evidence.write_csv(out / 'all_metrics.csv', [dict(group=group, **value) for group, value in metrics.items()])

    matched = {(row['frame'], row['pred_index']) for row in rows if not row['unmatched_gt']}
    unmatched = [i for i, route in enumerate(routes) if (route['frame'], route['pred_index']) not in matched]
    ledger, table, deltas = [], [], []
    paired = {}
    anchor = metrics['A']
    for group in GROUPS:
        score = metrics[group]
        counts = {kind: score[metric] - anchor[metric] for kind, metric in (
            ('added_other_instance', 'other_fp'), ('added_background', 'background_fp'),
            ('added_ambiguous', 'unassigned_fp'))}
        counts['restored_target'] = anchor['fn'] - score['fn']
        counts['added_unmatched_prediction'] = sum(
            int(cascade.rle.area(predictions[group][i]['segmentation'])) -
            int(cascade.rle.area(predictions['A'][i]['segmentation'])) for i in unmatched)
        if (min(counts.values()) < 0 or score['fp'] - anchor['fp'] !=
                sum(counts[k] for k in ('added_other_instance', 'added_background', 'added_ambiguous'))):
            raise ValueError(f'Invalid add-only restoration accounting: {group}')
        ledger.append(dict(group=group, **counts))
        table.append(dict(group=group, **{f'{k}_pct': 100 * score[k] for k in DISPLAY_SCORES},
                          fp=score['fp'], fn=score['fn'], **counts))
        if group != 'B+':
            delta = {k: table[0][k] - table[-1][k]
                     for k in (*(f'{m}_pct' for m in DISPLAY_SCORES), *DISPLAY_COUNTS)}
            deltas.append(dict(contrast=f'B+ minus {group}', **delta))
            sample = [dict(scene=row['scene'], **{key: difference(row[f'B+_{key}'], row[f'{group}_{key}'])
                           for key in cascade.METRICS}) for row in rows]
            paired[group] = {'delta': delta, 'scene_bootstrap_proportions': {
                key: cascade.scene_bootstrap(sample, key) for key in cascade.METRICS}}
    evidence.write_csv(out / 'ablation_results.csv', table)
    evidence.write_csv(out / 'binary_vs_three.csv', [row for row in table if row['group'] in ('B+', BINARY_GROUP)])
    evidence.write_csv(out / 'component_deltas.csv', deltas)
    evidence.write_csv(out / 'restoration_pixels.csv', ledger)
    evidence.write_json(out / 'paired_deltas.json', paired)
    if not all(item['exact'] for item in replay.values()):
        print('Reference mask replay differs. Use the arms of this run together; see reference_replay.json.',
              flush=True)


def evaluate(args, cascade, locked, paths):
    from refine_common_source import roi_box

    frames, gate, source, _, _, _, _, _, protocol = locked
    _, extractor, _ = cascade.open_a(args.root, args.device, args.cascade / 'support', source)
    heads = {}
    for name in (group for group in GROUPS if group != 'without_conservative_screen'):
        state = cascade.torch.load(paths[name], map_location='cpu', weights_only=True)
        head = cascade.OwnershipHead().to(args.device)
        head.load_state_dict(state['head_state'])
        heads[name] = (head.eval(), state['record']['head'])

    @cascade.torch.no_grad()
    def predict(refiner, gate, coarse, score, box, *_):
        masks, route = predict_all(cascade, roi_box, refiner, gate, coarse, score, box, heads)
        if any((route.mask & ~mask).any() for mask in masks.values()):
            raise ValueError('An ablation removed pixels from the shared A mask.')
        return masks, route

    out = args.out / f'test.partial-{uuid4().hex[:8]}'
    out.mkdir()
    cascade.evidence.write_json(out / 'protocol.json', protocol | {
        'head_sha256': {key: cascade.evidence.sha(path) for key, path in paths.items()},
        'binary_supervision': read(paths[BINARY_GROUP].parent / 'supervision.json'),
        'source_sha256': {str(path): cascade.evidence.sha(path) for path in (
            Path(__file__), Path(__file__).with_name('binary_ownership.py'),
            args.cascade / 'run_adaptive5_cascade.py', args.cascade / 'adaptive_round.py',
            args.cascade / 'support/gate.py', args.cascade / 'support/train_a_ownership.py', args.hard_trainer)},
    })
    eval_args = argparse.Namespace(root=args.root, fixed_rounds=[], verify_native=False)
    with patch.object(cascade, 'predict', predict):
        data = cascade.evaluate_frames(eval_args, frames, ('A', *GROUPS), extractor.refiner, gate, None, None)
    write_results(cascade, out, data, args.reference)
    (out / 'COMPLETE').write_text('ok\n', encoding='utf-8')
    out.rename(args.out / 'test')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--stage', choices=('preflight', 'train', 'eval', 'all'), default='all')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cascade', type=Path, default=Path('external/phoenix_adaptive5_cascade'))
    parser.add_argument('--hard-trainer', type=Path,
                        default=Path('external/phoenix_a_iter2_test/train_a_ownership_v2_hardneg.py'))
    parser.add_argument('--reference', type=Path, default=Path('run-phoenix-test/phoenix_adaptive5_cascade_test_v1'))
    parser.add_argument('--base-head', type=Path)
    parser.add_argument('--full-head', type=Path)
    parser.add_argument('--phoenix-source', type=Path)
    args = parser.parse_args()
    args.root = args.root.resolve()
    for key in ('out', 'cascade', 'hard_trainer', 'reference', 'base_head', 'full_head', 'phoenix_source'):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, (args.root / path).resolve())
    for path in (args.cascade / 'run_adaptive5_cascade.py', args.hard_trainer):
        if not path.is_file():
            raise FileNotFoundError(path)
    sys.path[:0] = [str(args.cascade), str(args.hard_trainer.parent)]
    cascade = importlib.import_module('run_adaptive5_cascade')
    locked = load_inputs(args, cascade)
    print(f'Locked {len(locked[0])} test frames and original B/B+ checkpoints.', flush=True)
    if args.stage == 'preflight':
        return
    if args.device.startswith('cuda') and not cascade.torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in the active Python environment.')
    if args.out == args.reference or (args.out / 'test').exists():
        raise FileExistsError(f'Choose a new output directory: {args.out}')
    paths = get_ablation_heads(args, cascade, locked)
    if args.stage != 'train':
        evaluate(args, cascade, locked, paths)
    print(f'COMPLETE ({args.stage}): {args.out}', flush=True)


if __name__ == '__main__':
    main()
