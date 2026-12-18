"""Fit the 4→5 comparator from archived validation masks and preserve the first three forests."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from common import mask, sha
from evidence_metrics import band
from gate import Gate, encode_mask, pair_features


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def key_for_rle(encoded):
    return {'size': list(encoded['size']), 'counts': encoded['counts'].decode('ascii')}


def training_pairs(root, original):
    val4 = root / 'run-phoenix/A_iter4_val_v1'
    archive = root / 'run-phoenix/phoenix_baseline_v1/val_20261122_161727'
    val5 = archive / 'step_001000'
    manifest = root / 'run-phoenix/phoenix_baseline_v1/data/data.jsonl'
    archive_spec, val5_spec = read(archive / 'protocol.json'), read(val5 / 'summary.json')
    identity = original.metadata['checkpoint_sha256']
    if (archive_spec['split'], archive_spec['iterations'], archive_spec['manifest_sha256']) != ('val', 5, sha(manifest)):
        raise ValueError('The archived fifth-round validation input differs from its manifest')
    if (val5_spec['config']['split'], val5_spec['config']['iters'], val5_spec['checkpoint_sha256']) != ('val', 5, identity):
        raise ValueError('The archived masks do not belong to round 5 of the frozen Phoenix A on validation')
    for filename, expected in original.metadata['source_sha256'][3].items():
        if sha(val4 / filename) != expected:
            raise ValueError(f'Validation round 4 differs from the original gate input: {filename}')
    protocol4 = read(val4 / 'protocol.json')
    if (protocol4['split'], protocol4['iterations'], protocol4['checkpoint_sha256']) != ('val', 4, identity):
        raise ValueError('Expected validation round 4 from the same checkpoint')
    if sorted(protocol4['scenes']['val']) != original.metadata['fit_scenes']:
        raise ValueError('Current and original gate training scenes differ')

    entries = [json.loads(line) for line in manifest.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    samples = {entry['id']: entry for entry in entries if entry['split'] == 'val'}
    archives = read(val5 / 'instances.json')
    records = {entry['id']: entry for entry in archives}
    if len(records) != len(archives) or set(records) != set(samples):
        raise ValueError('Archived round 5 IDs do not match the validation manifest')
    coco = read(val4 / 'coco_gt.json')
    image_keys = {row['id']: f"{Path(row['file_name']).parents[1].name}_{Path(row['file_name']).stem}"
                  for row in coco['images']}
    targets = {key: [] for key in image_keys.values()}
    for annotation in coco['annotations']:
        targets[image_keys[annotation['image_id']]].append(annotation['segmentation'])
    predictions = {}
    for coarse, refined in zip(read(val4 / 'coco_before.json'), read(val4 / 'coco_after.json'), strict=True):
        if (coarse['image_id'], coarse['score']) != (refined['image_id'], refined['score']):
            raise ValueError('Round 4 prediction order changed')
        predictions.setdefault(image_keys[coarse['image_id']], []).append((coarse, refined))

    features, labels, mask_hashes = [], [], {}
    with (val4 / 'instance_metrics.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if not row['pred_index'] or int(row['before_tp']) + int(row['before_fp']) == 0:
                continue
            instance, frame, index = row['id'], row['frame'], int(row['pred_index'])
            sample, record = samples[instance], records[instance]
            gt_index = int(row['gt_index'])
            if (sample['gt_index'], sample['pred_index'], sample['scene'], record['scene']) != (
                    gt_index, index, row['scene'], row['scene']):
                raise ValueError(f'Archived pair disagrees at {instance}')
            original_mask, round4 = predictions[frame][index]
            coarse = mask(manifest.parent / sample['coarse'])
            gt = mask(manifest.parent / sample['gt'])
            if (key_for_rle(encode_mask(coarse)) != original_mask['segmentation'] or
                    key_for_rle(encode_mask(gt)) != targets[frame][gt_index]):
                raise ValueError(f'Archived coarse mask or truth differs at {instance}')
            round5_path = val5 / record['mask']
            candidate = mask(round5_path)
            if (candidate.shape != gt.shape or int((gt & candidate).sum()) != record['after']['tp'] or
                    int((~gt & candidate).sum()) != record['after']['fp']):
                raise ValueError(f'Archived round 5 metrics disagree at {instance}')
            gt_band, candidate_band = band(gt), band(candidate)
            score5 = (gt_band & candidate_band).sum() / max(1, (gt_band | candidate_band).sum())
            features.append(pair_features(round4['score'], round4['segmentation'], encode_mask(candidate)))
            labels.append(score5 - float(row['after_boundary_iou']))
            mask_hashes[instance] = sha(round5_path)

    if len(labels) != original.metadata['fit_instances']:
        raise ValueError('The fifth comparator must use the same eligible validation instances as the original gate')
    return np.asarray(features), np.asarray(labels), {
        'validation_archive_protocol_sha256': sha(archive / 'protocol.json'),
        'validation_instances_sha256': sha(val5 / 'instances.json'),
        'validation_round5_mask_sha256': mask_hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--parent-gate', type=Path, default=Path(__file__).with_name('rollback_gate_val.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    original = Gate(args.parent_gate)
    if original.max_rounds != 4:
        parser.error('Expected the original four-round gate')
    x, y, source = training_pairs(args.root.resolve(), original)
    forest = RandomForestRegressor(n_estimators=160, min_samples_leaf=16, random_state=17, n_jobs=1)
    forest.fit(x, y)
    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        trees.append([
            [int(f), float(t), int(l), int(r)] if l >= 0 else [-1, float(v[0, 0])]
            for f, t, l, r, v in zip(tree.feature, tree.threshold, tree.children_left,
                                     tree.children_right, tree.value, strict=True)
        ])
    payload = {
        'metadata': dict(original.metadata, max_rounds=5, parent_gate_sha256=sha(args.parent_gate),
                         round5_fit_instances=len(y), round5_source=source),
        'forests': dict(original.forests, **{'5': trees}),
    }
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, separators=(',', ':'))
    frozen = Gate(args.out)
    np.testing.assert_allclose([frozen.predict(5, row) for row in x], forest.predict(x), rtol=0, atol=1e-12)
    print(f'Trained round 5 using {len(y)} validation instances. Saved {args.out}')


if __name__ == '__main__':
    main()
