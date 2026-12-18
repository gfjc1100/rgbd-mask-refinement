"""Run the missing Phoenix A test controls and export both manuscript tables."""

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
import json
import math
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import sha
from evaluate_iterations import EXPECTED, locate_phoenix
from validate_four import run, write_csv, write_json


HERE = Path(__file__).resolve().parent
ROUNDS = (1, 3, 4)
TEST_CACHE = Path('run-modify/instance_diagnostics_seed0_v3/test_cache')
REFERENCE = Path('run-phoenix-test/phoenix_adaptive5_cascade_test_v1')
GATE_SHA256 = '2383e260f07aeb7153c26cd6d8c5875f7a190672969180a0feeae2496cb109b2'
N_FRAMES, N_GT, N_PREDICTIONS, N_SCENES = 500, 590, 615, 10
N_RESAMPLES, SEED = 2000, 20261122


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def index_gt(folder):
    rows = read_csv(folder / 'instance_metrics.csv')
    index = {row['id']: row for row in rows}
    require(len(rows) == len(index) == N_GT, f'{folder}: expected {N_GT} unique GT records')
    return index


def index_routes(folder):
    rows = read_csv(folder / 'routing.csv')
    index = {(row['scene'], row['frame'], int(row['pred_index'])): row for row in rows}
    require(len(rows) == len(index) == N_PREDICTIONS,
            f'{folder}: expected {N_PREDICTIONS} unique prediction routes')
    return index


def prediction_order(records):
    return [(record['image_id'], record['category_id'], record['score']) for record in records]


def load_reference(folder):
    require((folder / 'COMPLETE').is_file(), f'Completed adaptive test archive not found: {folder}')
    protocol = read_json(folder / 'protocol.json')
    expected = {'split': 'test', 'smoke': False, 'frames': N_FRAMES, 'gt_instances': N_GT,
                'strategy': 'adaptive_rollback5', 'a_sha256': EXPECTED, 'gate_sha256': GATE_SHA256}
    for key, value in expected.items():
        require(protocol.get(key) == value, f'{folder}: unexpected adaptive protocol field {key}')
    require('A' in protocol['groups'] and len(set(protocol['scenes'])) == N_SCENES,
            f'{folder}: expected group A and {N_SCENES} test scenes')
    ground_truth = read_json(folder / 'coco_gt.json')
    require(len(ground_truth['images']) == N_FRAMES and len(ground_truth['annotations']) == N_GT,
            f'{folder}: unexpected image or GT count in COCO data')
    coarse = read_json(folder / 'coco_0.json')
    adaptive = read_json(folder / 'coco_A.json')
    require(len(coarse) == N_PREDICTIONS and prediction_order(coarse) == prediction_order(adaptive),
            f'{folder}: group A used a different prediction list or confidence scores')
    routing = index_routes(folder)
    for route in routing.values():
        attempted, selected = int(route['attempted']), int(route['selected'])
        require(0 <= selected <= attempted <= 5 and (selected == 0) == (attempted == 0),
                f'{folder}: invalid adaptive route')
    report = next(row for row in read_csv(folder / 'round_comparison.csv') if row['group'] == 'A')
    calls = sum(int(row['attempted']) for row in routing.values())
    require(calls == int(report['decoder_calls']), f'{folder}: adaptive decoder counts disagree')
    return {'folder': folder, 'protocol': protocol, 'ground_truth': ground_truth, 'coarse': coarse,
            'predictions': adaptive, 'gt_rows': index_gt(folder), 'routes': routing,
            'decoder_calls': calls, 'boundary': float(report['boundary_iou_pct']) / 100,
            'ap': float(report['AP_pct']) / 100}


def validate_fixed(folder, rounds, ref):
    protocol = read_json(folder / 'protocol.json')
    expected = {'split': 'test', 'smoke': False, 'frames': N_FRAMES, 'iterations': rounds,
                'strategy': f'fixed{rounds}'}
    for key, value in expected.items():
        require(protocol.get(key) == value, f'{folder}: unexpected fixed-round protocol field {key}')
    reference = ref['protocol']
    for key, reference_key in [('checkpoint_sha256', 'a_sha256'), ('refiner_sha256', 'refiner_sha256'),
                               ('cache_frames_sha256', 'cache_frames_sha256')]:
        require(protocol[key] == reference[reference_key], f'{folder}: {key} changed')
    require(protocol['frontend']['baseline_sha256'] == reference['frontend_sha256'],
            f'{folder}: frontend checkpoint changed')
    require(sorted(protocol['scenes']['test']) == sorted(reference['scenes']),
            f'{folder}: test scenes changed')
    require(read_json(folder / 'coco_gt.json') == ref['ground_truth'], f'{folder}: COCO GT changed')
    require(read_json(folder / 'coco_before.json') == ref['coarse'],
            f'{folder}: frozen coarse masks, scores, or frame order changed')
    predictions = read_json(folder / 'coco_after.json')
    require(prediction_order(predictions) == prediction_order(ref['predictions']),
            f'{folder}: prediction ordering or confidence changed')
    gt_rows = index_gt(folder)
    require(gt_rows.keys() == ref['gt_rows'].keys(), f'{folder}: GT instance identifiers changed')
    for key, row in gt_rows.items():
        baseline = ref['gt_rows'][key]
        require(all(row[field] == baseline[field] for field in ('scene', 'frame', 'pred_index', 'unmatched_gt')),
                f'{folder}: frozen GT pairing changed at {key}')
        require(math.isclose(float(row['before_boundary_iou']), float(baseline['0_boundary_iou']),
                             rel_tol=0, abs_tol=1e-12),
                f'{folder}: coarse Boundary IoU changed at {key}')
    routing = index_routes(folder)
    require(routing.keys() == ref['routes'].keys(), f'{folder}: prediction route identifiers changed')
    for key, route in routing.items():
        attempts = rounds if int(ref['routes'][key]['attempted']) else 0
        require(int(route['attempted']) == int(route['selected']) == attempts,
                f'{folder}: unexpected fixed-round routing at {key}')
    after = next(row for row in read_csv(folder / 'paper_comparison.csv') if row['stage'] == 'after')
    require(int(after['instances']) == N_GT, f'{folder}: metric denominator changed')
    return {'folder': folder, 'predictions': predictions, 'gt_rows': gt_rows,
            'decoder_calls': sum(int(row['attempted']) for row in routing.values()),
            'boundary': float(after['boundary_iou']), 'ap': float(after['AP'])}


def resampled_ap(gt, predictions, image_ids, image_draws):
    """Cache original per-image COCO matches, then globally rerank each resample."""
    with redirect_stdout(io.StringIO()):
        evaluation = COCOeval(gt, gt.loadRes([dict(record) for record in predictions]), 'segm')
        evaluation.evaluate()
    # COCOeval stores results by category, then area range, then sorted image ID.
    require(len(evaluation.params.catIds) == 1 and evaluation.params.maxDets[-1] == 100,
            'Expected the single-category, all-area, maxDets=100 evaluation')
    matches = evaluation.evalImgs[:len(image_ids)]
    width = max(len(row['dtScores']) for row in matches if row is not None)
    image_to_detections = np.full((len(image_ids), width), -1, dtype=int)
    positives = np.zeros(len(image_ids), dtype=int)
    scores, true_positives, false_positives = [], [], []
    for index, (image_id, row) in enumerate(zip(image_ids, matches, strict=True)):
        if row is None:
            continue
        require(row['image_id'] == image_id, 'COCO evaluation frame order changed')
        start = len(scores)
        scores.extend(row['dtScores'])
        image_to_detections[index, :len(row['dtScores'])] = np.arange(start, len(scores))
        positives[index] = np.count_nonzero(~np.asarray(row['gtIgnore'], dtype=bool))
        keep = ~np.asarray(row['dtIgnore'], dtype=bool)
        true_positives.extend(((row['dtMatches'] > 0) & keep).T)
        false_positives.extend(((row['dtMatches'] == 0) & keep).T)

    scores = np.asarray(scores)
    true_positives, false_positives = np.asarray(true_positives).T, np.asarray(false_positives).T
    recall_levels = evaluation.params.recThrs
    estimates = []
    for draw in image_draws:
        denominator = int(positives[draw].sum())
        require(denominator > 0, 'A resample had no eligible GT')
        detections = image_to_detections[draw].ravel()
        detections = detections[detections >= 0]
        ranked = detections[np.argsort(-scores[detections], kind='stable')]
        tp = np.cumsum(true_positives[:, ranked], axis=1)
        fp = np.cumsum(false_positives[:, ranked], axis=1)
        precision = tp / (tp + fp + np.spacing(1))
        envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        interpolated = np.zeros((len(tp), len(recall_levels)))
        for threshold, (matched, values) in enumerate(zip(tp, envelope, strict=True)):
            positions = np.searchsorted(matched / denominator, recall_levels, side='left')
            valid = positions < len(matched)
            interpolated[threshold, valid] = values[positions[valid]]
        estimates.append(interpolated.mean())
    return np.asarray(estimates)


def estimate_metrics(record, boundary_key, gt, image_ids, image_draws, scenes, weights, scene_n):
    boundary_sums = np.zeros(len(scenes))
    for row in record['gt_rows'].values():
        boundary_sums[scenes.index(row['scene'])] += float(row[boundary_key])
    boundary = (weights @ boundary_sums) / (weights @ scene_n)
    ap = resampled_ap(gt, record['predictions'], image_ids, image_draws)
    for name, value, archived in [('Boundary IoU', boundary[0], record['boundary']),
                                  ('Mask AP50–95', ap[0], record['ap'])]:
        require(math.isclose(value, archived, rel_tol=0, abs_tol=1e-10),
                f"{record['folder']}: computed {name} disagrees with the full-test report")
    return boundary, ap, boundary_sums


def paired_summary(delta):
    values = delta * 100
    bootstrap = values[1:1 + N_RESAMPLES]
    leave_one_out = values[1 + N_RESAMPLES:]
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {'delta_pp': float(values[0]), 'ci95_low_pp': float(low), 'ci95_high_pp': float(high),
            'loo_min_pp': float(leave_one_out.min()), 'loo_max_pp': float(leave_one_out.max())}


def make_tables(ref, fixed, out):
    gt = COCO()
    gt.dataset = deepcopy(ref['ground_truth'])
    with redirect_stdout(io.StringIO()):
        gt.createIndex()
    image_ids = sorted(gt.getImgIds())
    image_scenes = [PurePosixPath(gt.imgs[i]['file_name'].replace('\\', '/')).parts[-3]
                    for i in image_ids]
    scenes = sorted(set(image_scenes))
    require(scenes == sorted(ref['protocol']['scenes']), 'Image scenes disagree with the protocol')
    frame_scene_indices = np.array([scenes.index(scene) for scene in image_scenes])
    scene_n = np.array([sum(row['scene'] == scene for row in ref['gt_rows'].values())
                        for scene in scenes])
    require(scene_n.sum() == N_GT, 'Not all GT instances map to archived test scenes')
    random = np.random.default_rng(SEED)
    draws = random.integers(len(scenes), size=(N_RESAMPLES, len(scenes)))
    draws = np.array([np.bincount(draw, minlength=len(scenes)) for draw in draws])
    leave_one_out = np.ones((len(scenes), len(scenes)), dtype=int) - np.eye(len(scenes), dtype=int)
    weights = np.vstack((np.ones((1, len(scenes)), dtype=int), draws, leave_one_out))
    image_draws = [np.repeat(np.arange(len(image_ids)), weight[frame_scene_indices])
                   for weight in weights]

    adaptive_boundary, adaptive_ap, adaptive_sums = estimate_metrics(
        ref, 'A_boundary_iou', gt, image_ids, image_draws, scenes, weights, scene_n)
    table2, table4, details = [], [], {}
    for rounds, record in fixed.items():
        print(f'Recomputing paired scene statistics for fixed {rounds} vs adaptive...', flush=True)
        boundary, ap, scene_sums = estimate_metrics(
            record, 'after_boundary_iou', gt, image_ids, image_draws, scenes, weights, scene_n)
        table2.append({'strategy': f'fixed{rounds}', 'boundary_iou_pct': f'{100 * boundary[0]:.4f}',
                       'mask_ap50_95_pct': f'{100 * ap[0]:.4f}', 'decoder_calls': record['decoder_calls']})
        boundary_delta, ap_delta = adaptive_boundary - boundary, adaptive_ap - ap
        contrast = f'fixed{rounds}_to_A'
        metrics = {'boundary': paired_summary(boundary_delta), 'ap': paired_summary(ap_delta)}
        table4.append({'contrast': contrast,
                       **{f'{metric}_{key}': f'{value:.4f}' for metric, stats in metrics.items()
                          for key, value in stats.items()}})
        details[contrast] = {
            **metrics, 'adaptive_minus_fixed_decoder_calls': ref['decoder_calls'] - record['decoder_calls'],
            'scenes': [{
                'scene': scene, 'gt_n': int(scene_n[i]),
                'within_scene_boundary_delta_pp':
                    float(100 * (adaptive_sums[i] - scene_sums[i]) / scene_n[i]) if scene_n[i] else None,
                'leave_one_scene_out_boundary_delta_pp': float(100 * boundary_delta[1 + N_RESAMPLES + i]),
                'leave_one_scene_out_ap_delta_pp': float(100 * ap_delta[1 + N_RESAMPLES + i]),
            } for i, scene in enumerate(scenes)],
        }

    write_csv(out / 'table2_fixed_134.csv', table2)
    write_csv(out / 'table4_fixed_134.csv', table4)
    write_json(out / 'paired_scene_details.json', {
        'stage': 'Phoenix A output before ownership reclassification and restoration',
        'difference': 'adaptive minus fixed', 'test_frames': N_FRAMES, 'test_gt': N_GT,
        'test_predictions': N_PREDICTIONS, 'test_scenes': scenes, 'negative_scenes_in_ap': True,
        'bootstrap_unit': 'scene', 'resamples': N_RESAMPLES, 'seed': SEED,
        'ci_percentiles': [2.5, 97.5], 'adaptive_reference': str(ref['folder']),
        'adaptive_protocol_sha256': sha(ref['folder'] / 'protocol.json'),
        'adaptive_decoder_calls': ref['decoder_calls'], 'contrasts': details,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Cloud RGB-D project directory')
    parser.add_argument('--out', type=Path, required=True, help='New or previously used output directory')
    parser.add_argument('--adaptive-dir', type=Path, help='Completed group A test archive; default is under --root')
    parser.add_argument('--phoenix-source', type=Path, help='Explicit Phoenix-main source directory')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--preflight', action='store_true', help='Validate archived and live inputs without inference')
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    adaptive_dir = args.adaptive_dir.resolve() if args.adaptive_dir else root / REFERENCE
    require(out != adaptive_dir and adaptive_dir not in out.parents,
            'Write the new results outside the existing adaptive archive')
    ref = load_reference(adaptive_dir)
    source = locate_phoenix(root, args.phoenix_source)
    require(sha(source / 'phoenix/refiner.py') == ref['protocol']['refiner_sha256'],
            'Current Phoenix refiner differs from the adaptive run')
    require(sha(root / TEST_CACHE / 'test_frames.json') == ref['protocol']['cache_frames_sha256'],
            'Current test-frame cache differs from the adaptive run')
    base = [sys.executable, '-B', '-u', str(HERE / 'evaluate_iterations.py'),
            '--root', str(root), '--phoenix-source', str(source), '--split', 'test',
            '--device', args.device]
    if args.preflight:
        subprocess.run([*base, '--iterations', str(ROUNDS[0]), '--preflight'], check=True)
        print('Preflight complete: frozen test cache, weights, refiner and adaptive reference.', flush=True)
        return

    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    with (out / '.run.lock').open('a', encoding='utf-8') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another evaluation is using {out}') from error

        fixed = {}
        for rounds in ROUNDS:
            result = out / f'fixed{rounds}'
            if result.exists():
                print(f'Reusing {result}', flush=True)
                fixed[rounds] = validate_fixed(result, rounds, ref)
                continue
            # Publish a completed run only after its outputs pass the protocol checks.
            attempt = Path(tempfile.mkdtemp(prefix=f'.fixed{rounds}-', dir=out))
            staging = attempt / 'result'
            run([*base, '--iterations', str(rounds), '--out', str(staging)], out / f'fixed{rounds}.log')
            fixed[rounds] = validate_fixed(staging, rounds, ref)
            staging.rename(result)
            attempt.rmdir()
            fixed[rounds]['folder'] = result

        # Publish the summary files only after all metrics have been computed.
        with tempfile.TemporaryDirectory(prefix='.tables-', dir=out) as table_dir:
            staging = Path(table_dir)
            make_tables(ref, fixed, staging)
            for name in ('table2_fixed_134.csv', 'table4_fixed_134.csv', 'paired_scene_details.json'):
                (staging / name).replace(out / name)
        (out / 'COMPLETE').write_text('ok\n', encoding='utf-8')
        print(f'COMPLETE: {out}', flush=True)


if __name__ == '__main__':
    main()
