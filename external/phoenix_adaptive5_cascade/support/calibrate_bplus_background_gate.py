"""Compare global and background-competition gates on frozen B+ local scores."""

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np

from run_bplus_background_mining import (
    CALIBRATION, base_features, collect_cache, frame_scene, policies_at_recovery,
)
from run_bplus_local_recovery import evaluate, fingerprint, load_eval, policy_name, read, write


BACKGROUND_MARGINS = {
    'competition_n25': -.25,
    'competition_n10': -.10,
    'competition_000': 0.,
    'competition_p10': .10,
    'competition_p25': .25,
}
METHODS = ('blend_10', *BACKGROUND_MARGINS)


def score_candidates(models, rgb, depth):
    original, features = base_features(models, rgb, depth)
    p = models['hard_background'].predict_proba(features)
    blend = .9*original + .1*(p[:, 0]-np.maximum(p[:, 1], p[:, 2]))
    target_background = p[:, 0]-p[:, 2]
    return {'original': original, 'blend_10': blend,
            **{name: np.where(target_background >= margin, blend, -1.)
               for name, margin in BACKGROUND_MARGINS.items()}}


def choose(table, reference_tp):
    baseline = table[0]
    original = table[1]
    current = next(r for r in table if r['name'] == 'blend_10_100')
    detail_floor = .9 * max(0., current['detail_recall'] - baseline['detail_recall'])
    finalists = {}
    for family, allowed in (('global', ('blend_10',)), ('competition', tuple(BACKGROUND_MARGINS))):
        viable = [r for r in table if r['method'] in allowed
                  and r['restored_target'] >= .95*reference_tp
                  and r['added_background'] < original['added_background']
                  and r['total_added_fp'] <= original['total_added_fp']
                  and r['detail_recall'] - baseline['detail_recall'] >= detail_floor - 1e-12]
        stable_ap = [r for r in viable if r['AP'] >= baseline['AP'] - 1e-12]
        if viable:
            finalists[family] = min(stable_ap or viable,
                                    key=lambda r: (r['added_background'], -r['AP'], r['total_added_fp'],
                                                   -r['detail_recall']))
    if not finalists:
        return {}, None
    stable = [r for r in finalists.values() if r['AP'] >= baseline['AP'] - 1e-12]
    primary = min(stable or list(finalists.values()),
                  key=lambda r: (r['added_background'], -r['AP'], r['total_added_fp']))
    return finalists, primary


def test_policies(args, cfg, models, selected):
    test = load_eval(args.root, 'test')
    if set(cfg['mining_scenes'] + cfg['calibration_scenes']) & {frame_scene(f) for f in test[0]}:
        raise ValueError('Test and development scenes overlap')
    scores = collect_cache(args, 'test', test, list(range(1, len(test[0])+1)), models, score_candidates)
    evaluate(args, 'test', *test[:3], scores, selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trained', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--test-calibrated', action='store_true', help='Evaluate controls from a saved calibration sweep')
    args = parser.parse_args()

    model_path = args.trained / 'heads.joblib'
    previous = read(args.previous / 'selection.json')
    if previous['model_sha256'] != fingerprint(model_path):
        raise ValueError('The requested scores must come from the previously frozen model')
    original, current = previous['policies']
    if original['model'] != 'original' or current['model'] != 'blend_10':
        raise ValueError('Expected the previously evaluated original and 90/10 scores')
    models = joblib.load(model_path)
    cfg = read(args.trained / 'training.json')
    if args.test_calibrated:
        frozen = read(args.out / 'selection.json')
        if frozen['model_sha256'] != fingerprint(model_path):
            raise ValueError('Model differs from the recorded calibration sweep')
        with (args.out / 'calibration/paper_comparison.csv').open(encoding='utf-8-sig', newline='') as handle:
            control = next(row for row in csv.DictReader(handle) if row['name'] == 'blend_10_95')
        selected = [p for p in frozen['policies'] if policy_name(p) != control['name']]
        selected.append(dict(method='blend_10', model='blend_10', budget=95, inside=1.,
                             outside=float(control['outside'])))
        frozen.update(policies=selected, diagnostic_controls=[control['name']])
        write(args.out / 'selection.json', frozen)
        test_policies(args, cfg, models, selected)
        return

    args.out.mkdir(parents=True, exist_ok=False)
    val = load_eval(args.root, 'val')
    ids = [i for i, f in enumerate(val[0], 1) if frame_scene(f) in CALIBRATION]
    if previous['calibration_frame_ids'] != ids:
        raise ValueError('Calibration frames differ from the prior experiment')
    if set(cfg['mining_scenes']) & CALIBRATION:
        raise ValueError('Mining and calibration scenes overlap')

    scores = collect_cache(args, 'val', val, ids, models, score_candidates)
    reference_tp, policies = policies_at_recovery(scores, original, METHODS, retention=(95, 100))
    recomputed = next(p for p in policies if policy_name(p) == policy_name(current))
    if not np.isclose(recomputed['outside'], current['outside'], rtol=0, atol=1e-12):
        raise ValueError('The 100% blend operating point did not reproduce the prior threshold')
    table = evaluate(args, 'calibration', *val[:3], scores, policies, image_ids=set(ids))
    finalists, primary = choose(table, reference_tp)
    selected_names = {r['name'] for r in finalists.values()} | {policy_name(original), policy_name(current),
                                                               'blend_10_95'}
    selected = [p for p in policies if policy_name(p) in selected_names]
    write(args.out / 'selection.json', dict(
        primary=primary, finalists=finalists, policies=selected, model_sha256=fingerprint(model_path),
        calibration_frame_ids=ids, original_true_recovery=reference_tp, background_margins=BACKGROUND_MARGINS,
        diagnostic_controls=['blend_10_95'],
        passed_calibration_ap=bool(primary and primary['AP'] >= table[0]['AP'] - 1e-12),
        screening=('At least 95% of original true recoveries and 90% of current detail-recall gain. '
                   'Fewer background additions and no more total false additions than the original head.'),
    ))
    print(f"Calibration selected: {primary['name'] if primary else 'none'}", flush=True)
    if primary is None:
        return

    test_policies(args, cfg, models, selected)


if __name__ == '__main__':
    main()
