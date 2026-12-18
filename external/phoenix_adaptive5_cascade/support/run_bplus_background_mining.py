"""Mine actual frozen B+ errors on development scenes and calibrate on separate scenes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from run_bplus_local_recovery import (
    candidate_frame, evaluate, fingerprint, grouped, load_eval, policy_name, read, write,
)


CALIBRATION = {'scene_0007', 'scene_0089', 'scene_0137', 'scene_0165'}
ARMS = ('learned', 'hard_background', 'hard_background_blended')
VETO_ARMS = ('background_veto_10', 'background_veto_25', 'background_probability_12',
             'depth_veto_08', 'depth_veto_18', 'blend_10')
FLOOR = -.15


def foreground_margin(model, features):
    p = model.predict_proba(features)
    return p[:, 0] - np.maximum(p[:, 1], p[:, 2])


def base_features(models, rgb, depth):
    appearance = np.column_stack((rgb, depth))
    old = foreground_margin(models['rgbd'], appearance)
    # The old score is an input and supplies the frozen shortlist.
    return old, np.column_stack((appearance, old))


def collect(models, rgb, depth):
    old, features = base_features(models, rgb, depth)
    return {'original': old, 'features': features}


def rerank(models, rgb, depth):
    old, features = base_features(models, rgb, depth)
    keep = old >= FLOOR
    standard, hard = np.full_like(old, -1), np.full_like(old, -1)
    blended = np.full_like(old, -1)
    if keep.any():
        standard[keep] = foreground_margin(models['learned'], features[keep])
        hard[keep] = foreground_margin(models['hard_background'], features[keep])
        blended[keep] = (hard[keep] + old[keep]) / 2
    return {'original': old, 'learned': standard, 'hard_background': hard,
            'hard_background_blended': blended}


def veto_scores(models, rgb, depth):
    old, features = base_features(models, rgb, depth)
    p = models['hard_background'].predict_proba(features)
    conflict = np.maximum(0., p[:, 2] - p[:, 0])
    background = np.maximum(0., (p[:, 2]-.35)/.65)
    # Require both interior depth references to disagree with the candidate.
    mismatch = np.nan_to_num(np.minimum(depth[:, 4], depth[:, 6]), nan=0.)
    depth_penalty = np.clip((mismatch-.01)/.035, 0., 1.)
    new_margin = p[:, 0] - np.maximum(p[:, 1], p[:, 2])
    return {'original': old, 'background_veto_10': np.maximum(-1., old-.10*conflict),
            'background_veto_25': np.maximum(-1., old-.25*conflict),
            'background_probability_12': np.maximum(-1., old-.12*background),
            'depth_veto_08': np.maximum(-1., old-.08*depth_penalty),
            'depth_veto_18': np.maximum(-1., old-.18*depth_penalty),
            'blend_10': .9*old+.1*new_margin}


def frame_scene(frame):
    return frame['key'].rsplit('_', 1)[0]


def frames_with_scores(args, split, data, ids, models, score_candidates):
    frames, gt, refs, anchors = data
    annotations = grouped(gt['annotations'])

    def one(i):
        return candidate_frame(args.root, split, frames[i-1], annotations[i], refs[i],
                               anchors[i], models, score_candidates)

    with threadpool_limits(limits=1), ThreadPoolExecutor(args.workers) as pool:
        for n, (i, row) in enumerate(zip(ids, pool.map(one, ids)), 1):
            if n % 50 == 0:
                print(f'{split} candidate features {n}/{len(ids)}', flush=True)
            yield i, row


def train(args, data, ids, model, old_threshold):
    rng = np.random.default_rng(1)
    x, y = [], []
    for _, (detections, _) in frames_with_scores(args, 'val', data, ids, model, collect):
        for entry in detections:
            if entry is None:
                continue
            _, _, coarse, kind, scored = entry
            use = ~coarse & (scored['original'] >= FLOOR)
            for k in range(3):
                ix = np.flatnonzero(use & (kind == k))
                if not len(ix):
                    continue
                ix = rng.choice(ix, min(len(ix), 300), replace=False)
                x.append(scored['features'][ix])
                y.append(kind[ix])
    x, y = np.concatenate(x), np.concatenate(y)
    old = x[:, -1]
    counts = np.bincount(y, minlength=3)
    wrong_bg = (y == 2) & (old >= old_threshold)
    missed_fg = (y == 0) & (old < old_threshold)
    weights = len(y) / (3 * counts[y])
    hard_weights = weights * np.where(wrong_bg, 3., np.where(missed_fg, 1.5, 1.))
    # Keep total weight per class equal between arms so mining changes emphasis, not the class prior.
    for k in range(3):
        hard_weights[y == k] *= weights[y == k].sum() / hard_weights[y == k].sum()
    for name, w in (('learned', weights), ('hard_background', hard_weights)):
        clf = HistGradientBoostingClassifier(max_iter=115, max_leaf_nodes=19,
                                             learning_rate=.08, l2_regularization=3, random_state=1)
        with threadpool_limits(limits=args.workers):
            clf.fit(x, y, sample_weight=w)
        model[name] = clf
        print(f'Trained {name}: {len(y):,} candidates, {wrong_bg.sum():,} high-score background', flush=True)
    return dict(rows=len(y), class_counts=counts.tolist(), high_score_background=int(wrong_bg.sum()),
                low_score_foreground=int(missed_fg.sum()), mining_frames=len(ids),
                mining_scenes=sorted({frame_scene(data[0][i-1]) for i in ids}),
                calibration_scenes=sorted(CALIBRATION), original_threshold=old_threshold,
                shortlist_margin=FLOOR, source='frozen A and B+ from development scenes')


def collect_cache(args, split, data, ids, models, scorer=rerank):
    frames = data[0]
    cache = [([], {}) for _ in frames]
    for i, row in frames_with_scores(args, split, data, ids, models, scorer):
        cache[i-1] = row
    return cache


def policies_at_recovery(cache, original, arms, retention=(90, 100, 110)):
    positive_scores = {name: [] for name in arms}
    reference_tp = 0
    for detections, _ in cache:
        for entry in detections:
            if entry is None:
                continue
            _, _, inside, kind, p = entry
            positive = ~inside & (kind == 0)
            reference_tp += int((positive & (p['original'] >= original['outside'])).sum())
            for method in arms:
                positive_scores[method].append(p[method][positive & (p[method] > -1)])
    if reference_tp < 1:
        raise ValueError('Calibration shortlist lacks original true recoveries')
    policies = [original]
    for method, chunks in positive_scores.items():
        order = np.sort(np.concatenate(chunks))
        # Sweep a small range around the original recovery volume on calibration scenes.
        for retain in retention:
            count = int(np.ceil(reference_tp * retain / 100))
            if len(order) >= count:
                threshold = float(order[-count])
                policies.append(dict(method=method, model=method, budget=retain, inside=1., outside=threshold))
    return reference_tp, policies


def matched_recovery_diagnostic(cache, original, arms):
    """Compare ranking on test without changing the deployed calibration thresholds."""
    scores_by_model = {name: [] for name in ('original', *arms)}
    truth, kinds = [], []
    for detections, _ in cache:
        for entry in detections:
            if entry is None:
                continue
            _, _, inside, kind, margins = entry
            truth.append(kind[~inside] == 0)
            kinds.append(kind[~inside])
            for name, parts in scores_by_model.items():
                parts.append(margins[name][~inside])
    truth = np.concatenate(truth)
    kinds = np.concatenate(kinds)
    margins = {name: np.concatenate(parts) for name, parts in scores_by_model.items()}
    baseline = margins['original'] >= original['outside']
    target = int(truth[baseline].sum())
    def tally(keep):
        return dict(restored_target=int(truth[keep].sum()), background=int((kinds[keep] == 2).sum()),
                    neighbor=int((kinds[keep] == 1).sum()), all_false=int((~truth[keep]).sum()))
    result = {'original': tally(baseline)}
    for name in arms:
        p = margins[name]
        positives = p[truth & (p > -1)]
        if len(positives) >= target > 0:
            threshold = np.partition(positives, len(positives)-target)[len(positives)-target]
            result[name] = tally(p >= threshold)
    return dict(recovery_reference=target, diagnostic_only=True, comparison=result)


def selection(args, data, cache, ids, original, arms, model_path):
    reference_tp, policies = policies_at_recovery(cache, original, arms)
    # Here budget denotes a target percentage of the original true recovery on calibration.
    table = evaluate(args, 'calibration', *data[:3], cache, policies, image_ids=set(ids))
    prior = table[1]
    viable = [r for r in table[2:] if r['restored_target'] >= .95*reference_tp
              and r['added_background'] < prior['added_background']
              and r['total_added_fp'] <= prior['total_added_fp']]
    promoted = [r for r in viable if r['AP'] >= table[0]['AP']]
    best = max(promoted or viable, key=lambda r: (r['AP'], -r['added_background'], r['restored_target']),
               default=None)
    selected = [original]
    if best:
        selected.extend(p for p in policies if policy_name(p) == best['name'])
    result = dict(original_calibration_true_recovery=reference_tp, selected=best,
                  passed_calibration_ap=bool(promoted), policies=selected,
                  calibration_frame_ids=ids, model_sha256=fingerprint(model_path),
                  veto=args.veto_from is not None)
    write(args.out / 'selection.json', result)
    print(f"Calibration selected: {best['name'] if best else 'none'}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('develop', 'test'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--point-model', type=Path, required=True)
    parser.add_argument('--original-policy', type=Path, required=True)
    parser.add_argument('--veto-from', type=Path, help='Use learned scores as a veto on the original ranking')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    original = dict(read(args.original_policy)['policies'][0], model='original')
    trained_dir = args.veto_from or args.out
    model_path = trained_dir / 'heads.joblib'
    scorer = veto_scores if args.veto_from else rerank
    if args.stage == 'develop':
        args.out.mkdir(parents=True, exist_ok=True)
        data = load_eval(args.root, 'val')
        ids = [i for i, f in enumerate(data[0], 1) if frame_scene(f) in CALIBRATION]
        if args.veto_from:
            models = joblib.load(model_path)
        else:
            models = joblib.load(args.point_model)
            calibrate = set(ids)
            mining = [i for i in range(1, len(data[0])+1) if i not in calibrate]
            history = train(args, data, mining, models, original['outside'])
            joblib.dump(models, model_path)
            write(args.out / 'training.json', history)
        cache = collect_cache(args, 'val', data, ids, models, scorer)
        selection(args, data, cache, ids, original, VETO_ARMS if args.veto_from else ARMS, model_path)
    else:
        chosen = read(args.out / 'selection.json')
        if chosen['model_sha256'] != fingerprint(model_path) or chosen.get('veto', False) != bool(args.veto_from):
            raise ValueError('The test weights differ from the calibrated weights')
        if not chosen['selected']:
            raise ValueError('No option passed calibration for background and recovery')
        data = load_eval(args.root, 'test')
        training = read(trained_dir / 'training.json')
        if set(training['mining_scenes'] + training['calibration_scenes']) & {frame_scene(f) for f in data[0]}:
            raise ValueError('Test and development scenes overlap')
        models = joblib.load(model_path)
        cache = collect_cache(args, 'test', data, list(range(1, len(data[0])+1)), models, scorer)
        evaluate(args, 'test', *data[:3], cache, chosen['policies'])
        write(args.out / 'test/matched_recovery_diagnostic.json',
              matched_recovery_diagnostic(cache, chosen['policies'][0], [chosen['selected']['method']]))


if __name__ == '__main__':
    main()
