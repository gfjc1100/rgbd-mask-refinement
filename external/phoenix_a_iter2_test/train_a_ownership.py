"""Train the ownership head on frozen Phoenix ViT-H A (two native iterations)."""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ITERATIONS = 2
CLASSES = ('target', 'other_object', 'background')
DEFAULTS = {
    'box_margin': 0.10,
    'target_threshold': 0.50,
    'class_weights': (1.0, 1.5, 0.5),
    'dice_weight': 1.0,
    'keep_weight': 0.50,
    'detail_keep_weight': 0.25,
    'correction_limit': 6.0,
}


def existing_tools(root, helpers=None):
    if helpers is None:
        helpers = next((p for p in (Path(__file__).resolve().parent,
                                    root / 'external/phoenix_a_iter2_test',
                                    root / 'phoenix_a_iter2_test')
                        if (p / 'evaluate_iterations.py').is_file()), None)
    if helpers is None or not (helpers / 'evaluate_iterations.py').is_file():
        raise FileNotFoundError('Use --helpers to point to the existing A two-iteration evaluator folder.')
    sys.path.insert(0, str(helpers.resolve()))
    import evaluate_iterations as evidence
    return evidence


def open_a(root, device, helpers=None, phoenix_source=None):
    evidence = existing_tools(root, helpers)
    source = evidence.locate_phoenix(root, phoenix_source)
    sys.path.insert(0, str(source))
    from phoenix import PhoenixRefiner, build_phoenix

    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    checkpoint = root / 'run-phoenix/phoenix_baseline_v1/ft_seed0_s3484/step_001000.pt'
    if evidence.sha(checkpoint) != evidence.EXPECTED:
        raise ValueError('Phoenix A step_001000.pt does not match the fixed baseline SHA-256')
    model = build_phoenix(str(checkpoint), encoder='vit_h', device=device)
    model.requires_grad_(False).eval()
    return evidence, AFeatures(PhoenixRefiner(model)), {
        'a_sha256': evidence.EXPECTED,
        'phoenix_source': str(source),
        'refiner_sha256': evidence.sha(source / 'phoenix/refiner.py'),
        'iterations': ITERATIONS,
    }


class AFeatures:
    def __init__(self, refiner):
        self.refiner = refiner

    def set_image(self, image):
        self.refiner.set_image(image)

    @torch.no_grad()
    def extract(self, coarse):
        """Use the same native two iterations and the same final candidate as A."""
        refiner = self.refiner
        model = refiner.model
        recorded = []

        def capture(_module, _inputs, output):
            # Predictor later modifies the output dict, so retain the raw tensors here.
            recorded.append((output['upscaled_embedding'], output['masks'][-1],
                             output['iou_predictions']))

        hook = model.decoder.register_forward_hook(capture)
        try:
            a_mask = refiner.refine_current(coarse.astype(np.float32), refine_iters=ITERATIONS)
        finally:
            hook.remove()
        if len(recorded) != ITERATIONS:
            raise RuntimeError(f'Expected {ITERATIONS} native decoder calls, got {len(recorded)}')
        features, raw_candidates, quality = recorded[-1]
        best = quality[0, :model.num_mask_tokens].argmax().item()
        raw = raw_candidates[:, best:best + 1]
        predictor = refiner.predictor
        original_raw = model.postprocess_masks(raw, predictor.input_size, predictor.original_size)
        coarse_tensor = torch.as_tensor(coarse, device=raw.device, dtype=torch.float32)[None, None]
        prompt = predictor.transform.apply_mask_torch(coarse_tensor, predictor.input_mask_size)
        prompt = model.mask_preprocess(prompt, predictor.input_mask_size)
        if prompt.shape[-2:] != features.shape[-2:]:
            prompt = F.interpolate(prompt, features.shape[-2:], mode='nearest')
        inputs = torch.cat((features, ((raw - model.mask_threshold) / 8).clamp(-1, 1),
                            prompt), dim=1)
        return np.asarray(a_mask, dtype=bool), inputs, original_raw - model.mask_threshold, coarse_tensor


class OwnershipHead(nn.Module):
    """Residual target score with separate other-object and background probabilities."""

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(34, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 3, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, a, inputs, base, coarse, config):
        refiner = a.refiner
        predictor = refiner.predictor
        delta = self.head(inputs)
        delta = refiner.model.postprocess_masks(delta, predictor.input_size, predictor.original_size)
        offset, coarse_offset, other = delta[0].unbind()
        scale = config['correction_limit']
        target = base[0, 0].clamp(-16, 16) + scale * (
            offset.tanh() + coarse_offset.tanh() * coarse[0, 0])
        # exp(log_other) + exp(log_background) == 1, so softmax P(target) == sigmoid(target).
        return target, torch.stack((target, F.logsigmoid(other), F.logsigmoid(-other)))


def output_support(coarse, box, margin):
    from refine_common_source import roi_box

    x0, y0, x1, y1 = roi_box(box, coarse.shape, margin)
    support = coarse.copy()
    support[y0:y1, x0:x1] = True
    return support


def detail_region(gt):
    from scipy.ndimage import binary_opening

    return gt & ~binary_opening(gt, structure=np.ones((5, 5)), border_value=0)


def objective(target, logits, labels, support, coarse, detail, config, weights):
    valid = support & (labels != 255)
    goal = (labels == 0) & valid
    ce = F.cross_entropy(logits[:, valid].T, labels[valid], weight=weights)
    probability = target[valid].sigmoid()
    truth = goal[valid].float()
    dice = 1 - (2 * (probability * truth).sum() + 1) / (probability.sum() + truth.sum() + 1)
    keep = goal & coarse
    detail_keep = keep & detail
    nll = F.softplus(-target)
    keep_loss = nll[keep].sum() / keep.sum().clamp_min(1)
    detail_loss = nll[detail_keep].sum() / detail_keep.sum().clamp_min(1)
    terms = torch.stack((ce, dice, keep_loss, detail_loss))
    total = ce + config['dice_weight'] * dice + config['keep_weight'] * keep_loss
    return total + config['detail_keep_weight'] * detail_loss, terms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--helpers', type=Path)
    parser.add_argument('--phoenix-source', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--accum', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--limit-frames', type=int, default=0, help='For smoke tests only')
    args = parser.parse_args()
    if min(args.epochs, args.accum) < 1 or args.limit_frames < 0 or not 0 < args.lr < 1:
        parser.error('Invalid training budget or learning rate')
    root = args.root.resolve()
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    evidence = existing_tools(root, args.helpers)
    from common import load, manifest
    from refine_common_source import imread, labels3, polygons

    cache = root / 'run-modify/instance_ownership_seed0_v1/cache'
    test_cache = root / 'run-modify/instance_diagnostics_seed0_v3/test_cache'
    data = root / 'run-phoenix/phoenix_baseline_v1/data'
    manifest_path = data / 'data.jsonl'
    frames = {split: json.loads((folder / f'{split}_frames.json').read_text(encoding='utf-8'))
              for split, folder in [('train', cache), ('val', cache), ('test', test_cache)]}
    scenes = {split: {Path(f['image']).parent.parent.name for f in items}
              for split, items in frames.items()}
    if scenes['train'] & (scenes['val'] | scenes['test']) or scenes['val'] & scenes['test']:
        raise ValueError('Scene overlap between splits')
    frames_by_key = {f['key']: f for f in frames['train']}
    frontend = json.loads((cache / 'protocol.json').read_text(encoding='utf-8'))
    exported = json.loads((data / 'export_report.json').read_text(encoding='utf-8'))
    frontend_sha = frontend['baseline_sha256']
    frontend_weights = root / 'run-modify/neighbor_pair_seed0_v1/runs/neighbor0_seed0/weights/best.pt'
    if (frontend.get('smoke') or exported.get('smoke') or exported['front_end_sha256'] != frontend_sha
            or evidence.sha(frontend_weights) != frontend_sha):
        raise ValueError('Training export, frozen frontend and frame cache do not agree')

    grouped = defaultdict(list)
    for row in manifest(manifest_path, 'train'):
        key = row['id'].rsplit('_g', 1)[0]
        frame = frames_by_key[key]
        expected_image = root / 'datasets-new' / frame['image']
        if (row.get('smoke') or row['scene'] not in scenes['train']
                or frame['pairs'].get(str(row['gt_index'])) != row['pred_index']
                or Path(row['image']).resolve() != expected_image.resolve()):
            raise ValueError(f'Stale training record: {row["id"]}')
        grouped[key].append(row)

    _, a, identity = open_a(root, args.device, args.helpers, args.phoenix_source)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    order = list(grouped)
    rng.shuffle(order)
    if args.limit_frames:
        order = order[:args.limit_frames]
    config = dict(DEFAULTS)
    head = OwnershipHead().to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    weights = torch.tensor(config['class_weights'], device=args.device)
    n_samples = sum(len(grouped[k]) for k in order)
    record = {**identity, 'frontend_sha256': frontend_sha, 'head': config, 'classes': CLASSES,
              'train_manifest_sha256': evidence.sha(manifest_path), 'training': vars(args) | {
                  'root': str(root), 'train_frames': len(order), 'train_instances': n_samples},
              'smoke': bool(args.limit_frames), 'torch_version': str(torch.__version__)}
    record = json.loads(json.dumps(record, default=str))
    args.out.mkdir(parents=True, exist_ok=False)
    evidence.write_json(args.out / 'config.json', record)
    with (args.out / 'train.jsonl').open('w', encoding='utf-8') as log:
        for epoch in range(args.epochs):
            rng.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            running = np.zeros(5)
            seen = 0
            for key in order:
                rows = grouped[key]
                frame = frames_by_key[key]
                path = Path(rows[0]['image'])
                polygons_gt, _ = polygons(path.parent.parent / 'label-txt' / f'{path.stem}.txt',
                                          tuple(frame['shape']))
                raw_label = imread(path.parent.parent / 'label' / path.name)
                if raw_label.shape != tuple(frame['shape']):
                    raise ValueError(f'Misaligned source label: {path}')
                for pos, row in enumerate(rows):
                    rgb, coarse, gt, valid = load(row)
                    if pos == 0:
                        a.set_image(rgb)
                    labels, _ = labels3(raw_label, polygons_gt, row['gt_index'])
                    if not np.array_equal(gt, polygons_gt[row['gt_index']].astype(bool)):
                        raise ValueError(f'Ground truth differs from the training export: {row["id"]}')
                    labels[~valid] = 255
                    support = output_support(coarse, frame['boxes'][row['pred_index']], config['box_margin'])
                    if not coarse.any() or not ((labels == 0) & support).any():
                        raise ValueError(f'No coarse mask or supported target supervision: {row["id"]}')
                    _, inputs, base, n = a.extract(coarse)
                    target, logits = head(a, inputs, base, n, config)
                    loss, terms = objective(
                        target, logits, torch.as_tensor(labels, dtype=torch.long, device=args.device),
                        torch.as_tensor(support, device=args.device), n[0, 0].bool(),
                        torch.as_tensor(detail_region(gt), device=args.device), config, weights)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Nonfinite loss: {row["id"]}')
                    group_size = min(args.accum, n_samples - (seen // args.accum) * args.accum)
                    (loss / group_size).backward()
                    seen += 1
                    if seen % args.accum == 0 or seen == n_samples:
                        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    running += torch.cat((loss.detach().view(1), terms.detach())).cpu().numpy()
                    if seen % 100 == 0 or seen == n_samples:
                        entry = {'epoch': epoch + 1, 'seen': seen, 'total': n_samples}
                        entry.update(zip(('loss', 'ce', 'dice_loss', 'keep_loss', 'detail_keep_loss'),
                                         (running / seen).tolist()))
                        print(json.dumps(entry), flush=True)
                        log.write(json.dumps(entry) + '\n')
                        log.flush()
    temp = args.out / 'head.pt.tmp'
    torch.save({'head_state': head.state_dict(), 'record': record}, temp)
    temp.replace(args.out / 'head.pt')
    print(f'COMPLETE: {args.out / "head.pt"}', flush=True)


if __name__ == '__main__':
    main()
