"""Tune B's head on train-only A-rejected coarse pixels, with lighter broad keeping."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from train_a_ownership import (CLASSES, ITERATIONS, OwnershipHead, detail_region, existing_tools,
                              objective, open_a, output_support)


HARD_WEIGHT = 0.50
KEEP_WEIGHT = 0.25
DETAIL_WEIGHT = 0.25


def hard_region_loss(logits, labels, region):
    """Balance targets with the two error classes in the A-rejected coarse region."""
    loss = logits.sum() * 0
    mass = region.sum() * 0.0
    log_prob = logits.log_softmax(dim=0)
    for c, weight in enumerate((0.50, 0.25, 0.25)):
        selected = region & (labels == c)
        count = selected.sum()
        loss = loss - weight * log_prob[c][selected].sum() / count.clamp_min(1)
        mass = mass + weight * (count > 0)
    return loss / mass.clamp_min(1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--head', type=Path, required=True, help='Existing B head to fine-tune')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--helpers', type=Path)
    parser.add_argument('--phoenix-source', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--accum', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit-frames', type=int, default=0, help='Smoke only')
    args = parser.parse_args()
    if min(args.epochs, args.accum) < 1 or not 0 < args.lr < 1 or args.limit_frames < 0 or args.out.exists():
        parser.error('Invalid budget or output directory already exists')
    root = args.root.resolve()
    tools = existing_tools(root, args.helpers)
    from common import load, manifest
    from refine_common_source import imread, labels3, polygons

    old = torch.load(args.head, map_location='cpu', weights_only=True)
    prior = old['record']
    if prior.get('smoke') or prior['iterations'] != ITERATIONS or tuple(prior['classes']) != CLASSES:
        raise ValueError('Expected a full preceding B head on the same frozen Phoenix A')
    data = root / 'run-phoenix/phoenix_baseline_v1/data'
    manifest_path = data / 'data.jsonl'
    if tools.sha(manifest_path) != prior['train_manifest_sha256']:
        raise ValueError('Training manifest differs from the original B experiment')
    cache = root / 'run-modify/instance_ownership_seed0_v1/cache'
    test = root / 'run-modify/instance_diagnostics_seed0_v3/test_cache'
    frames = {split: json.loads((folder / f'{split}_frames.json').read_text(encoding='utf-8'))
              for split, folder in [('train', cache), ('val', cache), ('test', test)]}
    scenes = {s: {Path(frame['image']).parent.parent.name for frame in rows} for s, rows in frames.items()}
    if scenes['train'] & (scenes['val'] | scenes['test']) or scenes['val'] & scenes['test']:
        raise ValueError('Scene overlap between splits')
    cache_protocol = json.loads((cache / 'protocol.json').read_text(encoding='utf-8'))
    if cache_protocol.get('smoke') or cache_protocol['baseline_sha256'] != prior['frontend_sha256']:
        raise ValueError('Training cache and original B frontend do not agree')
    indexed = {frame['key']: frame for frame in frames['train']}
    groups = defaultdict(list)
    for row in manifest(manifest_path, 'train'):
        key = row['id'].rsplit('_g', 1)[0]
        frame = indexed[key]
        if (row.get('smoke') or row['scene'] not in scenes['train']
                or frame['pairs'].get(str(row['gt_index'])) != row['pred_index']
                or Path(row['image']).resolve() != (root / 'datasets-new' / frame['image']).resolve()):
            raise ValueError(f'Stale training record: {row["id"]}')
        groups[key].append(row)

    _, a, identity = open_a(root, args.device, args.helpers, args.phoenix_source)
    if any(identity[k] != prior[k] for k in ('a_sha256', 'refiner_sha256', 'iterations')):
        raise ValueError('Original B uses a different frozen Phoenix A')
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    keys = list(groups)
    rng.shuffle(keys)
    if args.limit_frames:
        keys = keys[:args.limit_frames]
    total = sum(len(groups[key]) for key in keys)
    config = dict(prior['head'], keep_weight=KEEP_WEIGHT, detail_keep_weight=DETAIL_WEIGHT)
    head = OwnershipHead().to(args.device)
    head.load_state_dict(old['head_state'])
    head.train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    weights = torch.tensor(config['class_weights'], dtype=torch.float32, device=args.device)
    record = {**identity, 'head': config, 'frontend_sha256': prior['frontend_sha256'],
        'train_manifest_sha256': prior['train_manifest_sha256'], 'classes': list(CLASSES),
        'parent_head_sha256': tools.sha(args.head), 'smoke': bool(args.limit_frames),
        'training': {'seed': args.seed, 'lr': args.lr, 'accum': args.accum, 'epochs': args.epochs,
                     'train_frames': len(keys), 'train_instances': total,
                     'hard_region': 'valid supported coarse foreground rejected by frozen A',
                     'hard_weight': HARD_WEIGHT}}
    args.out.mkdir(parents=True, exist_ok=False)
    tools.write_json(args.out / 'config.json', record)
    with (args.out / 'train.jsonl').open('w', encoding='utf-8') as log:
        for epoch in range(args.epochs):
            rng.shuffle(keys)
            seen, running, running_hard = 0, 0.0, 0.0
            optimizer.zero_grad(set_to_none=True)
            for key in keys:
                frame, rows = indexed[key], groups[key]
                path = Path(rows[0]['image'])
                scene = path.parent.parent
                gt_masks, _ = polygons(scene / 'label-txt' / f'{path.stem}.txt', tuple(frame['shape']))
                raw_labels = imread(scene / 'label' / path.name)
                if raw_labels.shape != tuple(frame['shape']):
                    raise ValueError(f'Misaligned source label: {path}')
                for index, row in enumerate(rows):
                    rgb, coarse, gt, valid = load(row)
                    if index == 0:
                        a.set_image(rgb)
                    labels, _ = labels3(raw_labels, gt_masks, row['gt_index'])
                    if not np.array_equal(gt, gt_masks[row['gt_index']].astype(bool)):
                        raise ValueError(f'Ground truth differs from the export: {row["id"]}')
                    labels[~valid] = 255
                    support = output_support(coarse, frame['boxes'][row['pred_index']], config['box_margin'])
                    if not coarse.any() or not ((labels == 0) & support).any():
                        raise ValueError(f'No supported target supervision: {row["id"]}')
                    a_mask, features, base, n = a.extract(coarse)
                    target, logits = head(a, features, base, n, config)
                    label_tensor = torch.as_tensor(labels, dtype=torch.long, device=args.device)
                    support_tensor = torch.as_tensor(support, device=args.device)
                    detail = torch.as_tensor(detail_region(gt), device=args.device)
                    base_loss, _ = objective(target, logits, label_tensor, support_tensor,
                                             n[0, 0].bool(), detail, config, weights)
                    region = torch.as_tensor(coarse & ~a_mask & support & (labels != 255), device=args.device)
                    hard_loss = hard_region_loss(logits, label_tensor, region)
                    loss = base_loss + HARD_WEIGHT * hard_loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Non-finite loss: {row["id"]}')
                    group_size = min(args.accum, total - (seen // args.accum) * args.accum)
                    (loss / group_size).backward()
                    seen += 1
                    if seen % args.accum == 0 or seen == total:
                        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    running += loss.detach().item()
                    running_hard += hard_loss.detach().item()
                    if seen % 100 == 0 or seen == total:
                        entry = dict(epoch=epoch + 1, seen=seen, total=total,
                                     loss=running / seen, hard_loss=running_hard / seen)
                        print(json.dumps(entry), flush=True)
                        log.write(json.dumps(entry) + '\n')
                        log.flush()
    temp = args.out / 'head.pt.tmp'
    torch.save({'head_state': head.state_dict(), 'record': record}, temp)
    temp.replace(args.out / 'head.pt')
    print(f'COMPLETE: {args.out / "head.pt"}', flush=True)


if __name__ == '__main__':
    main()
