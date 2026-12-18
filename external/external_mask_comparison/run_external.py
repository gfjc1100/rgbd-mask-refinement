"""Target adaptation on train/val and final comparison on the original test split."""

import argparse
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from data import (METRICS, TEST_HASH, boundary_iou, coarse_masks, decode_mask, encode_mask, frame_index,
                  image_path, load_split, manifest, measure, pairs, paper_row, prediction_groups, read,
                  read_archive, sha, target_masks, write_csv, write_json)


METHODS = ('cascadepsp', 'segrefiner_lr', 'samrefiner')
REFERENCES = {'RGB-D coarse': 'coco_0.json', 'Ours': 'coco_outside_rescore.json'}
EXPECTED = {'RGB-D coarse': ('84.2959', '78.9524', 1636819, 1023899),
            'Ours': ('86.1389', '80.7271', 1348285, 1102255)}


def load_image(path, shape):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'))
    if rgb.shape[:2] != tuple(shape):
        raise ValueError(f'Image dimensions differ from frozen cache: {path}')
    return rgb


def predict_frame(root, frame, original, adapter):
    if not len(original):
        return original
    path = image_path(root, frame)
    rgb = load_image(path, frame['shape'])
    masks = adapter.predict(path, rgb, original, frame['boxes'], frame['scores'])
    if masks.shape != original.shape or masks.dtype != bool:
        raise ValueError(f'Refiner must return an original-resolution Boolean mask for each input: {path}')
    return masks


def test_data(root):
    frames, _ = load_split(root, 'test')
    dataset = read_archive('coco_gt.json')
    index = frame_index(frames, dataset)
    reference = prediction_groups(frames, index, read_archive('coco_0.json'))
    actual = (len(dataset['annotations']), sum(len(f['scores']) for f in frames),
              sum(len(pairs(f)) for f in frames))
    if actual != (590, 615, 582):
        raise ValueError(f'Unexpected GT, prediction or match count: {actual}')
    return frames, dataset, index, reference


def verify_coarse(root, frame, image_id, reference):
    original = coarse_masks(root, 'test', frame)
    if any(not np.array_equal(mask, decode_mask(item['segmentation']))
           for mask, item in zip(original, reference[image_id])):
        raise ValueError(f'Coarse mask differs from the archived baseline: {frame["key"]}')
    return original


def reference_rows(root):
    frames, dataset, index, coarse = test_data(root)
    for frame in frames:
        verify_coarse(root, frame, index[frame['image']]['id'], coarse)
        if not image_path(root, frame).is_file():
            raise FileNotFoundError(image_path(root, frame))
    rows = {}
    for name, file in REFERENCES.items():
        metrics, _ = measure(frames, dataset, read_archive(file))
        row = paper_row(name, metrics)
        observed = tuple(row[metric] for metric in METRICS)
        if observed != EXPECTED[name]:
            raise ValueError(f'{name} did not reproduce the manuscript: {observed}')
        rows[name] = row
        print(row, flush=True)
    return rows


def optimized_state(adapter, method):
    state = adapter.model.state_dict()
    if method == 'samrefiner':
        state = {key: value for key, value in state.items() if 'lora' in key}
    return {key: value.detach().cpu() for key, value in state.items()}


def validate(root, frames, adapter):
    import torch

    adapter.model.eval()
    scores = []
    with torch.no_grad():
        for frame in frames:
            match = pairs(frame)
            targets_count = frame['gt_count']
            if not targets_count:
                continue
            original = coarse_masks(root, 'val', frame)
            masks = predict_frame(root, frame, original, adapter)
            targets = target_masks(root, frame)
            scores.extend(boundary_iou(gt, masks[match[gi]]) if gi in match else 0.0
                          for gi, gt in enumerate(targets))
    return float(np.mean(scores))


def train(args, adapter, identity):
    import torch

    frames, train_scenes = load_split(args.root, 'train')
    val, val_scenes = load_split(args.root, 'val')
    test_scenes = {f['image'].split('/')[1] for f in read(manifest(args.root, 'test'))}
    if train_scenes & val_scenes or (train_scenes | val_scenes) & test_scenes:
        raise ValueError('Train, validation and test scenes overlap')
    if sha(manifest(args.root, 'test')) != TEST_HASH:
        raise ValueError('Wrong test split manifest')

    optimizer = adapter.optimizer(args.lr)
    batch = 5 if args.method == 'samrefiner' else 1
    scheduler = (torch.optim.lr_scheduler.MultiStepLR(optimizer, [60, 100], gamma=.1)
                 if args.method == 'samrefiner' else None)
    best = -1.0
    log = []
    identity.update(train_frames_sha256=sha(manifest(args.root, 'train')),
                    val_frames_sha256=sha(manifest(args.root, 'val')),
                    validation_metric='mean Boundary IoU, earliest epoch on ties',
                    epochs=args.epochs, learning_rate=optimizer.param_groups[0]['lr'],
                    accumulation=batch, optimizer=type(optimizer).__name__)
    write_json(args.out / 'protocol.json', identity)
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(frames)))
        random.Random(args.seed + epoch).shuffle(order)
        adapter.model.train()
        optimizer.zero_grad(set_to_none=True)
        count, total_loss = 0, 0.0
        for position in order:
            frame = frames[position]
            if not frame['scores'] or (args.method != 'samrefiner' and not pairs(frame)):
                continue
            path = image_path(args.root, frame)
            original = coarse_masks(args.root, 'train', frame)
            rgb = load_image(path, frame['shape'])
            if args.method == 'samrefiner':
                samples = ((mask, None) for mask in original)
            else:
                labels = target_masks(args.root, frame)
                samples = ((original[pi], labels[gi]) for gi, pi in pairs(frame).items())
            for coarse, target in samples:
                if not coarse.any():
                    continue
                loss = adapter.train_loss(path, rgb, coarse, target)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f'Non-finite training loss on {frame["key"]}')
                (loss / batch).backward()
                count += 1
                total_loss += float(loss.detach().item())
                if count % batch == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
                if count % 100 == 0:
                    print(f'{args.method} epoch {epoch}: {count} instances, loss {total_loss/count:.6f}', flush=True)
        if not count:
            raise ValueError('No train instances processed')
        remainder = count % batch
        if remainder:
            for group in optimizer.param_groups:
                for parameter in group['params']:
                    if parameter.grad is not None:
                        parameter.grad.mul_(batch / remainder)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        torch.manual_seed(args.seed)
        score = validate(args.root, val, adapter)
        entry = dict(epoch=epoch, training_instances=count, mean_loss=total_loss/count,
                     val_boundary_iou=score)
        if score > best:
            temp = args.out / 'best.pt.tmp'
            torch.save(optimized_state(adapter, args.method), temp)
            temp.replace(args.out / 'best.pt')
            identity.update(best_epoch=epoch, best_val_boundary_iou=score,
                            best_checkpoint_sha256=sha(args.out / 'best.pt'))
            best = score
            write_json(args.out / 'protocol.json', identity)
        log.append(entry)
        write_csv(args.out / 'validation.csv', list(entry), log)
        print(entry, flush=True)


def load_selected(args, adapter, identity):
    import torch

    record = read(args.selected / 'protocol.json')
    path = args.selected / 'best.pt'
    keys = ('method', 'mode', 'seed', 'official_checkpoint_sha256', 'revision')
    if (not (args.selected / 'COMPLETE').is_file() or
        any(record[k] != identity[k] for k in keys) or
        record['best_checkpoint_sha256'] != sha(path) or
        record['val_frames_sha256'] != sha(manifest(args.root, 'val'))):
        raise ValueError(f'Missing, incomplete or incompatible validation-selected checkpoint: {path}')
    state = torch.load(path, map_location='cpu')
    if args.method == 'samrefiner':
        expected = {key for key in adapter.model.state_dict() if 'lora' in key}
        if set(state) != expected:
            raise ValueError('Selected checkpoint does not contain the expected SAMRefiner++ IoU-LoRA weights')
    adapter.model.load_state_dict(state, strict=args.method != 'samrefiner')
    identity.update(selected_checkpoint_sha256=record['best_checkpoint_sha256'],
                    selected_epoch=record['best_epoch'], selected_by=record['validation_metric'])


def test(args, adapter, identity, label):
    import torch

    frames, dataset, index, reference = test_data(args.root)
    records = []
    adapter.model.eval()
    with torch.no_grad():
        for count, frame in enumerate(frames, 1):
            image_id = index[frame['image']]['id']
            original = verify_coarse(args.root, frame, image_id, reference)
            masks = predict_frame(args.root, frame, original, adapter)
            for i, mask in enumerate(masks):
                x0, y0, x1, y1 = frame['boxes'][i]
                records.append(dict(image_id=image_id, category_id=1, pred_index=i,
                                    bbox=[x0, y0, x1-x0, y1-y0], bbox_xyxy=frame['boxes'][i],
                                    score=frame['scores'][i],
                                    segmentation=encode_mask(mask)))
            if count == 1 or count % 25 == 0:
                print(f'{args.method}: test {count}/{len(frames)} frames, {len(records)} predictions', flush=True)

    write_json(args.out / 'coco_predictions.json', records)
    metrics, rows = measure(frames, dataset, records)
    output = dict(metrics=metrics, paper_row=paper_row(label, metrics))
    write_json(args.out / 'summary.json', output)
    write_csv(args.out / 'instance_metrics.csv', list(rows[0]), rows)
    write_csv(args.out / 'paper_comparison.csv', ['method', *METRICS], [output['paper_row']])
    identity.update(split='test', test_frames_sha256=TEST_HASH, frames=len(frames),
                    predictions=len(records), gt_instances=len(rows), matched_instances=582)
    write_json(args.out / 'protocol.json', identity)
    print(output['paper_row'], flush=True)


def merge(args):
    baseline = reference_rows(args.root)
    rows = [baseline['RGB-D coarse']]
    for method in METHODS:
        location = args.out / method / 'test'
        if not (location / 'COMPLETE').is_file():
            raise FileNotFoundError(f'Test run is missing or incomplete: {location}')
        protocol = read(location / 'protocol.json')
        if (protocol['mode'], protocol['method'], protocol['seed'], protocol['split'],
            protocol['test_frames_sha256'], protocol['frames'], protocol['predictions'],
            protocol['gt_instances']) != (args.mode, method, args.seed, 'test', TEST_HASH, 500, 615, 590):
            raise ValueError(f'Incompatible test run: {location}')
        if args.mode == 'adapt':
            selected = read(location.parent / 'train' / 'protocol.json')
            if protocol['selected_checkpoint_sha256'] != selected['best_checkpoint_sha256']:
                raise ValueError(f'Test and selected training checkpoint differ: {location}')
        rows.append(read(location / 'summary.json')['paper_row'])
    rows.append(baseline['Ours'])
    write_csv(args.out / 'paper_comparison.csv', ['method', *METRICS], rows)
    lines = ['| Method | Mask AP50–95 ↑ | Boundary IoU ↑ | FP ↓ | FN ↓ |',
             '|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["method"]} | {row[METRICS[0]]}% | {row[METRICS[1]]}% | '
                     f'{row[METRICS[2]]:,} | {row[METRICS[3]]:,} |')
    (args.out / 'paper_comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('verify', 'smoke', 'train', 'test', 'merge'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--mode', choices=('adapt', 'official'), default='adapt')
    parser.add_argument('--selected', type=Path)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.phase == 'verify':
        reference_rows(args.root)
        return
    if args.phase == 'merge':
        merge(args)
        return
    if args.method is None or args.assets is None:
        parser.error('--method and --assets are required for model stages')
    if args.phase == 'train' and args.mode != 'adapt':
        parser.error('Use adapt mode for training')
    if args.phase in ('train', 'test') and args.out is None:
        parser.error('--out is required for train and test')
    if args.phase == 'test' and args.mode == 'adapt' and args.selected is None:
        parser.error('--selected is required for target-adapted test runs')
    if args.epochs < 1 or (args.lr is not None and args.lr <= 0):
        parser.error('Expected positive epochs and learning rate')

    import torch
    from methods import ADAPTED, CHECKPOINTS, NAMES, REPOS, REVISIONS, build

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if device.index is None:
            device = torch.device('cuda:0')
        torch.cuda.set_device(device)
    checkpoint = args.assets / 'weights' / CHECKPOINTS[args.method]
    repo = args.assets / 'repos' / REPOS[args.method]
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if (revision != REVISIONS[args.method] or
        subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'], text=True)):
        raise ValueError(f'Official source differs from the pinned revision: {repo}')
    identity = dict(method=args.method, mode=args.mode, seed=args.seed, revision=revision,
                    official_checkpoint_sha256=sha(checkpoint), torch=str(torch.__version__),
                    device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    adapter = build(args.method, args.assets, device, args.mode == 'adapt')
    if args.phase == 'smoke':
        frames, _ = load_split(args.root, 'val')
        frame = next(f for f in frames if f['scores'])
        with torch.no_grad():
            output = predict_frame(args.root, frame, coarse_masks(args.root, 'val', frame), adapter)
        print(f'Validation inference smoke: {frame["key"]}, output {output.shape}', flush=True)
        if args.mode == 'adapt':
            training_frames, _ = load_split(args.root, 'train')
            frame = next(f for f in training_frames if pairs(f))
            gi, pi = next(iter(pairs(frame).items()))
            path = image_path(args.root, frame)
            rgb = load_image(path, frame['shape'])
            coarse = coarse_masks(args.root, 'train', frame)[pi]
            target = None if args.method == 'samrefiner' else target_masks(args.root, frame)[gi]
            adapter.model.train()
            loss = adapter.train_loss(path, rgb, coarse, target)
            if not torch.isfinite(loss).item():
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            if not any(parameter.grad is not None for parameter in adapter.model.parameters()):
                raise RuntimeError('The train forward pass did not produce gradients')
            print(f'Training smoke: {frame["key"]}, loss {loss.detach().item():.6f}', flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    if args.phase == 'train':
        train(args, adapter, identity)
    else:
        if args.mode == 'adapt':
            load_selected(args, adapter, identity)
        label = (ADAPTED if args.mode == 'adapt' else NAMES)[args.method]
        test(args, adapter, identity, label)
    (args.out / 'COMPLETE').touch()


if __name__ == '__main__':
    main()
