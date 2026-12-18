"""Prepare/check/train four controlled independent-backbone spatial fusion variants.
Uses the latest run-modify/er_boundary_v1 data and common training protocol.
No existing checkpoint is fine-tuned and no original experiment is overwritten.
"""
import argparse
from copy import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
VARIANTS = ('rgb', 'add', 'fixed', 'gate')
AP = 'metrics/mAP50-95(M)'
BASIC = 'run-new/scene104_rgbd_basic_e50_multiseed_v1'
LATEST = 'run-modify/er_boundary_v1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def source_paths(root):
    package = Path(__file__).resolve().parents[1]
    return {'tools/train_scene104_spatial.py': Path(__file__).resolve(),
            'tools/er_boundary_data.py': package / 'tools/er_boundary_data.py',
            'ultralytics/nn/rgbd_spatial_fusion.py': package / 'ultralytics/nn/rgbd_spatial_fusion.py'}


def backend(root, out):
    os.environ['YOLO_CONFIG_DIR'] = str(out / '.yolo')
    sys.path[:0] = [str(root), str(Path(__file__).parent), str(root / 'tools')]
    import ultralytics
    import ultralytics.nn
    if not Path(ultralytics.__file__).resolve().is_relative_to(root):
        raise RuntimeError('Wrong Ultralytics installation')
    # Allows the reviewed upload package to be checked against a read-only mirror.
    extension = source_paths(root)['ultralytics/nn/rgbd_spatial_fusion.py'].parent
    if str(extension) not in ultralytics.nn.__path__:
        ultralytics.nn.__path__.insert(0, str(extension))
    import er_boundary_data
    er_boundary_data.install()
    import torch
    torch.set_num_threads(4)
    return torch


def frozen_files(root):
    lock_path = root / BASIC / 'baseline_lock.json'
    lock = read(lock_path)
    # Original core and common preprocessing must match the frozen backend.
    files = {k: v for k, v in lock['backend'].items()
             if k.startswith('ultralytics/') or k == 'tools/rgbd_early_common.py'}
    # Old entry train_rgbd_early_aug.py is not needed by this separate entry.
    files['weights/yolo11n-seg.pt'] = lock['per_seed'][0]['pretrained_sha256']
    files[f'{BASIC}/baseline_lock.json'] = sha(lock_path)
    for name in ('ultralytics/cfg/default.yaml', 'ultralytics/cfg/models/11/yolo11-seg.yaml',
                 f'{BASIC}/data_rgbd_basic.yaml', f'{BASIC}/input_hashes.json',
                 f'{BASIC}/augmentation_audit.json'):
        files[name] = sha(root / name)
    basic_run = root / BASIC / 'runs/rgbd_basic_seed0'
    for name in ('args.yaml', 'initialization.json', 'selection.json', 'final_metrics.json',
                 'results.csv', 'weights/best.pt', 'weights/last.pt'):
        path = basic_run / name
        if not path.is_file():
            raise FileNotFoundError(path)
        files[path.relative_to(root).as_posix()] = sha(path)
    # Existing RGB artifacts/test records are read-only; no new test inference.
    files.update(lock['files'])
    for name in ('prepared.json', 'data.yaml', 'lists/train.txt', 'lists/val.txt', 'runs/er_only_seed0/args.yaml'):
        files[f'{LATEST}/{name}'] = sha(root / LATEST / name)
    for name, digest in files.items():
        if sha(root / name) != digest:
            raise RuntimeError(f'Frozen file changed: {name}')
    return files, lock


def verify(root, out, inputs=True):
    prepared = read(out / 'prepared.json')
    for name, digest in prepared['frozen_files'].items():
        if sha(root / name) != digest:
            raise RuntimeError(f'Frozen baseline/core changed: {name}')
    for name, digest in prepared['extension_hashes'].items():
        if sha(source_paths(root)[name]) != digest:
            raise RuntimeError(f'Experiment implementation changed: {name}; use a new output version')
    for name, digest in prepared['prepared_files'].items():
        if sha(out / name) != digest:
            raise RuntimeError(f'Prepared protocol changed: {name}')
    if inputs:
        for name, digest in prepared['input_hashes'].items():
            if sha(root / 'datasets-new' / name) != digest:
                raise RuntimeError(f'Dataset content changed: {name}')
    return prepared


def prepare(a):
    import yaml
    root, out = a.root, a.out
    if out.exists():
        raise FileExistsError(f'Refusing existing study directory: {out}')
    frozen, lock = frozen_files(root)
    source = root / LATEST
    config = yaml.safe_load((source / 'data.yaml').read_text(encoding='utf-8-sig'))
    required = dict(channels=4, rgbd=True, g_replace=False, depth_source='measured_sensor_depth',
                    depth_size_policy='strict', depth_scale=1000., depth_max_m=2.5,
                    depth_suffix='', depth_ext='.png', names={0: 'block'})
    if any(config.get(k) != v for k, v in required.items()):
        raise ValueError('Basic RGB-D data contract differs')
    inputs = read(source / 'prepared.json')['input_hashes']
    manifests, selected = {}, {}
    for split, expected in (('train', 4200), ('val', 500)):
        lines = (source / 'lists' / f'{split}.txt').read_text(encoding='utf-8-sig').splitlines()
        images = []
        for line in lines:
            value = line.strip().replace('\\', '/')
            if not value:
                continue
            if '/datasets-new/' not in value:
                raise ValueError(f'Cannot map baseline path: {value}')
            relative = Path(value.split('/datasets-new/', 1)[1])
            if relative.parts[0] != split or relative.parts[-2] != 'rgb' or '..' in relative.parts:
                raise ValueError('Unexpected baseline split/path')
            image = root / 'datasets-new' / relative
            images.append(image)
        if len(images) != expected or len(set(images)) != expected:
            raise ValueError(f'Unexpected {split} manifest')
        if a.smoke:
            positive = [p for p in images if (p.parent.parent / 'label-txt' / (p.stem + '.txt')).stat().st_size]
            negative = [p for p in images if not (p.parent.parent / 'label-txt' / (p.stem + '.txt')).stat().st_size]
            images = positive[:2] + negative[:2]
            if len(images) != 4:
                raise ValueError('Smoke requires two positive and two negative real frames per split')
        manifests[split] = images
        for image in images:
            for folder, suffix in (('rgb', '.png'), ('depth', '.png'), ('meta', '.mat'), ('label-txt', '.txt')):
                path = image.parent.parent / folder / (image.stem + suffix)
                name = path.relative_to(root / 'datasets-new').as_posix()
                if name not in inputs or sha(path) != inputs[name]:
                    raise RuntimeError(f'Input differs from basic RGB-D: {path}')
                selected[name] = inputs[name]
    train_scenes = {p.parent.parent.name for p in manifests['train']}
    val_scenes = {p.parent.parent.name for p in manifests['val']}
    if train_scenes & val_scenes:
        raise ValueError('Scene leakage')
    out.mkdir(parents=True, exist_ok=False)
    for split, images in manifests.items():
        target = out / 'lists' / f'{split}.txt'
        target.parent.mkdir(exist_ok=True)
        target.write_text('\n'.join(str(p) for p in images) + '\n', encoding='utf-8')
    # Drop old absolute audit pointers. New manifests/caches live in this study.
    for key in ('augmentation_audit_file', 'baseline_lock_file', 'input_hashes_file', 'manifest_sha256', 'test'):
        config.pop(key, None)
    config.update(path=str(root / 'datasets-new'), train=str(out / 'lists/train.txt'),
                  val=str(out / 'lists/val.txt'), _er_cache_dir=str(out / 'cache'))
    (out / 'data.yaml').write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    prepared = dict(version=1, root=str(root), smoke=a.smoke,
                    split_counts={k: len(v) for k, v in manifests.items()},
                    frozen_files=frozen, input_hashes=selected,
                    extension_hashes={k: sha(v) for k, v in source_paths(root).items()},
                    prepared_files={k: sha(out / k) for k in ('data.yaml', 'lists/train.txt', 'lists/val.txt')},
                    baseline_runtime=lock['runtime'], reference_initialization=lock['per_seed'],
                    test_inference=False, source_data_modified=False,
                    mask_ratio=4, overlap_mask=True, fixed_epochs=50,
                    variants=list(VARIANTS))
    write(out / 'prepared.json', prepared)
    print(f'Prepared {out}: {prepared["split_counts"]}; smoke={a.smoke}', flush=True)


def build_model(root, data, variant, seed):
    from rgbd_early_common import depth_contract
    from ultralytics.nn.rgbd_spatial_fusion import build_spatial_model
    return build_spatial_model(root, data, variant, seed, depth_contract(data))


def get_data(a, cache_tag):
    from rgbd_early_common import resolved_data
    data = resolved_data(a.out / 'data.yaml', 'rgbd')
    data['_er_cache_dir'] = str(a.out / 'cache' / cache_tag)
    return data


def synthetic_batch(torch, size=128, empty=False):
    masks = torch.zeros(2, size // 4, size // 4)
    if not empty:
        masks[0, 6:20, 6:20] = 1
        masks[1, 8:24, 8:24] = 1
    return {'img': torch.rand(2, 4, size, size), 'masks': masks,
            'batch_idx': torch.tensor([] if empty else [0, 1]),
            'cls': torch.zeros((0 if empty else 2, 1)),
            'bboxes': torch.empty(0, 4) if empty else torch.tensor([[.40625, .40625, .4375, .4375], [.5, .5, .5, .5]])}


def check(a):
    prepared = verify(a.root, a.out)
    torch = backend(a.root, a.out)
    import io
    from copy import deepcopy
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.nn.rgbd_early import state_hash
    from rgbd_early_common import pack_input
    data = get_data(a, 'check')
    cfg = get_cfg(overrides=dict(task='segment', imgsz=128, batch=2, workers=0, cache=False,
                                mosaic=0., mixup=0., mask_ratio=4, overlap_mask=True))
    dataset = build_yolo_dataset(cfg, data['val'], 2, data, mode='val', rect=False)
    samples = []
    for i in range(len(dataset)):
        if len(dataset.labels[i]['cls']):
            samples.append(dataset[i])
        if len(samples) == 2:
            break
    if len(samples) != 2:
        raise RuntimeError('Need two positive validation samples')
    validator = DetectionValidator(save_dir=a.out / 'checks', args={'task': 'segment'})
    validator.device, validator.args.quantize = torch.device('cpu'), None
    batch = pack_input(validator.preprocess(dataset.collate_fn(samples)), data)
    results, rgb_states, depth_states, initial_outputs = {}, [], [], {}
    for variant in VARIANTS:
        model, initial = build_model(a.root, data, variant, 0)
        model.args = cfg
        rgb_states.append(initial['shared_rgb_state_sha256'])
        if variant != 'rgb':
            depth_states.append(initial['depth_state_sha256'])
        model.eval()
        with torch.no_grad():
            initial_outputs[variant] = model(batch['img'])[0][0].clone()
            # No depth contamination in the continuing RGB backbone.
            outputs = []
            handles = [model.model[i].register_forward_hook(lambda m, inp, out: outputs.append(out.clone()))
                       for i in (4, 6, 10)]
            model(batch['img'])
            changed = batch['img'].clone()
            changed[:, 3:] = 0
            no_depth = model(changed)[0][0]
            for handle in handles:
                handle.remove()
            if not all(torch.equal(outputs[i], outputs[i + 3]) for i in range(3)):
                raise RuntimeError('Depth leaked into RGB backbone')
            if variant == 'rgb' and not torch.equal(no_depth, initial_outputs[variant]):
                raise RuntimeError('RGB baseline depends on depth')
        model.train()
        loss, items = model(batch)
        if not torch.isfinite(loss).all():
            raise FloatingPointError(variant)
        loss.sum().backward()
        record = {'initialization': initial, 'loss': {k: float(v) for k, v in items.items()},
                  'rgb_backbone_independent': True}
        if variant != 'rgb':
            gradient = sum(float(p.grad.abs().sum()) for p in model.depth_branch.parameters() if p.grad is not None)
            if not math.isfinite(gradient) or gradient <= 0:
                raise RuntimeError('Dead depth branch')
            record['depth_gradient_l1'] = gradient
        if variant == 'gate':
            record['gate_gradient_l1'] = [float(g.output.weight.grad.abs().sum()) for g in model.gates]
            if not all(math.isfinite(g) and g > 0 for g in record['gate_gradient_l1']):
                raise RuntimeError('Dead gate output')
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            second, _ = model(batch)
            second.sum().backward()
            record['gate_hidden_step2_gradient_l1'] = [float(g.features[0].weight.grad.abs().sum()) for g in model.gates]
            if not all(math.isfinite(g) and g > 0 for g in record['gate_hidden_step2_gradient_l1']):
                raise RuntimeError('Dead hidden gate layer after step 2')
        model.zero_grad(set_to_none=True)
        empty_loss, _ = model(synthetic_batch(torch, empty=True))
        empty_loss.sum().backward()
        if not torch.isfinite(empty_loss).all():
            raise RuntimeError('Nonfinite empty-image loss')
        model.zero_grad(set_to_none=True)
        model.criterion = None
        model.eval()
        with torch.no_grad():
            expected = model(batch['img'])[0][0]
        stream = io.BytesIO()
        torch.save({'model': deepcopy(model)}, stream)
        stream.seek(0)
        loaded = torch.load(stream, weights_only=False)['model']
        with torch.no_grad():
            actual = loaded(batch['img'])[0][0]
        if not torch.equal(expected, actual):
            raise RuntimeError('Checkpoint roundtrip changed prediction')
        record['checkpoint_roundtrip'] = True
        # Exercise the same fusion path used by final validation/AutoBackend.
        loaded.fuse(verbose=False)
        with torch.no_grad():
            fused = loaded(batch['img'])[0][0]
        torch.testing.assert_close(expected, fused, rtol=1e-3, atol=1e-3)
        record['inference_fuse_equivalent'] = True
        results[variant] = record
    if len(set(rgb_states)) != 1 or len(set(depth_states)) != 1:
        raise RuntimeError('Common initialization differs')
    if not torch.equal(initial_outputs['fixed'], initial_outputs['gate']):
        raise RuntimeError('Gate initialization must match fixed=0.5')
    verify(a.root, a.out, inputs=False)
    write(a.out / 'checks/preflight.json', dict(passed=True, runtime=runtime(torch), results=results,
          initial_gate_matches_fixed=True, note='CPU functional checks, not research AP results'))
    print('All four variants passed real-frame gradient, independence and checkpoint checks', flush=True)


def runtime(torch):
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda)


def train(a):
    prepared = verify(a.root, a.out)
    if prepared['smoke'] != a.smoke:
        raise ValueError('Prepared study smoke flag mismatch')
    if not a.smoke and not read(a.out / 'checks/preflight.json').get('passed'):
        raise RuntimeError('Run check before formal training')
    torch = backend(a.root, a.out)
    if not a.smoke:
        if runtime(torch) != prepared['baseline_runtime']:
            raise RuntimeError('Formal runs require the frozen baseline Python/PyTorch/CUDA environment')
        if a.device == 'cpu' or not torch.cuda.is_available() or ',' in a.device:
            raise ValueError('Formal study requires one GPU; use a separate --smoke study for CPU checks')
    elif a.device != 'cpu':
        raise ValueError('Smoke is a CPU-only functional check')
    name = f'{a.variant}_seed{a.seed}'
    run = a.out / 'runs' / name
    protocol = a.out / 'protocols' / name
    if run.exists() or protocol.exists():
        raise FileExistsError(f'Refusing existing run/protocol: {name}')
    import yaml
    from ultralytics.models.yolo.segment.train import SegmentationTrainer
    from ultralytics.models.yolo.segment.val import SegmentationValidator
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from rgbd_early_common import pack_input
    data = get_data(a, name)
    protocol.mkdir(parents=True, exist_ok=False)
    data_file = protocol / 'data.yaml'
    data_file.write_text(yaml.safe_dump(data, allow_unicode=True), encoding='utf-8')
    model, initialization = build_model(a.root, data, a.variant, a.seed)
    if not a.smoke:
        ref = next(x for x in prepared['reference_initialization'] if x['seed'] == a.seed)
        if initialization['shared_rgb_state_sha256'] != ref['shared_rgb_state_sha256']:
            raise RuntimeError('Initialization differs from frozen same-seed RGB baseline')
    write(protocol / 'experiment.json', {'variant': a.variant, 'seed': a.seed, 'smoke': a.smoke,
          'runtime': runtime(torch), 'command': sys.argv, 'prepared_sha256': sha(a.out / 'prepared.json'),
          'initialization': initialization,
          'selection': 'validation Mask AP50-95', 'test_inference': False})

    def strict_pack(batch):
        if batch.get('depth') is None or batch['depth'].shape[-2:] != batch['img'].shape[-2:]:
            raise ValueError('Depth/RGB geometry mismatch')
        return pack_input(batch, data)

    class SpatialValidator(SegmentationValidator):
        def preprocess(self, batch):
            batch = strict_pack(DetectionValidator.preprocess(self, batch))
            batch['masks'] = batch['masks'].float()
            return batch

    class SpatialTrainer(SegmentationTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is not None:
                raise ValueError('No resume or fine-tuning from trained baselines')
            write(self.save_dir / 'initialization.json', initialization)
            return model

        def preprocess_batch(self, batch):
            return strict_pack(DetectionTrainer.preprocess_batch(self, batch))

        def get_validator(self):
            return SpatialValidator(self.test_loader, save_dir=self.save_dir,
                               args=copy(self.args), _callbacks=self.callbacks)

        def validate(self):
            previous = self.best_fitness
            metrics, _ = super().validate()
            value = float(metrics[AP])
            if not math.isfinite(value):
                raise FloatingPointError('Nonfinite validation Mask AP')
            self.best_fitness = value if previous is None else max(previous, value)
            return metrics, value

        def save_model(self):
            saved = super().save_model()
            if saved and self.best_fitness == self.fitness:
                write(self.save_dir / 'selection.json', {'epoch': self.epoch + 1,
                      'score': self.fitness, 'criterion': AP, 'metrics': self.metrics})
            return saved

        def final_eval(self):
            super().final_eval()
            write(self.save_dir / 'final_metrics.json', {'split': 'val',
                  'checkpoint': 'weights/best.pt', 'metrics': self.metrics, 'smoke': a.smoke})

    policy = dict(model=str(a.root / 'ultralytics/cfg/models/11/yolo11-seg.yaml'),
        data=str(data_file), task='segment', pretrained=False, resume=False,
        project=str(a.out / 'runs'), name=name, exist_ok=False, device=a.device,
        seed=a.seed, deterministic=True, epochs=1 if a.smoke else 50, patience=0,
        batch=2 if a.smoke else 8, imgsz=128 if a.smoke else 640, workers=0 if a.smoke else 4,
        cache=False, amp=False, optimizer='SGD', lr0=.001, lrf=.01, momentum=.937,
        weight_decay=.001, warmup_epochs=3., warmup_momentum=.8, warmup_bias_lr=.1,
        cos_lr=False, mosaic=.8, mixup=.1, copy_paste=0., cutmix=0., close_mosaic=0,
        multi_scale=0., overlap_mask=True, mask_ratio=4, fraction=1., plots=False,
        save=True, compile=False, channels_last=False)
    write(protocol / 'training_policy.json', policy)
    try:
        trainer = SpatialTrainer(overrides=policy)
        if not a.smoke:
            reference_args = yaml.safe_load((a.root / LATEST / 'runs/er_only_seed0/args.yaml').read_text(encoding='utf-8-sig'))
            operational = {'model', 'data', 'project', 'name', 'save_dir', 'seed', 'device', 'patience'}
            actual_args = vars(trainer.args)
            mismatches = {k: {'baseline': v, 'actual': actual_args.get(k)}
                          for k, v in reference_args.items()
                          if k not in operational and actual_args.get(k) != v}
            if mismatches:
                write(protocol / 'policy_mismatch.json', mismatches)
                raise RuntimeError('Resolved training arguments differ from frozen basic RGB-D')
        trainer.train()
        final = read(run / 'final_metrics.json')
        if not (run / 'weights/best.pt').is_file() or AP not in final['metrics']:
            raise RuntimeError('Missing best checkpoint or revalidation metrics')
        verify(a.root, a.out)
        write(run / 'completed.json', {'variant': a.variant, 'seed': a.seed, 'smoke': a.smoke,
              'best_sha256': sha(run / 'weights/best.pt'), 'metrics': final['metrics'],
              'selected_epoch': read(run / 'selection.json')['epoch'],
              'original_baselines_unchanged': True})
    finally:
        verify(a.root, a.out, inputs=False)


def summarize(a):
    prepared = verify(a.root, a.out, inputs=False)
    rows = []
    for path in sorted((a.out / 'runs').glob('*/completed.json')):
        record = read(path)
        if record['smoke'] != prepared['smoke'] or sha(path.parent / 'weights/best.pt') != record['best_sha256']:
            raise RuntimeError('Completed checkpoint or protocol mismatch')
        rows.append({'variant': record['variant'], 'seed': record['seed'],
                     'mask_ap50_95_percent': 100 * record['metrics'][AP],
                     'selected_epoch': record['selected_epoch']})
    grouped = {}
    for variant in VARIANTS:
        current = [r for r in rows if r['variant'] == variant]
        values = [r['mask_ap50_95_percent'] for r in current]
        grouped[variant] = {'seeds': [r['seed'] for r in current], 'n': len(values),
                           'mean_percent': statistics.mean(values) if values else None,
                           'sample_sd_pp': statistics.stdev(values) if len(values) > 1 else None}
    paired = []
    lookup = {(r['variant'], r['seed']): r['mask_ap50_95_percent'] for r in rows}
    for left, right in (('gate', 'add'), ('gate', 'fixed'), ('add', 'rgb'), ('gate', 'rgb')):
        for seed in range(5):
            if (left, seed) in lookup and (right, seed) in lookup:
                paired.append({'contrast': f'{left}-{right}', 'seed': seed,
                               'delta_pp': lookup[left, seed] - lookup[right, seed]})
    write(a.out / 'summary.json', {'smoke': prepared['smoke'], 'rows': rows,
          'groups': grouped, 'paired_differences': paired,
          'warning': 'Functional smoke only; not research results' if prepared['smoke'] else
                     'Missing variants/seeds remain missing; single seeds do not establish stability'})
    if rows:
        with (a.out / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(grouped, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('operation', choices=('prepare', 'check', 'train', 'run-seed0', 'summarize', 'verify'))
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--out', type=Path)
    p.add_argument('--variant', choices=VARIANTS)
    p.add_argument('--seed', type=int, choices=range(5), default=0)
    p.add_argument('--device', default='0')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    a.root = a.root.resolve()
    a.out = a.out.resolve() if a.out else a.root / 'run-modify' / ('spatial_fusion_smoke_v1' if a.smoke else 'spatial_fusion_v1')
    if a.operation == 'train' and not a.variant:
        p.error('train requires one explicit --variant; no implicit batch training')
    if a.operation == 'run-seed0':
        if a.smoke or a.seed != 0:
            p.error('run-seed0 is a formal sequential seed0 suite only')
        if not (a.out / 'checks/preflight.json').is_file():
            raise RuntimeError('Run check before the formal suite')
        (a.out / 'logs').mkdir(exist_ok=True)
        for variant in VARIANTS:
            command = [sys.executable, '-u', str(Path(__file__).resolve()), 'train',
                       '--root', str(a.root), '--out', str(a.out), '--variant', variant,
                       '--seed', '0', '--device', a.device]
            log = a.out / 'logs' / f'{variant}_seed0.log'
            if log.exists():
                raise FileExistsError(log)
            print(f'Running {variant}, log: {log}', flush=True)
            with log.open('w', encoding='utf-8') as stream:
                subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT,
                               env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        summarize(a)
        return
    if a.operation == 'verify':
        verify(a.root, a.out)
        print('Frozen baselines, source, inputs and protocol verified')
        return
    globals()[a.operation](a)


if __name__ == '__main__':
    main()
