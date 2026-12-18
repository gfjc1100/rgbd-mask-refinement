"""Validate four checkpoints on one frozen validation set; select by macro IoU."""
import argparse
import csv
import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from common import manifest, load, sha


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(command, log):
    print('RUN:', ' '.join(map(str, command)), flush=True)
    with log.open('w', encoding='utf-8') as f:
        p = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in p.stdout:
            print(line, end='', flush=True)
            f.write(line)
            f.flush()
        if p.wait():
            raise RuntimeError(f'Command failed; inspect {log}')


def visualize(folder, source, records, limit):
    """Worst delta IoU cases, with explicit error-transition colors."""
    target = folder / 'failure_overlays'
    target.mkdir()
    indexed = {r['id']: r for r in source}
    cases = sorted(records, key=lambda r: r['after']['iou'] - r['before']['iou'])[:limit]
    index = []
    colors = [(('removed_fp'), (0, 210, 90)), (('recovered'), (0, 180, 255)),
              (('new_deleted'), (255, 40, 40)), (('new_added_fp'), (255, 0, 220)),
              (('retained_fp'), (255, 170, 0)), (('retained_fn'), (255, 255, 0))]
    for k, r in enumerate(cases):
        rgb, n, g, v = load(indexed[r['id']])
        pred = np.asarray(Image.open(folder / r['mask'])) > 0
        regions = dict(removed_fp=n & ~g & ~pred, recovered=~n & g & pred,
                       new_deleted=n & g & ~pred, new_added_fp=~n & ~g & pred,
                       retained_fp=n & ~g & pred, retained_fn=~n & g & ~pred)
        error = (rgb.astype(float) * .35).astype(np.uint8)
        for name, color in colors:
            error[regions[name] & v] = color
        panels = [Image.fromarray(rgb)] + [Image.fromarray(x.astype(np.uint8)*255).convert('RGB') for x in (n,pred,g)] + [Image.fromarray(error)]
        canvas = Image.new('RGB', (1600, 320), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, (panel, name) in enumerate(zip(panels, ['RGB', 'Coarse', 'Phoenix', 'GT', 'Error transitions'])):
            panel.thumbnail((320, 230))
            canvas.paste(panel, (j*320, 30))
            draw.text((j*320+5, 8), name, fill='black')
        draw.text((5, 265), f"{r['id']} | IoU {r['before']['iou']:.5f} -> {r['after']['iou']:.5f}", fill='black')
        draw.text((5, 285), 'Green: cleared FP | Blue: recovered FN | Red: new FN | Magenta: new FP | Orange: retained FP | Yellow: retained FN', fill='black')
        filename = f'{k:03d}.png'
        canvas.save(target / filename)
        index.append(dict(id=r['id'],file=filename,delta_iou=r['after']['iou']-r['before']['iou']))
    write_json(target / 'index.json', index)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--iters', type=int, default=5)
    p.add_argument('--visualize', type=int, default=12)
    a = p.parse_args()
    root = a.root.resolve()
    scripts = Path(__file__).resolve().parent
    checkpoints = [root / 'run-phoenix/phoenix_baseline_v1/ft_seed0_s3484' / f'step_{step:06d}.pt' for step in (1000,2000,3000,3484)]
    for ck in checkpoints:
        if not ck.is_file():
            raise FileNotFoundError(ck)
    import torch
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Activate the original training environment first.')
    out = (a.out or root / 'run-phoenixv' / datetime.datetime.now().strftime('val_%Y%m%d_%H%M%S')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = (a.manifest or root / 'run-phoenix/phoenix_baseline_v1/data/data.jsonl').resolve()
    if not data.is_file():
        if a.manifest:
            raise FileNotFoundError(data)
        print('Formal manifest missing: exporting full val from frozen frontend cache.', flush=True)
        run([sys.executable, '-u', scripts/'export_existing_cache.py', '--root', root,
             '--out', out/'data_val', '--splits', 'val'], out/'export.log')
        data = out/'data_val/data.jsonl'
    rows = manifest(data, 'val')
    if any(r.get('smoke') for r in rows):
        raise ValueError('Smoke data is not accepted for checkpoint selection.')
    raw = [json.loads(s) for s in data.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if {r['scene'] for r in raw if r['split']=='train'} & {r['scene'] for r in rows}:
        raise ValueError('Train/val scene overlap.')
    for r in rows:
        load(r)  # Verify files, image alignment, binary masks and valid labels before GPU work.
    write_json(out/'protocol.json', dict(manifest=str(data),manifest_sha256=sha(data),
        n=len(rows),scenes=sorted({r['scene'] for r in rows}),checkpoints=list(map(str,checkpoints)),
        selection='maximum validation macro instance IoU; exact ties choose earlier step',
        split='val',iterations=a.iters,device=a.device,scope='paired instances, not mask AP',
        note='val-only export uses existing cache split; does not independently certify original training split'))
    ranked = []
    reference = None
    for ck in checkpoints:
        folder = out/ck.stem
        run([sys.executable,'-u',scripts/'evaluate.py','--manifest',data,'--checkpoint',ck,
             '--encoder','vit_h','--device',a.device,'--split','val','--iters',a.iters,'--out',folder],out/f'{ck.stem}.log')
        records = json.loads((folder/'instances.json').read_text())
        signature = [(r['id'],r['before']) for r in records]
        if reference is not None and signature != reference:
            raise ValueError('Validation instances or before metrics changed between checkpoints.')
        reference = signature
        details=[]
        for r in records:
            b,c=r['before'],r['after']
            if b['iou'] is None or c['iou'] is None:
                raise ValueError('Undefined IoU: explicitly resolve empty-GT evaluation policy first.')
            details.append(dict(id=r['id'],scene=r['scene'],before_iou=b['iou'],after_iou=c['iou'],
                delta_iou=c['iou']-b['iou'],removed_fp=c['removed_fp'],recovered_fn=c['recovered'],
                retained_fp=b['fp']-c['removed_fp'],retained_fn=b['fn']-c['recovered'],
                new_fn=c['new_deleted'],new_fp=c['new_added_fp']))
        write_csv(folder/'instance_errors.csv',details)
        visualize(folder,rows,records,max(0,a.visualize))
        summary=json.loads((folder/'summary.json').read_text())
        n=len(details)
        result=dict(checkpoint=str(ck),step=int(ck.stem.split('_')[1]),instances=n,
                    before_iou=sum(r['before_iou'] for r in details)/n,
                    after_iou=sum(r['after_iou'] for r in details)/n,
                    mean_delta_iou=sum(r['delta_iou'] for r in details)/n,
                    degraded_fraction=sum(r['delta_iou'] < -1e-12 for r in details)/n)
        for key in ['removed_fp','recovered_fn','retained_fp','retained_fn','new_fn','new_fp']:
            result[key]=sum(r[key] for r in details)
        ranked.append(result)
        write_json(folder/'checkpoint_identity.json',dict(path=str(ck),sha256=summary['checkpoint_sha256']))
        print('COMPLETE:',ck.name,'mean IoU:',result['after_iou'],flush=True)
    ranked.sort(key=lambda r:(-r['after_iou'],r['step']))
    write_csv(out/'checkpoint_comparison.csv',ranked)
    best=ranked[0]
    identity=json.loads((out/Path(best['checkpoint']).stem/'checkpoint_identity.json').read_text())
    write_json(out/'best_checkpoint.json',dict(**identity,selection_metric='validation macro instance IoU',
        score=best['after_iou'],manifest_sha256=sha(data),results=best,
        note='Selected among four checkpoints; not a significance claim or test-set result.'))
    print('BEST:',best['checkpoint'], '\nRESULTS:',out,flush=True)


if __name__ == '__main__':
    main()
