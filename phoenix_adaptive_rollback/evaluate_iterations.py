"""Frozen Phoenix baseline: all-prediction COCO AP and paired completeness evidence.

Reads original-resolution cache directly, retaining zero-GT and zero-prediction frames.
GT is never passed to Phoenix. Existing cached box matches are used ONLY for paired
diagnostics. COCOeval independently matches all predictions by mask overlap.
"""
import argparse
import copy
import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from common import sha
from evidence_metrics import paired, scene_bootstrap
from gate import MAX_ROUNDS
from validate_four import write_json, write_csv

EXPECTED = 'a567e80cff14a5efaca90375efd59924003c09e873b917d69f090dc220cf7380'
METRICS = ['iou','dice','completeness','precision','boundary_iou','detail_proxy_recall']


def locate_phoenix(root, explicit=None):
    candidates = [explicit] if explicit else [
        Path(__file__).resolve().parent.parent/'Phoenix-main',
        root/'external/Phoenix_baseline_20261120/Phoenix-main',
        root/'external/Phoenix-main',
    ]
    for path in candidates:
        path=Path(path).resolve()
        if (path/'phoenix/__init__.py').is_file():
            return path
    raise FileNotFoundError('Phoenix source not found. Supply --phoenix-source /path/to/Phoenix-main. Checked: '+', '.join(map(str,candidates)))


def encode(mask):
    from pycocotools import mask as mu
    r = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
    r['counts'] = r['counts'].decode('ascii')
    return r


def coco_score(dataset, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(); gt.dataset=copy.deepcopy(dataset); gt.createIndex()
    if predictions:
        dt = gt.loadRes(copy.deepcopy(predictions))
    else:
        dt=COCO();dt.dataset=dict(images=dataset['images'],categories=dataset['categories'],annotations=[]);dt.createIndex()
    ev=COCOeval(gt,dt,'segm');ev.evaluate();ev.accumulate();ev.summarize()
    names=['AP','AP50','AP75','AP_small','AP_medium','AP_large','AR1','AR10','AR100','AR_small','AR_medium','AR_large']
    result={k:(float(v) if v>=0 else None) for k,v in zip(names,ev.stats)}
    # Detection counts at mask IoU 0.50, all areas, maxDets=100.
    tp=fp=fn=0
    for e in ev.evalImgs:
        if e is None or e['aRng']!=ev.params.areaRng[0]:continue
        dm=e['dtMatches'][0];di=e['dtIgnore'][0]
        gm=e['gtMatches'][0];gi=e['gtIgnore']
        tp+=int(((dm>0)&~di).sum());fp+=int(((dm==0)&~di).sum());fn+=int(((gm==0)&~gi.astype(bool)).sum())
    result.update(tp50=tp,fp50=fp,fn50=fn,precision50=tp/max(1,tp+fp),recall50=tp/max(1,tp+fn))
    return result


def local_plot(image, g, n, r, path, title):
    union=g|n|r;ys,xs=np.where(union)
    y0,y1=max(0,int(ys.min())-20),min(g.shape[0],int(ys.max())+21)
    x0,x1=max(0,int(xs.min())-20),min(g.shape[1],int(xs.max())+21)
    errors=(image*.3).astype(np.uint8)
    for region,color in [(n&~g&~r,(0,210,90)),(~n&g&r,(0,180,255)),
                         (n&g&~r,(255,40,40)),(~n&~g&r,(255,0,220)),
                         (n&~g&r,(255,170,0)),(~n&g&~r,(255,255,0))]:errors[region]=color
    panels=[image]+[np.repeat((x.astype(np.uint8)*255)[...,None],3,2) for x in [n,r,g]]+[errors]
    canvas=Image.new('RGB',(1600,420),'white');d=ImageDraw.Draw(canvas)
    for i,(arr,label) in enumerate(zip(panels,['RGB','Coarse','Phoenix','GT','Transitions'])):
        im=Image.fromarray(arr[y0:y1,x0:x1]);im.thumbnail((320,320))
        # Upscale small objects for readable diagnosis; metrics remain original-resolution.
        scale=min(320/im.width,320/im.height)
        im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.NEAREST)
        canvas.paste(im,(i*320,25));d.text((i*320+4,5),label,fill='black')
    d.text((5,350),title,fill='black')
    d.text((5,375),'Green: removed FP; Blue: recovered FN; Red: new FN; Magenta: new FP; Orange: retained FP; Yellow: retained FN',fill='black')
    d.text((5,395),f'Original-image crop: x={x0}:{x1}, y={y0}:{y1}; nearest-neighbor display only',fill='black')
    canvas.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--split',choices=['test'],default='test')
    p.add_argument('--out',type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--phoenix-source',type=Path,help='Directory containing the phoenix package, normally Phoenix-main')
    p.add_argument('--test-history',choices=['fixed-evaluation-only','unknown'],default='unknown')
    strategy=p.add_mutually_exclusive_group(required=True)
    strategy.add_argument('--iterations',type=int,choices=range(1,MAX_ROUNDS+1))
    strategy.add_argument('--gate-model',type=Path,help='Frozen comparator evaluated after each candidate round finishes')
    p.add_argument('--verify-native',action='store_true',help='Verify adaptive masks against native rounds during smoke only')
    p.add_argument('--limit-frames',type=int,default=0,help='Smoke only: positive value limits first frames; not a formal evaluation')
    p.add_argument('--preflight',action='store_true',help='Validate inputs without loading model or creating output')
    a=p.parse_args();root=a.root.resolve()
    if a.limit_frames<0:raise ValueError('Invalid frame limit')
    if a.verify_native and (not a.limit_frames or not a.gate_model):
        p.error('--verify-native requires --gate-model and a positive --limit-frames')
    source=locate_phoenix(root,a.phoenix_source)
    sys.path.insert(0,str(source))
    print('Phoenix source:',source,flush=True)
    base=root/'run-modify/instance_ownership_seed0_v1/cache'
    test=root/'run-modify/instance_diagnostics_seed0_v3/test_cache'
    cache=base if a.split=='val' else test
    frames=json.loads((cache/f'{a.split}_frames.json').read_text())
    protocol=json.loads((cache/'protocol.json').read_text())
    if protocol.get('smoke'):raise ValueError('Smoke cache rejected')
    split_scenes={}
    for split,folder in [('train',base),('val',base),('test',test)]:
        fs=json.loads((folder/f'{split}_frames.json').read_text())
        split_scenes[split]=sorted({Path(f['image']).parent.parent.name for f in fs})
    for x,y in [('train','val'),('train','test'),('val','test')]:
        if set(split_scenes[x])&set(split_scenes[y]):raise ValueError(f'Scene overlap: {x}/{y}')
    ck=root/'run-phoenix/phoenix_baseline_v1/ft_seed0_s3484/step_001000.pt'
    digest=sha(ck)
    if digest!=EXPECTED:raise ValueError('Checkpoint differs from selected step_001000 identity')
    frontend=root/'run-modify/neighbor_pair_seed0_v1/runs/neighbor0_seed0/weights/best.pt'
    if sha(frontend)!=protocol['baseline_sha256']:raise ValueError('Frontend weight/cache mismatch')
    gate=None
    if a.gate_model:
        from gate import Gate, adaptive_refine
        gate=Gate(a.gate_model)
        meta=gate.metadata
        if meta['checkpoint_sha256']!=digest or meta['frontend_sha256']!=protocol['baseline_sha256']:
            raise ValueError('Gate and evaluator weight identities differ')
        if set(meta['fit_scenes']) & set(split_scenes[a.split]):
            raise ValueError('Gate fit and evaluation scenes overlap')
    if a.limit_frames:frames=frames[:a.limit_frames]
    if a.preflight:
        for frame in frames:
            ip=root/'datasets-new'/frame['image']
            for path in [ip,ip.parent.parent/'label-txt'/f'{ip.stem}.txt',cache/a.split/(frame['key']+'_baseline.npz')]:
                if not path.is_file():raise FileNotFoundError(path)
        print('PREFLIGHT PASS:',len(frames),'frames; A checkpoint SHA256:',digest,flush=True)
        return
    import torch
    from phoenix import build_phoenix,PhoenixRefiner
    from refine_common_source import polygons
    from pycocotools import mask as mu
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    out=(a.out or root/'run-phoenix'/f'evidence_{a.split}_{datetime.datetime.now():%Y%m%d_%H%M%S}').resolve()
    out.mkdir(parents=True,exist_ok=False);(out/'masks').mkdir();(out/'local_panels').mkdir()
    spec=dict(checkpoint=str(ck),checkpoint_sha256=digest,phoenix_source=str(source),
              refiner_sha256=sha(source/'phoenix/refiner.py'),split=a.split,test_history=a.test_history,
              frontend=protocol,scenes=split_scenes,frames=len(frames),iterations=a.iterations,smoke=bool(a.limit_frames),encoder='vit_h',
              strategy='adaptive_rollback' if gate else f'fixed{a.iterations}',
              gate=dict(sha256=sha(a.gate_model),metadata=gate.metadata) if gate else None,
              verify_native=a.verify_native,
              cache_frames_sha256=sha(cache/f'{a.split}_frames.json'),
              primary='macro GT-instance completeness=TP/(TP+FN); frozen cache box match; unmatched GT=0',
              safeguards='paired precision, IoU, Dice, Boundary IoU and independent all-prediction mask AP/AR',
              boundary='inner band: mask minus 3x3 erosion, d=max(1,round(0.02*image diagonal)), zero padding',
              detail_proxy='GT minus 5x5 binary opening, one iteration; proxy only, not semantic thin/corner labels',
              coco='single category, original GT polygons, scores unchanged, IoU .50:.05:.95, maxDets 1/10/100',
              scope='ALL cached predictions and ALL cached frames, including zero-GT frames; upstream confidence cutoff retained',
              visualization='top 10 worst delta IoU + top 10 best + 10 random; descriptive, not prevalence estimate',
              script_sha256={f:sha(Path(__file__).parent/f) for f in ['evaluate_iterations.py','evidence_metrics.py','gate.py']},
              versions=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__))
    write_json(out/'protocol.json',spec)
    net=build_phoenix(str(ck),encoder='vit_h',device=a.device);ref=PhoenixRefiner(net.requires_grad_(False).eval())
    dataset=dict(info={},images=[],annotations=[],categories=[dict(id=1,name='object')])
    predictions={'before':[],'after':[]};rows=[];frame_lookup={};source_records=[]
    routing=[]; timings=[]
    for fi,f in enumerate(frames,1):
        key=f['key'];image_path=root/'datasets-new'/f['image'];scene=image_path.parent.parent
        image=np.asarray(Image.open(image_path).convert('RGB'));shape=tuple(f['shape'])
        if image.shape[:2]!=shape:raise ValueError('Image shape mismatch')
        gts,_=polygons(scene/'label-txt'/f'{image_path.stem}.txt',shape);gts=gts.astype(bool)
        with np.load(cache/a.split/(key+'_baseline.npz')) as z:
            packed=z['masks']
            if packed.shape[1:]!=(shape[0],(shape[1]+7)//8):raise ValueError('Invalid bitpacked mask shape')
            coarse=np.unpackbits(packed,axis=-1,count=shape[1]).astype(bool)
        if len(gts)!=f['gt_count'] or len(coarse)!=len(f['scores']):raise ValueError('Cache count mismatch')
        pair={int(g):int(i) for g,i in f['pairs'].items()}
        if len(set(pair.values()))!=len(pair) or any(g<0 or g>=len(gts) or i<0 or i>=len(coarse) for g,i in pair.items()):raise ValueError('Invalid pairing')
        dataset['images'].append(dict(id=fi,file_name=f['image'],height=shape[0],width=shape[1]))
        for g in gts:
            if not g.any():raise ValueError('Empty GT polygon mask')
            enc=encode(g)
            dataset['annotations'].append(dict(id=len(dataset['annotations'])+1,image_id=fi,category_id=1,
                segmentation=enc,area=int(g.sum()),bbox=mu.toBbox(enc).tolist(),iscrowd=0))
        refined=[]
        if a.device.startswith('cuda'):torch.cuda.synchronize(a.device)
        t0=time.perf_counter()
        if len(coarse):ref.set_image(image)
        for pi,n in enumerate(coarse):
            selected, attempted, gains = 0, 0, []
            if not n.any():
                r=np.zeros(shape,bool)
            elif gate:
                r,selected,attempted,gains=adaptive_refine(ref,n,float(f['scores'][pi]),gate,a.verify_native)
            else:
                selected=attempted=a.iterations
                r=np.asarray(ref.refine_current(n.astype(np.float32),refine_iters=attempted),dtype=bool)
            if r.shape!=shape:raise ValueError('Refined mask shape mismatch')
            refined.append(r)
            routing.append(dict(frame=key,scene=scene.name,pred_index=pi,selected=selected,attempted=attempted,
                **{f'gain_round{k}':gains[k-2] if k-2<len(gains) else None for k in range(2,MAX_ROUNDS+1)}))
        if a.device.startswith('cuda'):torch.cuda.synchronize(a.device)
        timings.append(dict(frame=key,predictions=len(coarse),phoenix_ms=1000*(time.perf_counter()-t0)))
        for pi,(n,r) in enumerate(zip(coarse,refined,strict=True)):
            Image.fromarray(r.astype(np.uint8)*255).save(out/'masks'/f'{key}_p{pi:03d}.png')
            for stage,m in [('before',n),('after',r)]:
                # Keep empty predictions as empty RLE so detection accounting is explicit.
                predictions[stage].append(dict(image_id=fi,category_id=1,score=float(f['scores'][pi]),segmentation=encode(m)))
        for gi,g in enumerate(gts):
            pi=pair.get(gi);empty=np.zeros(shape,bool)
            n=coarse[pi] if pi is not None else empty;r=refined[pi] if pi is not None else empty
            row=dict(id=f'{key}_g{gi:03d}',frame=key,scene=scene.name,gt_index=gi,pred_index=pi,unmatched_gt=int(pi is None))
            row.update(paired(g,n,r));rows.append(row)
        frame_lookup[key]=f
        source_records.append(dict(frame=key,image=str(image_path),image_sha256=sha(image_path),
            gt_polygons=str(scene/'label-txt'/f'{image_path.stem}.txt'),gt_sha256=sha(scene/'label-txt'/f'{image_path.stem}.txt'),
            coarse_cache=str(cache/a.split/(key+'_baseline.npz')),coarse_sha256=sha(cache/a.split/(key+'_baseline.npz'))))
        if fi%10==0 or fi==1:print(f'[{a.split}] frame {fi}/{len(frames)}, paired GT {len(rows)}, predictions {len(predictions["after"])}',flush=True)
    if not rows:raise ValueError('No GT instances')
    write_csv(out/'phoenix_timing.csv',timings)
    if routing:write_csv(out/'routing.csv',routing)
    write_csv(out/'instance_metrics.csv',rows);write_json(out/'source_manifest.json',source_records)
    write_csv(out/'failure_review_template.csv',[dict(id=r['id'],scene=r['scene'],
        delta_iou=r['delta_iou'],delta_completeness=r['delta_completeness'],
        residual_expansion='',thin_part_loss='',corner_loss='',neighbor_merge='',
        image_border_truncation='',annotation_issue='',reviewer='',notes='') for r in rows])
    write_json(out/'coco_gt.json',dataset)
    ap={}
    for stage in predictions:
        write_json(out/f'coco_{stage}.json',predictions[stage]);ap[stage]=coco_score(dataset,predictions[stage])
    table=[]
    for stage in ['before','after']:
        row=dict(stage=stage,instances=len(rows),frames=len(frames),scenes=len(split_scenes[a.split]))
        for k in METRICS:
            values=[r[stage+'_'+k] for r in rows if r[stage+'_'+k] is not None]
            row[k]=float(np.mean(values)) if values else None
        row.update(ap[stage]);table.append(row)
    write_csv(out/'paper_comparison.csv',table)
    write_json(out/'summary.json',dict(comparison=table,
        scene_bootstrap_deltas={k:scene_bootstrap(rows,'delta_'+k) for k in METRICS},
        transitions={k:dict(pixels=sum(r[k] for r in rows),affected_instances=sum(r['has_'+k] for r in rows),denominator=len(rows)) for k in ['removed_fp','recovered_fn','retained_fp','retained_fn','new_fn','new_fp']},
        degraded_instances=sum(r['degraded'] for r in rows),unmatched_gt=sum(r['unmatched_gt'] for r in rows)))
    scene_table=[]
    for scene in sorted({r['scene'] for r in rows}):
        subset=[r for r in rows if r['scene']==scene]
        for stage in ['before','after']:
            s=dict(scene=scene,stage=stage,instances=len(subset))
            for k in METRICS:
                vals=[r[stage+'_'+k] for r in subset if r[stage+'_'+k] is not None]
                s[k]=float(np.mean(vals)) if vals else None
            scene_table.append(s)
    write_csv(out/'per_scene.csv',scene_table)
    ordered=sorted(rows,key=lambda x:x['delta_iou']);rng=np.random.default_rng(20261122)
    selected=[('worst',r) for r in ordered[:10]]+[('best',r) for r in ordered[-10:]]
    selected += [('random',rows[i]) for i in rng.choice(len(rows),size=min(10,len(rows)),replace=False)]
    visual_index=[]
    for index,(group,r) in enumerate(selected):
        f=frame_lookup[r['frame']];image_path=root/'datasets-new'/f['image'];scene=image_path.parent.parent
        image=np.asarray(Image.open(image_path).convert('RGB'));gts,_=polygons(scene/'label-txt'/f'{image_path.stem}.txt',tuple(f['shape']))
        g=gts[r['gt_index']].astype(bool);n=np.zeros_like(g);pred=n.copy();pi=r['pred_index']
        if pi is not None:
            with np.load(cache/a.split/(r['frame']+'_baseline.npz')) as z:n=np.unpackbits(z['masks'][pi],axis=-1,count=g.shape[1]).astype(bool)
            pred=np.asarray(Image.open(out/'masks'/f'{r["frame"]}_p{pi:03d}.png'))>0
        name=f'{index:03d}_{group}.png'
        local_plot(image,g,n,pred,out/'local_panels'/name,f'{r["id"]} | IoU {r["before_iou"]:.4f} -> {r["after_iou"]:.4f}')
        visual_index.append(dict(id=r['id'],group=group,file=name))
    write_json(out/'local_panels/index.json',visual_index)
    if not a.limit_frames and a.iterations == 2:
        write_json(out/'baseline_record.json', {
            'baseline': 'Phoenix ViT-H A, 2 refinement iterations',
            'split': a.split,
            'iterations': a.iterations,
            'checkpoint_sha256': digest,
            'frontend_sha256': protocol['baseline_sha256'],
            'cache_frames_sha256': spec['cache_frames_sha256'],
            'frames': len(frames),
            'gt_instances': len(rows),
            'metrics': 'paper_comparison.csv',
            'summary': 'summary.json',
            'protocol': 'protocol.json',
        })
    print('COMPLETE:',out,flush=True)


if __name__=='__main__':main()
