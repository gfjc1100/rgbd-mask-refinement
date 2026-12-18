"""Paired instance-mask evaluation. NOT full detection/mask AP or grasp success."""
import argparse,json,time
from pathlib import Path
from common import manifest,load,counts,sha
import numpy as np
from PIL import Image
import torch
from phoenix import build_phoenix,PhoenixRefiner

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True);p.add_argument('--encoder',default='vit_h');p.add_argument('--device',default='cuda')
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--iters',type=int,default=5)
    a=p.parse_args();rows=manifest(a.manifest,a.split);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    (out/'masks').mkdir();net=build_phoenix(a.checkpoint,encoder=a.encoder,device=a.device);ref=PhoenixRefiner(net)
    records=[];cached=None
    for idx,r in enumerate(rows):
        image,n,g,v=load(r)
        if 'cuda' in a.device:torch.cuda.synchronize()
        start=time.perf_counter()
        if r['image']!=cached:ref.set_image(image);cached=r['image']
        pred=ref.refine_current(n.astype(np.float32),refine_iters=a.iters) if n.any() else np.zeros_like(n)
        if 'cuda' in a.device:torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        maskfile=f'masks/{idx:06d}.png';Image.fromarray(pred.astype(np.uint8)*255).save(out/maskfile)
        entry=dict(id=r['id'],scene=r['scene'],mask=maskfile,seconds=seconds,before=counts(g,n,n,v),after=counts(g,n,pred,v))
        # Optional depth is used for evaluation ONLY, never passed into the refiner.
        if r.get('depth'):
            d=np.load(r['depth']) if r['depth'].endswith('.npy') else np.asarray(Image.open(r['depth']))
            if d.shape!=g.shape:raise ValueError('Unaligned depth')
            vd=np.isfinite(d)&(d>0)&v
            entry['valid_depth']=counts(g,n,pred,vd)
        records.append(entry)
    summary=dict(n=len(records),scope='manifest paired instances; excludes unlisted false detections; no AP',checkpoint_sha256=sha(a.checkpoint),config=vars(a))
    for stage in ['before','after']:
        pool={k:sum(x[stage][k] for x in records) for k in ['tp','fp','fn','new_deleted','recovered','removed_fp','new_added_fp']}
        macro={k:float(np.mean([x[stage][k] for x in records if x[stage][k] is not None])) if any(x[stage][k] is not None for x in records) else None for k in ['iou','fn_rate','new_deleted_rate','recovery_rate']}
        summary[stage]=dict(pooled_counts=pool,macro=macro)
    (out/'instances.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
