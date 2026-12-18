"""Decode existing ORIGINAL-resolution bitpacked baseline masks; no inference.
Preserves recorded GT-pred matching. Train: reliable matched nonempty only.
Val/test: every GT retained; unmatched GT uses empty prediction.
All predictions also recorded separately for later complete detection evaluation.
"""
import argparse,json,os,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from refine_common_source import polygons,labels3,imread

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--splits',nargs='+',choices=['train','val','test'],default=['train','val']);p.add_argument('--audit-only',action='store_true');p.add_argument('--max-frames',type=int,default=0)
 a=p.parse_args();root=a.root.resolve();out=a.out.resolve()
 cache=root/'run-modify/instance_ownership_seed0_v1/cache';test=root/'run-modify/instance_diagnostics_seed0_v3/test_cache'
 weight=root/'run-modify/neighbor_pair_seed0_v1/runs/neighbor0_seed0/weights/best.pt'
 digest=hashlib.sha256(weight.read_bytes()).hexdigest()
 if not a.audit_only:out.mkdir(parents=True,exist_ok=False)
 rows=[];predrows=[];stats={}
 def relative(x):return Path(os.path.relpath(x,out)).as_posix()
 def save(mask,path):
  if not a.audit_only:
   path.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(mask.astype(np.uint8)*255).save(path)
 for split in a.splits:
  c=test if split=='test' else cache;protocol=json.loads((c/'protocol.json').read_text())
  if protocol['baseline_sha256']!=digest:raise ValueError('Wrong frozen front-end')
  frames=json.loads((c/f'{split}_frames.json').read_text());frames=frames[:a.max_frames] if a.max_frames else frames
  st=dict(frames=0,predictions=0,gt=0,matched=0,unmatched_gt=0,unmatched_predictions=0,train_skipped=0,manifest_rows=0)
  for frame in frames:
   image=root/'datasets-new'/frame['image'];scene=image.parent.parent;shape=tuple(frame['shape']);key=frame['key']
   for f in [image,scene/'depth'/image.name,scene/'label'/image.name,scene/'label-txt'/(image.stem+'.txt')]:
    if not f.is_file():raise FileNotFoundError(f)
   with Image.open(image) as im:
    if im.size!=(shape[1],shape[0]):raise ValueError('RGB shape mismatch')
   with np.load(c/split/(key+'_baseline.npz')) as z:
    packed=z['masks']
    if packed.shape[1:]!=(shape[0],(shape[1]+7)//8):raise ValueError('Packed shape mismatch')
    masks=np.unpackbits(packed,axis=-1,count=shape[1]).astype(bool)
   gt,_=polygons(scene/'label-txt'/(image.stem+'.txt'),shape)
   if len(gt)!=frame['gt_count'] or len(masks)!=len(frame['boxes']):raise ValueError('Count mismatch')
   pairs={int(g):int(i) for g,i in frame['pairs'].items()}
   if len(set(pairs.values()))!=len(pairs):raise ValueError('Duplicate matching')
   if any(g>=len(gt) or i>=len(masks) for g,i in pairs.items()):raise ValueError('Invalid matching')
   for i,m in enumerate(masks):
    mp=out/'coarse'/split/f'{key}_p{i:03d}.png';save(m,mp)
    predrows.append(dict(split=split,frame=key,pred=i,image=relative(image),coarse=relative(mp),box=frame['boxes'][i],score=frame['scores'][i]))
   src=imread(scene/'label'/image.name) if split=='train' else None
   for gi,g in enumerate(gt):
    pi=pairs.get(gi);valid=None
    if split=='train':
     if pi is None or not masks[pi].any():st['train_skipped']+=1;continue
     y,meta=labels3(src,gt,gi)
     if not meta['eligible']:st['train_skipped']+=1;continue
     valid=y!=255
    mp=out/'coarse'/split/f'{key}_p{pi:03d}.png' if pi is not None else out/'coarse'/split/f'{key}_missing_gt{gi:03d}.png'
    if pi is None:save(np.zeros(shape,bool),mp)
    gp=out/'gt'/split/f'{key}_g{gi:03d}.png';save(g,gp)
    row=dict(id=f'{key}_g{gi:03d}',scene=scene.name,split=split,image=relative(image),coarse=relative(mp),gt=relative(gp),depth=relative(scene/'depth'/image.name),pred_index=pi,gt_index=gi,smoke=bool(a.max_frames))
    if valid is not None:
     vp=out/'valid'/split/f'{key}_g{gi:03d}.png';save(valid,vp);row['valid']=relative(vp)
    rows.append(row);st['manifest_rows']+=1
   st['frames']+=1;st['predictions']+=len(masks);st['gt']+=len(gt);st['matched']+=len(pairs);st['unmatched_gt']+=len(gt)-len(pairs);st['unmatched_predictions']+=len(masks)-len(pairs)
  stats[split]=st
 report=dict(root=str(root),front_end_sha256=digest,smoke=bool(a.max_frames),audit_only=a.audit_only,splits=stats,GT_policy='train reliable labels3 valid mask; val/test full polygon GT, matches previous evaluation',AP_status='not computed; predictions_all.jsonl includes unmatched predictions but separate AP adapter required')
 if not a.audit_only:
  (out/'data.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
  (out/'predictions_all.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in predrows),encoding='utf-8')
  (out/'export_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
