import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'Phoenix-main'))
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def manifest(path,split):
    path=Path(path).resolve();rows=[];ids=set()
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        r=json.loads(line)
        if r['split']!=split:continue
        if r['id'] in ids:raise ValueError('Duplicate id')
        ids.add(r['id'])
        for k in ('image','coarse','gt','valid','depth'):
            if r.get(k):
                q=Path(r[k]);r[k]=str(q if q.is_absolute() else path.parent/q)
                if not Path(r[k]).is_file():raise FileNotFoundError(r[k])
        if not r.get('gt'):raise ValueError('GT required for training/evaluation')
        rows.append(r)
    if not rows:raise ValueError('Empty split '+split)
    return rows
def mask(path):
    a=np.asarray(Image.open(path))
    if a.ndim!=2:raise ValueError('Mask must be single channel')
    if not set(np.unique(a)).issubset({0,1,255}):raise ValueError('Expected binary mask 0/1 or 0/255')
    return a>0
def load(r):
    im=np.array(Image.open(r['image']).convert('RGB'));n=mask(r['coarse']);g=mask(r['gt'])
    v=mask(r['valid']) if r.get('valid') else np.ones_like(g)
    if n.shape!=g.shape or n.shape!=im.shape[:2] or v.shape!=g.shape:raise ValueError('Unaligned image/masks '+r['id'])
    if not v.any():raise ValueError('No valid supervision')
    return im,n,g,v

def counts(g,n,r,v):
    def c(x):return int((x&v).sum())
    tp,fp,fn=c(r&g),c(r&~g),c(~r&g)
    kept=c(n&g);miss=c(~n&g);bad=c(n&~g)
    def ratio(a,b):return a/b if b else None
    return dict(tp=tp,fp=fp,fn=fn,iou=ratio(tp,tp+fp+fn),fn_rate=ratio(fn,c(g)),fp_over_pred=ratio(fp,c(r)),new_deleted=c(n&g&~r),new_added_fp=c(~n&~g&r),recovered=c(~n&g&r),removed_fp=c(n&~g&~r),keep_den=kept,recovery_den=miss,fp_remove_den=bad,new_deleted_rate=ratio(c(n&g&~r),kept),recovery_rate=ratio(c(~n&g&r),miss))
