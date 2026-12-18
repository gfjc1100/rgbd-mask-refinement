"""Fixed original-resolution paired metrics. No neural-network dependencies."""
import numpy as np
from scipy.ndimage import binary_erosion, binary_opening
from common import counts


def band(mask, ratio=0.02):
    # 3x3 repeated erosion, zero outside image; image diagonal scaling.
    d = max(1, int(round(ratio * np.hypot(*mask.shape))))
    return mask & ~binary_erosion(mask, structure=np.ones((3, 3)), iterations=d, border_value=0)


def metrics(gt, pred, ratio=0.02):
    if not gt.any():
        raise ValueError('Paired metrics require a nonempty GT instance.')
    tp = int((gt & pred).sum()); fp = int((~gt & pred).sum()); fn = int((gt & ~pred).sum())
    gb, pb = band(gt, ratio), band(pred, ratio)
    # Explicit proxy, not an anatomical/semantic thin-part or corner annotation.
    detail = gt & ~binary_opening(gt, structure=np.ones((5, 5)), border_value=0)
    return dict(iou=tp/(tp+fp+fn), dice=2*tp/(2*tp+fp+fn),
                completeness=tp/(tp+fn), precision=tp/(tp+fp) if tp+fp else 0.,
                boundary_iou=float((gb & pb).sum()/max(1, (gb | pb).sum())),
                detail_proxy_recall=float((detail & pred).sum()/detail.sum()) if detail.any() else None,
                gt_area=int(gt.sum()), detail_proxy_area=int(detail.sum()), tp=tp, fp=fp, fn=fn)


def paired(gt, coarse, refined, ratio=0.02):
    b, a = metrics(gt, coarse, ratio), metrics(gt, refined, ratio)
    c = counts(gt, coarse, refined, np.ones_like(gt))
    out = {f'{stage}_{k}': v for stage, m in [('before', b), ('after', a)] for k,v in m.items()}
    for k in ['iou', 'dice', 'completeness', 'precision', 'boundary_iou', 'detail_proxy_recall']:
        out['delta_'+k] = a[k]-b[k] if a[k] is not None and b[k] is not None else None
    out.update(removed_fp=c['removed_fp'], recovered_fn=c['recovered'],
               retained_fp=b['fp']-c['removed_fp'], retained_fn=b['fn']-c['recovered'],
               new_fn=c['new_deleted'], new_fp=c['new_added_fp'])
    # Non-exclusive error-presence flags; magnitudes remain available above.
    for k in ['removed_fp','recovered_fn','retained_fp','retained_fn','new_fn','new_fp']:
        out['has_'+k] = int(out[k] > 0)
    out['degraded'] = int(out['delta_iou'] < -1e-12)
    return out


def scene_bootstrap(rows, key, repeats=2000):
    """Resample scenes, retaining all correlated frames/instances within each scene."""
    scenes = sorted({r['scene'] for r in rows})
    groups = [[r[key] for r in rows if r['scene']==s and r[key] is not None] for s in scenes]
    sums = np.array([sum(x) for x in groups]); ns = np.array([len(x) for x in groups])
    if len(scenes)<2 or not ns.sum():
        return None
    rng = np.random.default_rng(20261122)
    idx = rng.integers(len(scenes), size=(repeats,len(scenes)))
    den = ns[idx].sum(1); valid = den>0
    values = sums[idx].sum(1)[valid]/den[valid]
    return dict(mean=float(sums.sum()/ns.sum()), ci95=np.quantile(values,[.025,.975]).tolist(),
                unit='scene cluster bootstrap', scenes=len(scenes), draws=repeats,
                seed=20261122, caveat='Sampling uncertainty only; not training-seed variability.')
