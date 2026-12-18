"""Target-domain decoder adaptation; not exact author training reproduction."""
import argparse,json,random,math
from pathlib import Path
from common import ROOT,manifest,load,sha
import numpy as np
import torch
from torch.nn import functional as F
from phoenix import build_phoenix, Predictor
from phoenix.utils.samrefiner import sam_input_prepare
from losses import CMRL,segmentation_loss

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--manifest',required=True);a.add_argument('--checkpoint',required=True)
    a.add_argument('--out',required=True);a.add_argument('--encoder',default='vit_h')
    a.add_argument('--device',default='cuda');a.add_argument('--steps',type=int,default=10000)
    a.add_argument('--accum',type=int,default=16);a.add_argument('--lr',type=float,default=1e-4)
    a.add_argument('--warmup',type=int,default=500);a.add_argument('--seed',type=int,default=0)
    a.add_argument('--cmrl-weight',type=float,default=0.0)
    a.add_argument('--prompt-drop',type=float,default=0.3)
    args=a.parse_args()
    if args.steps<1 or args.accum<1:raise ValueError('Positive steps/accum required')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    rows=manifest(args.manifest,'train');val=manifest(args.manifest,'val')
    if any(r.get('smoke') for r in rows+val):raise ValueError('Smoke export cannot be used for formal training')
    scenes={r['scene'] for r in rows}
    if scenes & {r['scene'] for r in val}:raise ValueError('Train/val scene leakage')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    net=build_phoenix(args.checkpoint,encoder=args.encoder,device=args.device)
    net.train();net.encoder.eval();net.freeze_encoder()
    predictor=Predictor(net)
    cmrl=CMRL().to(args.device)
    params=list(p for p in net.decoder.parameters() if p.requires_grad)
    if args.cmrl_weight:params+=list(cmrl.parameters())
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=5e-4)
    config=vars(args)|dict(initial_checkpoint_sha256=sha(args.checkpoint),manifest_sha256=sha(args.manifest),mode='target-domain-adaptation',cmrl='sampled-paper-reimplementation' if args.cmrl_weight else 'disabled')
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    log=(out/'train.jsonl').open('w',encoding='utf-8')
    order=list(range(len(rows)));random.shuffle(order);cursor=0
    for step in range(args.steps):
        factor=min((step+1)/max(1,args.warmup),1) if step<args.warmup else 0.5*(1+math.cos(math.pi*(step-args.warmup)/max(1,args.steps-args.warmup)))
        for group in opt.param_groups:group['lr']=args.lr*factor
        opt.zero_grad(set_to_none=True);total=0
        for micro in range(args.accum):
            if cursor==len(order):random.shuffle(order);cursor=0
            row=rows[order[cursor]];cursor+=1
            image,noisy,gt,valid=load(row)
            if not noisy.any():raise ValueError('Empty training coarse mask; document/exclude explicitly: '+row['id'])
            # Shared geometric augmentation. No GT used to generate prompts.
            if random.random()<0.5:
                image=np.ascontiguousarray(image[:,::-1]);noisy=noisy[:,::-1].copy();gt=gt[:,::-1].copy();valid=valid[:,::-1].copy()
            predictor.set_image(image)
            n=torch.as_tensor(noisy.copy(),device=args.device).float()
            g=torch.as_tensor(gt.copy(),device=args.device).float()
            v=torch.as_tensor(valid.copy(),device=args.device).bool()
            with torch.no_grad():
                prompts=sam_input_prepare(n.byte()[None],predictor.features,predictor.transform)
                mi=predictor.transform.apply_mask_torch(n[None,None],predictor.input_mask_size).squeeze(0)
                mi=net.mask_preprocess(mi,predictor.input_mask_size)
            drop=random.random()<args.prompt_drop
            points=None if drop else (prompts['point_coords'],prompts['point_labels'])
            boxes=None if drop else prompts['boxes']
            dec=net.decoder(image_embeddings=predictor.features,points=points,boxes=boxes,input_masks=mi)
            logits=net.postprocess_masks(dec['masks'][-1],predictor.input_size,predictor.original_size)
            loss=segmentation_loss(logits,g,v,dec['iou_predictions'])
            if args.cmrl_weight:
                best=int(dec['iou_predictions'][0].detach().argmax())
                refined=logits[0,best].detach()>0
                # Crop padding before matching CMRL features to original mask coordinates.
                feat=dec['upscaled_embedding']
                fh,fw=feat.shape[-2:];ih,iw=predictor.input_size
                feat=feat[:,:,:max(1,round(ih*fh/net.image_size)),:max(1,round(iw*fw/net.image_size))]
                terms=cmrl(feat,g,n,refined,v)
                loss=loss+args.cmrl_weight*sum(terms.values())
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            (loss/args.accum).backward();total+=float(loss.detach())/args.accum
        if any(p.grad is not None for p in net.encoder.parameters()):raise RuntimeError('Encoder received gradients')
        torch.nn.utils.clip_grad_norm_(params,0.1);opt.step()
        log.write(json.dumps(dict(step=step+1,loss=total,lr=opt.param_groups[0]['lr']))+'\n');log.flush()
        if step==0 or (step+1)%10==0:print(f'step={step+1} loss={total:.6f}',flush=True)
        if (step+1)%1000==0 or step+1==args.steps:
            torch.save(dict(model_state=net.state_dict(),projector_state=cmrl.state_dict(),optimizer=opt.state_dict(),step=step+1,config=config),out/f'step_{step+1:06d}.pt')
    log.close()
if __name__=='__main__':main()
