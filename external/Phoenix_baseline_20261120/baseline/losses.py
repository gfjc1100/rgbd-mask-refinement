"""Paper-guided CMRL reconstruction, NOT released author training code.
Eq.2-5, sampled keys/anchors for bounded memory. Self term keeps the
cross-class success union in the supplied v1 equation; no silent correction.
"""
import torch
from torch import nn
from torch.nn import functional as F

class CMRL(nn.Module):
    def __init__(self, channels=32, samples=128, keys=1024, temperature=0.1):
        super().__init__()
        self.projector=nn.Sequential(nn.Conv2d(channels,32,1),nn.ReLU(),nn.Conv2d(32,32,1),nn.ReLU(),nn.Conv2d(32,32,1))
        self.samples,self.keys,self.temperature=samples,keys,temperature
    def forward(self, features, gt, noisy, refined, valid):
        size=features.shape[-2:]
        def flat(x):
            return F.interpolate(x.float()[None,None],size=size,mode="nearest").flatten()>0.5
        t,n,r,v=map(flat,(gt,noisy,refined,valid))
        z=F.normalize(self.projector(features)[0].flatten(1).T,dim=-1)
        regs=dict(tf=t&n&r&v,tb=~t&~n&~r&v,sf=t&~n&r&v,sb=~t&n&~r&v,ff=t&~n&~r&v,fb=~t&n&r&v)
        def sample(m,k):
            ids=m.nonzero().flatten()
            return ids[torch.randperm(len(ids),device=z.device)[:k]]
        zero=z.sum()*0
        def attraction(anchor,positive):
            a=sample(anchor,self.samples);pos=sample(positive,self.samples)
            if not len(a) or not len(pos): return zero
            # Positive keys are a subset of denominator keys by construction.
            allkeys=torch.unique(torch.cat((sample(v,self.keys),pos)))
            num=(z[a]@z[pos].T)/self.temperature
            den=(z[a]@z[allkeys].T)/self.temperature
            return (torch.logsumexp(den,1)-torch.logsumexp(num,1)).mean()
        def repulsion(anchor,negative):
            a=sample(anchor,self.samples);b=sample(negative,self.keys)
            if not len(a) or not len(b): return zero
            return torch.logsumexp(z[a]@z[b].T/self.temperature,1).mean()
        intra=attraction(regs['ff'],regs['sf']|regs['tf'])+attraction(regs['fb'],regs['sb']|regs['tb'])
        inter=repulsion(regs['ff'],regs['fb']|regs['sb']|regs['tb'])+repulsion(regs['fb'],regs['ff']|regs['sf']|regs['tf'])
        self_loss=attraction(regs['ff']|regs['fb'],regs['sf']|regs['sb'])
        return dict(intra=intra,inter=inter,self=self_loss)

def segmentation_loss(logits,gt,valid,scores):
    """Our training choice: all-candidate BCE+Dice and IoU-head MSE."""
    x=logits[0];t=gt.expand_as(x);v=valid.expand_as(x).float()
    bce=(F.binary_cross_entropy_with_logits(x,t,reduction='none')*v).sum()/v.sum().clamp_min(1)
    prob=x.sigmoid()*v;tv=t*v
    dice=(1-(2*(prob*tv).sum((-2,-1))+1)/(prob.sum((-2,-1))+tv.sum((-2,-1))+1)).mean()
    with torch.no_grad():
        pred=x>0;truth=t>0.5;vb=v>0
        inter=(pred&truth&vb).sum((-2,-1)).float()
        union=((pred|truth)&vb).sum((-2,-1)).float()
        quality=inter/union.clamp_min(1)
    return bce+dice+F.mse_loss(scores[0],quality)
