"""Predictive scoring on the common match-level observation space."""
import torch
from event_forecasting.models.glm import components,poisson,nb,likelihood,sample

@torch.no_grad()
def outcome_pmf(model,w,ids,max_goal=50):
    eta,_,_,k=components(model,w,ids)
    grid=torch.arange(max_goal+1,device=w.device,dtype=w.dtype)
    lp=nb(grid,eta[...,None],k[...,None]) if model in ("M3","M4") else poisson(grid,eta[...,None])
    pmf=lp.exp()
    mass=pmf.sum(-1)
    tail=(1-mass.prod(-1)).clamp_min(0)
    pmf=pmf/mass[...,None].clamp_min(1e-30)
    h,a=pmf[:,:,0],pmf[:,:,1]
    return torch.stack(((h*(a.cumsum(-1)-a)).sum(-1),(h*a).sum(-1),(a*(h.cumsum(-1)-h)).sum(-1)),-1),tail

@torch.no_grad()
def score(model,w,data,posterior=False):
    lp=likelihood(model,w,data,"goals")
    joint=likelihood(model,w,data)
    probs,tail=outcome_pmf(model,w,data["ids"])
    g=data["goals"]
    if posterior:
        logn=torch.log(w.new_tensor(len(w)))
        lp=torch.logsumexp(lp,0,keepdim=True)-logn
        joint=torch.logsumexp(joint,0,keepdim=True)-logn
        probs=probs.mean(0,keepdim=True)
        tail=tail.max(0,keepdim=True).values
        g=g[:1]
    y=torch.where(g[:,:,0]>g[:,:,1],0,torch.where(g[:,:,0]==g[:,:,1],1,2))
    actual=probs.gather(-1,y[...,None]).squeeze(-1).clamp_min(1e-30)
    return {"goal_ll":lp.mean(-1),"outcome_ll":actual.log().mean(-1),
            "brier":(probs-torch.nn.functional.one_hot(y,3)).square().sum(-1).mean(-1),
            "joint_ll":joint.mean(-1),"max_tail":tail.max(-1).values,
            "match_ll":lp,"outcome_probs":probs}

def discrepancy(g,s=None):
    total=g.sum(-1)
    out={"mean_goals":total.mean(-1),"var_goals":total.var(-1,unbiased=False),
         "draw_rate":(g[:,:,0]==g[:,:,1]).float().mean(-1),
         "home_win":(g[:,:,0]>g[:,:,1]).float().mean(-1),
         "zero_goals":(total==0).float().mean(-1),
         "high_scoring":(total>=5).float().mean(-1)}
    if s is not None:
        x=s.flatten(1); y=g.flatten(1)
        x=x-x.mean(-1,keepdim=True); y=y-y.mean(-1,keepdim=True)
        out["shot_goal_corr"]=(x*y).sum(-1)/(x.square().sum(-1)*y.square().sum(-1)).sqrt().clamp_min(1e-9)
    return out

@torch.no_grad()
def replicated(model,w,data):
    g,s=sample(model,w,data["ids"])
    if model=="M2G":
        s=None
    return discrepancy(g,s),discrepancy(data["goals"],data["shots"] if s is not None else None)
