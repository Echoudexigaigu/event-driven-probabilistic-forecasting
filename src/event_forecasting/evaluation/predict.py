"""Predictive scoring on the common match-level observation space."""
import torch
from event_forecasting.models.glm import components,poisson,nb,likelihood,sample,OVER

@torch.no_grad()
def outcome_pmf(model,w,ids,max_goal=50,tol=1e-7,cap=8192,chunk=256):
    """Adaptive, bounded-memory double-precision probability grid.

    A failed grid is explicitly NaN, never silently renormalized.
    Tail is joint mass outside the square; conditional independence is assumed.
    """
    eta,_,_,k=components(model,w,ids)
    shape=eta.shape[:-1]
    eta=eta.reshape(-1,2).double()
    k=k.expand(*shape,1).reshape(-1,1).double()
    all_probs=[]; all_tails=[]
    for start in range(0,len(eta),chunk):
        z=eta[start:start+chunk]; kk=k[start:start+chunk]
        limit=min(max_goal,cap)
        while True:
            grid=torch.arange(limit+1,device=w.device,dtype=torch.float64)
            lp=nb(grid,z[...,None],kk[...,None]) if model in OVER else poisson(grid,z[...,None])
            pmf=lp.exp()
            mass=pmf.sum(-1)
            tail=(1-mass.prod(-1)).clamp_min(0)
            valid=torch.isfinite(mass).all(-1) & (mass<=1+tol).all(-1) & (tail<=tol)
            if valid.all() or limit>=cap:
                break
            limit=min(2*limit+1,cap)
        pmf=pmf/mass[...,None].clamp_min(1e-300)
        h,a=pmf[:,0],pmf[:,1]
        hc=torch.nn.functional.pad(h.cumsum(-1)[...,:-1],(1,0))
        ac=torch.nn.functional.pad(a.cumsum(-1)[...,:-1],(1,0))
        p=torch.stack(((h*ac).sum(-1),(h*a).sum(-1),(a*hc).sum(-1)),-1)
        p=torch.where(valid[:,None],p,torch.full_like(p,float("nan")))
        all_probs.append(p.to(w.dtype)); all_tails.append(tail.to(w.dtype))
    return torch.cat(all_probs).reshape(*shape,3),torch.cat(all_tails).reshape(*shape)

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
            "invalid_outcomes":(~torch.isfinite(probs).all(-1)).sum(-1),
            "match_ll":lp,"outcome_probs":probs}

def discrepancy(g,s=None):
    total=g.sum(-1)
    out={"mean_goals":total.mean(-1),"var_goals":total.var(-1,unbiased=False),
         "draw_rate":(g[:,:,0]==g[:,:,1]).float().mean(-1),
         "home_win":(g[:,:,0]>g[:,:,1]).float().mean(-1),
         "zero_goals":(total==0).float().mean(-1),
         "high_scoring":(total>=5).float().mean(-1)}
    def corr(x,y):
        x=x-x.mean(-1,keepdim=True); y=y-y.mean(-1,keepdim=True)
        denom=(x.square().sum(-1)*y.square().sum(-1)).sqrt()
        return torch.where(denom>0,(x*y).sum(-1)/denom.clamp_min(1e-12),torch.full_like(denom,float("nan")))
    out["home_away_goal_corr"]=corr(g[:,:,0],g[:,:,1])
    if s is not None:
        out["shot_goal_corr"]=corr(s.flatten(1),g.flatten(1))
        out["home_away_shot_corr"]=corr(s[:,:,0],s[:,:,1])
        out["home_shot_var"]=s[:,:,0].var(-1,unbiased=False)
        out["away_shot_var"]=s[:,:,1].var(-1,unbiased=False)
        out["home_shot_goal_corr"]=corr(s[:,:,0],g[:,:,0])
        out["away_shot_goal_corr"]=corr(s[:,:,1],g[:,:,1])
    return out

@torch.no_grad()
def replicated(model,w,data):
    g,s=sample(model,w,data["ids"])
    if model in ("M2G","M4G"):
        s=None
    return discrepancy(g,s),discrepancy(data["goals"],data["shots"] if s is not None else None)
