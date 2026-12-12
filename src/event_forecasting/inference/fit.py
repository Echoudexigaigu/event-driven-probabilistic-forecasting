"""Batched MAP and Gaussian reparameterization BBVI."""
import math
import torch
from event_forecasting.models.glm import init, likelihood, log_prior

def fit_map(model,data,teams,std,steps=600,lr=.04):
    g=data["goals"]
    w=init(model,len(g),teams,g.device,g.dtype).requires_grad_()
    opt=torch.optim.Adam([w],lr=lr)
    n=g.shape[1]
    trace=[]
    for step in range(steps):
        opt.zero_grad()
        joint=likelihood(model,w,data).sum(-1)+log_prior(model,w,std)
        (-joint.sum()/n).backward()
        opt.step()
        if step==0 or (step+1)%100==0 or step+1==steps:
            trace.append({"step":step+1,"mean_log_joint":joint.detach().mean().item()})
    joint=likelihood(model,w,data).sum(-1)+log_prior(model,w,std)
    grad,=torch.autograd.grad(-joint.sum()/n,w)
    norm=grad.flatten(1).norm(dim=1).detach()
    if not torch.isfinite(w).all() or not torch.isfinite(norm).all():
        raise FloatingPointError(model)
    return w.detach(),norm,trace

def fit_vi(model,data,w,std,steps=800,lr=.015,samples=8):
    if len(w)!=1:
        raise ValueError("VI expects one selected configuration")
    mu=w.clone().requires_grad_()
    rho=torch.full_like(mu,-3.).requires_grad_()
    opt=torch.optim.Adam([mu,rho],lr=lr)
    expanded={k:v.expand(samples,*v.shape[1:]) for k,v in data.items()}
    trace=[]
    for step in range(steps):
        opt.zero_grad()
        sd=torch.nn.functional.softplus(rho)+1e-6
        z=mu+sd*torch.randn((samples,*mu.shape[1:]),device=w.device,dtype=w.dtype)
        joint=likelihood(model,z,expanded).sum(-1)+log_prior(model,z,std.expand(samples))
        entropy=(sd.log()+.5*math.log(2*math.pi*math.e)).sum()
        elbo=joint.mean()+entropy
        (-elbo/data["goals"].shape[1]).backward()
        opt.step()
        if step==0 or (step+1)%100==0 or step+1==steps:
            trace.append({"step":step+1,"elbo":elbo.detach().item()})
    sd=torch.nn.functional.softplus(rho)+1e-6
    if not torch.isfinite(mu).all() or not torch.isfinite(sd).all():
        raise FloatingPointError("VI "+model)
    return mu.detach(),sd.detach(),trace
