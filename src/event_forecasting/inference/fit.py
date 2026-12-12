"""Batched MAP and Gaussian reparameterization BBVI."""
import math
import torch
from event_forecasting.models.glm import init, likelihood, log_prior

def fit_map(model,data,teams,std,steps=600,lr=.04,tol=None):
    """Optional per-fit convergence freezing, with a fixed maximum budget.

    M1 has two independent blocks; freeze each separately so M0/M1 goal
    estimates follow the same optimization path. Others freeze jointly.
    Norms are gradients of negative log joint per match, not raw likelihood.
    """
    g=data["goals"]
    w=init(model,len(g),teams,g.device,g.dtype).requires_grad_()
    opt=torch.optim.Adam([w],lr=lr)
    n=g.shape[1]
    trace=[]
    active=torch.ones(w.shape[:2],dtype=torch.bool,device=w.device)
    stopped=torch.full(w.shape[:2],steps,dtype=torch.long,device=w.device)
    for step in range(steps):
        opt.zero_grad()
        joint=likelihood(model,w,data).sum(-1)+log_prior(model,w,std)
        (-joint.sum()/n).backward()
        if tol is not None and step>=min(100,steps-1) and step%25==0:
            block_norm=w.grad.detach().norm(dim=-1)
            done=block_norm<=tol if model=="M1" else (block_norm.norm(dim=-1)<=tol)[:,None].expand_as(active)
            newly=active & done
            stopped=torch.where(newly,torch.full_like(stopped,step),stopped)
            active=active & ~done
            if not active.any():
                trace.append({"step":step,"mean_log_joint":joint.detach().mean().item(),"active_blocks":0})
                break
        # Adam momentum could otherwise move a converged block.
        before=w.detach().clone() if tol is not None else None
        opt.step()
        if before is not None:
            with torch.no_grad():
                w.copy_(torch.where(active[...,None],w,before))
        if step==0 or (step+1)%100==0 or step+1==steps:
            trace.append({"step":step+1,"mean_log_joint":joint.detach().mean().item(),
                          "active_blocks":int(active.sum().item())})
    joint=likelihood(model,w,data).sum(-1)+log_prior(model,w,std)
    grad,=torch.autograd.grad(-joint.sum()/n,w)
    block_norm=grad.detach().norm(dim=-1)
    norm=block_norm.norm(dim=-1)
    criterion=block_norm.max(dim=-1).values if model=="M1" else norm
    if not torch.isfinite(w).all() or not torch.isfinite(norm).all():
        raise FloatingPointError(model)
    trace.append({"final":True,"criterion":criterion.cpu().tolist(),
                  "iterations":stopped.max(dim=-1).values.cpu().tolist(),
                  "tolerance":tol,
                  "converged":(criterion<=tol).cpu().tolist() if tol is not None else None})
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
