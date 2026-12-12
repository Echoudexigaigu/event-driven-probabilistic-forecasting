"""Vectorized GLMs; parameters [B, blocks, 2*T+3], observations [B,N,2]."""
import math
import torch
from torch.nn import functional as F

MODELS=("M0","M1","M2G","M2","M3","M4G","M4")
OVER=("M3","M4G","M4")
JOINT=("M1","M2","M4")
BLOCKS={"M0":1,"M1":2,"M2G":2,"M2":2,"M3":1,"M4G":2,"M4":2}

def poisson(y,z):
    return y*z-z.exp()-torch.lgamma(y+1)

def nb(y,z,klog):
    k=klog.exp()
    den=torch.logaddexp(klog,z)
    return torch.lgamma(y+k)-torch.lgamma(k)-torch.lgamma(y+1)+k*(klog-den)+y*(z-den)

def binomial(g,s,z):
    return torch.lgamma(s+1)-torch.lgamma(g+1)-torch.lgamma(s-g+1)+g*F.logsigmoid(z)+(s-g)*F.logsigmoid(-z)

def init(model,b,t,device,dtype):
    w=torch.zeros(b,BLOCKS[model],2*t+3,device=device,dtype=dtype)
    if model=="M1":
        w[:,1,0]=math.log(12.)
    if model in ("M2","M2G","M4G","M4"):
        w[:,0,0]=math.log(12.)
        w[:,1,0]=-2.
    if model in OVER:
        w[:,0,-1]=math.log(10.)
    return w

def linear(w,ids):
    t=(w.shape[-1]-3)//2
    a,d=w[:,2:2+t],w[:,2+t:2+2*t]
    a=F.pad(a-a.mean(-1,keepdim=True),(0,1))
    d=F.pad(d-d.mean(-1,keepdim=True),(0,1))
    b=ids.shape[0]
    attack=a.gather(1,ids.reshape(b,-1)).reshape_as(ids)
    defense=d.gather(1,ids.flip(-1).reshape(b,-1)).reshape_as(ids)
    return w[:,0,None,None]+attack-defense+w[:,1,None,None]*w.new_tensor([1.,0.])

def components(model,w,ids):
    z=linear(w[:,0],ids)
    k=w[:,0,-1,None,None]
    if model in ("M2","M2G","M4G","M4"):
        conv=linear(w[:,1],ids)
        return z+F.logsigmoid(conv),z,conv,k
    return z,linear(w[:,1],ids) if model=="M1" else None,None,k

def likelihood(model,w,data,target="train"):
    g,s,ids=data["goals"],data["shots"],data["ids"]
    goal,shot,conv,k=components(model,w,ids)
    gl=nb(g,goal,k) if model in OVER else poisson(g,goal)
    if target=="goals" or model in ("M0","M2G","M3","M4G"):
        return gl.sum(-1)
    if model=="M1":
        return (gl+poisson(s,shot)).sum(-1)
    sl=nb(s,shot,k) if model=="M4" else poisson(s,shot)
    return (sl+binomial(g,s,conv)).sum(-1)

def log_prior(model,w,std):
    scale=torch.ones_like(w)*std[:,None,None]
    scale[:,:,0]=3.
    scale[:,:,-1]=2.
    center=torch.zeros_like(w)
    if model in OVER:
        center[:,0,-1]=math.log(10.)
    return (-.5*((w-center)/scale).square()-scale.log()-.5*math.log(2*math.pi)).sum((-1,-2))

@torch.no_grad()
def sample(model,w,ids):
    goal,shot,conv,k=components(model,w,ids)
    def count(z,over=False):
        rate=z.exp()
        if over:
            rate=torch.distributions.Gamma(k.exp().expand_as(rate),k.exp()/rate).sample()
        return torch.poisson(rate)
    if model in ("M2","M2G","M4G","M4"):
        s=count(shot,model in OVER)
        return torch.binomial(s,conv.sigmoid()),s
    return count(goal,model=="M3"),count(shot) if shot is not None else None
