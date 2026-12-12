"""Reproducible pilot/full study with explicit final-test gate."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import gammaln
from event_forecasting.evaluation.analysis import summarize_pairs, summarize_checks, summarize_ppn
from event_forecasting.models.glm import MODELS, JOINT, init, sample, likelihood
from event_forecasting.inference.fit import fit_map, fit_vi
from event_forecasting.evaluation.predict import score, replicated

def load_epl(device,dtype,final_test=False):
    frames={s:pd.read_csv(f"data/processed/{s}.csv") for s in ("train","validation")}
    if final_test:
        frames["test"]=pd.read_csv("data/processed/test.csv")
    tr=frames["train"]
    names=sorted(set(tr.home_team)|set(tr.away_team))
    lookup={n:i for i,n in enumerate(names)}
    def encode(d):
        ids=np.stack([d[c].map(lookup).fillna(len(names)).astype(int) for c in ("home_team","away_team")],-1)
        return {"ids":torch.as_tensor(ids,device=device,dtype=torch.long)[None],
                "goals":torch.as_tensor(d[["home_goals","away_goals"]].values,device=device,dtype=dtype)[None],
                "shots":torch.as_tensor(d[["home_shots","away_shots"]].values,device=device,dtype=dtype)[None]}
    return {s:encode(d) for s,d in frames.items()},len(names)

def repeat(data,n):
    return {k:v.expand(n,*v.shape[1:]) for k,v in data.items()}

def synthetic(n,heter,over,b,device,dtype,teams=20):
    def ids(n):
        home=torch.randint(teams,(b,n),device=device)
        away=(home+torch.randint(1,teams,(b,n),device=device))%teams
        return torch.stack((home,away),-1)
    model="M4" if over else "M2"
    w=init(model,b,teams,device,dtype)
    w[:,:,2:2+2*teams]=heter*torch.randn_like(w[:,:,2:2+2*teams])
    w[:,0,1]=.15
    w[:,1,1]=.10
    if over:
        w[:,0,-1]=np.log(3.)
    def make(n):
        i=ids(n)
        g,s=sample(model,w,i)
        return {"ids":i,"goals":g,"shots":s}
    return make(n),make(200),make(380),teams

def choose(model,train,val,teams,priors,steps,lr,tol=None):
    b=len(train["goals"])
    k=len(priors)
    def tile(data):
        return {key:v.repeat_interleave(k,0) for key,v in data.items()}
    std=train["goals"].new_tensor(priors).repeat(b)
    w,norm,trace=fit_map(model,tile(train),teams,std,steps,lr,tol=tol)
    v=likelihood(model,w,tile(val),"goals").mean(-1).reshape(b,k).detach()
    if not torch.isfinite(v).all():
        raise FloatingPointError("Nonfinite validation score: "+model)
    selected=v.argmax(-1)
    ix=torch.arange(b,device=w.device)*k+selected
    final=trace[-1]
    final['selected_indices']=ix.cpu().tolist()
    final['validation_scores']=v.cpu().tolist()
    return w[ix],std[ix],norm[ix],v.max(-1).values,trace

def baseline(train,val,out):
    y=train["goals"][0].cpu().numpy()
    s=train["shots"][0].cpu().numpy()
    a=1+y.sum(0); rate=1+len(y)
    beta_a=1+y.sum(0); beta_b=1+(s-y).sum(0)
    gv=val["goals"][0].cpu().numpy()
    lp=gammaln(gv+a)-gammaln(a)-gammaln(gv+1)+a*np.log(rate/(rate+1))+gv*np.log(1/(rate+1))
    rng=np.random.default_rng(6701)
    shots=rng.poisson(12,100000)
    goals=rng.binomial(shots,.125)
    direct=rng.poisson(1.5,100000)
    thinning={"coupled_mean":float(goals.mean()),"direct_mean":float(direct.mean()),
              "coupled_var":float(goals.var()),"direct_var":float(direct.var()),
              "theory_mean":1.5,"theory_var":1.5}
    (out/"baseline.json").write_text(json.dumps({"gamma_shape":a.tolist(),"gamma_rate":rate,
        "beta_a":beta_a.tolist(),"beta_b":beta_b.tolist(),"validation_goal_ll":float(lp.sum(-1).mean()),
        "thinning":thinning},indent=2))

def save_scores(rows,model,metrics,std,norm,v,extra,fit_trace,offset=0):
    final=fit_trace[-1]
    for i in range(len(std)):
        ix=final["selected_indices"][i]
        row=dict(extra,model=model,replicate=offset+i,prior_std=std[i].item(),grad_norm=norm[i].item(),
                 val_goal_ll=v[i].item(),iterations=final["iterations"][ix],
                 convergence_criterion=final["criterion"][ix],
                 converged=final["converged"][ix] if final["converged"] is not None else None)
        for key in ("goal_ll","outcome_ll","brier","max_tail","invalid_outcomes"):
            row[key]=metrics[key][i].item()
        row["joint_ll"]=metrics["joint_ll"][i].item() if model in JOINT else None
        rows.append(row)

def run(args):
    if min(args.reps,args.draws,args.batch_size)<1 or (args.steps is not None and args.steps<1) or (args.tol is not None and args.tol<=0):
        raise ValueError("Positive reps, draws and steps required")
    if args.final_test and args.stage=="synthetic":
        raise ValueError("Final test only applies to real data")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab, or explicitly use --device cpu")
    dtype=torch.float64 if args.float64 else torch.float32
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    priors=[.15,.3,.5,1.,2.] if args.profile=="milestone" else ([.5,1.,2.] if args.profile=="full" else [.5,1.])
    steps=args.steps or (1200 if args.profile=="milestone" else 800 if args.profile=="full" else 350)
    tol=args.tol if args.tol is not None else (1e-3 if args.profile=="milestone" else None)
    lr=.04
    splits,teams=load_epl(device,dtype,args.final_test)
    baseline(splits["train"],splits["validation"],out)
    rows=[]; trace={}; fitted={}; posterior={}; checks=[]; predictions=[]; synthetic_data=[]; candidates=[]
    def track_candidates(model,t,extra,b,offset=0):
        final=t[-1]
        for j in range(b):
            for p,prior in enumerate(priors):
                ix=j*len(priors)+p
                candidates.append(dict(extra,model=model,replicate=offset+j,prior_std=prior,
                    validation_goal_ll=final["validation_scores"][j][p],
                    iterations=final["iterations"][ix],criterion=final["criterion"][ix],
                    converged=final["converged"][ix] if final["converged"] is not None else None,
                    selected=final["selected_indices"][j]==ix))
    if args.stage in ("real","all"):
        tr,va=splits["train"],splits["validation"]
        held=splits["test"] if args.final_test else va
        tag="test" if args.final_test else "validation"
        for model in MODELS:
            w,sd,gn,v,t=choose(model,tr,va,teams,priors,steps,lr,tol)
            track_candidates(model,t,{"experiment":"real","n":tr['goals'].shape[1]},1)
            m=score(model,w,held)
            save_scores(rows,model,m,sd,gn,v,{"experiment":"real","split":tag,"n":tr["goals"].shape[1]},t)
            trace[model]=t
            fitted[model]=w
            for i,(ll,prob) in enumerate(zip(m["match_ll"][0].cpu().tolist(),m["outcome_probs"][0].cpu().tolist())):
                predictions.append(dict(model=model,split=tag,match_index=i,goal_ll=ll,p_home=prob[0],p_draw=prob[1],p_away=prob[2]))
            if args.vi:
                mu,sigma,vt=fit_vi(model,tr,w,sd,steps=args.vi_steps or steps)
                z=mu+sigma*torch.randn((args.draws,*mu.shape[1:]),device=device,dtype=dtype)
                d=repeat(held,args.draws)
                vm=score(model,z,d,posterior=True)
                save_scores(rows,model,vm,sd,gn,v,{"experiment":"real_vi","split":tag,"n":tr["goals"].shape[1]},t)
                trace[model+"_vi"]=vt
                torch.save({"mean":mu.cpu(),"std":sigma.cpu()},out/(model+"_vi.pt"))
            else:
                z=w.expand(args.draws,*w.shape[1:])
                d=repeat(held,args.draws)
            posterior[model]=(z,d)
            rep,obs=replicated(model,z,d)
            for name,x in rep.items():
                for j,(rv,ov) in enumerate(zip(x.cpu().tolist(),obs[name].cpu().tolist())):
                    checks.append(dict(model=model,discrepancy=name,draw=j,replicated=rv,observed=ov,
                                       inference="vi" if args.vi else "map_plugin"))
        ppn=[]
        for a,b in (("M0","M2"),("M1","M2"),("M3","M4"),("M2G","M2"),("M4G","M4")):
            za,da=posterior[a]; zb,db=posterior[b]
            ra,_=replicated(a,za,da); rb,_=replicated(b,zb,db)
            for name in sorted(set(ra)&set(rb)):
                for j,(x,y) in enumerate(zip(ra[name].cpu().tolist(),rb[name].cpu().tolist())):
                    ppn.append(dict(simple=a,complex=b,discrepancy=name,draw=j,simple_value=x,complex_value=y,
                                    inference="vi" if args.vi else "map_plugin"))
        pd.DataFrame(ppn).to_csv(out/"ppn_draws.csv",index=False)
        pd.DataFrame(checks).to_csv(out/"predictive_checks.csv",index=False)
        summarize_checks(pd.DataFrame(checks)).to_csv(out/"predictive_check_summary.csv",index=False)
        summarize_ppn(pd.DataFrame(ppn)).to_csv(out/"ppn_summary.csv",index=False)
        pd.DataFrame(predictions).to_csv(out/"predictions.csv",index=False)
        torch.save({m:w.cpu() for m,w in fitted.items()},out/"map_parameters.pt")
    if args.stage in ("synthetic","all"):
        sizes=[50,500,1520] if args.profile=="milestone" else ([50,200,500,1520] if args.profile=="full" else [50,500])
        heterogeneity=[.15,.4,.7] if args.profile in ("milestone","full") else [.15,.7]
        for ni,n in enumerate(sizes):
            for hi,heter in enumerate(heterogeneity):
                for over in (False,True):
                    regime="stress" if heter>=.7 else "moderate"
                    extra={"experiment":"synthetic","split":"test","n":n,"heterogeneity":heter,
                           "overdispersion":over,"regime":regime}
                    for offset in range(0,args.reps,args.batch_size):
                        b=min(args.batch_size,args.reps-offset)
                        # Stable seed per cell and batch; models share exactly these datasets.
                        batch_seed=args.seed+1000000+ni*100000+hi*10000+int(over)*1000+offset
                        torch.manual_seed(batch_seed)
                        tr,va,te,t=synthetic(n,heter,over,b,device,dtype)
                        for j in range(b):
                            g=te["goals"][j]; sh=te["shots"][j]
                            synthetic_data.append(dict(extra,replicate=offset+j,batch_seed=batch_seed,
                                goal_mean=g.mean().item(),goal_max=g.max().item(),
                                shot_mean=sh.mean().item(),shot_max=sh.max().item()))
                        for model in MODELS:
                            w,sd,gn,v,ft=choose(model,tr,va,t,priors,steps,lr,tol)
                            m=score(model,w,te)
                            save_scores(rows,model,m,sd,gn,v,extra,ft,offset)
                            track_candidates(model,ft,extra,b,offset)
                        print("Synthetic:",n,heter,over,offset+b,"/",args.reps,flush=True)
                    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
                    pd.DataFrame(candidates).to_csv(out/"fit_candidates.csv",index=False)
                    pd.DataFrame(synthetic_data).to_csv(out/"synthetic_data_summary.csv",index=False)
        summarize_pairs(pd.DataFrame(rows)).to_csv(out/"paired_summary.csv",index=False)
    pd.DataFrame(candidates).to_csv(out/"fit_candidates.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    (out/"trace.json").write_text(json.dumps(trace,indent=2))
    if device.type=="cuda": torch.cuda.synchronize()
    meta=vars(args)|{"seconds":time.perf_counter()-start,"torch":torch.__version__,
        "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        "git_commit":subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(),
        "data_audit":json.loads(Path("data/processed/audit.json").read_text()),"priors":priors,"max_steps":steps,
        "convergence_tolerance":tol,"data_sha256":{name:hashlib.sha256(Path(f"data/processed/{name}.csv").read_bytes()).hexdigest()
        for name in splits}}
    (out/"run.json").write_text(json.dumps(meta,indent=2))
    print(pd.DataFrame(rows).groupby(["experiment","model"])["goal_ll"].mean())
    print("Saved:",out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=["real","synthetic","all"],default="all")
    p.add_argument("--profile",choices=["pilot","full","milestone"],default="pilot")
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=6701)
    p.add_argument("--reps",type=int,default=8)
    p.add_argument("--steps",type=int)
    p.add_argument("--tol",type=float)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--vi-steps",type=int)
    p.add_argument("--draws",type=int,default=256)
    p.add_argument("--float64",action="store_true")
    p.add_argument("--vi",action="store_true")
    p.add_argument("--final-test",action="store_true")
    p.add_argument("--out",required=True)
    run(p.parse_args())

if __name__=="__main__":
    main()
