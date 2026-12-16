"""Targeted optimizer comparison on new, shared synthetic draws (CPU)."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from event_forecasting.inference.cpu_map import encode, fit, objective, goal_logpmf
from event_forecasting.experiments.partial_observation import PRIORS
from event_forecasting.experiments.final import SEED, json_write

# Predetermined stress cells, not a second full simulation grid.
CELLS = ((500,.4,False),(500,.7,False),(1520,.7,False),(500,.7,True))
MODELS = ("M2G","M2","M4G","M4")
REPS = 5
TOL = .001
STEPS = 1200


def convert(data, teams):
    ids = data["ids"].cpu().numpy()
    g = data["goals"].cpu().numpy()
    s = data["shots"].cpu().numpy()
    names = list(range(teams))
    return [encode(pd.DataFrame(dict(home_team=i[:,0],away_team=i[:,1],
                                    home_goals=y[:,0],away_goals=y[:,1],
                                    home_shots=z[:,0],away_shots=z[:,1])),names)
            for i,y,z in zip(ids,g,s)]


def ll(model,w,data):
    return float(goal_logpmf(model,w,data).reshape(-1,2).sum(1).mean())


def summarize(candidates):
    keys=["n","heterogeneity","overdispersion","model","optimizer"]
    summary = candidates.groupby(keys).agg(candidates=("converged","size"),
                    converged=("converged","sum"),median_criterion=("criterion","median")).reset_index()
    sel=candidates[candidates.selected]
    stats=sel.groupby(keys).agg(selected=("converged","size"),selected_converged=("converged","sum"),
                                mean_test_goal_ll=("test_goal_ll","mean")).reset_index()
    return summary.merge(stats,on=keys,validate="one_to_one")


def pairs(candidates):
    selected=candidates[candidates.selected]
    result=[]
    for keys,g in selected.groupby(["n","heterogeneity","overdispersion","optimizer"]):
        l=g.pivot(index="replicate",columns="model",values="test_goal_ll")
        c=g.pivot(index="replicate",columns="model",values="converged")
        for a,b in (("M2","M2G"),("M4","M4G")):
            d=l[a]-l[b]
            both=c[a]&c[b]
            result.append(dict(zip(["n","heterogeneity","overdispersion","optimizer"],keys),
                               contrast=f"{a}-{b}",pairs=len(d),converged_pairs=int(both.sum()),
                               mean_delta_all=float(d.mean()),
                               mean_delta_converged=float(d[both].mean()) if both.any() else np.nan))
    return pd.DataFrame(result)


def run(out):
    import torch
    from event_forecasting.experiments.study import synthetic
    from event_forecasting.inference.fit import fit_map
    torch.set_num_threads(1)
    start=time.perf_counter()
    rows, timings = [], []
    for cell,(n,heter,over) in enumerate(CELLS):
        seed=SEED+2000000+1000*cell
        torch.manual_seed(seed)
        tr,va,te,teams=synthetic(n,heter,over,REPS,torch.device("cpu"),torch.float32)
        tn,vn,en=(convert(d,teams) for d in (tr,va,te))
        tiled={k:v.repeat_interleave(len(PRIORS),0) for k,v in tr.items()}
        for model in MODELS:
            t0=time.perf_counter()
            std=tr["goals"].new_tensor(PRIORS).repeat(REPS)
            tw,_,trace=fit_map(model,tiled,teams,std,steps=STEPS,lr=.04,tol=TOL)
            adam_seconds=time.perf_counter()-t0
            tw=tw.cpu().numpy().astype(float)
            # Original optimizer's stopping rule remains unchanged. Recompute
            # both optimizers' terminal objective and gradient in float64.
            t0=time.perf_counter()
            cw,diags=[],[]
            for j in range(REPS):
                for prior in PRIORS:
                    w,d=fit(model,tn[j],prior,maxiter=STEPS,tol=TOL)
                    cw.append(w); diags.append(d)
            cpu_seconds=time.perf_counter()-t0
            timings.append(dict(n=n,heterogeneity=heter,overdispersion=over,model=model,
                                seed=seed,logical_fits=REPS*len(PRIORS),
                                adam_cpu_seconds=adam_seconds,lbfgsb_cpu_seconds=cpu_seconds))
            for j in range(REPS):
                for optimizer,ww in (("Adam",tw),("L-BFGS-B",cw)):
                    group=[]
                    for k,prior in enumerate(PRIORS):
                        ix=j*len(PRIORS)+k
                        w=ww[ix]
                        _,fun=objective(model,tn[j],prior)
                        obj,grad=fun(w.ravel())
                        criterion=float(np.linalg.norm(grad))
                        bound=bool(diags[ix]["bound_hit"]) if optimizer=="L-BFGS-B" else False
                        d=dict(n=n,heterogeneity=heter,overdispersion=over,seed=seed,
                               replicate=j,model=model,prior_std=prior,optimizer=optimizer,
                               criterion=criterion,converged=bool(criterion<=TOL and not bound),
                               bound_hit=bound,neg_log_joint_per_match=float(obj),
                               validation_goal_ll=ll(model,w,vn[j]),test_goal_ll=ll(model,w,en[j]),
                               iterations=diags[ix]["iterations"] if optimizer=="L-BFGS-B" else trace[-1]["iterations"][ix],
                               native_criterion=diags[ix]["criterion"] if optimizer=="L-BFGS-B" else trace[-1]["criterion"][ix])
                        if not np.isfinite([d["criterion"],d["neg_log_joint_per_match"],
                                            d["validation_goal_ll"],d["test_goal_ll"]]).all():
                            raise FloatingPointError(f"Nonfinite stress fit: {model} {optimizer}")
                        group.append(d)
                    best=int(np.argmax([d["validation_goal_ll"] for d in group]))
                    for i,d in enumerate(group): d["selected"]=i==best
                    rows.extend(group)
            pd.DataFrame(rows).to_csv(out/"stress_candidates.csv",index=False)
            pd.DataFrame(timings).to_csv(out/"stress_timing.csv",index=False)
            print(f"Stress {n}, heter={heter}, over={over}, {model}: Adam {adam_seconds:.1f}s / L-BFGS-B {cpu_seconds:.1f}s",flush=True)
    tab=pd.DataFrame(rows)
    assert len(tab)==len(CELLS)*len(MODELS)*REPS*len(PRIORS)*2
    summary=summarize(tab)
    summary.to_csv(out/"stress_summary.csv",index=False)
    pairs(tab).to_csv(out/"stress_pairs.csv",index=False)
    keys=["n","heterogeneity","overdispersion","replicate","model","prior_std"]
    w=tab.pivot(index=keys,columns="optimizer",values=["criterion","neg_log_joint_per_match","test_goal_ll"]).reset_index()
    w.columns=["_".join(str(v) for v in k if v!="") for k in w.columns]
    w["objective_lbfgsb_minus_adam"]=w["neg_log_joint_per_match_L-BFGS-B"]-w["neg_log_joint_per_match_Adam"]
    w.to_csv(out/"stress_paired_optimizers.csv",index=False)
    json_write(out/"stress_run.json",dict(cells=CELLS,models=MODELS,reps=REPS,priors=PRIORS,
                    max_steps=STEPS,tolerance=TOL,device="cpu",torch=str(torch.__version__),
                    adam_dtype="float32",lbfgsb_dtype="float64",seconds=time.perf_counter()-start,
                    note="New CPU-generated draws; identical within each Adam/L-BFGS-B pair, not the original GPU samples."))
    print(summary.to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    out=Path(a.out)
    if not (out/"freeze.json").exists() or (out/"stress_run.json").exists():
        raise ValueError("Use a fresh frozen run directory")
    run(out)


if __name__=="__main__":
    main()
