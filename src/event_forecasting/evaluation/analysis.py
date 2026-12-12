"""Descriptive, paired Monte Carlo summaries and predictive diagnostics.

Independent synthetic datasets are the units of replication. Intervals
quantify Monte Carlo uncertainty in average simulated gains, not EPL
significance or universal guarantees. Selection failures stay visible.
"""
import numpy as np
import pandas as pd
from scipy.stats import t

PAIRS={"information_poisson":("M2","M2G"),"information_gamma_poisson":("M4","M4G"),
       "coupling_vs_independent":("M2","M1"),"dispersion_direct":("M3","M0"),
       "event_vs_direct_nb":("M4","M3"),"independence_sanity":("M1","M0")}
GROUPS=["n","heterogeneity","overdispersion","regime"]

def summarize_pairs(metrics):
    rows=[]
    syn=metrics[metrics.experiment=="synthetic"]
    for condition,g in syn.groupby(GROUPS,dropna=False):
        ll=g.pivot(index="replicate",columns="model",values="goal_ll")
        cv=g.pivot(index="replicate",columns="model",values="converged")
        deltas={name:(ll[a]-ll[b],[a,b]) for name,(a,b) in PAIRS.items()}
        deltas["information_x_family"]=((ll.M4-ll.M4G)-(ll.M2-ll.M2G),["M4","M4G","M2","M2G"])
        for name,(delta,models) in deltas.items():
            known=cv[models].notna().all(axis=1)
            converged=known & cv[models].eq(True).all(axis=1)
            for cohort,mask in (("all",pd.Series(True,index=ll.index)),("converged_only",converged)):
                d=delta[mask & np.isfinite(delta)].to_numpy(float)
                n=len(d); mean=float(d.mean()) if n else np.nan
                sd=float(d.std(ddof=1)) if n>1 else np.nan
                se=sd/np.sqrt(n) if n>1 else np.nan
                half=t.ppf(.975,n-1)*se if n>1 else np.nan
                rows.append(dict(zip(GROUPS,condition))|dict(contrast=name,cohort=cohort,
                    total_pairs=len(ll),known_convergence=int(known.sum()),converged_pairs=int(converged.sum()),
                    valid_pairs=n,mean_delta=mean,sd=sd,mc_se=se,mc_low=mean-half,mc_high=mean+half,
                    positive_fraction=float((d>0).mean()) if n else np.nan))
    return pd.DataFrame(rows)

def summarize_checks(checks):
    rows=[]
    for keys,g in checks.groupby(["model","discrepancy","inference"]):
        valid=g[np.isfinite(g.replicated)&np.isfinite(g.observed)]
        n=len(valid)
        p=float((valid.replicated>=valid.observed).mean()) if n else np.nan
        rows.append(dict(zip(["model","discrepancy","inference"],keys))|dict(
            total_draws=len(g),valid_draws=n,upper_tail=p,
            mc_se=np.sqrt(p*(1-p)/n) if n else np.nan,
            observed_mean=valid.observed.mean(),rep_mean=valid.replicated.mean(),
            rep_q025=valid.replicated.quantile(.025),rep_q975=valid.replicated.quantile(.975)))
    return pd.DataFrame(rows)

def summarize_ppn(draws,bins=20):
    rows=[]
    for keys,g in draws.groupby(["simple","complex","discrepancy","inference"]):
        a=g.simple_value.to_numpy(float); b=g.complex_value.to_numpy(float)
        a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
        if not len(a) or not len(b):
            continue
        lo=min(a.min(),b.min()); hi=max(a.max(),b.max())
        if lo==hi:
            kl=0.
        else:
            edges=np.linspace(lo,hi,bins+1)
            pa=np.histogram(a,edges)[0].astype(float)+.5
            pb=np.histogram(b,edges)[0].astype(float)+.5
            pa/=pa.sum(); pb/=pb.sum()
            kl=float(((pa-pb)*np.log(pa/pb)).sum())
        rows.append(dict(zip(["simple","complex","discrepancy","inference"],keys))|dict(
            simple_draws=len(a),complex_draws=len(b),simple_mean=a.mean(),complex_mean=b.mean(),
            sym_kl_hist=kl,bins=bins,pseudocount=.5))
    return pd.DataFrame(rows)
