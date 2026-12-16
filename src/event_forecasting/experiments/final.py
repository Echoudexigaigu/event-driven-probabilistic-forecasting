"""Locked, CPU MAP final evaluation. Freeze uses train/validation only."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import poisson, nbinom
from event_forecasting.inference.cpu_map import (
    MODELS, COUPLED, OVER, Data, encode, fit, goal_logpmf)
from event_forecasting.experiments.partial_observation import PRIORS, FRACTIONS, nested_masks

WINDOWS = (380, 760, 1520)
SEED = 6701
MASK_REPS = 5
BOOT_REPS = 2000
BLOCK_LENGTH = 20
PAIR_CONTRASTS = (
    ("M2", "M2G"), ("M4", "M4G"), ("M2", "M1"),
    ("M4", "M3"), ("M3", "M0"), ("M1", "M0"),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip() or None


def ordered(frame):
    return frame.sort_values(["date", "source_row"], kind="stable").reset_index(drop=True)


def load_development(root):
    tr, va = [ordered(pd.read_csv(root / (s + ".csv"))) for s in ("train", "validation")]
    if len(tr) != 1520 or len(va) != 380 or tr.date.max() >= va.date.min():
        raise ValueError("Unexpected development cohort")
    if set(tr.season) != {"2020-21", "2021-22", "2022-23", "2023-24"} or set(va.season) != {"2024-25"}:
        raise ValueError("Unexpected development seasons")
    return tr, va


def freeze(root, out):
    """Select every prior on validation, then persist all selected weights."""
    tr, va = load_development(root)
    out.mkdir(parents=True, exist_ok=False)
    rows, candidates, weights, vocab = [], [], {}, {}
    start = time.perf_counter()
    for n in WINDOWS:
        frame = tr.tail(n)
        teams = sorted(set(frame.home_team) | set(frame.away_team))
        vocab[str(n)] = teams
        train, val = encode(frame, teams), encode(va, teams)
        configs = [(m, None, None, None) for m in ("M0", "M1", "M3")]
        for model in ("M2", "M4"):
            configs += [(model, f, None, mask) for f, mask in nested_masks(n, SEED, (0., 1.))]
            for seed in range(SEED, SEED+MASK_REPS):
                configs += [(model, f, seed, mask) for f, mask in nested_masks(n, seed, FRACTIONS[1:-1])]
        for model, fraction, seed, mask in configs:
            key = f"fit_{len(rows):03d}"
            label = model + "G" if fraction == 0. else model
            extra = dict(fit_id=key, n=n, model=model, label=label, fraction=fraction,
                         mask_seed=seed, observed_matches=int(mask.sum()) if mask is not None else None)
            scores, fitted = [], []
            for prior in PRIORS:
                t0 = time.perf_counter()
                w, diag = fit(model, train, prior, mask)
                seconds = time.perf_counter()-t0
                ll = float(goal_logpmf(model, w, val).reshape(-1, 2).sum(1).mean())
                if not np.isfinite(ll):
                    raise FloatingPointError(key)
                scores.append(dict(extra, prior_std=prior, validation_goal_ll=ll,
                                   fit_seconds=seconds, **diag))
                fitted.append(w)
            best = int(np.argmax([r["validation_goal_ll"] for r in scores]))
            for i, r in enumerate(scores):
                r["selected"] = i == best
            candidates.extend(scores)
            rows.append(scores[best])
            weights[key] = fitted[best]
        print(f"Frozen {n} historical matches", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "selected_fits.csv", index=False)
    pd.DataFrame(candidates).to_csv(out / "fit_candidates.csv", index=False)
    np.savez_compressed(out / "weights.npz", **weights)
    if len(rows) != 111 or len(candidates) != 555:
        raise RuntimeError("Unexpected number of fits")
    if not table.converged.all():
        raise RuntimeError("Selected fit failed convergence; final test remains unopened")
    manifest = dict(protocol="final-v1", source_commit=commit(), windows=list(WINDOWS),
                    fractions=list(FRACTIONS), mask_reps=MASK_REPS, seed=SEED,
                    priors=list(PRIORS), maxiter=1200, tolerance=.001,
                    score="goal log likelihood (nats/match); higher is better",
                    inference="float64 CPU L-BFGS-B MAP", bootstrap_reps=BOOT_REPS,
                    block_length_matches=BLOCK_LENGTH, vocab=vocab,
                    dev_sha256={s: digest(root/(s+".csv")) for s in ("train", "validation")},
                    frozen_sha256={f: digest(out/f) for f in ("selected_fits.csv","fit_candidates.csv","weights.npz")},
                    seconds=time.perf_counter()-start)
    json_write(out/"freeze.json", manifest)
    print("Freeze complete; final test has not been read.", flush=True)
    return manifest


def score_goals(model, w, data, tol=1e-7, cap=8192):
    """Score future goal and H/D/A probabilities without realized shots."""
    from scipy.special import expit
    eta = data.x @ w[0]
    if model in COUPLED:
        eta -= np.logaddexp(0., -(data.x @ w[1]))
    eta = eta.reshape(-1, 2)
    rate = np.exp(eta)
    limit = 50
    while True:
        grid = np.arange(limit+1)[None,None,:]
        if model in OVER:
            k = np.exp(w[0,-1])
            pmf = nbinom.pmf(grid, k, expit(w[0,-1]-eta)[...,None])
        else:
            pmf = poisson.pmf(grid, rate[...,None])
        mass = pmf.sum(-1)
        tail = np.maximum(0., 1-mass.prod(-1))
        if np.isfinite(mass).all() and (mass <= 1+tol).all() and tail.max() <= tol:
            break
        if limit >= cap:
            raise FloatingPointError("Outcome grid failed tail tolerance")
        limit = min(2*limit+1, cap)
    pmf /= mass[...,None]
    h, a = pmf[:,0], pmf[:,1]
    hc = np.column_stack((np.zeros(len(h)), h.cumsum(-1)[:,:-1]))
    ac = np.column_stack((np.zeros(len(a)), a.cumsum(-1)[:,:-1]))
    probs = np.stack(((h*ac).sum(-1), (h*a).sum(-1), (a*hc).sum(-1)), axis=-1)
    np.testing.assert_allclose(probs.sum(-1), 1., atol=1e-10)
    goals = data.goals.reshape(-1,2)
    y = np.where(goals[:,0]>goals[:,1],0,np.where(goals[:,0]==goals[:,1],1,2))
    ll = goal_logpmf(model,w,data).reshape(-1,2).sum(1)
    outcome_ll = np.log(np.maximum(probs[np.arange(len(y)),y], 1e-30))
    brier = ((probs-np.eye(3)[y])**2).sum(-1)
    if not all(np.isfinite(z).all() for z in (ll,outcome_ll,brier)):
        raise FloatingPointError("Nonfinite final scoring")
    return ll, outcome_ll, brier, probs, y, tail


def boot_indices(n, reps=BOOT_REPS, block=BLOCK_LENGTH):
    """Circular moving-block bootstrap, same indices for every paired model."""
    rng = np.random.default_rng(SEED+200)
    starts = rng.integers(n, size=(reps, int(np.ceil(n/block))))
    return ((starts[:,:,None] + np.arange(block)) % n).reshape(reps,-1)[:,:n]


def interval(delta, indices):
    lo, hi = np.quantile(delta[indices].mean(axis=1), [.025,.975])
    return float(lo), float(hi)


def figures(out, partial, full, calibration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(12,3.7),sharey=True)
    for ax,n in zip(axes,WINDOWS):
        for model,g in partial[partial.n==n].groupby("model"):
            x=g.fraction.to_numpy()*100
            ax.plot(x,g.mean_delta,marker="o",label=model)
            ax.fill_between(x,g.block_low,g.block_high,alpha=.14)
        ax.axhline(0,color="gray",ls="--")
        ax.set(title=f"{n} historical matches",xlabel="Observed shot records (%)",xticks=[0,25,50,75,100])
    axes[0].set_ylabel("Test goal LL gain (nats/match)")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(out/"final_partial.png",dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(11,3.5),sharex=True,sharey=True)
    for ax, outcome in zip(axes,("home","draw","away")):
        ax.plot([0,1],[0,1],"--",color="gray",lw=1)
        for label in ("M0","M2","M3","M4"):
            g=calibration[(calibration.label==label)&(calibration.outcome==outcome)]
            ax.plot(g.mean_probability,g.observed_frequency,"o-",label=label)
        ax.set(title=outcome.capitalize(),xlabel="Predicted probability",xlim=(0,1),ylim=(0,1))
    axes[0].set_ylabel("Observed frequency")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(out/"final_calibration.png",dpi=170)
    plt.close(fig)


def evaluate(root, out, final_test=False):
    if not final_test:
        raise ValueError("Explicit --final-test required; no test data read")
    freeze_meta = json.loads((out/"freeze.json").read_text())
    if freeze_meta["protocol"] != "final-v1" or freeze_meta["source_commit"] != commit():
        raise ValueError("Protocol/source changed after freeze")
    if any(digest(root/(s+".csv")) != h for s,h in freeze_meta["dev_sha256"].items()):
        raise ValueError("Development data changed after freeze")
    if any(digest(out/f) != h for f,h in freeze_meta["frozen_sha256"].items()):
        raise ValueError("Frozen artifacts changed")
    if (out/"test_opened.json").exists():
        raise ValueError("Test already opened for this frozen run; no re-evaluation")
    selected = pd.read_csv(out/"selected_fits.csv")
    if len(selected)!=111 or not selected.converged.all():
        raise ValueError("Freeze not complete")
    # Write the access marker before the first read, even if scoring later fails.
    json_write(out/"test_opened.json", {"protocol":"final-v1","freeze_sha256":digest(out/"freeze.json"),
                                      "utc":pd.Timestamp.now(tz="UTC").isoformat()})
    start=time.perf_counter()
    frame=ordered(pd.read_csv(root/"test.csv"))
    if len(frame)!=380 or set(frame.season)!={"2025-26"} or frame.date.min()<=pd.read_csv(root/"validation.csv").date.max():
        raise ValueError("Unexpected test cohort")
    # Remove shots entirely before encoding so prediction cannot use them.
    frame=frame.assign(home_shots=np.nan,away_shots=np.nan)
    data={n:encode(frame,freeze_meta["vocab"][str(n)]) for n in WINDOWS}
    rows, pred, lls, call = [], [], {}, []
    with np.load(out/"weights.npz",allow_pickle=False) as weights:
        for r in selected.to_dict("records"):
            key=r["fit_id"]
            ll, oll, brier, p, y, tail=score_goals(r["model"],weights[key],data[r["n"]])
            lls[key]=ll
            rows.append(dict(r,goal_ll=float(ll.mean()),outcome_ll=float(oll.mean()),
                             outcome_nll=float(-oll.mean()),brier=float(brier.mean()),max_tail=float(tail.max())))
            pred.extend(dict(fit_id=key,match_index=i,goal_ll=ll[i],outcome_ll=oll[i],
                             brier=brier[i],p_home=p[i,0],p_draw=p[i,1],p_away=p[i,2],actual=int(y[i]))
                        for i in range(len(ll)))
            if r["n"]==1520 and (pd.isna(r["fraction"]) or r["fraction"] in (0.,1.)):
                for j,name in enumerate(("home","draw","away")):
                    bins=np.minimum((p[:,j]*10).astype(int),9)
                    for b in range(10):
                        sel=bins==b
                        if sel.any():
                            call.append(dict(label=r["label"],outcome=name,bin=b,count=int(sel.sum()),
                                             mean_probability=p[sel,j].mean(),observed_frequency=(y[sel]==j).mean()))
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/"final_metrics.csv",index=False)
    pd.DataFrame(pred).to_csv(out/"predictions.csv",index=False)
    full=metrics[(metrics.n==1520)&(metrics.fraction.isna()|metrics.fraction.isin([0.,1.]))].copy()
    assert set(full.label)==set(MODELS) and len(full)==7
    full.to_csv(out/"final_full_models.csv",index=False)
    indices=boot_indices(len(frame))
    lby={r.label:lls[r.fit_id] for r in full.itertuples()}
    pairs=[]
    contrasts=[(f"{a}-{b}",lby[a]-lby[b]) for a,b in PAIR_CONTRASTS]
    contrasts.append(("information_x_family",(lby["M4"]-lby["M4G"])-(lby["M2"]-lby["M2G"])))
    for name,delta in contrasts:
        lo,hi=interval(delta,indices)
        pairs.append(dict(contrast=name,mean_delta=delta.mean(),block_low=lo,block_high=hi))
    pd.DataFrame(pairs).to_csv(out/"final_paired.csv",index=False)
    partial=[]
    for (n,model),g in metrics[metrics.fraction.notna()].groupby(["n","model"]):
        base=lls[g[g.fraction==0].fit_id.iloc[0]]
        for frac,sub in g.groupby("fraction"):
            ds=np.stack([lls[key]-base for key in sub.fit_id])
            means=ds.mean(1)
            avg=ds.mean(0)
            lo,hi=interval(avg,indices)
            partial.append(dict(n=n,model=model,fraction=frac,mask_reps=len(ds),
                                observed_matches=int(sub.observed_matches.iloc[0]),mean_delta=avg.mean(),
                                mask_sd=means.std(ddof=1) if len(ds)>1 else np.nan,
                                min_delta=means.min(),max_delta=means.max(),block_low=lo,block_high=hi))
    partial=pd.DataFrame(partial)
    partial.to_csv(out/"final_partial_summary.csv",index=False)
    cal=pd.DataFrame(call)
    cal.to_csv(out/"final_calibration.csv",index=False)
    figures(out,partial,full,cal)
    json_write(out/"final_evaluation.json",dict(split="test",season="2025-26",matches=len(frame),
                    source_commit=commit(),test_sha256=digest(root/"test.csv"),
                    freeze_sha256=digest(out/"freeze.json"),seconds=time.perf_counter()-start,
                    numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version(),
                    bootstrap="conditional circular moving blocks, approximate; no season-level inference",
                    max_tail=float(metrics.max_tail.max()),inference="MAP plug-in"))
    print(full[["label","prior_std","validation_goal_ll","goal_ll","outcome_nll","brier"]].to_string(index=False))
    print("Final evaluation finished. Do not tune on the test.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["freeze","evaluate"])
    p.add_argument("--data",default="data/processed")
    p.add_argument("--out",required=True)
    p.add_argument("--final-test",action="store_true")
    a=p.parse_args()
    if a.stage=="freeze":
        if a.final_test:
            p.error("freeze does not allow --final-test")
        freeze(Path(a.data),Path(a.out))
    else:
        evaluate(Path(a.data),Path(a.out),a.final_test)


if __name__=="__main__":
    main()
