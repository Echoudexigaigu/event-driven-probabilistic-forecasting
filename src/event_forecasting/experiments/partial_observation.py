"""Validation-only experiment: value of collecting intermediate shot counts.

Run on CPU with the same static GLM priors as the original milestone.
The final test file is intentionally never read by this entry point.
"""
import argparse
import hashlib
import json
import time
import os
import platform
import scipy
from pathlib import Path
import numpy as np
import pandas as pd
from event_forecasting.inference.cpu_map import encode, fit, goal_logpmf, MODELS

PRIORS = (.15, .3, .5, 1., 2.)
FRACTIONS = (0., .25, .5, .75, 1.)
FAMILIES = ("M2", "M4")


def nested_masks(n, seed, fractions=FRACTIONS):
    perm = np.random.default_rng(seed).permutation(n)
    for frac in fractions:
        mask = np.zeros(n, dtype=bool)
        mask[perm[:round(n * frac)]] = True
        yield frac, mask


def goal_ll(model, w, data):
    return float(goal_logpmf(model, w, data).reshape(-1, 2).sum(1).mean())


def choose(model, train, val, mask=None, priors=PRIORS):
    candidates = []
    for prior in priors:
        start = time.perf_counter()
        w, diag = fit(model, train, prior, mask)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        ll = goal_ll(model, w, val)
        evaluation_seconds = time.perf_counter() - start
        candidates.append(dict(prior_std=prior, goal_ll=ll, fit_seconds=fit_seconds,
                               evaluation_seconds=evaluation_seconds, **diag))
    # Same validation-based selection as milestone; keep failed candidates visible.
    best = int(np.argmax([row["goal_ll"] for row in candidates]))
    for i, row in enumerate(candidates):
        row["selected"] = i == best
    return {**candidates[best], "search_fit_seconds": sum(c["fit_seconds"] for c in candidates)}, candidates


def summarize(metrics):
    rows = []
    for (n, model), group in metrics[metrics.fraction.notna()].groupby(["n", "model"]):
        base = float(group[group.fraction == 0].goal_ll.iloc[0])
        full = float(group[group.fraction == 1].goal_ll.iloc[0])
        for frac, g in group.groupby("fraction"):
            delta = g.goal_ll - base
            rows.append(dict(n=n, model=model, fraction=frac, observed_matches=int(g.observed_matches.iloc[0]),
                             mask_reps=len(g), mean_goal_ll=g.goal_ll.mean(), mean_delta=delta.mean(),
                             mask_sd=delta.std(ddof=1) if len(g) > 1 else np.nan,
                             min_delta=delta.min(), max_delta=delta.max(),
                             full_minus_zero=full-base, converged=int(g.converged.sum()),
                             mean_search_fit_seconds=g.search_fit_seconds.mean()))
    return pd.DataFrame(rows)


def plot_summary(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    windows = sorted(summary.n.unique())
    fig, axes = plt.subplots(1, len(windows), figsize=(4.4*len(windows), 3.6),
                             sharey=True, squeeze=False)
    for ax, n in zip(axes[0], windows):
        for model, g in summary[summary.n == n].groupby("model"):
            x = g.fraction.to_numpy()*100
            y = g.mean_delta.to_numpy()
            ax.plot(x, y, marker="o", label=model)
            ax.fill_between(x, g.min_delta.to_numpy(), g.max_delta.to_numpy(), alpha=.13)
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set(title=f"{n:,} training matches", xlabel="Historical matches with shots (%)")
        ax.set_xticks([0,25,50,75,100])
    axes[0,0].set_ylabel("Validation goal LL gain (nats/match)")
    axes[0,-1].legend(title="Joint model")
    fig.tight_layout()
    fig.savefig(out/"partial_observation.png", dpi=160)
    plt.close(fig)


def run(args):
    root = Path(args.data)
    tr = pd.read_csv(root / "train.csv").sort_values(["date", "source_row"], kind="stable")
    va = pd.read_csv(root / "validation.csv")
    if args.mask_reps < 1 or any(n < 1 or n > len(tr) for n in args.windows):
        raise ValueError("Invalid windows or mask repetitions")
    if len(set(args.windows)) != len(args.windows):
        raise ValueError("Duplicate windows")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    metrics, candidates, reference = [], [], []
    start = time.perf_counter()

    def evaluate(model, train, val, n, frac=None, mask=None, seed=None):
        chosen, all_candidates = choose(model, train, val, mask)
        extra = dict(n=n, model=model, fraction=frac, mask_seed=seed,
                     observed_matches=int(mask.sum()) if mask is not None else None)
        metrics.append(dict(extra, **chosen))
        candidates.extend(dict(extra, **row) for row in all_candidates)
        return chosen

    for n in args.windows:
        frame = tr.tail(n)
        teams = sorted(set(frame.home_team) | set(frame.away_team))
        train, val = encode(frame, teams), encode(va, teams)
        for model in ("M0", "M1", "M3"):
            evaluate(model, train, val, n)
        # Endpoints deterministic; fit once, not once per seed.
        for model in FAMILIES:
            for frac, mask in nested_masks(n, args.seed, (0., 1.)):
                evaluate(model, train, val, n, frac, mask)
            for seed in range(args.seed, args.seed + args.mask_reps):
                for frac, mask in nested_masks(n, seed, FRACTIONS[1:-1]):
                    evaluate(model, train, val, n, frac, mask, seed)
        if n == len(tr):
            # Reproduce all seven original milestone MAP conditions on the CPU.
            # The paired endpoints share exactly the same model and prior.
            for model in MODELS:
                family = {"M2G":"M2", "M4G":"M4"}.get(model, model)
                frac = 0. if model.endswith("G") else 1. if model in FAMILIES else None
                match = next(r for r in metrics if r["n"] == n and r["model"] == family
                             and r["fraction"] == frac)
                reference.append({**match, "model": model})
        pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(candidates).to_csv(out / "fit_candidates.csv", index=False)
        print(f"Completed {n} training matches", flush=True)
    summary = summarize(pd.DataFrame(metrics))
    summary.to_csv(out / "partial_summary.csv", index=False)
    plot_summary(summary, out)
    if reference:
        pd.DataFrame(reference).to_csv(out / "original_model_replay.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(
        split="validation", windows=args.windows, fractions=FRACTIONS,
        mask_reps=args.mask_reps, seed=args.seed, priors=PRIORS,
        seconds=time.perf_counter()-start, inference="CPU L-BFGS-B",
        numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
        platform=platform.platform(), openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
        data_sha256={f: hashlib.sha256((root/f).read_bytes()).hexdigest()
                                        for f in ("train.csv", "validation.csv")}), indent=2))
    print(summary.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", nargs="+", type=int, default=[380, 760, 1520])
    p.add_argument("--mask-reps", type=int, default=5)
    p.add_argument("--seed", type=int, default=6701)
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
