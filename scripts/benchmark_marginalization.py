"""Measure exact vs simulation-based fixed-parameter goal probabilities on CPU."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson, nbinom


def benchmark(seed=6701, repeats=30, mu=12., p=.125, k=3., goal=2):
    rng = np.random.default_rng(seed)
    rows = []
    for family in ("Poisson", "Gamma-Poisson"):
        exact_fn = (lambda: poisson.pmf(goal, mu*p)) if family == "Poisson" else (
            lambda: nbinom.pmf(goal, k, k/(k+mu*p)))
        start = time.perf_counter()
        for _ in range(repeats):
            exact = exact_fn()
        exact_seconds = (time.perf_counter()-start)/repeats
        rows.append(dict(family=family, method="exact", draws=0, repeats=repeats,
                         probability=exact, rmse=0., seconds_per_estimate=exact_seconds,
                         theory_mcse=0.))
        for draws in (100, 1000, 10000, 100000):
            estimate, elapsed = [], []
            for _ in range(repeats):
                start = time.perf_counter()
                rate = mu if family == "Poisson" else rng.gamma(k,mu/k,size=draws)
                shots = rng.poisson(rate, size=draws)
                goals = rng.binomial(shots,p)
                estimate.append(np.mean(goals==goal))
                elapsed.append(time.perf_counter()-start)
            rows.append(dict(family=family, method="simulation", draws=draws,
                             repeats=repeats, probability=np.mean(estimate),
                             rmse=np.sqrt(np.mean((np.array(estimate)-exact)**2)),
                             seconds_per_estimate=np.mean(elapsed),
                             theory_mcse=np.sqrt(exact*(1-exact)/draws)))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--seed",type=int,default=6701)
    args=parser.parse_args()
    out=Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    results=benchmark(seed=args.seed)
    results.to_csv(out,index=False)
    print(results.to_string(index=False))


if __name__=="__main__":
    main()
