# Data-scarce competitive sports: third Box's-loop iteration

## Context and research question

The practical motivation is an Archery Tag multi-agent simulator: collecting
complete shooting-attempt records for every match is costly, but final outcomes
are easier to record. Football provides a data-rich attempt-to-success example,
allowing us to investigate an actionable data collection decision: **what is the
predictive value of annotating more historical matches with shot counts, given
a fixed set of matches with goal counts?** Football and Archery Tag have different
rules, resource constraints and dependencies. No transfer of fitted parameters
or validation on Archery Tag is claimed.

The previous milestone compared completely observed shots with goals-only
training, and explored sample size and count-family misspecification in synthetic
experiments. We keep those results and test intermediate annotation budgets.
Goal marginal predictive log likelihood (nats/match, higher is better) is the
primary criterion. Cost of annotation is represented by observed-match
fraction, not measured money or labor. Computational cost is measured separately.

## Model and inference

For Poisson shots, S ~ Poisson(mu), G | S ~ Binomial(S,p) gives
G ~ Poisson(mu*p). For Gamma-Poisson shots with shape k and mean mu, thinning
gives negative-binomial goals with shape k and mean mu*p. We retain the same
static attack, defense, home effects and Gaussian priors as the milestone.

With a match-level observed-shot set O, the mixed likelihood is

    log L(theta) = sum_{i in O} log p_theta(s_i,g_i)
                 + sum_{i not in O} log p_theta(g_i).

The two extremes recover M2G/M2 and M4G/M4 respectively. Missing shots are
integrated out analytically; no future shot counts are used or imputed.
For fixed covariates in the Poisson case, a=log(mu), b=logit(p), the goals-only
Fisher information is mu*p times the outer product of (1, 1-p) with itself;
the complete-data information is diag(mu, mu*p*(1-p)). Thus at a single
covariate value the former is rank one, the latter full rank for interior p.
Improved parameter identification does not imply improved marginal prediction,
particularly under model misspecification. This is not a proof of global
non-identifiability of the full team-effects model.

CPU inference uses exact analytic gradients of the normalized negative log
joint and SciPy L-BFGS-B in float64. The original PyTorch Adam and BBVI are
unchanged. All five prior candidates (.15, .3, .5, 1, 2) are evaluated at
each setting, then selected by validation goal likelihood as before.
The convergence criterion is the milestone's normalized gradient norm
(M1: maximum block norm) <= 0.001; optimizer status, iterations, objective,
time, and active numerical bounds are also recorded. Broad numerical bounds
(-15,15) and (-8,12) for log shape guard line search; a fit at a bound is
flagged, not treated as equivalent to an unconstrained solution.
No claim about synthetic stress-condition convergence is made from this run.

## Validation design

- Data: last 380, 760, or 1,520 chronologically ordered training matches;
  same 380 validation matches for every comparison. Vocabulary from each
  training window only, unseen teams at zero centered effects.
- Fractions 0, .25, .5, .75, 1; 5 reproducible nested match-mask permutations
  (seeds 6701–6705) at intermediate fractions, the same masks in both families.
  Deterministic endpoints are fit once, not treated as five replicates.
- Compare within each window and family against the goals-only endpoint.
  Report the mean, SD and min/max across masks. This variability describes
  random annotation choices conditional on one fixed historical dataset,
  not uncertainty across independent EPL seasons. The mask sample is small.
- Training windows confound history recency, team composition and sample
  size. Synthetic experiments isolate sample size; real windows demonstrate
  a practical collection scenario.
- Missingness is simulated by uniformly sampling matches, independent of the
  data. Selective or outcome-dependent annotation is not addressed.
- Validation also selects the prior, so results are exploratory and possibly
  optimistic. Final test stays unopened; lock the protocol before accessing
  it. Do not select the most favorable mask/fraction after final testing.

## Cost and proposed reporting

The CPU runner writes metrics, all prior candidates, selected-fit diagnostics,
per-fit and search times, partial summaries, a plot (bands: min/max mask gains),
a seven-condition full-window replay, and a run manifest with data hashes.
Separate the costs of fitting and scoring from annotation cost. A negative
gain should not be interpreted as evidence that all intermediate data have
no value: the outcome is validation predictive quality under this model family.

The fixed-parameter marginalization microbenchmark estimates P(G=2) with
mu=12, p=.125 and k=3 (for Gamma-Poisson), comparing the direct probability
to a frequency estimator from 100–100,000 simulated shot/goal pairs. Report
RMSE over 30 independent repetitions, seconds/estimate, and theoretical
Monte Carlo SE sqrt(q*(1-q)/R). It does not replace posterior predictive
integration over unknown parameters and does not compare MAP to BBVI.

## Reproduction

Run from the repository root:

    OPENBLAS_NUM_THREADS=1 python scripts/run_partial_observation.py --out results/partial-validation
    python scripts/benchmark_marginalization.py --out results/marginalization.csv
    python -m unittest discover -s tests -p test_cpu_map.py -v

See [CPU validation replay](partial_observation_replay.md) for the observed run
and limitations. No cloud GPU is required. The previous executed notebooks
and final-test gate are retained unchanged.
