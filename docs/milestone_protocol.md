# HW3 milestone — second Box's-loop iteration

**Project category:** Real-world probabilistic modeling with controlled simulation. The HW3 description should be at most three pages and cover context, data, model, inference and evaluation. Submit code with the write-up. The goal is reliable statistical insight, not guaranteed improvement over a direct model.

## Context
When does additional historical intermediate-event information improve marginal forecasting, and when does model misspecification undermine its value? Compare within the same generative structure (M2/M2G and M4/M4G). Quantify how the contrast interacts with assumed and true count family, sample size and latent heterogeneity.

## Data
EPL: 1,520 training, 380 validation, 380 held-out test matches. The new notebook does not evaluate the final test. Training-only team vocabulary; unknown effects fixed at prior mean. No observed future shots used for forecasts. Missing shot quality, static team ability, aggregate counting conventions and match-level dependence limit interpretation.

## Model and inference
Seven conditions: M0 direct Poisson, M1 independent Poisson, M2G/M2 goals-only/joint Poisson-Binomial, M3 direct Gamma-Poisson, M4G/M4 goals-only/joint Gamma-Poisson-Binomial. M4G integrates out shots: goals are NB with mean mu_S p and shape k. M2G and M4G do not identify separate shot and conversion strengths from goals alone. Direct/coupled contrasts also change mean parameterization, not just dependence. Gaussian priors, adaptive batched MAP, optional mean-field BBVI initialized at MAP; MAP-selected priors for BBVI. Exact conjugate baseline and thinning demonstration remain.
The prior grid is [.15,.3,.5,1,2]; validation goal log likelihood selects a candidate. The normalized log joint gradient stopping tolerance is 0.001, with at most 1200 steps. Per-block stopping preserves the independent M1 goal optimization path. Report nonconverged candidates, not silently exclude them. VI uses ELBO diagnostics, not MAP gradient convergence as a proxy.

## Evaluation and success
- Primary metric: match-level goal predictive log likelihood. Secondary: W/D/L LL, Brier, joint LL on matched observation spaces. Outcome grids are expanded in double precision up to a cap; rows failing tail tolerance are marked invalid. Goal likelihood is unaffected by this scoring grid.
- Synthetic grid: n=50,500,1520; sigma=.15,.4,.7; true Poisson or Gamma-Poisson; 20 replications by default in Colab, 30–50 optional; shared data within each cell and batch. High heterogeneity is a stress test; moderate settings are not empirically calibrated. Record maxima and means. All synthetic data use a coupled generator, so generalization to other dependence mechanisms is not established.
- Paired contrasts M2-M2G and M4-M4G plus their difference-in-differences. Compare across true families. Report all-pair and converged-only sensitivity, n, SD, MC standard error, approximate 95% t interval for mean simulated difference; no EPL IID significance test. These intervals are an engineering/statistical supplement to the course, not a new theorem.
- Chapter 10 predictive checks: goal mean, variance, zero and high scoring frequency, draw/home win, home-away correlation; shot variance and dependencies where observed in training. VI draws approximate posterior uncertainty. PPN-style comparisons use parameter-independent discrepancies on common observables; smoothed 20-bin symmetrized KL is descriptive and bin-dependent. Models need not be nested.
- Success means finite valid predictions, documented optimization and uncertainty, correct analytical controls, interpretable contrast estimates and model criticism even when simpler models win. Do not revise using final test scores.

## Execution
Open notebooks/milestone_colab.ipynb using Colab Secrets GITHUB_TOKEN (read access for clone, write for explicit result publication). Run tests, a short smoke test, real validation MAP/BBVI, then controlled simulation. Results are saved on Drive; publication is dry-run by default. The executed first-round notebook remains unchanged. New methods build on Ch. 2, 3, 7, 9, 10 and Appendix A; no course draft is redistributed.
