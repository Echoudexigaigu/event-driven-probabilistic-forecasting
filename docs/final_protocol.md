# Frozen final evaluation and optimizer recheck

The final season is 2025–26 (380 EPL matches). The notebook uses CPU, preserving
the earlier pilot, milestone and partial-observation validation runs. Football
is an empirical testbed for the value of recording intermediate events in
data-scarce competitive sports, not evidence of transfer to Archery Tag.

## Freeze before testing

- Training: 2020–21 through 2023–24 (1,520 matches); validation: 2024–25 (380).
  Keep the three existing recent-history windows (380, 760, 1,520).
- Keep the exact seven full-history MAP conditions and the previous partial
  observation design. Five prior SDs (.15, .3, .5, 1, 2); select by validation
  goal log likelihood, ties in fixed grid order. For M2/M4, 0%, 25%, 50%, 75%,
  100% observed historical shots; same nested masks, seeds 6701–6705, fit each
  endpoint once. Include M0/M1/M3 controls. This gives 111 selected settings and
  555 candidates. No refit on validation, and no new hyperparameter search.
- Use float64 CPU L-BFGS-B MAP as in the third iteration, max 1,200 iterations,
  normalized gradient tolerance .001, identical priors and numerical guards.
  If a selected fit fails convergence, stop before opening test.
- Store selected weights, all candidates, training-only team vocabulary, code
  commit and checksums in Drive. No test file read during freeze. The dedicated
  evaluate command must receive the explicit --final-test flag and verifies
  the freeze and development checksums first. The test-open marker prevents
  repeated evaluation of that frozen run. Never tune after observing test.
- Future shot counts are removed before encoding. Unseen teams receive zero
  centered attack/defense effects. Primary metric is marginal goal LL in
  nats/match (higher is better); secondary H/D/A NLL and multiclass Brier
  (lower is better). Goal PMFs and adaptively truncated outcome probabilities
  use the existing independent home/away conditional model with tail <= 1e-7.
  The seven full-window conditions receive fixed 10-bin calibration tables.
- Primary paired contrasts are M2−M2G and M4−M4G (value of shot observations);
  secondary contrasts M2−M1, M4−M3, M3−M0, M1−M0 and the family interaction.
  M2−M1 holds shot availability fixed; M4−M3 does not isolate coupling from
  the use of additional shot records. No final joint shot–goal score is
  claimed because this held-out evaluation deliberately excludes test shots.
  Partial-observation gains are relative to each family/window's zero endpoint.
  Report all settings and mask range/SD, not the best mask. Approximate
  conditional 95% percentile intervals use a shared, circular moving-block
  bootstrap (2,000 draws, 20 chronological matches per block). For intermediate
  fractions bootstrap the per-match mean across the five masks. Intervals
  neither refit models nor represent uncertainty across seasons, and no
  multiple-testing correction is implied; treat secondary contrasts as
  descriptive. Mask SD describes variation in annotation choices separately.
- Final scores are MAP plug-in, not integrated Bayesian predictive scores.
  Previously executed BBVI and predictive discrepancy checks remain validation
  diagnostics. Real recent windows confound recency and team composition;
  the simulated masks are uniform rather than outcome-dependent.

## Targeted convergence recheck

Use four predetermined stress cells (n=500, heterogeneity=.4 Poisson;
n=500 and n=1,520, heterogeneity=.7 Poisson; n=500, heterogeneity=.7 Gamma-Poisson).
Use five new independent synthetic datasets per cell, same generation routine
as the milestone, common CPU-generated data for both optimizers. Compare M2G,
M2, M4G, M4 under all five prior candidates, original float32 batched CPU Adam
(1,200 steps, lr=.04, same freezing) and float64 CPU L-BFGS-B (1,200 iterations).
This is 400 candidates per optimizer, not a rerun of the original 20-rep grid.
Both optimizers' terminal objective and normalized gradient are evaluated on
the common float64 reference. Also save native criteria, iteration counts,
bound flags, selected prior, held-out goal LL and per-model/cell batched fit
times. Selection is by validation LL; compare all and converged-only selected
pairs without excluding failures from the audit. Time comparisons combine
optimizer, numerical precision and implementation differences, not hardware
speed alone; the new CPU draws are not identical to the old CUDA draws.
Five replicates are a diagnostic, not a robust new estimate of simulation
effects. Do not overwrite the original synthetic conclusions or modify the
real evaluation protocol based on these results.

## Operation

Open notebooks/final_colab.ipynb in a CPU Colab runtime, enable GITHUB_TOKEN
Secret access (write permission for result publication), then Run all. The
dedicated final notebook authorizes evaluation only after all development
checks pass. Its internal gate starts False and automatically changes to True
when a new test is safe to open. The original stage code is pinned at commit
1f75b151c97a50a9b1ff5ae88bf4c991d5a5ad4f in a detached worktree, so previously
frozen weights can pass the original exact source-commit check. The new
notebook/publication revision is recorded separately.

The notebook automatically finds compatible prior Drive snapshots, copies
verified freeze/stress artifacts (or all verified already-completed evaluation
artifacts) into a new uniquely named directory, and runs only missing stages.
It never overwrites old directories or removes test access markers. If a prior
test has already been opened but a completed result cannot be verified, stop
for review instead of trying another run. A best-effort shared Drive lock plus
a second access-marker check prevents accidental overlapping evaluations;
do not run multiple final notebooks concurrently. If no compatible previous
snapshot exists and no prior test access is recorded, freeze and stress recheck
run from scratch.

Drive stores all outputs. The final cell automatically dry-runs the isolated
publisher, pushes permitted small artifacts to a unique branch, and verifies
the remote ref. If publication is blocked, the complete results remain on
Drive; repair write permission and rerun only the publication cell. A prior
partial-observation artifact bundle is copied if present.

No new GCP instance, neural network, or comprehensive synthetic grid is needed.
