# CPU validation replay — 2026-12-16

Base commit: `45286d2ba002910884912fbb5f871a077965955a`. The following results were generated with the new CPU runner, not copied from the previous notebook. Original validation MAP values are transcribed from the saved milestone Colab output. Both are on the same data split, not independent test estimates.

## Original seven model conditions

| Model | Original Adam goal LL | CPU L-BFGS-B goal LL | CPU minus Adam | Selected prior | CPU criterion |
|---|---:|---:|---:|---:|---:|
| M0 | -3.020674 | -3.020715 | -0.000041 | 0.15 | 1.21e-06 |
| M1 | -3.020674 | -3.020715 | -0.000041 | 0.15 | 1.78e-05 |
| M2G | -3.024221 | -3.024543 | -0.000322 | 0.15 | 3.28e-06 |
| M2 | -3.026651 | -3.026654 | -0.000003 | 0.15 | 2.58e-06 |
| M3 | -3.021321 | -3.021047 | +0.000274 | 0.15 | 1.45e-06 |
| M4G | -3.024451 | -3.024755 | -0.000304 | 0.15 | 3.42e-06 |
| M4 | -3.029386 | -3.029398 | -0.000012 | 0.15 | 1.08e-05 |

Maximum absolute difference: 0.000322 nats/match. All seven retain the same prior selection. M0 and M1 agree to within 4.32e-07 nats/match; the small discrepancy is numerical.

## Annotation budget: full-window results

Mean difference from the goals-only endpoint (nats/match); 25–75% are averages over five shared random masks. Endpoints are deterministic.

| Observed fraction | Annotated matches | M2 gain | M4 gain |
|---:|---:|---:|---:|
| 0% | 0 | +0.000000 | +0.000000 |
| 25% | 380 | -0.000286 | -0.002002 |
| 50% | 760 | -0.000569 | -0.002974 |
| 75% | 1140 | -0.001242 | -0.003735 |
| 100% | 1520 | -0.002111 | -0.004644 |

All 24 nonzero fraction means across three windows and both model families are negative. Some individual intermediate masks in M2 and M4 achieve positive gains; the means are small and are not population-level significance estimates. In this model class, more annotated games did not consistently improve goal marginal forecasts. This is a useful caution for the Archery Tag data collection problem, not evidence that attempts are irrelevant for hit prediction, player skill inference, or simulation of interventions.

## Computational efficiency

- 555 prior candidates; 555 passed the gradient criterion; 0 reached the numerical bounds. The 111 selected fits likewise passed.
- Two runs completed in 26.03 s (before adding plotting) and 38.87 s (final runner including plotting) on an external CPU environment with OPENBLAS_NUM_THREADS=1. These are wall-clock times, not GPU speedup estimates. The original 61.01 s T4 run also included BBVI and predictive checks; it is not directly comparable.
- Marginalization benchmark at 100,000 simulated pairs: Poisson exact 0.115 ms vs simulation 16.616 ms (RMSE 0.001776); Gamma-Poisson exact 0.080 ms vs simulation 32.905 ms (RMSE 0.001463). At 100 draws, simulation was faster but RMSE much larger. Exact calculations remove this sampling error at fixed parameters, not posterior uncertainty.

## Checks and restrictions

- Eight existing non-PyTorch test functions executed successfully. Five new CPU unittest cases passed, including seven-model finite-difference gradient checks, independent SciPy PMF comparison, mask endpoints, missing-shot invariance, and M0/M1/nesting checks. Optional Torch parity test skipped; PyTorch and pytest unavailable in this environment. The original Torch suite and original Adam/BBVI code were not rerun.
- The 2025/26 final test was not loaded. These results are validation-only; five masks do not establish robust out-of-sample gains. The high-heterogeneity original synthetic convergence issues are not resolved by this validation run.

Machine-readable artifacts: [summary](replay_20261216/partial_summary.csv), [seven-model replay](replay_20261216/original_model_replay.csv), [run manifest](replay_20261216/run.json), [marginalization benchmark](replay_20261216/marginalization.csv). The runner regenerates the full candidate-level CSVs and plot without committing raw match records.
