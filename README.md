# Event-Driven Probabilistic Forecasting

Final project for **STCS 6701 — Probabilistic Machine Learning, Columbia University**  
Haoxuan Lin · Fall 2026

**Status: experiments completed.** The final held-out evaluation and targeted optimizer audit are published. This README summarizes the frozen results; it is not an invitation to tune on the test season.

## Motivation and research questions

Archery Tag is a competitive sport for which detailed historical event records are scarce. Recording attempts and successful hits is more expensive than recording final scores. This raises a practical question: should limited annotation effort be spent on more matches or on more detailed records of each match?

We use English Premier League football as a data-rich empirical testbed for a related attempt-to-success structure. We ask:

1. Does recording intermediate events (historical shot counts) improve future goal and match-outcome forecasts, conditional on the available history and model class?
2. Given the same observed training data, does explicitly coupling shot counts and goal conversion improve forecasts over independent models?
3. How do annotation coverage, model assumptions, and numerical optimization affect the predictive benefit and computational cost?

Football is a testbed, not a validated proxy for Archery Tag. No transfer of parameters, game rules, or performance to Archery Tag is claimed.

## Models

| Model | Description | Historical shots used |
|---|---|---|
| M0 | Direct Poisson goals | No |
| M1 | Independent Poisson shots and goals; same goal block as M0 | Yes |
| M2G | Poisson shot–Binomial goal model, fitted with marginalized goal likelihood | No |
| M2 | Poisson shots and conditional Binomial goals | Yes |
| M3 | Direct negative-binomial goals | No |
| M4G | Gamma–Poisson shot–Binomial goal model, fitted with marginalized goal likelihood | No |
| M4 | Gamma–Poisson shots and conditional Binomial goals | Yes |

The models use home/away attack and defense effects with sum-to-zero team effects and Gaussian priors. MAP inference selects the prior strength by validation goal log likelihood. The milestone also includes BBVI and predictive checks; the final evaluation uses the frozen float64 CPU L-BFGS-B MAP estimates, not integrated posterior predictions.

For coupled Poisson counts, if S is Poisson with mean mu and G given S is Binomial(S,p), the goal marginal is Poisson(mu p). Gamma–Poisson thinning similarly preserves the negative-binomial goal family. For historical matches without observed shots we use this exact marginal likelihood, avoiding imputation or Monte Carlo draws of missing shots. At forecast time, future shot counts are never supplied.

## Data and evaluation protocol

Source: [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php). See [data instructions](data/README.md).

| Split | EPL seasons | Matches |
|---|---|---:|
| Training | 2020/21–2023/24 | 1,520 |
| Validation | 2024/25 | 380 |
| Independent final test | 2025/26 | 380 |

- Training windows: 380, 760 and 1,520 recent matches. These also change season recency and team composition.
- Historical shot annotation fractions: 0%, 25%, 50%, 75% and 100%. Five nested shared random masks at intermediate fractions; deterministic endpoints fitted once.
- Prior standard deviation grid: 0.15, 0.3, 0.5, 1, 2. All 555 candidates and 111 selected model/window/annotation settings were frozen on development data before accessing test.
- Primary metric: marginal goal log likelihood (LL, nats/match; higher is better). Secondary metrics: home/draw/away negative log likelihood (NLL), multiclass Brier score and calibration. Lower NLL and Brier are better.
- Paired mean LL differences use approximate conditional 95% circular moving-block bootstrap intervals (2,000 draws, 20 chronological matches per block). These do not refit models, account for multiple comparisons, or quantify population-level uncertainty across seasons.

Full specification: [frozen final protocol](docs/final_protocol.md).

## Final held-out results

All 380 eligible 2025/26 matches were evaluated with the frozen MAP estimates. All 555 development candidates and 111 selected fits met the gradient convergence criterion.

| Model | Goal LL ↑ | Outcome NLL ↓ | Brier ↓ |
|---|---:|---:|---:|
| M0 | **-2.888764** | 1.041565 | 0.626469 |
| M1 | -2.888764 | 1.041566 | 0.626469 |
| M2G | -2.891782 | 1.043265 | 0.627872 |
| M2 | -2.890613 | 1.043659 | 0.627970 |
| M3 | -2.891125 | **1.041542** | **0.626393** |
| M4G | -2.893786 | 1.043113 | 0.627734 |
| M4 | -2.900063 | 1.042742 | 0.627228 |

The small differences between M0 and M1 reflect numerical optimization of theoretically independent goal blocks. M0 has the best goal LL; M3 has marginally lower outcome NLL and Brier.

### Paired comparisons

| Contrast | Mean goal LL gain | Approx. conditional 95% interval |
|---|---:|---:|
| M2 − M2G (Poisson information) | +0.001168 | [-0.002169, +0.004344] |
| M4 − M4G (Gamma–Poisson information) | -0.006278 | [-0.011315, -0.001000] |
| M2 − M1 (coupling, same observed data) | -0.001849 | [-0.006838, +0.002927] |
| M4 − M3 (structure and additional event records) | -0.008938 | [-0.014056, -0.003681] |

Shot information is not uniformly beneficial for marginal goal forecasting. The Poisson information contrast is small and uncertain, while the Gamma–Poisson contrast is negative in this held-out season. The controlled M2/M1 comparison does not show a clear benefit from explicit coupling. M4/M3 changes both the model and shot availability, so it is not a pure coupling test.

### Partial observation

Full-shot minus no-shot goal LL gains:

| Historical matches | M2 − M2G | M4 − M4G |
|---:|---:|---:|
| 380 | +0.008659 | +0.004242 |
| 760 | +0.004853 | -0.001921 |
| 1,520 | +0.001168 | -0.006278 |

The point estimates are compatible with greater relative information value in the shortest history, but window size also changes recency and the team mix. Most intervals overlap zero. Intermediate-budget results are not necessarily monotonic, and the uniform masks do not represent selective missingness. These findings motivate careful sports-data collection rather than a claim that shot data are intrinsically harmful or that the football results generalize to Archery Tag.

![Held-out partial-observation comparisons](results/forecasting/final-20261216-110926-4413cf/final_partial.png)

## Computational efficiency

The targeted synthetic audit compared the original float32 batched CPU Adam implementation with the float64 analytic-gradient CPU L-BFGS-B implementation on the same new synthetic datasets (four fixed stress cells, five replicates per cell).

| Optimizer | Converged candidates | Fit time across stress cells |
|---|---:|---:|
| Adam | 142/400 (35.5%) | 146.24 s |
| L-BFGS-B | 400/400 (100%) | 61.56 s |

Measured fitting speedup: **2.38x**. The comparison combines optimizer, precision and implementation differences; it is not a controlled hardware speed comparison. The five-replicate audit diagnoses convergence, not a replacement for the original synthetic grid.

The 555-candidate real-data freeze took 37.80 s and the final held-out scoring/plotting phase took 2.90 s on Colab CPU. Earlier fixed-parameter marginalization benchmarks compare analytic calculation with simulation and are documented separately in the [validation replay](docs/partial_observation_replay.md). Exact marginalization eliminates sampling error in the conditional probability calculation, not posterior uncertainty.

## Research workflow (Box's loop)

The four executed notebooks preserve the progression from baseline models to model criticism, partial observation, and a locked final test.

| Stage | Notebook | Purpose |
|---|---|---|
| 1 | [experiment_colab.ipynb](notebooks/experiment_colab.ipynb) | Original pilot and baseline comparisons |
| 2 | [milestone_colab.ipynb](notebooks/milestone_colab.ipynb) | Gamma–Poisson extension, synthetic study, convergence and predictive checks |
| 3 | [partial_observation_colab.ipynb](notebooks/partial_observation_colab.ipynb) | CPU MAP replay, annotation budgets and marginalization benchmark; validation only |
| 4 | [final_colab.ipynb](notebooks/final_colab.ipynb) | Frozen priors/parameters, targeted convergence audit and independent test; completed |

Protocols: [pilot](docs/experiment_plan.md), [milestone](docs/milestone_protocol.md), [partial observation](docs/partial_observation_protocol.md), [final](docs/final_protocol.md).

## Reproduction and artifact access

### Inspect results without rerunning experiments

- [Final result directory](results/forecasting/final-20261216-110926-4413cf/)
- [All 111 test settings](results/forecasting/final-20261216-110926-4413cf/final_metrics.csv)
- [Seven full-history models](results/forecasting/final-20261216-110926-4413cf/final_full_models.csv)
- [Paired contrasts](results/forecasting/final-20261216-110926-4413cf/final_paired.csv)
- [Partial annotation summary](results/forecasting/final-20261216-110926-4413cf/final_partial_summary.csv)
- [Calibration figure](results/forecasting/final-20261216-110926-4413cf/final_calibration.png)
- [Optimizer convergence](results/forecasting/final-20261216-110926-4413cf/stress_summary.csv) and [timing](results/forecasting/final-20261216-110926-4413cf/stress_timing.csv)
- [Freeze manifest](results/forecasting/final-20261216-110926-4413cf/freeze.json), [test access marker](results/forecasting/final-20261216-110926-4413cf/test_opened.json), [test metadata](results/forecasting/final-20261216-110926-4413cf/final_evaluation.json), [run manifest](results/forecasting/final-20261216-110926-4413cf/run.json)
- [Earlier CPU validation replay](docs/partial_observation_replay.md) and [marginalization benchmark CSV](docs/replay_20261216/marginalization.csv)

The final archive is preserved on [the original results branch](https://github.com/Echoudexigaigu/event-driven-probabilistic-forecasting/tree/results/forecasting/final-20261216-110926-4413cf). The execution source remains pinned at [1f75b151](https://github.com/Echoudexigaigu/event-driven-probabilistic-forecasting/commit/1f75b151c97a50a9b1ff5ae88bf4c991d5a5ad4f). The newer notebook/publication commit is recorded separately. Full weights and match-level predictions remain on Drive, not in the GitHub results archive; the old partial-observation Drive bundle was unavailable to the final notebook, so the executed notebook and repository validation replay remain the record.

### Colab CPU

Inspect the executed notebooks on GitHub first. If resuming the final workflow, open [the completed final notebook in Colab](https://colab.research.google.com/github/Echoudexigaigu/event-driven-probabilistic-forecasting/blob/3807afd8fbb49985b9007dbcf1ebefc5d55c1df2/notebooks/final_colab.ipynb), choose a CPU runtime, and enable the notebook-scoped `GITHUB_TOKEN` Secret (write permission only for publication). The dedicated final workflow automatically copies compatible Drive snapshots to unique directories and reuses verified completed tests rather than opening them again. It stops for review if a prior test was opened without a verified result. It uses the retained `research/partial-observation` branch and the pinned execution commit; keep both reachable. Do not rerun final evaluation from another Drive or modify model selection after observing test.

### Local setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[experiment]"
pytest -q
```

The original final Colab execution passed 31 tests (plus 9 subtests) and 5 resume tests. For validation-only CPU experiments, use `scripts/run_partial_observation.py` and `scripts/benchmark_marginalization.py`. The final test requires the frozen protocol and must not be used for further tuning.

## Limitations

Final results are from a single held-out season with MAP plug-in predictions, uniform random annotation masks, and a static team-effects model. They do not establish causal annotation value, season-level significance, cost in dollars or labor, or transfer to Archery Tag. Intermediate-event data may still be valuable for identification of latent attempt/conversion mechanisms, intervention analysis and game simulation even when they do not improve aggregate forecasts. The completed experiment is intended to inform that data-collection decision, not to claim a universal forecast advantage.
