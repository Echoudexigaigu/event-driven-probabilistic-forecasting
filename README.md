# Event-Driven Probabilistic Forecasting

Research project for STCS 6701 (Probabilistic Machine Learning), Columbia University.

## Research questions
1. Do historical intermediate observations improve outcome forecasts?
2. Does explicit event–outcome coupling improve forecasts when training observations are held fixed?

Football shot-to-goal dynamics provide a case study. More complex simulation is not assumed to improve prediction.

## Models (planned)
- M0: direct Poisson goal model with attack, defense and home effects.
- M1: independent Poisson shot and goal models; goal predictions match M0 under identical goal specifications and independent priors.
- M2: Poisson shots and conditional Binomial goals; marginalize future shots at prediction time.
- M3: direct Negative Binomial benchmark for overdispersion.

MAP with Gaussian priors and sum-to-zero team effects; validation predictive likelihood selects prior strength. Laplace uncertainty is optional.

## Experimental protocol
- Synthetic: Poisson thinning equivalence, sample size and team heterogeneity, Gamma–Poisson misspecification.
- Real data: English Premier League, 2020/21–2023/24 training, 2024/25 validation, 2025/26 test.
- Evaluate goal predictive log likelihood, H/D/A log loss and Brier score, calibration, predictive checks, and M1/M2 joint shot–goal likelihood.
- Use the same eligible match cohort for model comparisons; never use realized future shots for pre-match prediction. Define cold-start handling for promoted teams before evaluation.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

See [data instructions](data/README.md) for sourcing and preparing the dataset.

## Status
Scaffold initialized. Data preparation and statistical models are separate stages; no fitted models or empirical conclusions yet.

## Colab experiments
Open notebooks/experiment_colab.ipynb in Colab (GPU runtime). Add the notebook-scoped Secret GITHUB_TOKEN with Contents access to this repository. A read-only token suffices for cloning; publishing needs write access. The notebook runs tests and a validation smoke test, then a pilot. Full runs and final test require manual flags. Results persist on Drive if enabled; optional publication uses a separate results branch with dry-run by default. See docs/experiment_plan.md. For local execution install the experiment extra and run python scripts/run_study.py --device cpu --stage real --out results/local-pilot.

## HW3 milestone — model revision
Use [milestone_colab.ipynb](notebooks/milestone_colab.ipynb) for the second experimental iteration, described in [milestone protocol](docs/milestone_protocol.md). The original executed pilot notebook is retained. The new study has seven conditions (including M4G), adaptive scoring, convergence diagnostics, paired simulation summaries and VI predictive checks. Default milestone notebook runs validation only and preserves the final test. New experimental results require execution; no outcomes are claimed here.

## Data-scarce sports: partial observation and CPU replay

The project is motivated by data collection for an Archery Tag simulation, where
attempts and successful hits are expensive to annotate. Football is a data-rich
testbed with a related attempt-to-success structure, not a validated proxy for
Archery Tag dynamics. The new validation-only study estimates how much recording
historical shot counts helps when every final goal count is known. See
[protocol and observed pilot results](docs/partial_observation_protocol.md).

No GPU or GCP credits are needed for this path. Open [partial_observation_colab.ipynb](notebooks/partial_observation_colab.ipynb), select a CPU runtime, enable the notebook-scoped `GITHUB_TOKEN` Secret, and run all cells. Results persist on Drive by default; optional publication uses a separate results branch.

Alternatively, install the base package locally:

```bash
python -m pip install -e .
OPENBLAS_NUM_THREADS=1 python scripts/run_partial_observation.py --out results/partial-validation
python scripts/benchmark_marginalization.py --out results/marginalization.csv
python -m unittest discover -s tests -p test_cpu_map.py -v
```

The original PyTorch milestone, synthetic experiments and BBVI remain unchanged.
The CPU replay uses SciPy L-BFGS-B, not Adam; it is a numerical cross-check,
not a claim that the optimizers are identical. The new runner never opens
the final held-out test.

## Final evaluation (CPU)

Use [final_colab.ipynb](notebooks/final_colab.ipynb) after the exploratory
validation study. The [frozen final protocol](docs/final_protocol.md) preserves
the seven full-history MAP models and 111 annotation/window settings, records
all 555 validation candidates before opening the test, and targets four
synthetic optimizer stress cells. The notebook begins with the test gate closed, reuses compatible Drive snapshots
when available, and opens the held-out test automatically only after the freeze
and stress checks pass. Running this dedicated final notebook authorizes the test;
it never reruns an already verified test. Results are persisted to a new Drive
snapshot and published automatically to an isolated GitHub results branch (write
access required). Do not tune afterward. No GPU or GCP credit is required. Final results are pending a verified completed notebook run.
