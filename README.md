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
