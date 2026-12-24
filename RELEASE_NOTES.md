# Final project release — v1.0.0

**Project:** Event-Driven Probabilistic Forecasting  
**Course:** Columbia STCS 6701, Fall 2026  
**Release date:** 2026-12-23  
**Release branch:** `release/final-project-2026`

## Scope

Reproducible research code and archived results for *When Do Intermediate Observations Improve Probabilistic Forecasting?* This snapshot includes:

- Seven model conditions: M0, M1, M2G, M2, M3, M4G, and M4.
- Independent goal models and coupled shot-to-goal models with Poisson / Gamma–Poisson count families.
- Gaussian-prior MAP fitting, an earlier mean-field Gaussian BBVI implementation, analytic marginalization of unobserved shot counts, and predictive scoring / model checking.
- Chronological EPL data preparation and audit, controlled synthetic studies, nested partial-shot annotation experiments, and a frozen independent held-out final evaluation.
- The experiment protocols, Colab notebooks, validation and final result summaries, tests, and reproducibility manifests.

## Frozen evaluation

- Training: EPL 2020/21–2023/24 (1,520 matches).
- Validation: EPL 2024/25 (380 matches).
- Final test: EPL 2025/26 (380 matches).
- Seven-model final Goal LL: M0 -2.888764; M1 -2.888764; M2G -2.891782; M2 -2.890613; M3 -2.891125; M4G -2.893786; M4 -2.900063 nats/match.
- Held-out full-history contrasts (nats/match): M2–M2G +0.001168; M4–M4G -0.006278; M2–M1 -0.001849.
- Frozen final inference: CPU float64 L-BFGS-B MAP with analytic gradients. Earlier BBVI runs are validation/model-criticism diagnostics, **not** the source of frozen final test scores.

## Reproduction

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[experiment]"
pytest -q
```

Start with `README.md` and `docs/final_protocol.md`. Inspect the archived CSVs under `results/forecasting/final-20261216-110926-4413cf/`. The final test must **not** be rerun or used for further hyperparameter tuning; its locked evaluation protocol is part of the research record.

## Provenance and limitations

- Source execution commit: `1f75b151c97a50a9b1ff5ae88bf4c991d5a5ad4f`.
- Integration baseline: `b042fce62fdbeb49cf34f108223bce871b5ef274`.
- Final run ID: `final-20261216-110926-4413cf`.
- Full model weights and match-level predictions were retained on Drive and **are not packaged as release assets** in this GitHub source archive.
- Research findings apply to the reported datasets, model assumptions, and MAP plug-in predictions; they are not claims of causal effects or validated transfer to Archery Tag.

The branch is intended as a frozen final-project snapshot. Further experiments should use separate branches rather than mutate this snapshot.
