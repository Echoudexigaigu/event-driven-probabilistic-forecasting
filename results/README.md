# Results

## Final frozen held-out evaluation

**Run:** `final-20261216-110926-4413cf`  
**Split:** EPL 2025/26, 380 matches; 111 settings.  
**Status:** final test and synthetic optimizer audit completed.

- [Run manifest](forecasting/final-20261216-110926-4413cf/run.json)
- [Freeze](forecasting/final-20261216-110926-4413cf/freeze.json)
- [Final data and timing metadata](forecasting/final-20261216-110926-4413cf/final_evaluation.json)
- [Full-window model scores](forecasting/final-20261216-110926-4413cf/final_full_models.csv)
- [All selected test configurations](forecasting/final-20261216-110926-4413cf/final_metrics.csv)
- [Paired effects](forecasting/final-20261216-110926-4413cf/final_paired.csv)
- [Annotation coverage](forecasting/final-20261216-110926-4413cf/final_partial_summary.csv) ([figure](forecasting/final-20261216-110926-4413cf/final_partial.png))
- [Calibration](forecasting/final-20261216-110926-4413cf/final_calibration.csv) ([figure](forecasting/final-20261216-110926-4413cf/final_calibration.png))
- [Stress convergence](forecasting/final-20261216-110926-4413cf/stress_summary.csv) and [timings](forecasting/final-20261216-110926-4413cf/stress_timing.csv)

The [original result branch](https://github.com/Echoudexigaigu/event-driven-probabilistic-forecasting/tree/results/forecasting/final-20261216-110926-4413cf) is retained. Final artifacts are copied without modifying their contents. The manifest also records checksums for Drive-only `weights.npz` and `predictions.csv`; these files were intentionally not published. The original validation replay and marginalization benchmark live under [docs/replay_20261216](../docs/replay_20261216/). Do not modify or replace this result snapshot; preserve the source commit, data manifests, seed and test access marker.
