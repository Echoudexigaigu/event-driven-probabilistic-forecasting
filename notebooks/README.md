# Notebooks

Planned: 01_data_audit, 02_poisson_thinning, 03_synthetic_comparison, 04_real_data, 05_predictive_checks.

## Executable workflows
- `experiment_colab.ipynb`: original pilot (GPU).
- `milestone_colab.ipynb`: second iteration, MAP/BBVI and synthetic study (GPU).
- `partial_observation_colab.ipynb`: third iteration, CPU validation replay, partial observations and marginalization benchmark. Default full run saves to Drive and leaves the final test unopened.
- `final_colab.ipynb`: CPU final MAP freeze, targeted synthetic optimizer recheck, explicit held-out evaluation and isolated results publication. Run all to automatically reuse compatible Drive snapshots, validate the frozen state, evaluate once (or reuse an existing verified test), and publish isolated results; see [final protocol](../docs/final_protocol.md).
