# Executed notebooks

The four notebooks preserve the research iterations. Their saved outputs are retained.

| Notebook | Role | Runtime |
|---|---|---|
| [experiment_colab.ipynb](experiment_colab.ipynb) | Pilot and baseline comparison | GPU (original run) |
| [milestone_colab.ipynb](milestone_colab.ipynb) | Model revision, BBVI, synthetic experiments and predictive checks | GPU (original run) |
| [partial_observation_colab.ipynb](partial_observation_colab.ipynb) | CPU validation replay, annotation coverage and marginalization benchmark | CPU |
| [final_colab.ipynb](final_colab.ipynb) | Final frozen MAP test, stress recheck and verified publication | CPU |

The final notebook has **completed** and published the [final result archive](../results/forecasting/final-20261216-110926-4413cf/). Inspect the saved outputs rather than repeating the final test. For authorized recovery, the automatic workflow reuses compatible Drive snapshots and stops if a previous test opening cannot be verified. See the [final protocol](../docs/final_protocol.md).
