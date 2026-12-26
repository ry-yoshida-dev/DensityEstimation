# evaluation

## Overview

The distributions with known densities and clusters, and the checks that `evaluate_methods.py` runs on them.

## Components

| Component | Description |
|-----------|-------------|
| [situation.py](./situation.py) | `Situation`, a distribution with a known density that the evaluation draws from. |
| [situation_errors.py](./situation_errors.py) | `SituationErrors`, the averaged L1 errors of one situation and sample size. |
| [tail_check.py](./tail_check.py) | `TailCheck`, the far-out sample rule of the README usage. |
| [anomaly_check.py](./anomaly_check.py) | `AnomalyCheck`, how many of the truly rarest samples each method flags. |
| [anomaly_result.py](./anomaly_result.py) | `AnomalyResult`, the share of the truly rarest samples each approach flags. |
| [cluster_situation.py](./cluster_situation.py) | `ClusterSituation`, the labeled clusters the clustering check draws from. |
| [cluster_count_check.py](./cluster_count_check.py) | `ClusterCountCheck`, how well BIC and the Bayesian mixture find an unknown number of clusters. |
| [cluster_count_result.py](./cluster_count_result.py) | `ClusterCountResult`, the cluster counts one approach found and its label agreement. |
