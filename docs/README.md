# docs

## Overview

The flowchart in the root README, the script that draws it, and the evaluation that backs its branches.

## Components

| Component | Description |
|-----------|-------------|
| [draw_decision_chart.py](./draw_decision_chart.py) | Draws `decision.svg`, the flowchart of which density estimation method suits which task. |
| [flowchart/](./flowchart/README.md) | The boxes and arrows of the flowchart. |
| [decision.svg](./decision.svg) | The flowchart shown in the root README. |
| [evaluate_methods.py](./evaluate_methods.py) | Writes `evaluation.md`: what cross-validation picks, checked against the true density over sample sizes and seeds. |
| [situation_errors.py](./situation_errors.py) | `SituationErrors`, the averaged L1 errors of one situation and sample size. |
| [tail_check.py](./tail_check.py) | `TailCheck`, the far-out sample rule of the README usage. |
| [anomaly_check.py](./anomaly_check.py) | `AnomalyCheck`, how many of the truly rarest samples each method flags. |
| [cluster_count_check.py](./cluster_count_check.py) | `ClusterCountCheck`, how well BIC and the Bayesian mixture find an unknown number of clusters. |
| [cluster_situation.py](./cluster_situation.py) | `ClusterSituation`, the labeled clusters the clustering check draws from. |
| [situation.py](./situation.py) | The distributions with known densities that the evaluation draws from. |
| [evaluation.md](./evaluation.md) | L1 errors per situation, sample size, and method, the rarest samples each method flags, and the cluster counts each mixture finds. |
