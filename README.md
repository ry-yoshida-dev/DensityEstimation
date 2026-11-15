# DensityEstimation

## Overview

DensityEstimation (`density_estimation`) wraps scikit-learn density estimators, plus a from-scratch k-NN estimator, behind one API: parameter dataclasses build processors with `fit`, `fit_score_samples`, `score_samples`, and `evaluate_grid`, and methods that can generate data also offer `sample`. `CrossValidation` compares methods and their settings on your own samples. Outputs are immutable result types: `DensityScores` (log-likelihoods, outliers, rankings), `DensityGrid` (mode, highest density regions, marginals), and `DensitySamples`. Everything is exported from the top-level `density_estimation` package.

| Method | Parameters | `sample` | Normalized density | Extra results |
|---|---|---|---|---|
| Kernel density estimation | `KDEParameters` | Gaussian and top-hat kernels | Yes | Fitted `bandwidth` |
| Gaussian mixture | `GMMParameters` | Yes | Yes | `MixtureComponents`, `InformationCriteria` (AIC/BIC) |
| Bayesian Gaussian mixture | `BayesianGMMParameters` | Yes | Yes | `MixtureComponents` with effective components |
| k-nearest neighbor | `KNNParameters` | No | No | Leave-one-out training scores |

## Installation

```bash
pip install .
```

## Usage

Let cross-validation pick the method and its setting, then use the winner:

```python
import numpy as np

from density_estimation import CrossValidation, GridAxes

rng = np.random.default_rng(0)
X = np.vstack(
    [rng.standard_normal((200, 2)), 0.5 * rng.standard_normal((200, 2)) + 4.0]
)

result = CrossValidation().compare(X)
print(result)  # The ranking, best first; * marks candidates tied with the best.

processor = result.best.parameters.build_processor()
scores = processor.fit_score_samples(X)
print(scores.mean_log_likelihood, scores.get_outlier_indices(contamination=0.01))

grid = processor.evaluate_grid(GridAxes.from_samples(X, num_points=100))
print(grid.mode, grid.get_highest_density_region_mask(0.9).sum())
```

Build a method directly, for example a Gaussian mixture with a known number of clusters:

```python
from density_estimation import GMMParameters

processor = GMMParameters(num_components=2).build_processor()
processor.fit(X)
print(processor.sample(1000).mean)
```

When the number of clusters is unknown, keep the mixture with the lowest BIC:

```python
processors = [GMMParameters(num_components=k).build_processor() for k in range(1, 11)]
for processor in processors:
    processor.fit(X)
best = min(processors, key=lambda processor: processor.get_information_criteria(X).bic)
labels = best.predict_component_probabilities(X).argmax(axis=1)
```
