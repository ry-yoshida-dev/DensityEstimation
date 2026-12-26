# DensityEstimation

## Overview

DensityEstimation (`density_estimation`) wraps scikit-learn density estimators, plus a from-scratch k-NN estimator, behind one API: parameter dataclasses build processors with `fit`, `fit_score_samples`, `score_samples`, and `evaluate_grid`, and methods that can generate data also offer `sample`. `CrossValidation` compares methods and their settings on your own samples. Every parameter dataclass and `CrossValidation` builds from a Hydra YAML section, with presets shipped in the package. Outputs are immutable result types: `DensityScores` (log-likelihoods, outliers, rankings), `DensityGrid` (mode, highest density regions, marginals), and `DensitySamples`. Everything is exported from the top-level `density_estimation` package.

| Method | Parameters | `sample` | Normalized density | Extra results |
|---|---|---|---|---|
| Kernel density estimation | `KDEParameters` | Gaussian and top-hat kernels | Yes | Fitted `bandwidth` |
| Gaussian mixture | `GMMParameters` | Yes | Yes | `MixtureComponents`, `InformationCriteria` (AIC/BIC) |
| Bayesian Gaussian mixture | `BayesianGMMParameters` | Yes | Yes | `MixtureComponents` with effective components |
| k-nearest neighbor | `KNNParameters` | No | No | Leave-one-out training scores |

Which method suits which task:

![Flowchart from the task to the density estimation method](docs/decision.svg)

Anomaly detection shares the density row: it flags the samples with the lowest estimated density, so it needs the same good estimate. [docs/evaluation.md](docs/evaluation.md) backs every branch: it checks, against known densities and clusters from 100 to 2000 samples, which method cross-validation picks, which method flags the truly rarest samples, when the far-out sample rule fires, and how well BIC and the Bayesian mixture find the number of clusters.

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

Build a method directly when the flowchart ends at one, for example a Gaussian mixture with a known number of clusters:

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

When the flowchart ends at the Gaussian mixture on the density row, let cross-validation pick its number of components:

```python
from density_estimation import CandidateGrid

mixtures_only = CandidateGrid(is_kde_included=False, is_bayesian_gmm_included=False)
result = CrossValidation(candidate_grid=mixtures_only).compare(X)
processor = result.best.parameters.build_processor()
```

When cross-validation picks among all methods and many samples lie far out, leave KDE out, since cross-validation then favors wide KDE bandwidths that blur the center:

```python
median = np.median(X, axis=0)
robust_scale = 1.4826 * np.median(np.abs(X - median), axis=0)
is_far = np.any(np.abs(X - median) > 5.0 * robust_scale, axis=1)
if is_far.mean() >= 0.01:
    result = CrossValidation(
        candidate_grid=CandidateGrid(is_kde_included=False)
    ).compare(X)
```

Build a method or cross-validation from a Hydra config section. [src/density_estimation/config/](src/density_estimation/config/README.md) ships a preset of every method and of cross-validation with every parameter at its default:

```yaml
density:
  method: GMM
  parameters:
    num_components: 3
selection:
  num_folds: 10
  candidate_grid:
    max_num_components: 6
```

```python
from dictconfig_handler import DictConfigHandler

from density_estimation import CrossValidation, DensityEstimationMethodConfig

handler = DictConfigHandler(cfg)
processor = handler.build_dataclass(
    DensityEstimationMethodConfig, "density"
).build_processor()
cross_validation = handler.build_dataclass(CrossValidation, "selection")
```

## Development

[docs/draw_decision_chart.py](docs/draw_decision_chart.py) redraws the flowchart above, and [docs/evaluate_methods.py](docs/evaluate_methods.py) rewrites the evaluation behind it. They declare their own dependencies, including [MatplotlibUtilities](https://github.com/ry-yoshida-dev/MatplotlibUtilities), so the package does not depend on them:

```bash
uv run docs/draw_decision_chart.py
uv run docs/evaluate_methods.py
```
