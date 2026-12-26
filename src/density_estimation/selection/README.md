# selection

## Overview

Chooses a method and its parameters for given samples by cross-validated held-out log-likelihood.

## Components

| Component | Description |
|-----------|-------------|
| [cross_validation.py](./cross_validation.py) | `CrossValidation`, which scores candidate parameters on held-out folds. |
| [candidate_grid.py](./candidate_grid.py) | `CandidateGrid`, the default candidates of each normalized method. |
| [candidate_score.py](./candidate_score.py) | `CandidateScore`, one candidate's held-out log density per sample. |
| [result.py](./result.py) | `CrossValidationResult`, the ranking, the best candidate per method, and the candidates tied with the best. |

## Examples

```python
from density_estimation import CrossValidation

result = CrossValidation().compare(X)
print(result)
processor = result.best.parameters.build_processor()
processor.fit(X)
```
