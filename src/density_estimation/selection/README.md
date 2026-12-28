# selection

## Overview

Chooses a method and its parameters for given samples by cross-validated held-out log-likelihood.

## Components

| Component | Description |
|-----------|-------------|
| [cross_validator.py](./cross_validator.py) | `CrossValidator`, which scores candidate parameters on held-out folds. |
| [candidate_builder.py](./candidate_builder.py) | `CandidateBuilder`, the default candidates of each normalized method. |
| [candidate_score.py](./candidate_score.py) | `CandidateScore`, one candidate's held-out log density per sample. |
| [result.py](./result.py) | `CrossValidationResult`, the ranking, the best candidate per method, and the candidates tied with the best. |

## Examples

```python
from density_estimation import CrossValidator

result = CrossValidator().compare(X)
print(result)
processor = result.best.parameters.build_processor()
processor.fit(X)
```
