# config

## Overview

YAML presets holding every parameter at its default, one folder per code package they configure. Presets in `methods/` name the method and its parameters and build `DensityEstimationMethodConfig`; the `selection/` preset holds the fields of `CrossValidation`. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [methods/](./methods) | `kde`, `gmm`, `bayesian_gmm`, `knn`, one per [method](../methods/README.md) |
| [selection/](./selection) | `cross_validation`, for [selection/](../selection/README.md) |

## Examples

```yaml
density:
  method: GMM
  parameters:
    num_components: 3
```

```python
config = DictConfigHandler(cfg).build_dataclass(
    DensityEstimationMethodConfig, "density"
)
processor = config.build_processor()
```
