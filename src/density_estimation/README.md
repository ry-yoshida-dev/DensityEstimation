# density_estimation

## Overview

Unified density estimation interface: parameter dataclasses build processors that fit a density, score samples, evaluate grids, and, for generative methods, draw samples.

## Components

| Component | Description |
|-----------|-------------|
| [method.py](./method.py) | `DensityEstimationMethod` enum of available methods. |
| [method_config.py](./method_config.py) | `DensityEstimationMethodConfig`, a method and its parameters as written in a config section. |
| [validation.py](./validation.py) | Validation of sample matrices. |
| [grid_axes.py](./grid_axes.py) | `GridAxes`, the coordinates of an evaluation grid. |
| [results/](./results/README.md) | Result types shared by every method. |
| [methods/](./methods/README.md) | Parameter and processor base classes and their per-method implementations. |
| [selection/](./selection/README.md) | Choosing a method and its parameters by cross-validation. |
| [config/](./config/README.md) | YAML presets of every method and of cross-validation, mirroring `methods/` and `selection/`. |
