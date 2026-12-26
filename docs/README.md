# docs

## Overview

The flowchart in the root README and the evaluation that backs its branches, with the scripts that write them.

## Components

| Component | Description |
|-----------|-------------|
| [decision.svg](./decision.svg) | The flowchart of which density estimation method suits which task, shown in the root README. |
| [evaluation.md](./evaluation.md) | L1 errors per situation, sample size, and method, the rarest samples each method flags, and the cluster counts each mixture finds. |
| [draw_decision_chart.py](./draw_decision_chart.py) | Draws `decision.svg`. |
| [evaluate_methods.py](./evaluate_methods.py) | Writes `evaluation.md`: what cross-validation picks, checked against the true density over sample sizes and seeds. |
| [flowchart/](./flowchart/README.md) | The boxes and arrows that `draw_decision_chart.py` draws. |
| [evaluation/](./evaluation/README.md) | The situations and checks that `evaluate_methods.py` runs. |
