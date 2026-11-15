# Evaluation

## Overview

How close `CrossValidation().compare(X)` gets to the true density. For each situation and sample size, 5 sample sets are drawn, and each estimate is scored by its L1 error against the true density, integrated over a window around the data: 0 is exact, 2 is disjoint. The numbers are averages over the sample sets. [evaluate_methods.py](evaluate_methods.py) writes this file.

- Method columns: the error of the method's candidate ranked highest by cross-validation, then, in parentheses, the lowest error over its candidates, which needs the true density. Bold marks the lowest tuned error of the row.
- CV pick: the error of the candidate cross-validation ranks first overall, then on how many sample sets its method is the one with the lowest tuned error.

k-NN is left out: it is not normalized, so cross-validation cannot score it and its L1 error mostly measures the excess mass of its tails.

## Situations that separate the methods

The three clusters are ten times longer than wide. The heavy-tailed one is a Student's t with 3 degrees of freedom and the skewed one has a gamma distribution with shape 2 along its long axis, so the mixtures do not win only because the data are Gaussian.

| Situation | n | KDE | Gaussian mixture | Bayesian mixture | CV pick |
|---|---:|---:|---:|---:|---:|
| Unequal modes (1-D) | 100 | 0.274 (0.253) | **0.202** (0.201) | 0.560 (0.560) | 0.219 (3/5) |
| Unequal modes (1-D) | 400 | 0.185 (0.172) | **0.113** (0.113) | 0.322 (0.322) | 0.113 (5/5) |
| Unequal modes (1-D) | 2000 | 0.094 (0.091) | **0.052** (0.042) | 0.107 (0.107) | 0.052 (5/5) |
| Elongated cluster (2-D) | 100 | 0.497 (0.448) | **0.130** (0.130) | 0.149 (0.149) | 0.130 (3/5) |
| Elongated cluster (2-D) | 400 | 0.337 (0.299) | **0.073** (0.072) | 0.118 (0.118) | 0.073 (5/5) |
| Elongated cluster (2-D) | 2000 | 0.217 (0.184) | **0.025** (0.025) | 0.064 (0.064) | 0.025 (5/5) |
| Heavy-tailed cluster (2-D) | 100 | 0.743 (0.452) | 0.247 (0.210) | **0.219** (0.219) | 0.219 (3/5) |
| Heavy-tailed cluster (2-D) | 400 | 0.928 (0.318) | 0.146 (0.126) | **0.135** (0.135) | 0.146 (2/5) |
| Heavy-tailed cluster (2-D) | 2000 | 0.922 (0.212) | 0.107 (0.084) | **0.062** (0.062) | 0.099 (1/5) |
| Skewed cluster (2-D) | 100 | 0.671 (0.450) | 0.352 (0.304) | **0.330** (0.330) | 0.360 (1/5) |
| Skewed cluster (2-D) | 400 | 0.446 (0.284) | 0.194 (0.172) | **0.186** (0.186) | 0.194 (2/5) |
| Skewed cluster (2-D) | 2000 | 0.232 (0.161) | 0.119 (0.108) | **0.091** (0.091) | 0.119 (0/5) |
| Flat square (2-D) | 100 | **0.431** (0.425) | 0.592 (0.549) | 0.492 (0.492) | 0.431 (5/5) |
| Flat square (2-D) | 400 | **0.314** (0.312) | 0.427 (0.406) | 0.417 (0.417) | 0.314 (5/5) |
| Flat square (2-D) | 2000 | **0.241** (0.225) | 0.329 (0.327) | 0.307 (0.307) | 0.241 (5/5) |

## Situations that do not

In these situations the methods end up close at their best candidates, or the ranking changes with the sample size, so the choice of method matters little. A round skewed cluster is the round counterpart of the skewed one: without the elongation, which a single KDE bandwidth cannot follow, KDE comes close to the mixtures. Heavy tails are the exception for cross-validation itself: a held-out sample far out in a tail costs a lot of log-likelihood, so cross-validation favors wide KDE bandwidths that cover the tails and blur the center, and its pick has up to twice the lowest error at 100 samples.

| Situation | n | KDE | Gaussian mixture | Bayesian mixture | CV pick |
|---|---:|---:|---:|---:|---:|
| Skewed round cluster (2-D) | 100 | 0.368 (0.343) | 0.377 (0.363) | **0.332** (0.332) | 0.354 (1/5) |
| Skewed round cluster (2-D) | 400 | 0.233 (0.204) | 0.225 (0.193) | **0.192** (0.192) | 0.225 (1/5) |
| Skewed round cluster (2-D) | 2000 | 0.139 (0.132) | 0.152 (0.142) | **0.115** (0.115) | 0.152 (0/5) |
| Ring (2-D) | 100 | **0.440** (0.425) | 0.481 (0.467) | 0.664 (0.664) | 0.440 (5/5) |
| Ring (2-D) | 400 | 0.289 (0.283) | **0.282** (0.258) | 0.389 (0.389) | 0.280 (3/5) |
| Ring (2-D) | 2000 | 0.176 (0.176) | **0.133** (0.131) | 0.174 (0.174) | 0.133 (5/5) |
| Boundary at zero (1-D) | 100 | 0.385 (0.268) | **0.354** (0.293) | 0.376 (0.376) | 0.371 (1/5) |
| Boundary at zero (1-D) | 400 | 0.257 (0.188) | **0.229** (0.205) | 0.244 (0.244) | 0.229 (1/5) |
| Boundary at zero (1-D) | 2000 | **0.140** (0.110) | 0.159 (0.152) | 0.148 (0.148) | 0.159 (0/5) |
| Heavy tails (1-D) | 100 | 0.463 (0.166) | 0.201 (0.145) | **0.179** (0.179) | 0.325 (0/5) |
| Heavy tails (1-D) | 400 | 0.404 (0.128) | 0.128 (0.102) | **0.119** (0.119) | 0.139 (0/5) |
| Heavy tails (1-D) | 2000 | 0.315 (0.078) | 0.084 (0.069) | **0.063** (0.063) | 0.071 (3/5) |

## Heavy-tail check

The README's far-sample rule flags samples when at least 1% of them lie more than 5 robust standard deviations (1.4826 times the median absolute deviation) from the median in some feature. Flagged: on how many sample sets the check fires. CV pick: the error of the candidate ranked first among all defaults. Mixtures only: the error of the mixture ranked first, which the README recommends for flagged samples.

| Situation | n | Flagged | CV pick | Mixtures only |
|---|---:|---:|---:|---:|
| Heavy tails (1-D) | 100 | 5/5 | 0.325 | 0.182 |
| Heavy tails (1-D) | 400 | 5/5 | 0.139 | 0.139 |
| Heavy tails (1-D) | 2000 | 5/5 | 0.071 | 0.071 |
| Moderate tails (1-D) | 100 | 4/5 | 0.242 | 0.153 |
| Moderate tails (1-D) | 400 | 5/5 | 0.099 | 0.099 |
| Moderate tails (1-D) | 2000 | 5/5 | 0.076 | 0.076 |
| Log-normal (1-D) | 100 | 5/5 | 0.298 | 0.315 |
| Log-normal (1-D) | 400 | 5/5 | 0.237 | 0.237 |
| Log-normal (1-D) | 2000 | 5/5 | 0.148 | 0.148 |
| Boundary at zero (1-D) | 100 | 4/5 | 0.371 | 0.371 |
| Boundary at zero (1-D) | 400 | 3/5 | 0.229 | 0.229 |
| Boundary at zero (1-D) | 2000 | 5/5 | 0.159 | 0.159 |
| Unequal modes (1-D) | 100 | 0/5 | 0.219 | 0.202 |
| Unequal modes (1-D) | 400 | 0/5 | 0.113 | 0.113 |
| Unequal modes (1-D) | 2000 | 0/5 | 0.052 | 0.052 |
| Elongated cluster (2-D) | 100 | 0/5 | 0.130 | 0.130 |
| Elongated cluster (2-D) | 400 | 0/5 | 0.073 | 0.073 |
| Elongated cluster (2-D) | 2000 | 0/5 | 0.025 | 0.025 |
| Heavy-tailed cluster (2-D) | 100 | 3/5 | 0.219 | 0.219 |
| Heavy-tailed cluster (2-D) | 400 | 4/5 | 0.146 | 0.146 |
| Heavy-tailed cluster (2-D) | 2000 | 4/5 | 0.099 | 0.099 |
| Skewed cluster (2-D) | 100 | 2/5 | 0.360 | 0.352 |
| Skewed cluster (2-D) | 400 | 0/5 | 0.194 | 0.194 |
| Skewed cluster (2-D) | 2000 | 0/5 | 0.119 | 0.119 |
| Flat square (2-D) | 100 | 0/5 | 0.431 | 0.592 |
| Flat square (2-D) | 400 | 0/5 | 0.314 | 0.427 |
| Flat square (2-D) | 2000 | 0/5 | 0.241 | 0.329 |
| Ring (2-D) | 100 | 0/5 | 0.440 | 0.481 |
| Ring (2-D) | 400 | 0/5 | 0.280 | 0.282 |
| Ring (2-D) | 2000 | 0/5 | 0.133 | 0.133 |

## Anomaly detection

Which method flags the rarest samples. On each sample set, the truly rarest are the 5% of samples with the lowest true density. Each approach scores the samples it was fitted to and flags the same share with its lowest scores; the cells give the fraction of the truly rarest it flags, 1 for all of them and about 0.05 for random flags, averaged over the sample sets. The normalized methods are at the candidate cross-validation ranks highest within each, k-NN is at its default k = 10, and its scores leave each sample out of its own neighbors. Bold marks the highest fraction of the row. The flat square is left out: all its samples share one true density, so none is rarer.

| Situation | n | KDE | Gaussian mixture | Bayesian mixture | k-NN | CV pick |
|---|---:|---:|---:|---:|---:|---:|
| Unequal modes (1-D) | 100 | 0.64 | **0.76** | 0.48 | 0.36 | 0.76 |
| Unequal modes (1-D) | 400 | 0.77 | **0.85** | 0.47 | 0.79 | 0.85 |
| Unequal modes (1-D) | 2000 | 0.85 | **0.92** | 0.82 | 0.80 | 0.92 |
| Elongated cluster (2-D) | 100 | 0.52 | **0.80** | **0.80** | 0.48 | 0.80 |
| Elongated cluster (2-D) | 400 | 0.66 | **0.95** | 0.90 | 0.58 | 0.95 |
| Elongated cluster (2-D) | 2000 | 0.80 | **0.98** | 0.94 | 0.81 | 0.98 |
| Heavy-tailed cluster (2-D) | 100 | 0.64 | **0.72** | **0.72** | 0.68 | 0.68 |
| Heavy-tailed cluster (2-D) | 400 | 0.73 | **0.87** | **0.87** | 0.71 | 0.87 |
| Heavy-tailed cluster (2-D) | 2000 | 0.75 | 0.93 | **0.95** | 0.88 | 0.94 |
| Skewed cluster (2-D) | 100 | 0.52 | 0.76 | **0.84** | 0.48 | 0.72 |
| Skewed cluster (2-D) | 400 | 0.63 | **0.81** | 0.80 | 0.60 | 0.81 |
| Skewed cluster (2-D) | 2000 | 0.80 | 0.92 | **0.95** | 0.82 | 0.92 |
| Skewed round cluster (2-D) | 100 | **0.84** | 0.76 | 0.76 | 0.76 | 0.80 |
| Skewed round cluster (2-D) | 400 | 0.85 | **0.89** | 0.81 | 0.86 | 0.89 |
| Skewed round cluster (2-D) | 2000 | 0.92 | 0.89 | **0.93** | 0.88 | 0.89 |
| Ring (2-D) | 100 | **0.56** | 0.52 | 0.36 | 0.36 | 0.56 |
| Ring (2-D) | 400 | 0.74 | 0.73 | 0.72 | **0.76** | 0.73 |
| Ring (2-D) | 2000 | 0.81 | **0.88** | 0.87 | 0.80 | 0.88 |
| Boundary at zero (1-D) | 100 | **1.00** | 0.96 | **1.00** | 0.96 | 1.00 |
| Boundary at zero (1-D) | 400 | 0.80 | 0.82 | **1.00** | 0.80 | 0.82 |
| Boundary at zero (1-D) | 2000 | 0.99 | 0.97 | **1.00** | 0.90 | 0.97 |
| Heavy tails (1-D) | 100 | 0.84 | 0.84 | 0.84 | **0.92** | 0.84 |
| Heavy tails (1-D) | 400 | **0.94** | 0.91 | 0.93 | 0.89 | 0.91 |
| Heavy tails (1-D) | 2000 | **0.99** | 0.96 | 0.98 | 0.93 | 0.98 |

## Number of clusters

Clustering with an unknown number of clusters, on Gaussian clusters whose long axis has five times the variance of the short one. GMM + BIC fits 1 to 10 components and keeps the lowest BIC. Bayesian GMM fits up to 10 components with its default prior and counts those with at least 5% weight. Counts: the number found on each sample set. ARI: the adjusted Rand index of the labels, 1 for perfect and 0 for chance, averaged over the sample sets.

| Clusters | n | GMM + BIC counts | GMM + BIC ARI | Bayesian GMM counts | Bayesian GMM ARI |
|---|---:|---|---:|---|---:|
| Two separated clusters | 100 | 2, 2, 2, 2, 2 | 0.94 | 2, 2, 2, 2, 2 | 0.94 |
| Two separated clusters | 400 | 2, 2, 2, 2, 2 | 0.97 | 2, 2, 2, 3, 2 | 0.91 |
| Two separated clusters | 2000 | 2, 2, 2, 2, 2 | 0.97 | 5, 4, 6, 6, 5 | 0.54 |
| Three overlapping clusters | 100 | 3, 3, 3, 3, 3 | 0.84 | 3, 3, 3, 3, 3 | 0.83 |
| Three overlapping clusters | 400 | 3, 3, 3, 3, 3 | 0.87 | 3, 3, 4, 4, 3 | 0.84 |
| Three overlapping clusters | 2000 | 3, 3, 3, 3, 3 | 0.89 | 6, 5, 6, 5, 5 | 0.71 |
| Four separated clusters | 100 | 4, 4, 5, 4, 4 | 0.92 | 4, 4, 4, 4, 4 | 0.95 |
| Four separated clusters | 400 | 4, 4, 4, 4, 4 | 0.98 | 4, 4, 4, 4, 4 | 0.98 |
| Four separated clusters | 2000 | 4, 4, 4, 4, 4 | 0.98 | 6, 4, 6, 5, 4 | 0.97 |
