"""
The share of truly rarest samples each approach flags.
"""

from __future__ import annotations

from dataclasses import dataclass

from density_estimation import DensityEstimationMethod


@dataclass(frozen=True)
class AnomalyResult:
    """
    The share of truly rarest samples each approach flags, averaged over the sample sets.

    Attributes
    ----------
    tuned : dict[DensityEstimationMethod, float]
        Each normalized method at the candidate cross-validation ranks highest within it.
    knn : float
        k-NN at its default number of neighbors.
    picked : float
        The candidate cross-validation ranks first overall.
    """

    tuned: dict[DensityEstimationMethod, float]
    knn: float
    picked: float
