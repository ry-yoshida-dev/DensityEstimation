"""
The averaged L1 errors of one situation and sample size.
"""

from __future__ import annotations

from dataclasses import dataclass

from density_estimation import DensityEstimationMethod


@dataclass(frozen=True)
class SituationErrors:
    """
    L1 errors of one situation and sample size, averaged over the seeds.

    Attributes
    ----------
    tuned : dict[DensityEstimationMethod, float]
        The error of each method's best candidate by cross-validation.
    best : dict[DensityEstimationMethod, float]
        The lowest error over each method's candidates, which needs the true density.
    picked : float
        The error of the candidate that cross-validation ranks first overall.
    num_correct_picks : int
        The seeds on which that candidate's method has the lowest tuned error.
    """

    tuned: dict[DensityEstimationMethod, float]
    best: dict[DensityEstimationMethod, float]
    picked: float
    num_correct_picks: int
