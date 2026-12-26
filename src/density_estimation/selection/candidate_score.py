from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike

from ..method import DensityEstimationMethod
from ..methods import DensityParameters


@dataclass(frozen=True, eq=False)
class CandidateScore:
    """
    The held-out log densities of one candidate under cross-validation.

    Every sample is held out exactly once, so each candidate has one held-out
    log density per sample, and two candidates can be compared sample by
    sample.

    Attributes
    ----------
    parameters : DensityParameters
        The candidate's parameters.
    held_out_log_densities : Float64Array
        The log density of each sample, in the order of the samples, from
        the fit on the folds that exclude it. Read-only.
    """

    parameters: DensityParameters
    held_out_log_densities: Float64Array = field(repr=False)

    def __init__(
        self,
        parameters: DensityParameters,
        held_out_log_densities: ArrayLike,
    ) -> None:
        owned = np.array(held_out_log_densities, dtype=np.float64).ravel()
        if owned.size < 2:
            raise ValueError("held_out_log_densities must have at least 2 values")
        if np.any(np.isnan(owned)):
            raise ValueError("held_out_log_densities must not contain NaN")
        owned.setflags(write=False)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "held_out_log_densities", owned)

    @property
    def method(self) -> DensityEstimationMethod:
        """
        Get the method of the candidate's parameters.

        Returns
        -------
        DensityEstimationMethod
            The method the parameters build.
        """
        return self.parameters.method

    @property
    def mean_log_likelihood(self) -> float:
        """
        Get the held-out log-likelihood per sample.

        Returns
        -------
        float
            The mean held-out log density; higher is better. It is ``-inf``
            when a sample falls where the estimate is zero, as outside a
            compact kernel.
        """
        return float(np.mean(self.held_out_log_densities))

    def get_gap_standard_error(self, other: CandidateScore) -> float:
        """
        Get the standard error of the difference in mean log-likelihood from another candidate.

        The difference is taken sample by sample, so the variation that both
        candidates share, such as hard samples, cancels out.

        Parameters
        ----------
        other : CandidateScore
            A candidate scored on the same samples and folds.

        Returns
        -------
        float
            The standard error, or ``nan`` when either candidate has an
            infinite log density.

        Raises
        ------
        ValueError
            If the candidates were scored on different numbers of samples.
        """
        if other.held_out_log_densities.size != self.held_out_log_densities.size:
            raise ValueError("other must be scored on the same samples")
        differences = self.held_out_log_densities - other.held_out_log_densities
        if not np.all(np.isfinite(differences)):
            return math.nan
        return float(np.std(differences, ddof=1) / math.sqrt(differences.size))
