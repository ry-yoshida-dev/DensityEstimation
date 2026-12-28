from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from ..methods import (
    BayesianGMMParameters,
    DensityParameters,
    GMMParameters,
    KDEBandwidthRule,
    KDEParameters,
)


@dataclass(frozen=True)
class CandidateBuilder:
    """
    The default candidates that cross-validation compares, covering the usual range of each normalized method.

    - KDE: ``num_bandwidths`` bandwidths log-spaced from
      ``min_bandwidth_factor`` to ``max_bandwidth_factor`` times the
      bandwidth of ``bandwidth_rule``. Scott's rule oversmooths data with
      several modes, so by default most of the range lies below it.
    - Gaussian mixture: 1 to ``max_num_components`` components with full
      covariances, fewer when the training folds are small.
    - Bayesian Gaussian mixture: up to ``max_num_components`` components,
      which switches off the ones it does not need.

    Attributes
    ----------
    num_bandwidths : int
        The number of KDE bandwidths, at least 1.
    min_bandwidth_factor : float
        The smallest KDE bandwidth as a positive multiple of the rule's.
    max_bandwidth_factor : float
        The largest KDE bandwidth as a multiple of the rule's, at least
        ``min_bandwidth_factor``.
    bandwidth_rule : KDEBandwidthRule
        The rule whose bandwidth the KDE factors multiply.
    max_num_components : int
        The largest number of mixture components, at least 1.
    is_kde_included : bool
        Whether the KDE candidates are included.
    is_gmm_included : bool
        Whether the Gaussian mixture candidates are included.
    is_bayesian_gmm_included : bool
        Whether the Bayesian Gaussian mixture candidate is included.
    """

    num_bandwidths: int = 11
    min_bandwidth_factor: float = 0.0625
    max_bandwidth_factor: float = 2.0
    bandwidth_rule: KDEBandwidthRule = KDEBandwidthRule.SCOTT
    max_num_components: int = 10
    is_kde_included: bool = True
    is_gmm_included: bool = True
    is_bayesian_gmm_included: bool = True

    def __post_init__(self) -> None:
        if self.num_bandwidths < 1:
            raise ValueError(
                f"num_bandwidths must be at least 1, got {self.num_bandwidths}"
            )
        if not 0.0 < self.min_bandwidth_factor < math.inf:
            raise ValueError(
                f"min_bandwidth_factor must be positive and finite, got {self.min_bandwidth_factor}"
            )
        if not self.min_bandwidth_factor <= self.max_bandwidth_factor < math.inf:
            raise ValueError(
                f"max_bandwidth_factor must be finite and at least min_bandwidth_factor, got {self.max_bandwidth_factor}"
            )
        if self.max_num_components < 1:
            raise ValueError(
                f"max_num_components must be at least 1, got {self.max_num_components}"
            )
        if not (
            self.is_kde_included
            or self.is_gmm_included
            or self.is_bayesian_gmm_included
        ):
            raise ValueError("at least one method must be included")

    def build_candidates(
        self, samples: Float64Array, num_training_samples: int
    ) -> list[DensityParameters]:
        """
        Build the candidates for the given samples.

        Parameters
        ----------
        samples : Float64Array
            The validated samples with shape (n_samples, n_features).
        num_training_samples : int
            The size of the smallest training set; mixtures get fewer
            components than this, at least 2.

        Returns
        -------
        list[DensityParameters]
            The candidates: KDE, then Gaussian mixtures by component count,
            then the Bayesian Gaussian mixture.

        Raises
        ------
        ValueError
            If num_training_samples is below 2, or the KDE candidates are
            included and the bandwidth rule fails on the samples.
        """
        if num_training_samples < 2:
            raise ValueError(
                f"num_training_samples must be at least 2, got {num_training_samples}"
            )
        # The smallest training set must have more samples than components.
        max_num_components = min(self.max_num_components, num_training_samples - 1)
        candidates: list[DensityParameters] = []
        if self.is_kde_included:
            reference = self.bandwidth_rule.get_bandwidth(samples)
            factors: list[float] = np.geomspace(
                self.min_bandwidth_factor,
                self.max_bandwidth_factor,
                self.num_bandwidths,
            ).tolist()
            candidates.extend(
                KDEParameters(bandwidth=reference * factor) for factor in factors
            )
        if self.is_gmm_included:
            candidates.extend(
                GMMParameters(num_components=num_components)
                for num_components in range(1, max_num_components + 1)
            )
        if self.is_bayesian_gmm_included:
            candidates.append(BayesianGMMParameters(num_components=max_num_components))
        return candidates
