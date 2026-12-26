from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array, NumericArray

from ..methods import (
    BayesianGMMParameters,
    DensityParameters,
    GMMParameters,
    KDEBandwidthRule,
    KDEParameters,
)
from ..validation import as_sample_matrix
from .candidate_score import CandidateScore
from .result import CrossValidationResult


@dataclass(frozen=True)
class CrossValidation:
    """
    Compares methods and their settings by k-fold held-out log-likelihood.

    Each candidate is fitted on all folds but one and scored on the held-out
    fold, so a candidate that only memorizes its training samples scores
    poorly. The score needs no true density, so it works on your own data,
    and one criterion covers both the choice of method and of its parameter.
    Only normalized methods can be compared: k-NN is not.

    Attributes
    ----------
    num_folds : int
        The number of folds, at least 2.
    seed : int
        The seed that shuffles the samples into folds.
    """

    num_folds: int = 5
    seed: int = 0

    def __post_init__(self) -> None:
        if self.num_folds < 2:
            raise ValueError(f"num_folds must be at least 2, got {self.num_folds}")

    def compare(
        self,
        samples: NumericArray,
        candidates: Sequence[DensityParameters] | None = None,
    ) -> CrossValidationResult:
        """
        Score every candidate and rank them.

        Parameters
        ----------
        samples : NumericArray
            The samples with shape (n_samples, n_features).
        candidates : Sequence[DensityParameters] | None
            The parameters to compare. None uses get_default_candidates(samples).

        Returns
        -------
        CrossValidationResult
            The candidates, best first.

        Raises
        ------
        ValueError
            If samples is not a finite 2-D array with at least two samples per
            fold, if candidates is empty, or if a candidate is not normalized.
        """
        matrix = as_sample_matrix(samples)
        num_samples = len(matrix)
        if num_samples < 2 * self.num_folds:
            raise ValueError(
                f"samples must have at least {2 * self.num_folds} samples for {self.num_folds} folds, got {num_samples}"
            )
        resolved = (
            self.get_default_candidates(matrix) if candidates is None else candidates
        )
        if not resolved:
            raise ValueError("candidates must not be empty")
        for parameters in resolved:
            if not parameters.is_normalized:
                raise ValueError(
                    f"{parameters.label} is not normalized, so held-out log-likelihood cannot compare it"
                )
        folds = self._get_folds(num_samples)
        scores = [self._score(matrix, folds, parameters) for parameters in resolved]
        scores.sort(key=lambda score: score.mean_log_likelihood, reverse=True)
        return CrossValidationResult(tuple(scores), num_samples)

    def get_default_candidates(self, samples: NumericArray) -> list[DensityParameters]:
        """
        Build candidates that cover the usual range of each normalized method.

        - KDE: 11 bandwidths from 1/16 to 2 times Scott's rule, log-spaced.
          Scott's rule oversmooths data with several modes, so most of the
          range lies below it.
        - Gaussian mixture: 1 to 10 components with full covariances, fewer
          when the training folds are small.
        - Bayesian Gaussian mixture: up to 10 components, which switches off
          the ones it does not need.

        Parameters
        ----------
        samples : NumericArray
            The samples with shape (n_samples, n_features).

        Returns
        -------
        list[DensityParameters]
            The candidates.

        Raises
        ------
        ValueError
            If samples is not a finite 2-D array with at least two samples per
            fold, or every feature is constant.
        """
        matrix = as_sample_matrix(samples)
        if len(matrix) < 2 * self.num_folds:
            raise ValueError(
                f"samples must have at least {2 * self.num_folds} samples for {self.num_folds} folds, got {len(matrix)}"
            )
        scott = KDEBandwidthRule.SCOTT.get_bandwidth(matrix)
        # The smallest training set must have more samples than components.
        num_training = len(matrix) - math.ceil(len(matrix) / self.num_folds)
        max_num_components = min(10, num_training - 1)
        candidates: list[DensityParameters] = [
            KDEParameters(bandwidth=scott * float(factor))
            for factor in np.geomspace(1.0 / 16.0, 2.0, 11)
        ]
        candidates.extend(
            GMMParameters(num_components=num_components)
            for num_components in range(1, max_num_components + 1)
        )
        candidates.append(BayesianGMMParameters(num_components=max_num_components))
        return candidates

    def _get_folds(self, num_samples: int) -> list[Int64Array]:
        order = np.random.default_rng(self.seed).permutation(num_samples)
        return [fold.astype(np.int64) for fold in np.array_split(order, self.num_folds)]

    @staticmethod
    def _score(
        samples: Float64Array, folds: list[Int64Array], parameters: DensityParameters
    ) -> CandidateScore:
        held_out_log_densities = np.empty(len(samples))
        method = parameters.build_processor().method
        for fold in folds:
            processor = parameters.build_processor()
            processor.fit(np.delete(samples, fold, axis=0))
            held_out_log_densities[fold] = processor.score_samples(
                samples[fold]
            ).log_densities
        return CandidateScore(parameters, method, held_out_log_densities)
