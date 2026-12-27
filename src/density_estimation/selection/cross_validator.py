from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array, Int64Array, NumericArray

from ..methods import DensityParameters
from ..validation import as_sample_matrix
from .candidate_builder import CandidateBuilder
from .candidate_score import CandidateScore
from .result import CrossValidationResult


@dataclass(frozen=True)
class CrossValidator:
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
    random_state : int
        The seed that shuffles the samples into folds.
    candidate_grid : CandidateBuilder
        The candidates compared when none are given.
    """

    num_folds: int = 5
    random_state: int = 0
    candidate_grid: CandidateBuilder = field(default_factory=CandidateBuilder)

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
        Build the candidates of ``candidate_grid`` for the given samples.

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
        num_training_samples = len(matrix) - math.ceil(len(matrix) / self.num_folds)
        return self.candidate_grid.build_candidates(matrix, num_training_samples)

    def _get_folds(self, num_samples: int) -> list[Int64Array]:
        order = np.random.default_rng(self.random_state).permutation(num_samples)
        return [fold.astype(np.int64) for fold in np.array_split(order, self.num_folds)]

    @staticmethod
    def _score(
        samples: Float64Array, folds: list[Int64Array], parameters: DensityParameters
    ) -> CandidateScore:
        held_out_log_densities = np.empty(len(samples))
        for fold in folds:
            processor = parameters.build_processor()
            processor.fit(np.delete(samples, fold, axis=0))
            held_out_log_densities[fold] = processor.score_samples(
                samples[fold]
            ).log_densities
        return CandidateScore(parameters, held_out_log_densities)
