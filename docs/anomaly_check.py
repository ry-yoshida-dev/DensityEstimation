"""
How well each method finds the rarest samples, judged by the true density.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from situation import Situation

from density_estimation import (
    CrossValidation,
    DensityEstimationMethod,
    DensityParameters,
    KNNParameters,
)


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


@dataclass(frozen=True)
class AnomalyCheck:
    """
    Compares the methods at flagging the rarest samples, as anomaly detection does.

    On each sample set, the truly rarest samples are the share with the
    lowest true density. Each approach scores the same samples it was fitted
    to, flags the same share with its lowest scores, and is credited with the
    fraction of the truly rarest it flags: 1 finds them all, and flagging at
    random finds about the share itself.

    Attributes
    ----------
    contamination : float
        The share of samples flagged, from 0 to 1.
    cross_validation : CrossValidation
        The cross-validation that tunes the normalized methods.
    knn : KNNParameters
        The k-NN setting, which cross-validation cannot tune.
    """

    contamination: float = 0.05
    cross_validation: CrossValidation = CrossValidation()
    knn: KNNParameters = KNNParameters()

    def __post_init__(self) -> None:
        if not 0.0 < self.contamination < 1.0:
            raise ValueError("contamination must be between 0 and 1")

    def evaluate(
        self,
        situation: Situation,
        num_samples: int,
        num_seeds: int,
        methods: tuple[DensityEstimationMethod, ...],
    ) -> AnomalyResult:
        """
        Average each approach's share of the truly rarest samples over the sample sets.

        Parameters
        ----------
        situation : Situation
            The distribution to draw from.
        num_samples : int
            The number of samples per set.
        num_seeds : int
            The number of sample sets, drawn with seeds 0 to num_seeds - 1.
        methods : tuple[DensityEstimationMethod, ...]
            The normalized methods to tune by cross-validation.

        Returns
        -------
        AnomalyResult
            The averaged shares.
        """
        tuned = dict.fromkeys(methods, 0.0)
        knn = 0.0
        picked = 0.0
        for seed in range(num_seeds):
            samples = situation.draw_samples(np.random.default_rng(seed), num_samples)
            count = max(1, math.floor(self.contamination * num_samples + 0.5))
            rarest = set(np.argsort(situation.density(samples))[:count].tolist())
            result = self.cross_validation.compare(samples)
            best_per_method = result.get_best_per_method()
            for method in methods:
                tuned[method] += self._get_share(
                    samples, best_per_method[method].parameters, rarest, count
                )
            knn += self._get_share(samples, self.knn, rarest, count)
            picked += self._get_share(samples, result.best.parameters, rarest, count)
        return AnomalyResult(
            {method: value / num_seeds for method, value in tuned.items()},
            knn / num_seeds,
            picked / num_seeds,
        )

    @staticmethod
    def _get_share(
        samples: Float64Array,
        parameters: DensityParameters,
        rarest: set[int],
        count: int,
    ) -> float:
        scores = parameters.build_processor().fit_score_samples(samples)
        return len(rarest.intersection(scores.get_lowest_indices(count))) / count
