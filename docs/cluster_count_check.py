"""
How well each mixture finds the number of clusters when it is not given.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array
from cluster_situation import ClusterSituation
from sklearn.metrics import adjusted_rand_score

from density_estimation import BayesianGMMParameters, GMMParameters, MixtureProcessor


@dataclass(frozen=True)
class ClusterCountResult:
    """
    The cluster counts one approach found on every sample set, and its label agreement.

    Attributes
    ----------
    counts : list[int]
        The number of clusters found, one per sample set.
    adjusted_rand_index : float
        The adjusted Rand index against the true labels, averaged over the
        sample sets: 1 is perfect, 0 is chance.
    """

    counts: list[int]
    adjusted_rand_index: float


@dataclass(frozen=True)
class ClusterCountCheck:
    """
    Compares two ways to find an unknown number of clusters, with package defaults.

    - Gaussian mixture with BIC: fits 1 to max_num_components components and
      keeps the fit with the lowest BIC.
    - Bayesian Gaussian mixture: fits up to max_num_components components and
      counts those whose weight reaches weight_threshold.

    Attributes
    ----------
    max_num_components : int
        The largest count either approach can find.
    weight_threshold : float
        The weight from which a Bayesian mixture component counts as a cluster.
    """

    max_num_components: int = 10
    weight_threshold: float = 0.05

    def __post_init__(self) -> None:
        if self.max_num_components < 2:
            raise ValueError("max_num_components must be at least 2")
        if not 0.0 < self.weight_threshold < 1.0:
            raise ValueError("weight_threshold must be between 0 and 1")

    def evaluate(
        self, situation: ClusterSituation, num_samples: int, num_seeds: int
    ) -> tuple[ClusterCountResult, ClusterCountResult]:
        """
        Run both approaches on independent sample sets.

        Parameters
        ----------
        situation : ClusterSituation
            The clusters to draw from.
        num_samples : int
            The number of samples per set.
        num_seeds : int
            The number of sample sets.

        Returns
        -------
        tuple[ClusterCountResult, ClusterCountResult]
            The Gaussian mixture with BIC, then the Bayesian Gaussian mixture.
        """
        if num_seeds <= 0:
            raise ValueError("num_seeds must be greater than 0")
        information_counts: list[int] = []
        information_indices: list[float] = []
        bayesian_counts: list[int] = []
        bayesian_indices: list[float] = []
        for seed in range(num_seeds):
            samples, labels = situation.draw_samples(
                np.random.default_rng(seed), num_samples
            )
            processor = self._fit_by_information_criterion(samples)
            information_counts.append(processor.components.num_components)
            information_indices.append(self._get_agreement(processor, samples, labels))
            processor = BayesianGMMParameters(
                num_components=self.max_num_components
            ).build_processor()
            processor.fit(samples)
            bayesian_counts.append(
                len(
                    processor.components.get_effective_component_indices(
                        self.weight_threshold
                    )
                )
            )
            bayesian_indices.append(self._get_agreement(processor, samples, labels))
        return (
            ClusterCountResult(information_counts, float(np.mean(information_indices))),
            ClusterCountResult(bayesian_counts, float(np.mean(bayesian_indices))),
        )

    def _fit_by_information_criterion(self, samples: Float64Array) -> MixtureProcessor:
        best: tuple[float, MixtureProcessor] | None = None
        for num_components in range(1, self.max_num_components + 1):
            processor = GMMParameters(num_components=num_components).build_processor()
            processor.fit(samples)
            bic = processor.get_information_criteria(samples).bic
            if best is None or bic < best[0]:
                best = (bic, processor)
        assert best is not None
        return best[1]

    @staticmethod
    def _get_agreement(
        processor: MixtureProcessor, samples: Float64Array, labels: Int64Array
    ) -> float:
        predicted = processor.predict_component_probabilities(samples).argmax(axis=1)
        return float(adjusted_rand_score(labels, predicted))
