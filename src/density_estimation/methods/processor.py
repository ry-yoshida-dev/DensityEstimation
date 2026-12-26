from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array, NumericArray
from sklearn.exceptions import NotFittedError

from ..grid_axes import GridAxes
from ..method import DensityEstimationMethod
from ..results import DensityGrid, DensityScores
from ..validation import as_sample_matrix


@dataclass
class DensityProcessor(ABC):
    """
    Unified interface over a fitted-on-demand density estimator.

    Subclasses provide the raw fitting and log-density computation; this base
    class validates inputs, tracks the fitted feature count, and wraps outputs
    in result types.
    """

    _num_features: int | None = field(default=None, init=False, repr=False)

    def fit(self, samples: NumericArray) -> None:
        """
        Fit the density estimator.

        Parameters
        ----------
        samples : NumericArray
            The training samples with shape (n_samples, n_features).

        Raises
        ------
        ValueError
            If samples is not a non-empty finite 2-D array, or violates a
            method-specific requirement such as a minimum sample count.
        """
        matrix = as_sample_matrix(samples)
        self._fit(matrix)
        self._num_features = self._get_num_columns(matrix)

    def fit_score_samples(self, samples: NumericArray) -> DensityScores:
        """
        Fit the density estimator and score its training samples.

        Parameters
        ----------
        samples : NumericArray
            The training samples with shape (n_samples, n_features).

        Returns
        -------
        DensityScores
            The log densities of the training samples. Methods that support it
            exclude each sample's own contribution (see the method's
            documentation).

        Raises
        ------
        ValueError
            If samples is not a non-empty finite 2-D array, or violates a
            method-specific requirement such as a minimum sample count.
        """
        matrix = as_sample_matrix(samples)
        log_densities = self._fit_score_samples(matrix)
        self._num_features = self._get_num_columns(matrix)
        return DensityScores(log_densities)

    def score_samples(self, samples: NumericArray) -> DensityScores:
        """
        Evaluate the fitted log density at the given samples.

        Parameters
        ----------
        samples : NumericArray
            The samples with shape (n_samples, n_features).

        Returns
        -------
        DensityScores
            The log densities of the samples.

        Raises
        ------
        NotFittedError
            If the processor has not been fitted yet.
        ValueError
            If samples is not a non-empty finite 2-D array with the fitted number of
            features.
        """
        return DensityScores(
            self._score_samples(self._as_fitted_sample_matrix(samples))
        )

    def evaluate_grid(self, axes: GridAxes) -> DensityGrid:
        """
        Evaluate the fitted log density at every point of a grid.

        Parameters
        ----------
        axes : GridAxes
            The grid coordinates, one axis per feature.

        Returns
        -------
        DensityGrid
            The log densities on the grid.

        Raises
        ------
        NotFittedError
            If the processor has not been fitted yet.
        ValueError
            If the grid dimension differs from the fitted number of features.
        """
        if axes.num_dimensions != self.num_features:
            raise ValueError(
                f"axes must have {self.num_features} dimensions as in fit, got {axes.num_dimensions}"
            )
        return DensityGrid(axes, self.score_samples(axes.points).log_densities)

    @property
    @abstractmethod
    def method(self) -> DensityEstimationMethod:
        """
        Get the density estimation method this processor implements.

        Returns
        -------
        DensityEstimationMethod
            The method.
        """

    @property
    def is_fitted(self) -> bool:
        """
        Check whether the processor has been fitted.

        Returns
        -------
        bool
            True after a successful fit or fit_score_samples call.
        """
        return self._num_features is not None

    @property
    def num_features(self) -> int:
        """
        Get the number of features seen during fit.

        Returns
        -------
        int
            The number of features.

        Raises
        ------
        NotFittedError
            If the processor has not been fitted yet.
        """
        if self._num_features is None:
            raise NotFittedError(
                "Processor is not fitted yet. Call fit() or fit_score_samples() first."
            )
        return self._num_features

    def _as_fitted_sample_matrix(self, samples: NumericArray) -> Float64Array:
        num_features = self.num_features
        matrix = as_sample_matrix(samples)
        if self._get_num_columns(matrix) != num_features:
            raise ValueError(
                f"samples must have {num_features} features as in fit, got {self._get_num_columns(matrix)}"
            )
        return matrix

    @staticmethod
    def _get_num_columns(samples: Float64Array) -> int:
        return np.size(samples, 1)

    @abstractmethod
    def _fit(self, samples: Float64Array) -> None: ...

    @abstractmethod
    def _score_samples(self, samples: Float64Array) -> Float64Array: ...

    def _fit_score_samples(self, samples: Float64Array) -> Float64Array:
        self._fit(samples)
        return self._score_samples(samples)
