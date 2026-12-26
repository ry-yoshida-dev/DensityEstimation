"""
The distributions that the evaluation behind the README flowchart fits every method to.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from density_estimation import GridAxes

Density = Callable[[Float64Array], Float64Array]
SampleDrawer = Callable[[np.random.Generator, int], Float64Array]


_ELONGATED_ANGLE: float = math.radians(35.0)
# Turns the long axis of the elongated clusters from the x-axis by 35 degrees.
_ELONGATED_ROTATION: Float64Array = np.array(
    [
        [math.cos(_ELONGATED_ANGLE), -math.sin(_ELONGATED_ANGLE)],
        [math.sin(_ELONGATED_ANGLE), math.cos(_ELONGATED_ANGLE)],
    ]
)
# The gamma shape of the skewed clusters; smaller is more skewed.
_SKEW_SHAPE: float = 2.0


@dataclass(frozen=True)
class Situation:
    """
    A 1-D or 2-D distribution with a known density, shown on a square window.

    Attributes
    ----------
    name : str
        The column title.
    num_dimensions : int
        The number of features, 1 or 2.
    draw_samples : SampleDrawer
        Draws samples with shape (n_samples, num_dimensions).
    density : Density
        The true density of points with shape (n_points, num_dimensions).
    lower : float
        The lower bound of every axis of the window.
    upper : float
        The upper bound of every axis of the window.
    """

    name: str
    num_dimensions: int
    draw_samples: SampleDrawer
    density: Density
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if self.num_dimensions not in (1, 2):
            raise ValueError(
                f"num_dimensions must be 1 or 2, got {self.num_dimensions}"
            )
        if self.lower >= self.upper:
            raise ValueError("lower must be below upper")

    @classmethod
    def get_separating(cls) -> list[Situation]:
        """
        Get the situations in which the methods differ even at their best parameters.

        Returns
        -------
        list[Situation]
            Unequal modes, an elongated cluster, the same cluster with heavy
            tails or skewed, and a flat square.
        """
        return [
            cls.unequal_modes(),
            cls.elongated_cluster(),
            cls.heavy_tailed_cluster(),
            cls.skewed_cluster(),
            cls.flat_square(),
        ]

    @classmethod
    def get_non_separating(cls) -> list[Situation]:
        """
        Get candidate situations that were checked but do not separate the methods.

        Returns
        -------
        list[Situation]
            A skewed round cluster, a ring, a boundary at zero, and heavy tails.
        """
        return [
            cls.skewed_round_cluster(),
            cls.ring(),
            cls.boundary(),
            cls.heavy_tails(),
        ]

    @classmethod
    def get_tail_candidates(cls) -> list[Situation]:
        """
        Get the situations that test the far-sample rule of the README.

        Returns
        -------
        list[Situation]
            Two heavy-tailed, two skewed, and every other situation, which
            should not be flagged.
        """
        return [
            cls.heavy_tails(),
            cls.moderate_tails(),
            cls.log_normal(),
            cls.boundary(),
            *cls.get_separating(),
            cls.ring(),
        ]

    @classmethod
    def get_anomaly_candidates(cls) -> list[Situation]:
        """
        Get the situations that test anomaly detection.

        Returns
        -------
        list[Situation]
            Every separating and non-separating situation except the flat
            square, whose samples all share one true density, so none is rarer.
        """
        return [
            situation
            for situation in cls.get_separating() + cls.get_non_separating()
            if situation.name != cls.flat_square().name
        ]

    def get_grid_axes(self) -> GridAxes:
        """
        Get the evaluation grid over the window.

        Returns
        -------
        GridAxes
            600 points in 1-D, or 150 per axis in 2-D.
        """
        num_points = 600 if self.num_dimensions == 1 else 150
        return GridAxes.from_bounds(
            [self.lower] * self.num_dimensions,
            [self.upper] * self.num_dimensions,
            num_points=num_points,
        )

    def get_l1_error(self, axes: GridAxes, estimated_densities: Float64Array) -> float:
        """
        Integrate the absolute difference between an estimate and the true density.

        The integral covers only the window, so it misses the true mass outside it.

        Parameters
        ----------
        axes : GridAxes
            The grid that the estimate was evaluated on.
        estimated_densities : Float64Array
            The estimate on the grid, in any shape with one value per grid point.

        Returns
        -------
        float
            The L1 error, from 0 (exact) to 2 (disjoint) for normalized densities.
        """
        true_densities = self.density(axes.points)
        cell_volume = math.prod(
            float(coordinates[1] - coordinates[0]) for coordinates in axes.coordinates
        )
        return float(
            np.sum(np.abs(estimated_densities.ravel() - true_densities)) * cell_volume
        )

    @staticmethod
    def _get_normal_density(x: Float64Array, mean: float, scale: float) -> Float64Array:
        standardized = (x - mean) / scale
        return np.exp(-0.5 * standardized**2) / (scale * math.sqrt(2.0 * math.pi))

    @classmethod
    def unequal_modes(cls) -> Situation:
        """
        Build three 1-D Gaussian modes, two narrow and one wide.
        """
        weights = np.array([0.3, 0.45, 0.25])
        means = np.array([-3.0, 0.0, 3.5])
        scales = np.array([0.25, 1.0, 0.4])

        def draw_samples(rng: np.random.Generator, num_samples: int) -> Float64Array:
            component = rng.choice(len(weights), size=num_samples, p=weights)
            return rng.normal(means[component], scales[component])[:, np.newaxis]

        def density(points: Float64Array) -> Float64Array:
            x = points[:, 0]
            densities = np.zeros_like(x)
            for weight, mean, scale in zip(weights, means, scales, strict=True):
                densities += weight * Situation._get_normal_density(
                    x, float(mean), float(scale)
                )
            return densities

        return cls("Unequal modes (1-D)", 1, draw_samples, density, -5.0, 6.0)

    @classmethod
    def elongated_cluster(cls) -> Situation:
        """
        Build one 2-D Gaussian cluster, ten times longer than wide, tilted by 35 degrees.
        """
        covariance = (
            _ELONGATED_ROTATION @ np.diag([1.5**2, 0.15**2]) @ _ELONGATED_ROTATION.T
        )
        precision = np.linalg.inv(covariance)
        normalizer = 2.0 * math.pi * math.sqrt(float(np.linalg.det(covariance)))

        def draw_samples(rng: np.random.Generator, num_samples: int) -> Float64Array:
            return rng.multivariate_normal(np.zeros(2), covariance, size=num_samples)

        def density(points: Float64Array) -> Float64Array:
            squared = np.einsum("ij,jk,ik->i", points, precision, points)
            return np.exp(-0.5 * squared) / normalizer

        return cls("Elongated cluster (2-D)", 2, draw_samples, density, -3.5, 3.5)

    @classmethod
    def heavy_tailed_cluster(cls) -> Situation:
        """
        Build the elongated cluster as a Student's t distribution with 3 degrees of freedom.

        Its scale matrix is the covariance of the Gaussian elongated cluster.
        """
        degrees = 3.0
        covariance = (
            _ELONGATED_ROTATION @ np.diag([1.5**2, 0.15**2]) @ _ELONGATED_ROTATION.T
        )
        precision = np.linalg.inv(covariance)
        log_normalizer = (
            math.lgamma(0.5 * (degrees + 2.0))
            - math.lgamma(0.5 * degrees)
            - math.log(degrees * math.pi)
            - 0.5 * math.log(float(np.linalg.det(covariance)))
        )

        def draw_samples(rng: np.random.Generator, num_samples: int) -> Float64Array:
            gaussian = rng.multivariate_normal(
                np.zeros(2), covariance, size=num_samples
            )
            mixing = np.sqrt(rng.chisquare(degrees, size=num_samples) / degrees)
            return gaussian / mixing[:, np.newaxis]

        def density(points: Float64Array) -> Float64Array:
            squared = np.einsum("ij,jk,ik->i", points, precision, points)
            return np.exp(
                log_normalizer - 0.5 * (degrees + 2.0) * np.log1p(squared / degrees)
            )

        return cls("Heavy-tailed cluster (2-D)", 2, draw_samples, density, -3.5, 3.5)

    @classmethod
    def skewed_cluster(cls) -> Situation:
        """
        Build the elongated cluster with a gamma distribution along its long axis.
        """
        return cls._skewed("Skewed cluster (2-D)", 1.5, 0.15, _ELONGATED_ROTATION)

    @classmethod
    def skewed_round_cluster(cls) -> Situation:
        """
        Build a round cluster with a gamma distribution along one axis.
        """
        return cls._skewed("Skewed round cluster (2-D)", 1.0, 1.0, np.eye(2))

    @classmethod
    def flat_square(cls) -> Situation:
        """
        Build the 2-D uniform distribution on the square [-2, 2]^2.
        """
        half_width = 2.0

        def draw_samples(rng: np.random.Generator, num_samples: int) -> Float64Array:
            return rng.uniform(-half_width, half_width, size=(num_samples, 2))

        def density(points: Float64Array) -> Float64Array:
            is_inside = np.all(np.abs(points) <= half_width, axis=1)
            return is_inside / (2.0 * half_width) ** 2

        return cls("Flat square (2-D)", 2, draw_samples, density, -3.5, 3.5)

    @classmethod
    def ring(cls) -> Situation:
        """
        Build a 2-D ring of radius 2 whose radial spread is Gaussian.
        """
        radius, spread = 2.0, 0.3

        def draw_samples(rng: np.random.Generator, num_samples: int) -> Float64Array:
            radii = rng.normal(radius, spread, size=num_samples)
            angles = rng.uniform(0.0, 2.0 * math.pi, size=num_samples)
            return np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

        def density(points: Float64Array) -> Float64Array:
            distances = np.maximum(np.linalg.norm(points, axis=1), 1e-12)
            # The radial density spread over the circumference at each radius.
            return Situation._get_normal_density(distances, radius, spread) / (
                2.0 * math.pi * distances
            )

        return cls("Ring (2-D)", 2, draw_samples, density, -3.5, 3.5)

    @classmethod
    def boundary(cls) -> Situation:
        """
        Build the 1-D standard exponential distribution, which drops to zero below 0.
        """

        def draw_samples(rng: np.random.Generator, num_samples: int) -> Float64Array:
            return rng.exponential(1.0, size=(num_samples, 1))

        def density(points: Float64Array) -> Float64Array:
            x = points[:, 0]
            return np.where(x >= 0.0, np.exp(-np.maximum(x, 0.0)), 0.0)

        return cls("Boundary at zero (1-D)", 1, draw_samples, density, -1.5, 6.0)

    @classmethod
    def heavy_tails(cls) -> Situation:
        """
        Build the 1-D Student's t distribution with 2 degrees of freedom.
        """
        return cls._student_t("Heavy tails (1-D)", 2.0)

    @classmethod
    def moderate_tails(cls) -> Situation:
        """
        Build the 1-D Student's t distribution with 3 degrees of freedom.
        """
        return cls._student_t("Moderate tails (1-D)", 3.0)

    @classmethod
    def log_normal(cls) -> Situation:
        """
        Build the 1-D log-normal distribution whose logarithm is standard normal.
        """

        def draw_samples(rng: np.random.Generator, num_samples: int) -> Float64Array:
            return rng.lognormal(0.0, 1.0, size=(num_samples, 1))

        def density(points: Float64Array) -> Float64Array:
            x = np.maximum(points[:, 0], 1e-300)
            values = np.exp(-0.5 * np.log(x) ** 2) / (x * math.sqrt(2.0 * math.pi))
            return np.where(points[:, 0] > 0.0, values, 0.0)

        return cls("Log-normal (1-D)", 1, draw_samples, density, -1.0, 12.0)

    @classmethod
    def _skewed(
        cls, name: str, long_scale: float, short_scale: float, rotation: Float64Array
    ) -> Situation:
        """
        Build a 2-D cluster centered on its mean, skewed along its first axis, and then rotated.

        The first axis follows a gamma distribution with standard deviation
        long_scale; the second is Gaussian with standard deviation short_scale.
        """
        gamma_scale = long_scale / math.sqrt(_SKEW_SHAPE)
        shift = _SKEW_SHAPE * gamma_scale
        log_gamma_normalizer = math.lgamma(_SKEW_SHAPE) + _SKEW_SHAPE * math.log(
            gamma_scale
        )

        def draw_samples(rng: np.random.Generator, num_samples: int) -> Float64Array:
            along = rng.gamma(_SKEW_SHAPE, gamma_scale, size=num_samples) - shift
            across = rng.normal(0.0, short_scale, size=num_samples)
            return np.column_stack([along, across]) @ rotation.T

        def density(points: Float64Array) -> Float64Array:
            local = points @ rotation
            along = local[:, 0] + shift
            positive = np.maximum(along, 1e-300)
            gamma = np.exp(
                (_SKEW_SHAPE - 1.0) * np.log(positive)
                - positive / gamma_scale
                - log_gamma_normalizer
            )
            return np.where(along > 0.0, gamma, 0.0) * Situation._get_normal_density(
                local[:, 1], 0.0, short_scale
            )

        return cls(name, 2, draw_samples, density, -3.5, 3.5)

    @classmethod
    def _student_t(cls, name: str, degrees: float) -> Situation:
        log_normalizer = (
            math.lgamma(0.5 * (degrees + 1.0))
            - math.lgamma(0.5 * degrees)
            - 0.5 * math.log(degrees * math.pi)
        )

        def draw_samples(rng: np.random.Generator, num_samples: int) -> Float64Array:
            return rng.standard_t(degrees, size=(num_samples, 1))

        def density(points: Float64Array) -> Float64Array:
            x = points[:, 0]
            return np.exp(
                log_normalizer - 0.5 * (degrees + 1.0) * np.log1p(x**2 / degrees)
            )

        return cls(name, 1, draw_samples, density, -8.0, 8.0)
