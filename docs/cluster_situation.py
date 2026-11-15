"""
The labeled clusters that the clustering check behind the README flowchart draws from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntegerArray = NDArray[np.int64]

# The standard deviations along each cluster's long and short axes, before it is turned.
LONG_SCALE: float = 1.0
SHORT_SCALE: float = math.sqrt(0.2)


@dataclass(frozen=True)
class ClusterSituation:
    """
    2-D Gaussian clusters of known count, each elongated and turned its own way.

    The first cluster holds 40% of the samples once there are three or more,
    and the others share the rest equally.

    Attributes
    ----------
    name : str
        The row title.
    num_clusters : int
        The number of clusters, from 2 to 4.
    separation : float
        The distance between neighboring cluster centers, in units of the
        long-axis standard deviation.
    """

    name: str
    num_clusters: int
    separation: float

    def __post_init__(self) -> None:
        if not 2 <= self.num_clusters <= 4:
            raise ValueError(
                f"num_clusters must be from 2 to 4, got {self.num_clusters}"
            )
        if self.separation <= 0.0:
            raise ValueError("separation must be positive")

    @classmethod
    def get_all(cls) -> list[ClusterSituation]:
        """
        Get the situations of the clustering check.

        Returns
        -------
        list[ClusterSituation]
            Two and four well-separated clusters, and three overlapping ones.
        """
        return [
            cls("Two separated clusters", 2, 4.0),
            cls("Three overlapping clusters", 3, 2.5),
            cls("Four separated clusters", 4, 4.0),
        ]

    def draw_samples(
        self, rng: np.random.Generator, num_samples: int
    ) -> tuple[FloatArray, IntegerArray]:
        """
        Draw samples and the cluster each one comes from.

        Parameters
        ----------
        rng : np.random.Generator
            The random generator.
        num_samples : int
            The number of samples.

        Returns
        -------
        tuple[FloatArray, IntegerArray]
            The samples with shape (num_samples, 2) and their cluster labels.
        """
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        means = self.separation * LONG_SCALE * corners[: self.num_clusters]
        weights = (
            np.full(self.num_clusters, 1.0 / self.num_clusters)
            if self.num_clusters == 2
            else np.array(
                [0.4] + [0.6 / (self.num_clusters - 1)] * (self.num_clusters - 1)
            )
        )
        labels = rng.choice(self.num_clusters, size=num_samples, p=weights)
        standard = rng.normal(size=(num_samples, 2)) * np.array(
            [LONG_SCALE, SHORT_SCALE]
        )
        angles = np.linspace(0.0, 2.5, self.num_clusters)[labels]
        cosines, sines = np.cos(angles), np.sin(angles)
        turned = np.column_stack(
            [cosines * standard[:, 0] - sines * standard[:, 1],
             sines * standard[:, 0] + cosines * standard[:, 1]]
        )  # fmt: skip
        return turned + means[labels], labels.astype(np.int64)
