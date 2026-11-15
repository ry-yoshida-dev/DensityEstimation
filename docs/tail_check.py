"""
The far-out sample rule of the README usage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# Scales the median absolute deviation to the standard deviation of a Gaussian.
GAUSSIAN_MAD_SCALE: float = 1.4826


@dataclass(frozen=True)
class TailCheck:
    """
    Flags samples whose tails reach far beyond what a Gaussian allows.

    Each feature is centered on its median and scaled by its robust standard
    deviation, 1.4826 times the median absolute deviation, which a few far
    samples cannot inflate. A Gaussian puts about one sample in two million
    beyond 5 robust standard deviations, so a share of 1% there means heavy
    tails. The README shows the same check as a snippet.

    Attributes
    ----------
    num_scales : float
        How many robust standard deviations from the median count as far.
    max_far_share : float
        The share of far samples from which the tails count as heavy.
    """

    num_scales: float = 5.0
    max_far_share: float = 0.01

    def __post_init__(self) -> None:
        if self.num_scales <= 0.0:
            raise ValueError("num_scales must be positive")
        if not 0.0 < self.max_far_share < 1.0:
            raise ValueError("max_far_share must be between 0 and 1")

    def get_far_share(self, samples: FloatArray) -> float:
        """
        Get the share of samples that are far from the median in any feature.

        Parameters
        ----------
        samples : FloatArray
            The samples with shape (n_samples, n_features).

        Returns
        -------
        float
            The share from 0 to 1. A feature with zero spread never counts as far.
        """
        median = np.median(samples, axis=0)
        deviations = np.abs(samples - median)
        scale = GAUSSIAN_MAD_SCALE * np.median(deviations, axis=0)
        is_far = (deviations > self.num_scales * scale) & (scale > 0.0)
        return float(np.mean(np.any(is_far, axis=1)))

    def is_heavy_tailed(self, samples: FloatArray) -> bool:
        """
        Check whether the samples have heavy tails.

        Parameters
        ----------
        samples : FloatArray
            The samples with shape (n_samples, n_features).

        Returns
        -------
        bool
            True when at least max_far_share of the samples are far.
        """
        return self.get_far_share(samples) >= self.max_far_share
