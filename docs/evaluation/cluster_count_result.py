"""
The cluster counts one approach found and its label agreement.
"""

from __future__ import annotations

from dataclasses import dataclass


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
