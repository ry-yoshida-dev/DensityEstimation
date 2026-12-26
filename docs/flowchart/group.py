"""
One group of the samples every flowchart picture shows.
"""

from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True)
class Group:
    """
    The samples of one group and whether a single Gaussian describes them.

    Attributes
    ----------
    points : Float64Array
        The samples, with shape (n_samples, 2).
    is_blob : bool
        True for a round or elongated blob, False for the flat square.
    """

    points: Float64Array
    is_blob: bool
