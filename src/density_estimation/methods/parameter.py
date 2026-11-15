from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .processor import DensityProcessor


class DensityParameters(ABC):
    """
    Base class for density estimation parameters that build a processor.
    """

    @property
    @abstractmethod
    def label(self) -> str:
        """
        Get a short description of the method and its main setting.

        Returns
        -------
        str
            The method name, then its main setting after a comma, such as
            ``"KDE, bandwidth 0.14"``.
        """

    @property
    def is_normalized(self) -> bool:
        """
        Check whether the estimated density integrates to one.

        Only normalized estimates can be compared by held-out log-likelihood.

        Returns
        -------
        bool
            True unless the method overrides it.
        """
        return True

    @abstractmethod
    def build_processor(self) -> DensityProcessor:
        """
        Build the density processor.

        Returns
        -------
        DensityProcessor
            The density processor.
        """
