from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from ..method import DensityEstimationMethod

if TYPE_CHECKING:
    from .processor import DensityProcessor


class DensityParameters(ABC):
    """
    Base class for density estimation parameters that build a processor.

    Each concrete subclass names its method in the class statement, such as
    ``class KDEParameters(DensityParameters, method=DensityEstimationMethod.KDE)``,
    which registers it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : DensityEstimationMethod
        The method these parameters configure.
    """

    method: ClassVar[DensityEstimationMethod]
    _types: ClassVar[dict[DensityEstimationMethod, type[DensityParameters]]] = {}

    def __init_subclass__(cls, *, method: DensityEstimationMethod) -> None:
        super().__init_subclass__()
        if method in DensityParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        DensityParameters._types[method] = cls

    @staticmethod
    def type_of(method: DensityEstimationMethod) -> type[DensityParameters]:
        """
        Get the parameter type of a method.

        Parameters
        ----------
        method : DensityEstimationMethod
            The method.

        Returns
        -------
        type[DensityParameters]
            The registered parameter type.
        """
        return DensityParameters._types[method]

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
