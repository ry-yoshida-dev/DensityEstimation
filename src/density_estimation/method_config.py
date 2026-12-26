from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer

from .method import DensityEstimationMethod
from .methods import DensityParameters

if TYPE_CHECKING:
    from .methods import DensityProcessor


@dataclass(frozen=True, eq=False)
class DensityEstimationMethodConfig:
    """
    A density estimation method and its parameters, as written in a config section.

    Builds from a section such as ``{method: GMM, parameters: {num_components: 3}}``
    through DataclassInitializer or DictConfigHandler. The parameters are
    validated on construction, and two configs are equal when they build equal
    parameters.

    Attributes
    ----------
    method : DensityEstimationMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass; missing fields take their
        defaults.
    """

    method: DensityEstimationMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DensityEstimationMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    @override
    def __hash__(self) -> int:
        return hash(self.build_parameters())

    def build_parameters(self) -> DensityParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        DensityParameters
            The parameters.
        """
        return DataclassInitializer.build(
            DensityParameters.type_of(self.method), self.parameters
        )

    def build_processor(self) -> DensityProcessor:
        """
        Build an unfitted processor of the method.

        Returns
        -------
        DensityProcessor
            The processor.
        """
        return self.build_parameters().build_processor()
