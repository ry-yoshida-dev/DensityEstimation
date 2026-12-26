from __future__ import annotations

import unittest
from importlib.resources import files
from importlib.resources.abc import Traversable

from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from density_estimation import (
    CandidateGrid,
    CrossValidation,
    DensityEstimationMethod,
    DensityEstimationMethodConfig,
    DensityParameters,
    GMMParameters,
    KDEBandwidthRule,
    KDEParameters,
)
from tests.helpers import two_blobs

_CONFIG: Traversable = files("density_estimation") / "config"


def _handler(preset: Traversable, key: str) -> DictConfigHandler:
    cfg = OmegaConf.create({key: OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def _method_presets() -> dict[str, Traversable]:
    return {
        preset.name.removesuffix(".yaml"): preset
        for preset in (_CONFIG / "methods").iterdir()
        if preset.name.endswith(".yaml")
    }


def _snake(name: str) -> str:
    return name.lower()


class TestMethodPresets(unittest.TestCase):
    def test_every_method_has_a_preset_of_its_defaults(self) -> None:
        presets = _method_presets()
        self.assertEqual(
            sorted(presets),
            sorted(_snake(method.name) for method in DensityEstimationMethod),
        )
        for method in DensityEstimationMethod:
            with self.subTest(method=method.value):
                config = _handler(
                    presets[_snake(method.name)], "density"
                ).build_dataclass(DensityEstimationMethodConfig, "density")
                self.assertIs(config.method, method)
                self.assertEqual(
                    config.build_parameters(), DensityParameters.type_of(method)()
                )

    def test_every_preset_builds_a_working_processor(self) -> None:
        x = two_blobs()
        for name, preset in _method_presets().items():
            with self.subTest(preset=name):
                config = _handler(preset, "density").build_dataclass(
                    DensityEstimationMethodConfig, "density"
                )
                processor = config.build_processor()
                self.assertIs(processor.method, config.method)
                self.assertEqual(len(processor.fit_score_samples(x)), len(x))

    def test_missing_parameters_take_the_defaults(self) -> None:
        config = DataclassInitializer.build(
            DensityEstimationMethodConfig, {"method": "GMM"}
        )
        self.assertEqual(config.build_parameters(), GMMParameters())

    def test_parameters_override_the_defaults(self) -> None:
        config = DataclassInitializer.build(
            DensityEstimationMethodConfig,
            {"method": "KDE", "parameters": {"bandwidth": "silverman"}},
        )
        self.assertEqual(
            config.build_parameters(),
            KDEParameters(bandwidth=KDEBandwidthRule.SILVERMAN),
        )
        fixed = DataclassInitializer.build(
            DensityEstimationMethodConfig,
            {"method": "KDE", "parameters": {"bandwidth": 0.5}},
        )
        self.assertEqual(fixed.build_parameters(), KDEParameters(bandwidth=0.5))

    def test_configs_compare_by_their_parameters(self) -> None:
        explicit = DensityEstimationMethodConfig(
            DensityEstimationMethod.GMM, {"num_components": 2}
        )
        implicit = DensityEstimationMethodConfig(DensityEstimationMethod.GMM)
        self.assertEqual(explicit, implicit)
        self.assertEqual(hash(explicit), hash(implicit))

    def test_invalid_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _ = DensityEstimationMethodConfig(
                DensityEstimationMethod.KNN, {"num_neighbors": 0}
            )
        with self.assertRaises(ValueError):
            _ = DataclassInitializer.build(
                DensityEstimationMethodConfig, {"method": "Histogram"}
            )


class TestSelectionPreset(unittest.TestCase):
    def test_cross_validation_preset_holds_the_defaults(self) -> None:
        cross_validation = _handler(
            _CONFIG / "selection" / "cross_validation.yaml", "selection"
        ).build_dataclass(CrossValidation, "selection")
        self.assertEqual(cross_validation, CrossValidation())
        self.assertEqual(cross_validation.candidate_grid, CandidateGrid())
