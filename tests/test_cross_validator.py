from __future__ import annotations

import math
import unittest

import numpy as np

from density_estimation import (
    BayesianGMMParameters,
    CandidateBuilder,
    CandidateScore,
    CrossValidationResult,
    CrossValidator,
    DensityEstimationMethod,
    GMMParameters,
    KDEBandwidthRule,
    KDEKernel,
    KDEParameters,
    KNNParameters,
    MixtureCovarianceType,
)
from tests.helpers import standard_normal, two_blobs


class TestParameterLabels(unittest.TestCase):
    def test_labels_name_method_and_setting(self) -> None:
        self.assertEqual(KDEParameters(bandwidth=0.25).label, "KDE, bandwidth 0.25")
        self.assertEqual(
            KDEParameters(bandwidth=KDEBandwidthRule.SILVERMAN).label,
            "KDE, silverman bandwidth",
        )
        self.assertEqual(
            KDEParameters(bandwidth=0.5, kernel=KDEKernel.TOPHAT).label,
            "KDE, bandwidth 0.5, tophat kernel",
        )
        self.assertEqual(GMMParameters(num_components=1).label, "GMM, 1 component")
        self.assertEqual(
            GMMParameters(covariance_type=MixtureCovarianceType.DIAGONAL).label,
            "GMM, 2 components, diagonal covariance",
        )
        self.assertEqual(
            BayesianGMMParameters().label, "Bayesian GMM, up to 10 components"
        )
        self.assertEqual(KNNParameters(num_neighbors=7).label, "k-NN, k = 7")

    def test_only_knn_is_not_normalized(self) -> None:
        self.assertTrue(KDEParameters().is_normalized)
        self.assertTrue(GMMParameters().is_normalized)
        self.assertTrue(BayesianGMMParameters().is_normalized)
        self.assertFalse(KNNParameters().is_normalized)


class TestCrossValidator(unittest.TestCase):
    def test_prefers_two_components_for_two_blobs(self) -> None:
        candidates = [GMMParameters(num_components=n) for n in (1, 2)]
        result = CrossValidator().compare(two_blobs(), candidates)
        self.assertEqual(result.best.parameters, GMMParameters(num_components=2))
        self.assertFalse(result.is_tied_with_best(result.scores[1]))

    def test_ranking_is_sorted_and_covers_every_candidate(self) -> None:
        candidates = [KDEParameters(bandwidth=b) for b in (0.05, 0.5, 5.0)]
        result = CrossValidator().compare(standard_normal(), candidates)
        means = [score.mean_log_likelihood for score in result.scores]
        self.assertEqual(means, sorted(means, reverse=True))
        self.assertEqual({score.parameters for score in result.scores}, set(candidates))
        self.assertEqual(result.num_samples, 200)

    def test_every_sample_is_held_out_once(self) -> None:
        x = standard_normal(50)
        result = CrossValidator(num_folds=5).compare(
            x, [GMMParameters(num_components=1)]
        )
        self.assertEqual(result.best.held_out_log_densities.shape, (50,))
        self.assertTrue(np.all(np.isfinite(result.best.held_out_log_densities)))

    def test_is_deterministic_for_a_seed(self) -> None:
        x = standard_normal()
        candidates = [KDEParameters(bandwidth=0.3), GMMParameters(num_components=1)]
        first = CrossValidator(random_state=3).compare(x, candidates)
        second = CrossValidator(random_state=3).compare(x, candidates)
        self.assertTrue(
            np.array_equal(
                first.best.held_out_log_densities, second.best.held_out_log_densities
            )
        )

    def test_default_candidates_cover_normalized_methods(self) -> None:
        candidates = CrossValidator().get_default_candidates(standard_normal())
        methods = {c.build_processor().method for c in candidates}
        self.assertEqual(
            methods,
            {
                DensityEstimationMethod.KDE,
                DensityEstimationMethod.GMM,
                DensityEstimationMethod.BAYESIAN_GMM,
            },
        )
        self.assertTrue(all(c.is_normalized for c in candidates))

    def test_default_components_fit_small_training_folds(self) -> None:
        candidates = CrossValidator().get_default_candidates(standard_normal(10))
        counts = [c.num_components for c in candidates if isinstance(c, GMMParameters)]
        # 10 samples in 5 folds leave 8 training samples.
        self.assertEqual(max(counts), 7)
        result = CrossValidator().compare(standard_normal(10))
        self.assertEqual(len(result.scores), len(candidates))

    def test_best_per_method(self) -> None:
        result = CrossValidator().compare(two_blobs())
        best_per_method = result.get_best_per_method()
        self.assertIs(next(iter(best_per_method.values())), result.best)
        for method, score in best_per_method.items():
            self.assertEqual(score.method, method)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            _ = CrossValidator(num_folds=1)
        with self.assertRaises(ValueError):
            _ = CrossValidator().compare(standard_normal(9))
        with self.assertRaises(ValueError):
            _ = CrossValidator().compare(standard_normal(), [])
        with self.assertRaises(ValueError):
            _ = CrossValidator().compare(standard_normal(), [KNNParameters()])


class TestCandidateBuilder(unittest.TestCase):
    def test_settings_shape_the_candidates(self) -> None:
        builder = CandidateBuilder(
            num_bandwidths=3,
            min_bandwidth_factor=0.5,
            max_bandwidth_factor=2.0,
            max_num_components=4,
            is_bayesian_gmm_included=False,
        )
        x = standard_normal()
        candidates = builder.build_candidates(x, num_training_samples=160)
        scott = KDEBandwidthRule.SCOTT.get_bandwidth(x)
        bandwidths: list[float] = []
        for candidate in candidates:
            if isinstance(candidate, KDEParameters):
                assert isinstance(candidate.bandwidth, float)
                bandwidths.append(candidate.bandwidth)
        for bandwidth, factor in zip(bandwidths, (0.5, 1.0, 2.0), strict=True):
            self.assertAlmostEqual(bandwidth, factor * scott)
        self.assertEqual(
            [
                candidate.num_components
                for candidate in candidates
                if isinstance(candidate, GMMParameters)
            ],
            [1, 2, 3, 4],
        )
        self.assertFalse(
            any(
                isinstance(candidate, BayesianGMMParameters) for candidate in candidates
            )
        )

    def test_excluding_kde_leaves_only_mixtures(self) -> None:
        candidates = CrossValidator(
            candidate_grid=CandidateBuilder(is_kde_included=False)
        ).get_default_candidates(standard_normal())
        self.assertFalse(
            any(isinstance(candidate, KDEParameters) for candidate in candidates)
        )

    def test_rejects_invalid_settings(self) -> None:
        with self.assertRaises(ValueError):
            _ = CandidateBuilder(num_bandwidths=0)
        with self.assertRaises(ValueError):
            _ = CandidateBuilder(min_bandwidth_factor=0.0)
        with self.assertRaises(ValueError):
            _ = CandidateBuilder(min_bandwidth_factor=2.0, max_bandwidth_factor=1.0)
        with self.assertRaises(ValueError):
            _ = CandidateBuilder(max_num_components=0)
        with self.assertRaises(ValueError):
            _ = CandidateBuilder(
                is_kde_included=False,
                is_gmm_included=False,
                is_bayesian_gmm_included=False,
            )
        with self.assertRaises(ValueError):
            _ = CandidateBuilder().build_candidates(standard_normal(), 1)


class TestCrossValidationResult(unittest.TestCase):
    def _score(self, values: list[float]) -> CandidateScore:
        return CandidateScore(KDEParameters(), values)

    def test_tie_uses_sample_by_sample_gap(self) -> None:
        best = self._score([0.0, -1.0, -2.0, -3.0])
        # A constant gap has no spread, so even a small gap is not a tie.
        shifted = self._score([-0.1, -1.1, -2.1, -3.1])
        noisy = self._score([0.5, -1.5, -1.5, -3.5])
        result = CrossValidationResult((best, noisy, shifted), 4)
        self.assertEqual(result.get_tied_with_best(), [best, noisy])
        self.assertAlmostEqual(best.get_gap_standard_error(shifted), 0.0)

    def test_infinite_gap_is_not_a_tie(self) -> None:
        best = self._score([0.0, -1.0])
        outside = self._score([-math.inf, -1.0])
        result = CrossValidationResult((best, outside), 2)
        self.assertTrue(math.isnan(best.get_gap_standard_error(outside)))
        self.assertFalse(result.is_tied_with_best(outside))

    def test_rejects_invalid_scores(self) -> None:
        with self.assertRaises(ValueError):
            _ = self._score([0.0])
        with self.assertRaises(ValueError):
            _ = self._score([0.0, math.nan])
        with self.assertRaises(ValueError):
            _ = CrossValidationResult((), 2)
        low, high = self._score([-2.0, -2.0]), self._score([0.0, 0.0])
        with self.assertRaises(ValueError):
            _ = CrossValidationResult((low, high), 2)
        with self.assertRaises(ValueError):
            _ = self._score([0.0, 1.0]).get_gap_standard_error(
                self._score([0.0, 1.0, 2.0])
            )

    def test_table_lists_candidates_and_marks_ties(self) -> None:
        result = CrossValidator().compare(two_blobs())
        table = result.format_table(max_rows=3)
        lines = table.splitlines()
        self.assertEqual(len(lines), 5)
        self.assertIn(result.best.parameters.label, lines[1])
        self.assertTrue(lines[1].endswith("*"))
        self.assertEqual(str(result), result.format_table())
        with self.assertRaises(ValueError):
            _ = result.format_table(max_rows=0)
