# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "density-estimation",
#     "numpy>=2.0",
#     "scikit-learn",
# ]
#
# [tool.uv]
# exclude-newer = "7 days"
#
# [tool.uv.sources]
# density-estimation = { path = "..", editable = true }
# ///
"""
Write evaluation.md, the L1 errors behind the README flowchart.

Run ``uv run docs/evaluate_methods.py`` from the repository root.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from anomaly_check import AnomalyCheck
from array_type import Float64Array
from cluster_count_check import ClusterCountCheck, ClusterCountResult
from cluster_situation import ClusterSituation
from situation import Situation
from situation_errors import SituationErrors
from tail_check import TailCheck

from density_estimation import (
    CrossValidation,
    DensityEstimationMethod,
    DensityParameters,
    GridAxes,
)

METHODS: dict[DensityEstimationMethod, str] = {
    DensityEstimationMethod.KDE: "KDE",
    DensityEstimationMethod.GMM: "Gaussian mixture",
    DensityEstimationMethod.BAYESIAN_GMM: "Bayesian mixture",
}


@dataclass(frozen=True)
class MethodEvaluation:
    """
    Checks, against the true density, what CrossValidation chooses.

    For each situation, sample size, and seed, it runs CrossValidation with
    its default candidates and records three L1 errors: each method at the
    candidate cross-validation ranks highest within it, each method at its
    lowest-error candidate, and the candidate cross-validation ranks first
    overall. A difference between methods that remains at their lowest-error
    candidates comes from the methods, not from the tuning.

    Attributes
    ----------
    sample_sizes : tuple[int, ...]
        The numbers of samples.
    num_seeds : int
        The number of independent sample sets per size.
    cross_validation : CrossValidation
        The cross-validation that tunes and picks the methods.
    tail_check : TailCheck
        The far-sample rule of the README.
    anomaly_check : AnomalyCheck
        The comparison of methods at flagging the rarest samples.
    cluster_count_check : ClusterCountCheck
        The comparison of mixtures that find an unknown number of clusters.
    """

    sample_sizes: tuple[int, ...] = (100, 400, 2000)
    num_seeds: int = 5
    cross_validation: CrossValidation = CrossValidation()
    tail_check: TailCheck = TailCheck()
    anomaly_check: AnomalyCheck = AnomalyCheck()
    cluster_count_check: ClusterCountCheck = ClusterCountCheck()

    def __post_init__(self) -> None:
        if not self.sample_sizes or min(self.sample_sizes) < 20:
            raise ValueError("sample_sizes must be non-empty and at least 20")
        if self.num_seeds <= 0:
            raise ValueError("num_seeds must be greater than 0")

    def write(self, save_path: Path) -> None:
        """
        Evaluate every situation and write the tables as Markdown.

        Parameters
        ----------
        save_path : Path
            Where to write the Markdown file.
        """
        sections: list[str] = [
            "# Evaluation",
            "",
            "## Overview",
            "",
            "How close `CrossValidation().compare(X)` gets to the true density. For each situation and sample size, "
            + f"{self.num_seeds} sample sets are drawn, and each estimate is scored by its L1 error against the true "
            + "density, integrated over a window around the data: 0 is exact, 2 is disjoint. The numbers are averages over the "
            + "sample sets. [evaluate_methods.py](evaluate_methods.py) writes this file.",
            "",
            "- Method columns: the error of the method's candidate ranked highest by cross-validation, then, in "
            + "parentheses, the lowest error over its candidates, which needs the true density. Bold marks the lowest "
            + "tuned error of the row.",
            "- CV pick: the error of the candidate cross-validation ranks first overall, then on how many sample sets "
            + "its method is the one with the lowest tuned error.",
            "",
            "k-NN is left out: it is not normalized, so cross-validation cannot score it and its L1 error mostly "
            + "measures the excess mass of its tails.",
            "",
            "## Situations that separate the methods",
            "",
            "The three clusters are ten times longer than wide. The heavy-tailed one is a Student's t with 3 degrees of freedom and "
            + "the skewed one has a gamma distribution with shape 2 along its long axis, so the mixtures do not win only "
            + "because the data are Gaussian.",
            "",
            self._get_table(Situation.get_separating()),
            "",
            "## Situations that do not",
            "",
            "In these situations the methods end up close at their best candidates, or the ranking changes with the "
            + "sample size, so the choice of method matters little. A round skewed cluster is the round counterpart of "
            + "the skewed one: without the elongation, which a single KDE bandwidth cannot follow, KDE comes close to "
            + "the mixtures. Heavy tails are the exception for cross-validation "
            + "itself: a held-out sample far out in a tail costs a lot of log-likelihood, so cross-validation favors "
            + "wide KDE bandwidths that cover the tails and blur the center, and its pick has up to twice the lowest "
            + "error at 100 samples.",
            "",
            self._get_table(Situation.get_non_separating()),
            "",
            "## Heavy-tail check",
            "",
            f"The README's far-sample rule flags samples when at least {100 * self.tail_check.max_far_share:g}% of them lie "
            + f"more than {self.tail_check.num_scales:g} robust standard deviations (1.4826 times the median absolute "
            + "deviation) from the median in some feature. Flagged: on how many sample sets the check fires. CV pick: "
            + "the error of the candidate ranked first among all defaults. Mixtures only: the error of the mixture "
            + "ranked first, which the README recommends for flagged samples.",
            "",
            self._get_tail_table(Situation.get_tail_candidates()),
            "",
            "## Anomaly detection",
            "",
            f"Which method flags the rarest samples. On each sample set, the truly rarest are the {100 * self.anomaly_check.contamination:g}% "
            + "of samples with the lowest true density. Each approach scores the samples it was fitted to and flags the "
            + "same share with its lowest scores; the cells give the fraction of the truly rarest it flags, 1 for all of "
            + f"them and about {self.anomaly_check.contamination:g} for random flags, averaged over the sample sets. The normalized methods are at "
            + f"the candidate cross-validation ranks highest within each, k-NN is at its default k = {self.anomaly_check.knn.num_neighbors}, "
            + "and its scores leave each sample out of its own neighbors. Bold marks the highest fraction of the row. The flat square is "
            + "left out: all its samples share one true density, so none is rarer.",
            "",
            self._get_anomaly_table(Situation.get_anomaly_candidates()),
            "",
            "## Number of clusters",
            "",
            "Clustering with an unknown number of clusters, on Gaussian clusters whose long axis has five times the variance of the short one. GMM + BIC fits 1 to "
            + f"{self.cluster_count_check.max_num_components} components and keeps the lowest BIC. Bayesian GMM fits up to "
            + f"{self.cluster_count_check.max_num_components} components with its default prior and counts those with at "
            + f"least {100 * self.cluster_count_check.weight_threshold:g}% weight. Counts: the number found on each sample set. "
            + "ARI: the adjusted Rand index of the labels, 1 for perfect and 0 for chance, averaged over the sample sets.",
            "",
            self._get_cluster_table(ClusterSituation.get_all()),
            "",
        ]
        save_path.write_text("\n".join(sections))

    def _get_anomaly_table(self, situations: list[Situation]) -> str:
        lines: list[str] = [
            "| Situation | n | " + " | ".join(METHODS.values()) + " | k-NN | CV pick |",
            "|---|---:|" + "---:|" * (len(METHODS) + 2),
        ]
        for situation in situations:
            for num_samples in self.sample_sizes:
                result = self.anomaly_check.evaluate(
                    situation, num_samples, self.num_seeds, tuple(METHODS)
                )
                # Rounded as shown, so that sums of equal shares in another order still tie.
                shares = [
                    round(share, 2)
                    for share in (
                        *(result.tuned[method] for method in METHODS),
                        result.knn,
                    )
                ]
                highest = max(shares)
                cells = [
                    f"**{share:.2f}**" if share == highest else f"{share:.2f}"
                    for share in shares
                ]
                cells.append(f"{result.picked:.2f}")
                lines.append(
                    f"| {situation.name} | {num_samples} | " + " | ".join(cells) + " |"
                )
        return "\n".join(lines)

    def _get_cluster_table(self, situations: list[ClusterSituation]) -> str:
        lines: list[str] = [
            "| Clusters | n | GMM + BIC counts | GMM + BIC ARI | Bayesian GMM counts | Bayesian GMM ARI |",
            "|---|---:|---|---:|---|---:|",
        ]
        for situation in situations:
            for num_samples in self.sample_sizes:
                results = self.cluster_count_check.evaluate(
                    situation, num_samples, self.num_seeds
                )
                cells = [
                    cell for result in results for cell in self._format_counts(result)
                ]
                lines.append(
                    f"| {situation.name} | {num_samples} | " + " | ".join(cells) + " |"
                )
        return "\n".join(lines)

    @staticmethod
    def _format_counts(result: ClusterCountResult) -> tuple[str, str]:
        return (
            ", ".join(str(count) for count in result.counts),
            f"{result.adjusted_rand_index:.2f}",
        )

    def _get_tail_table(self, situations: list[Situation]) -> str:
        lines: list[str] = [
            "| Situation | n | Flagged | CV pick | Mixtures only |",
            "|---|---:|---:|---:|---:|",
        ]
        mixtures = (DensityEstimationMethod.GMM, DensityEstimationMethod.BAYESIAN_GMM)
        for situation in situations:
            axes = situation.get_grid_axes()
            for num_samples in self.sample_sizes:
                num_flagged = 0
                picked = 0.0
                mixture = 0.0
                for seed in range(self.num_seeds):
                    samples = situation.draw_samples(
                        np.random.default_rng(seed), num_samples
                    )
                    num_flagged += int(self.tail_check.is_heavy_tailed(samples))
                    result = self.cross_validation.compare(samples)
                    best_mixture = next(
                        score for score in result.scores if score.method in mixtures
                    )
                    picked += self._get_error(
                        situation, axes, samples, result.best.parameters
                    )
                    mixture += self._get_error(
                        situation, axes, samples, best_mixture.parameters
                    )
                lines.append(
                    f"| {situation.name} | {num_samples} | {num_flagged}/{self.num_seeds} | "
                    + f"{picked / self.num_seeds:.3f} | {mixture / self.num_seeds:.3f} |"
                )
        return "\n".join(lines)

    def _get_table(self, situations: list[Situation]) -> str:
        lines: list[str] = [
            "| Situation | n | " + " | ".join(METHODS.values()) + " | CV pick |",
            "|---|---:|" + "---:|" * (len(METHODS) + 1),
        ]
        for situation in situations:
            axes = situation.get_grid_axes()
            for num_samples in self.sample_sizes:
                errors = self._evaluate(situation, axes, num_samples)
                lowest = min(errors.tuned, key=errors.tuned.__getitem__)
                cells = [
                    (
                        f"**{errors.tuned[method]:.3f}**"
                        if method == lowest
                        else f"{errors.tuned[method]:.3f}"
                    )
                    + f" ({errors.best[method]:.3f})"
                    for method in METHODS
                ]
                cells.append(
                    f"{errors.picked:.3f} ({errors.num_correct_picks}/{self.num_seeds})"
                )
                lines.append(
                    f"| {situation.name} | {num_samples} | " + " | ".join(cells) + " |"
                )
        return "\n".join(lines)

    def _evaluate(
        self, situation: Situation, axes: GridAxes, num_samples: int
    ) -> SituationErrors:
        tuned = dict.fromkeys(METHODS, 0.0)
        best = dict.fromkeys(METHODS, 0.0)
        picked = 0.0
        num_correct_picks = 0
        for seed in range(self.num_seeds):
            samples = situation.draw_samples(np.random.default_rng(seed), num_samples)
            result = self.cross_validation.compare(samples)
            errors_by_label = {
                score.parameters.label: self._get_error(
                    situation, axes, samples, score.parameters
                )
                for score in result.scores
            }
            seed_tuned = {
                method: errors_by_label[score.parameters.label]
                for method, score in result.get_best_per_method().items()
            }
            for method in METHODS:
                tuned[method] += seed_tuned[method]
                best[method] += min(
                    errors_by_label[score.parameters.label]
                    for score in result.scores
                    if score.method == method
                )
            picked += errors_by_label[result.best.parameters.label]
            if result.best.method == min(seed_tuned, key=seed_tuned.__getitem__):
                num_correct_picks += 1
        return SituationErrors(
            {method: value / self.num_seeds for method, value in tuned.items()},
            {method: value / self.num_seeds for method, value in best.items()},
            picked / self.num_seeds,
            num_correct_picks,
        )

    @staticmethod
    def _get_error(
        situation: Situation,
        axes: GridAxes,
        samples: Float64Array,
        parameters: DensityParameters,
    ) -> float:
        processor = parameters.build_processor()
        processor.fit(samples)
        return situation.get_l1_error(axes, processor.evaluate_grid(axes).densities)


if __name__ == "__main__":
    # Gaussian mixtures with many components on few samples warn that they did not converge.
    warnings.filterwarnings("ignore", category=UserWarning)
    output: Path = Path(__file__).resolve().parent / "evaluation.md"
    MethodEvaluation().write(output)
