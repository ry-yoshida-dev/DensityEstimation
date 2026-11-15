from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import override

from ..method import DensityEstimationMethod
from .candidate_score import CandidateScore


@dataclass(frozen=True)
class CrossValidationResult:
    """
    Candidates ranked by cross-validated held-out log-likelihood.

    ``print(result)`` shows the ranking as a table.

    Attributes
    ----------
    scores : tuple[CandidateScore, ...]
        Every candidate, best first.
    num_samples : int
        The number of samples the folds were drawn from.
    """

    scores: tuple[CandidateScore, ...]
    num_samples: int

    def __post_init__(self) -> None:
        if not self.scores:
            raise ValueError("scores must not be empty")
        means = [score.mean_log_likelihood for score in self.scores]
        if any(later > earlier for earlier, later in pairwise(means)):
            raise ValueError("scores must be sorted best first")

    @override
    def __str__(self) -> str:
        return self.format_table()

    @property
    def best(self) -> CandidateScore:
        """
        Get the candidate with the highest held-out log-likelihood.

        Returns
        -------
        CandidateScore
            The first candidate of the ranking.
        """
        return self.scores[0]

    def get_best_per_method(self) -> dict[DensityEstimationMethod, CandidateScore]:
        """
        Get the best candidate of each method.

        Returns
        -------
        dict[DensityEstimationMethod, CandidateScore]
            The best candidate per method, in ranking order.
        """
        best_per_method: dict[DensityEstimationMethod, CandidateScore] = {}
        for score in self.scores:
            if score.method not in best_per_method:
                best_per_method[score.method] = score
        return best_per_method

    def is_tied_with_best(self, score: CandidateScore) -> bool:
        """
        Check whether a candidate is within two standard errors of the best.

        A tied candidate is not reliably worse than the best on these
        samples, so you may prefer it for its features, such as sampling or
        mixture components, or for its simplicity.

        Parameters
        ----------
        score : CandidateScore
            A candidate of this result.

        Returns
        -------
        bool
            True for the best itself, and for a candidate whose gap to the
            best is at most twice the sample-by-sample standard error of
            that gap. False when the gap is infinite.
        """
        best = self.best
        if score is best:
            return True
        gap = best.mean_log_likelihood - score.mean_log_likelihood
        standard_error = best.get_gap_standard_error(score)
        return math.isfinite(standard_error) and gap <= 2.0 * standard_error

    def get_tied_with_best(self) -> list[CandidateScore]:
        """
        Get the best candidate and those tied with it.

        Returns
        -------
        list[CandidateScore]
            The candidates for which is_tied_with_best holds, best first.
        """
        return [score for score in self.scores if self.is_tied_with_best(score)]

    def format_table(self, max_rows: int | None = 10) -> str:
        """
        Format the ranking as a plain-text table.

        Parameters
        ----------
        max_rows : int | None
            The number of candidates shown, best first; None shows all.

        Returns
        -------
        str
            One row per candidate with its rank, label, mean held-out
            log-likelihood, gap to the best with its standard error, and
            ``*`` for candidates tied with the best.

        Raises
        ------
        ValueError
            If max_rows is not positive.
        """
        if max_rows is not None and max_rows <= 0:
            raise ValueError(f"max_rows must be positive, got {max_rows}")
        shown = self.scores if max_rows is None else self.scores[:max_rows]
        width = max(len("Candidate"), *(len(s.parameters.label) for s in shown))
        best = self.best
        lines = [
            f"{'Rank':>4}  {'Candidate':<{width}}  {'Log-lik':>8}  {'Gap':>7}  {'Gap SE':>6}  Tied"
        ]
        for rank, score in enumerate(shown, start=1):
            gap = score.mean_log_likelihood - best.mean_log_likelihood
            standard_error = best.get_gap_standard_error(score)
            tied = "*" if self.is_tied_with_best(score) else ""
            lines.append(
                f"{rank:>4}  {score.parameters.label:<{width}}  "
                + f"{score.mean_log_likelihood:>8.3f}  {gap:>7.3f}  {standard_error:>6.3f}  {tied}"
            )
        if len(shown) < len(self.scores):
            lines.append(f"({len(self.scores) - len(shown)} more candidates)")
        return "\n".join(lines)
