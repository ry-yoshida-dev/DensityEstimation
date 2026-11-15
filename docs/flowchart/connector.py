"""
A right-angled arrow between flowchart boxes, with its YES or NO label.
"""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch

from .answer import Answer

LINE: str = "#6f6e69"


@dataclass(frozen=True)
class Connector:
    """
    An arrow through a list of points, drawn as straight horizontal and vertical segments.

    Attributes
    ----------
    points : tuple[tuple[float, float], ...]
        The start, the corners, and the end, in inches. Consecutive points
        must share an x or a y, so that every segment is straight.
    answer : Answer | None
        The answer the arrow stands for, or None for an unlabeled arrow.
    label_segment : int
        The index of the segment whose middle carries the label.
    label_fraction : float
        How far along that segment the label sits, from 0 at its start to 1 at its end.
    label_background : str
        The color behind the label, which hides the line under it.
    """

    points: tuple[tuple[float, float], ...]
    answer: Answer | None = None
    label_segment: int = 0
    label_fraction: float = 0.5
    label_background: str = "#ffffff"

    def __post_init__(self) -> None:
        if len(self.points) < 2:
            raise ValueError("points must have a start and an end")
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:], strict=False):
            if x0 != x1 and y0 != y1:
                raise ValueError("every segment must be horizontal or vertical")
        if not 0 <= self.label_segment < len(self.points) - 1:
            raise ValueError("label_segment must index a segment")
        if not 0.0 <= self.label_fraction <= 1.0:
            raise ValueError("label_fraction must be between 0 and 1")

    def draw(self, axes: Axes) -> None:
        """
        Draw the arrow and its label.

        Parameters
        ----------
        axes : Axes
            The chart's axes, in inches with an equal aspect.
        """
        *lines, last = zip(self.points, self.points[1:], strict=False)
        for start, end in lines:
            axes.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color=LINE,
                linewidth=1.5,
                solid_capstyle="round",
                zorder=2,
            )
        axes.add_patch(
            FancyArrowPatch(
                last[0],
                last[1],
                arrowstyle="-|>,head_length=6.5,head_width=4",
                color=LINE,
                linewidth=1.5,
                shrinkA=0,
                shrinkB=0,
                zorder=2,
            )
        )
        if self.answer is None:
            return
        start, end = (
            self.points[self.label_segment],
            self.points[self.label_segment + 1],
        )
        axes.text(
            start[0] + self.label_fraction * (end[0] - start[0]),
            start[1] + self.label_fraction * (end[1] - start[1]),
            self.answer.value,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=self.answer.color,
            bbox={
                "boxstyle": "round,pad=0.25,rounding_size=0.3",
                "facecolor": self.label_background,
                "edgecolor": "none",
            },
            zorder=3,
        )
