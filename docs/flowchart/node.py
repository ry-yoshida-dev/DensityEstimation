"""
A box of the flowchart: the start, a question, or a method.
"""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch

from .node_style import NodeStyle
from .picture import PICTURE_HEIGHT, PICTURE_WIDTH, Picture

TITLE_SIZE: float = 13.0
DETAIL_SIZE: float = 9.5
# The vertical gap between the title and the detail line, in inches.
LINE_GAP: float = 0.27
# Distances from the box top to the title, and from the detail line to the picture.
TITLE_OFFSET: float = 0.32
PICTURE_GAP: float = 0.2


@dataclass(frozen=True)
class Node:
    """
    A rounded box placed by its center, in inches from the lower left of the chart.

    Attributes
    ----------
    title : str
        The first line: a question or a method.
    detail : str
        The smaller line under the title; empty for none.
    x : float
        The horizontal center.
    y : float
        The vertical center.
    width : float
        The width.
    height : float
        The height.
    style : NodeStyle
        The kind of box, which sets its colors.
    picture : Picture | None
        A picture centered under the text, which then sits at the top of the
        box; None centers the text in the whole box.
    """

    title: str
    detail: str
    x: float
    y: float
    width: float
    height: float
    style: NodeStyle
    picture: Picture | None = None

    def __post_init__(self) -> None:
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("width and height must be positive")
        if self.picture is not None and (
            self.height < self._get_picture_top_offset() + PICTURE_HEIGHT
            or self.width < PICTURE_WIDTH
        ):
            raise ValueError("the box is too small for its picture")

    @property
    def top(self) -> tuple[float, float]:
        """
        Get the middle of the top edge.

        Returns
        -------
        tuple[float, float]
            The point in inches.
        """
        return (self.x, self.y + 0.5 * self.height)

    @property
    def bottom(self) -> tuple[float, float]:
        """
        Get the middle of the bottom edge.

        Returns
        -------
        tuple[float, float]
            The point in inches.
        """
        return (self.x, self.y - 0.5 * self.height)

    @property
    def left(self) -> tuple[float, float]:
        """
        Get the middle of the left edge.

        Returns
        -------
        tuple[float, float]
            The point in inches.
        """
        return (self.x - 0.5 * self.width, self.y)

    @property
    def right(self) -> tuple[float, float]:
        """
        Get the middle of the right edge.

        Returns
        -------
        tuple[float, float]
            The point in inches.
        """
        return (self.x + 0.5 * self.width, self.y)

    def draw(self, axes: Axes) -> None:
        """
        Draw the box and its text.

        Parameters
        ----------
        axes : Axes
            The chart's axes, in inches with an equal aspect.
        """
        is_pill = self.style == NodeStyle.START
        rounding = 0.5 * self.height if is_pill else 0.12
        axes.add_patch(
            FancyBboxPatch(
                (self.x - 0.5 * self.width, self.y - 0.5 * self.height),
                self.width,
                self.height,
                boxstyle=f"round,pad=0,rounding_size={rounding}",
                facecolor=self.style.fill,
                edgecolor=self.style.edge,
                linewidth=1.6 if self.style == NodeStyle.QUESTION else 0.0,
                zorder=3,
            )
        )
        title_y = self.y + (0.5 * LINE_GAP if self.detail else 0.0)
        if self.picture is not None:
            top = self.y + 0.5 * self.height
            title_y = top - TITLE_OFFSET
            picture_top = top - self._get_picture_top_offset()
            self.picture.draw(
                axes.inset_axes(
                    (
                        self.x - 0.5 * PICTURE_WIDTH,
                        picture_top - PICTURE_HEIGHT,
                        PICTURE_WIDTH,
                        PICTURE_HEIGHT,
                    ),
                    transform=axes.transData,
                    zorder=4,
                )
            )
        axes.text(
            self.x,
            title_y,
            self.title,
            ha="center",
            va="center",
            fontsize=TITLE_SIZE,
            fontweight="bold",
            color=self.style.title_color,
            zorder=4,
        )
        if self.detail:
            axes.text(
                self.x,
                title_y - LINE_GAP,
                self.detail,
                ha="center",
                va="center",
                fontsize=DETAIL_SIZE,
                color=self.style.detail_color,
                zorder=4,
            )

    def _get_picture_top_offset(self) -> float:
        """
        Get the distance from the box top to the top of the picture.
        """
        num_text_lines = 2 if self.detail else 1
        return TITLE_OFFSET + LINE_GAP * (num_text_lines - 1) + PICTURE_GAP + 0.1
