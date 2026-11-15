"""
The pictures that show at a glance what a flowchart question asks about.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Ellipse, Patch
from numpy.typing import NDArray

from .answer import Answer

FloatArray = NDArray[np.float64]

# What leads to an answer takes the color of that answer's arrow; everything else stays gray.
YES_COLOR: str = Answer.YES.color
NO_COLOR: str = Answer.NO.color
POINT: str = "#a3a19b"
# The space a picture takes under the text of its box, in inches.
PICTURE_WIDTH: float = 3.3
PICTURE_HEIGHT: float = 1.5
# Axis limits in the picture's own units, with the shape of that space so circles stay round.
Y_LIMIT: float = 1.1
X_LIMIT: float = Y_LIMIT * PICTURE_WIDTH / PICTURE_HEIGHT
# A blob counts as elongated when its long axis has this many times the variance of its short one.
ELONGATION_RATIO: float = 4.0
ENCLOSURE_MARGIN: float = 0.08
# Each shading level of the flat group adds this opacity.
SHADE_ALPHA: float = 0.2
# The flat group: samples spread evenly over a square, this many along each side.
SQUARE_POINTS_PER_SIDE: int = 4
SQUARE_SPACING: float = 0.22
SQUARE_CENTER: tuple[float, float] = (0.3, 0.42)
# The kernel width that shades the flat group, near its point spacing.
KERNEL_WIDTH: float = 0.11
# Shares of the peak kernel density that the flat group's shading levels start at.
KERNEL_LEVELS: tuple[float, ...] = (0.08, 0.3, 0.55, 0.8)


@dataclass(frozen=True)
class Group:
    """
    The samples of one group and whether a single Gaussian describes them.

    Attributes
    ----------
    points : FloatArray
        The samples, with shape (n_samples, 2).
    is_blob : bool
        True for a round or elongated blob, False for the flat square.
    """

    points: FloatArray
    is_blob: bool


class Picture(Enum):
    """
    One stage of a single dataset, shown in the box of the question it illustrates.

    Every picture draws the same samples: two round blobs, one elongated
    blob, and one flat square.
    Each stage marks what the question looks at, so reading down the chart
    follows one dataset through the questions.

    Attributes
    ----------
    GROUPS
        The groups in green and unmarked: which group each sample belongs to
        is what clustering has to find.
    KNOWN_COUNT
        The groups, each enclosed in green: the number of groups is known before fitting.
    FLAT
        The blobs in gray and the flat square in green, shaded by a kernel
        density: KDE follows its plateau, which no single Gaussian does,
        though it still rounds the edges.
    """

    GROUPS = "groups"
    KNOWN_COUNT = "known_count"
    FLAT = "flat"

    def draw(self, axes: Axes) -> None:
        """
        Draw the picture.

        Parameters
        ----------
        axes : Axes
            Axes reserved for the picture; their frame is hidden.
        """
        axes.set_axis_off()
        axes.patch.set_alpha(0.0)
        axes.set_xlim(-X_LIMIT, X_LIMIT)
        axes.set_ylim(-Y_LIMIT, Y_LIMIT)
        groups = self._get_groups()
        points = np.concatenate([group.points for group in groups])
        match self:
            case Picture.GROUPS:
                self._scatter(axes, points, YES_COLOR)
            case Picture.KNOWN_COUNT:
                self._scatter(axes, points, YES_COLOR)
                for group in groups:
                    axes.add_patch(self._enclose(group.points))
            case Picture.FLAT:
                for group in groups:
                    if group.is_blob:
                        self._scatter(axes, group.points, POINT)
                    else:
                        self._shade_kernel(axes, group.points, YES_COLOR)
                        self._dot(axes, group.points, YES_COLOR)

    @staticmethod
    def _get_groups() -> list[Group]:
        """
        Get the two round blobs, the elongated blob, and the flat square.
        """
        rng = np.random.default_rng(7)
        round_top = rng.normal((-0.75, 0.55), 0.12, size=(15, 2))
        round_bottom = rng.normal((-0.75, -0.5), 0.12, size=(15, 2))
        angle = np.radians(35.0)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        standard = rng.normal(size=(20, 2)) * np.array([0.3, 0.055])
        elongated = standard @ rotation.T + np.array([0.55, -0.45])
        # Evenly spaced samples, slightly jittered, fill a square with no peak inside.
        offsets = SQUARE_SPACING * (
            np.arange(SQUARE_POINTS_PER_SIDE) - 0.5 * (SQUARE_POINTS_PER_SIDE - 1)
        )
        x, y = np.meshgrid(offsets, offsets)
        square = (
            np.column_stack([x.ravel(), y.ravel()])
            + np.array(SQUARE_CENTER)
            + rng.normal(0.0, 0.02, size=(x.size, 2))
        )
        return [
            Group(round_top, True),
            Group(round_bottom, True),
            Group(elongated, True),
            Group(square, False),
        ]

    @staticmethod
    def _scatter(axes: Axes, points: FloatArray, color: str) -> None:
        axes.scatter(points[:, 0], points[:, 1], s=18, color=color, linewidths=0.0)

    @staticmethod
    def _dot(axes: Axes, points: FloatArray, color: str) -> None:
        """
        Draw small points, which leave the shading under them visible.
        """
        axes.scatter(points[:, 0], points[:, 1], s=5, color=color, linewidths=0.0)

    @staticmethod
    def _get_shape(points: FloatArray) -> tuple[FloatArray, FloatArray, float]:
        """
        Get the center, the variances along the principal axes, and the long axis angle.

        A round blob gets one variance in every direction, so its shapes are circles.
        """
        center = points.mean(axis=0)
        variances, directions = np.linalg.eigh(np.cov(points, rowvar=False))
        if variances[1] < ELONGATION_RATIO * variances[0]:
            variances = np.full(2, variances.mean())
        long_axis = directions[:, 1]
        angle = float(np.degrees(np.arctan2(long_axis[1], long_axis[0])))
        return center, variances, angle

    @classmethod
    def _enclose(cls, points: FloatArray) -> Patch:
        """
        Build the smallest circle or ellipse of a group's own shape that holds all its points.
        """
        center, variances, angle = cls._get_shape(points)
        radians = np.radians(angle)
        long_axis = np.array([np.cos(radians), np.sin(radians)])
        short_axis = np.array([-long_axis[1], long_axis[0]])
        offsets = points - center
        whitened = np.column_stack(
            [offsets @ long_axis / np.sqrt(variances[1]),
             offsets @ short_axis / np.sqrt(variances[0])]
        )  # fmt: skip
        scale = float(np.max(np.linalg.norm(whitened, axis=1)))
        return Ellipse(
            (float(center[0]), float(center[1])),
            2.0 * (scale * float(np.sqrt(variances[1])) + ENCLOSURE_MARGIN),
            2.0 * (scale * float(np.sqrt(variances[0])) + ENCLOSURE_MARGIN),
            angle=angle,
            fill=False,
            edgecolor=YES_COLOR,
            linewidth=1.3,
        )

    @staticmethod
    def _get_kernel_density(
        points: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """
        Evaluate a Gaussian kernel density of the points on a grid over the picture.
        """
        x, y = np.meshgrid(
            np.linspace(-X_LIMIT, X_LIMIT, 321), np.linspace(-Y_LIMIT, Y_LIMIT, 221)
        )
        squared = (x[..., np.newaxis] - points[:, 0]) ** 2 + (
            y[..., np.newaxis] - points[:, 1]
        ) ** 2
        density = np.exp(-0.5 * squared / KERNEL_WIDTH**2).sum(axis=-1)
        return x, y, density

    @classmethod
    def _shade_kernel(cls, axes: Axes, points: FloatArray, color: str) -> None:
        """
        Shade the kernel density of a group, darker where it is higher.
        """
        x, y, density = cls._get_kernel_density(points)
        peak = float(density.max())
        for share in KERNEL_LEVELS:
            axes.contourf(
                x, y, density, levels=[share * peak, np.inf],
                colors=[color], alpha=SHADE_ALPHA,
            )  # fmt: skip
