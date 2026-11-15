"""
The colors of each kind of flowchart box; every method has its own.
"""

from __future__ import annotations

from enum import Enum


class NodeStyle(Enum):
    """
    The kind of a flowchart box, which sets its colors.

    Attributes
    ----------
    START
        The entry point.
    QUESTION
        A yes/no question about the task or the data.
    GMM
        The Gaussian mixture fitted by expectation-maximization.
    KDE
        Kernel density estimation.
    """

    START = "start"
    QUESTION = "question"
    GMM = "gmm"
    KDE = "kde"

    @property
    def fill(self) -> str:
        """
        Get the background color of the box.

        Returns
        -------
        str
            A hex color.
        """
        match self:
            case NodeStyle.START:
                return "#2b2a27"
            case NodeStyle.QUESTION:
                return "#ffffff"
            case NodeStyle.GMM:
                return "#17806b"
            case NodeStyle.KDE:
                return "#2563b0"

    @property
    def edge(self) -> str:
        """
        Get the border color of the box.

        Returns
        -------
        str
            A hex color.
        """
        return "#3d3c38" if self == NodeStyle.QUESTION else self.fill

    @property
    def title_color(self) -> str:
        """
        Get the color of the title.

        Returns
        -------
        str
            A hex color.
        """
        return "#2b2a27" if self == NodeStyle.QUESTION else "#ffffff"

    @property
    def detail_color(self) -> str:
        """
        Get the color of the detail line.

        Returns
        -------
        str
            A hex color.
        """
        return "#6f6e69" if self == NodeStyle.QUESTION else "#ffffffd9"
