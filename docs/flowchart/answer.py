"""
The answer that an arrow out of a flowchart question stands for.
"""

from __future__ import annotations

from enum import Enum


class Answer(Enum):
    """
    The answer that an arrow out of a question stands for.

    Attributes
    ----------
    YES
        The question holds.
    NO
        The question does not hold.
    """

    YES = "YES"
    NO = "NO"

    @property
    def color(self) -> str:
        """
        Get the color of the answer label.

        Returns
        -------
        str
            A hex color.
        """
        match self:
            case Answer.YES:
                return "#1d7a45"
            case Answer.NO:
                return "#b8352a"
