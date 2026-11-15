# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "matplotlib-utilities",
#     "numpy>=2.0",
# ]
#
# [tool.uv]
# exclude-newer = "7 days"
#
# [tool.uv.sources]
# matplotlib-utilities = { git = "https://github.com/ry-yoshida-dev/MatplotlibUtilities" }
# ///
"""
Draw the README flowchart, as SVG, that shows which density estimation method suits which task.

Run ``uv run docs/draw_decision_chart.py`` from the repository root.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from flowchart import Answer, Connector, Node, NodeStyle, Picture
from matplotlib_utilities import GraphLayout, GraphParameters, MatplotGraphMaker

WIDTH_INCHES: float = 16.2
HEIGHT_INCHES: float = 9.25
# The lowest content sits above this, so the chart starts here.
BOTTOM_INCHES: float = 1.25
SPINE_X: float = 2.65
SPINE_WIDTH: float = 4.8
QUESTION_HEIGHT: float = 2.6
# The same empty space separates every box of the left column from the next.
SPINE_GAP: float = 0.85
# The centers of the two rows: clustering on top, density estimation below.
CLUSTERS_Y: float = 6.2
DENSITY_Y: float = 2.75
START_HEIGHT: float = 0.46
# The middle column holds the question about the data that picks the method on each row.
DATA_QUESTION_X: float = 8.05
DATA_QUESTION_WIDTH: float = 3.95
METHOD_X: float = 13.3
METHOD_WIDTH: float = 4.6
METHOD_HEIGHT: float = 0.66
# Where the YES and NO branches to the method column turn, leaving room for their labels.
METHOD_CORNER: float = 10.3
# Where the labels of arrows leaving the questions on the left sit.
SPINE_LABEL_X: float = 5.45


@dataclass(frozen=True)
class DecisionChart:
    """
    A yes/no flowchart from the task to the density estimation method that suits it.

    It describes the methods in general, not this package. The task question
    sits on the left; each answer leads to one row, where a question about the
    data picks the method, each method in its own color. Every question shows
    the same dataset, marked in the color of the answer it leads to:

    - Clustering: clusters are mixture components. When the count is
      unknown, BIC picks it; a Bayesian mixture keeps extra components as
      samples grow, as evaluation.md shows.
    - Density estimation and anomaly detection share a row, because flagging
      rare samples means ranking them by their estimated density. As
      evaluation.md shows, KDE wins only on flat shapes, whose plateau it
      follows while still rounding the edges. Everywhere else the Gaussian
      mixture is best or close to it: it wins on Gaussian blobs, and on
      heavy-tailed or skewed blobs, rings, or a hard bound it trails the
      best method by at most 0.05 in L1 error. The
      Bayesian mixture sometimes wins but fails badly on unequal modes, and
      KDE fails badly on heavy tails, so neither is the safe pick. For
      anomaly detection, the tuned Gaussian mixture flags at least as many
      of the truly rarest samples as k-NN in 22 of 24 rows, and up to 0.37
      more on the elongated cluster, so no path ends at k-NN.

    Coordinates are in inches from the lower left corner.
    """

    def draw(self, save_path: Path) -> None:
        """
        Draw the chart and save it.

        Parameters
        ----------
        save_path : Path
            Where to write the image.
        """
        maker = MatplotGraphMaker(
            layout=GraphLayout.from_row_column(row=1, column=1),
            parameters=GraphParameters(
                figsize=(WIDTH_INCHES, HEIGHT_INCHES - BOTTOM_INCHES), dpi=110
            ),
        )
        axes = maker.access_subplot(0)
        axes.set_position((0.0, 0.0, 1.0, 1.0))
        axes.set_xlim(0.0, WIDTH_INCHES)
        axes.set_ylim(BOTTOM_INCHES, HEIGHT_INCHES)
        axes.set_aspect("equal")
        axes.set_axis_off()

        start_y = CLUSTERS_Y + 0.5 * QUESTION_HEIGHT + SPINE_GAP + 0.5 * START_HEIGHT
        start = Node("START", "", SPINE_X, start_y, 1.1, START_HEIGHT, NodeStyle.START)
        clusters = Node(
            "Looking for groups?",
            "Clustering: which group each sample is in",
            SPINE_X,
            CLUSTERS_Y,
            SPINE_WIDTH,
            QUESTION_HEIGHT,
            NodeStyle.QUESTION,
            Picture.GROUPS,
        )
        count = self._data_question(
            "Know how many groups?",
            "e.g. four known product types",
            CLUSTERS_Y,
            Picture.KNOWN_COUNT,
        )
        flat = self._data_question(
            "Flat, with sharp edges?",
            "Density estimation or anomaly detection",
            DENSITY_Y,
            Picture.FLAT,
        )
        known = self._method("Gaussian mixture", CLUSTERS_Y + 0.55, NodeStyle.GMM)
        unknown = self._method(
            "Gaussian mixture + BIC", CLUSTERS_Y - 0.55, NodeStyle.GMM
        )
        kde = self._method("KDE", DENSITY_Y + 0.55, NodeStyle.KDE)
        mixture = self._method("Gaussian mixture", DENSITY_Y - 0.55, NodeStyle.GMM)

        connectors = [
            Connector((start.bottom, clusters.top)),
            self._from_spine(clusters, count),
            self._branch(count, known, Answer.YES),
            self._branch(count, unknown, Answer.NO),
            # Down the left column, then right into the density row.
            Connector(
                (clusters.bottom, (SPINE_X, DENSITY_Y), flat.left),
                Answer.NO,
            ),
            self._branch(flat, kde, Answer.YES),
            self._branch(flat, mixture, Answer.NO),
        ]
        nodes = [start, clusters, count, flat, known, unknown, kde, mixture]
        for connector in connectors:
            connector.draw(axes)
        for node in nodes:
            node.draw(axes)
        maker.finalize(save_path=str(save_path), is_showing_result_enabled=False)

    @staticmethod
    def _data_question(title: str, detail: str, y: float, picture: Picture) -> Node:
        """
        Build a question about the data in the middle column, with its picture of the shared dataset.
        """
        return Node(
            title,
            detail,
            DATA_QUESTION_X,
            y,
            DATA_QUESTION_WIDTH,
            QUESTION_HEIGHT,
            NodeStyle.QUESTION,
            picture,
        )

    @staticmethod
    def _method(title: str, y: float, style: NodeStyle) -> Node:
        """
        Build a method on the right column, named without further text.
        """
        return Node(title, "", METHOD_X, y, METHOD_WIDTH, METHOD_HEIGHT, style)

    @staticmethod
    def _from_spine(question: Node, target: Node) -> Connector:
        """
        Build the YES arrow from a question on the left to a box on its row.
        """
        start, end = question.right, target.left
        return Connector(
            (start, end),
            Answer.YES,
            label_fraction=(SPINE_LABEL_X - start[0]) / (end[0] - start[0]),
        )

    @staticmethod
    def _branch(question: Node, method: Node, answer: Answer) -> Connector:
        """
        Build an arrow that leaves a question rightward, turns to a method's row, and enters it.
        """
        return Connector(
            (
                question.right,
                (METHOD_CORNER, question.y),
                (METHOD_CORNER, method.y),
                method.left,
            ),
            answer,
            label_segment=2,
        )


if __name__ == "__main__":
    # Vector output stays sharp at any zoom; text is stored as paths.
    output: Path = Path(__file__).resolve().parent / "decision.svg"
    DecisionChart().draw(output)
