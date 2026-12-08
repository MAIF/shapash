"""Estimated label-noise matrix heatmap.

Sibling of :mod:`~shapash.plots.plot_confusion_matrix`, and deliberately *not* a mode of it. The two
render the same shape but answer different questions and need different axes, hover text and number
formatting:

* a confusion matrix is **true vs. predicted**, in counts — how the model behaves;
* a noise matrix is **given vs. estimated-true**, as a fraction of the whole corpus — how the labels
  behave.

Folding the second into the first would mean an axis reading "Predicted class" over a column that
means "estimated true class", which is exactly the sort of quietly-wrong label the panel exists to
find.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from plotly import graph_objs as go

from shapash.plots.plot_confusion_matrix import _matrix_heatmaps
from shapash.style.style_utils import DEFAULT_NLP_THEME


def plot_noise_matrix(
    noise_matrix: np.ndarray,
    labels: list[str],
    normalize: str | None = None,
    title: str = "Estimated label noise",
    width: int | None = None,
    height: int | None = None,
    colorscale: Sequence[str] | str | None = None,
    emphasize_off_diagonal: bool = True,
) -> go.Figure:
    """Heatmap of an estimated label-noise joint distribution.

    Parameters
    ----------
    noise_matrix : numpy.ndarray
        Joint distribution of shape ``(n_classes, n_classes)`` summing to 1, where
        ``noise_matrix[i, j]`` is the estimated fraction of the corpus labelled ``i`` but truly
        ``j`` — :attr:`~shapash.compute.diagnostics.label_noise.LabelNoiseReport.noise_matrix`.
    labels : list of str
        Class display names, ordered to match the rows/columns.
    normalize : {None, "given"}, optional
        If ``"given"``, divide each row by its sum so a cell reads as the fraction of samples
        *labelled* ``i`` that are probably ``j``, and the diagonal as each label's clean rate. If
        ``None`` (default), show fractions of the whole corpus, where the diagonal mostly reflects
        class size.
    title : str
        Figure title.
    width : int, optional
        Figure width in pixels. Defaults to a size scaled to the number of classes.
    height : int, optional
        Figure height in pixels. Defaults to a size scaled to the number of classes.
    colorscale : sequence of str or str, optional
        Plotly heatmap colorscale for the noise cells. Defaults to the active palette's
        ``confusion_matrix_colorscale``, so this matrix reads like the confusion matrix next to it.
    emphasize_off_diagonal : bool, optional
        Colour the noise on its own scale (default). The correctly-labelled diagonal is normally
        well over 90% of the joint, so on a shared scale every off-diagonal cell flattens to the
        palest shade and hides the only part of the matrix anyone reads it for. With this on, the
        diagonal is drawn in faint grey and the off-diagonal cells are scaled to the noisiest pair.
        Set ``False`` for a single scale where the diagonal is coloured too.

    Returns
    -------
    plotly.graph_objs.Figure
    """
    joint = np.asarray(noise_matrix, dtype=float)
    n = joint.shape[0]
    if colorscale is None:
        colorscale = DEFAULT_NLP_THEME.confusion_scale
    emphasize = emphasize_off_diagonal and n > 1

    if normalize == "given":
        row_sums = joint.sum(axis=1, keepdims=True)
        # Guard against a label no sample carries (row sum 0) producing NaNs.
        joint = np.divide(joint, row_sums, out=np.zeros_like(joint), where=row_sums != 0)
        unit, hover = "% of label", "%{z:.1%} of '%{y}' labels"
    else:
        unit, hover = "% of corpus", "%{z:.2%} of corpus"

    text = np.array([[f"{v:.1%}" for v in row] for row in joint])
    fig = go.Figure(
        _matrix_heatmaps(
            joint,
            text,
            colorscale,
            dict(title=f"noise<br>({unit})" if emphasize else unit, tickformat=".1%"),
            emphasize,
            x=labels,
            y=labels,
            hovertemplate=f"labelled: %{{y}}<br>probably: %{{x}}<br>{hover}<extra></extra>",
        )
    )

    size = max(360, 90 * n + 120)
    # Same layout as the confusion matrix next door: x-axis on top, title pinned above it.
    top_margin = 115 if title else 40
    fig.update_layout(
        title=dict(text=title, x=0.5, y=0.98, yanchor="top"),
        xaxis_title=dict(text="Estimated true class", standoff=25),
        yaxis_title="Given label",
        width=width or size,
        height=height or size,
        plot_bgcolor="white",
        showlegend=False,
        # First class at the top so the diagonal reads top-left to bottom-right.
        yaxis=dict(autorange="reversed", automargin=True),
        xaxis=dict(automargin=True, side="top"),
        margin=dict(l=20, r=20, t=top_margin, b=20),
    )
    return fig
