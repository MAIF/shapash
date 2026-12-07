"""Unit tests for the plot_noise_matrix function — pure, no explainer or model required."""

import unittest

import numpy as np
import plotly.graph_objs as go

from shapash.plots.plot_noise_matrix import plot_noise_matrix
from shapash.style.style_utils import DEFAULT_NLP_THEME


class TestPlotNoiseMatrix(unittest.TestCase):
    """The noise matrix is given-vs-true and mostly diagonal, so it needs its own axes and masking."""

    def setUp(self):
        # Typical shape: ~94% correctly labelled, one contaminated pair (A labelled, really B).
        self.joint = np.array([[0.50, 0.05, 0.0], [0.01, 0.30, 0.0], [0.0, 0.0, 0.14]])
        self.labels = ["A", "B", "C"]

    def test_returns_heatmap_figure(self):
        self.assertIsInstance(plot_noise_matrix(self.joint, self.labels), go.Figure)

    def test_diagonal_is_greyed_and_noise_gets_its_own_trace(self):
        # Left on one scale, the ~90% diagonal flattens every off-diagonal cell to the palest shade.
        fig = plot_noise_matrix(self.joint, self.labels)
        self.assertEqual([t.name for t in fig.data], ["correct", "errors"])
        noise = fig.data[1]
        self.assertTrue(np.all(np.isnan(np.diag(np.asarray(noise.z)))))
        self.assertAlmostEqual(noise.z[0][1], 0.05)
        self.assertEqual(noise.zmax, 0.05)  # scaled to the noisiest pair, not the diagonal

    def test_diagonal_keeps_its_value_as_text(self):
        fig = plot_noise_matrix(self.joint, self.labels)
        self.assertEqual(fig.data[0].text[0][0], "50.0%")
        self.assertEqual(fig.data[1].text[0][0], "")
        self.assertEqual(fig.data[1].text[0][1], "5.0%")

    def test_noise_colorscale_defaults_to_the_palette(self):
        stops = [color for _, color in plot_noise_matrix(self.joint, self.labels).data[1].colorscale]
        self.assertEqual(stops, list(DEFAULT_NLP_THEME.confusion_scale))

    def test_custom_colorscale_is_honoured(self):
        fig = plot_noise_matrix(self.joint, self.labels, colorscale=["rgb(0,0,0)", "rgb(255,255,255)"])
        self.assertEqual([color for _, color in fig.data[1].colorscale], ["rgb(0,0,0)", "rgb(255,255,255)"])

    def test_emphasis_can_be_switched_off(self):
        fig = plot_noise_matrix(self.joint, self.labels, emphasize_off_diagonal=False)
        self.assertEqual(len(fig.data), 1)
        np.testing.assert_allclose(np.diag(np.asarray(fig.data[0].z)), [0.50, 0.30, 0.14])

    def test_does_not_mutate_the_callers_matrix(self):
        original = self.joint.copy()
        plot_noise_matrix(self.joint, self.labels)
        np.testing.assert_array_equal(self.joint, original)

    def test_axes_name_the_label_semantics_not_the_prediction(self):
        # The whole reason this is not a plot_confusion_matrix mode: the columns are the estimated
        # *true* class, not the model's prediction.
        layout = plot_noise_matrix(self.joint, self.labels).layout
        self.assertEqual(layout.yaxis.title.text, "Given label")
        self.assertEqual(layout.xaxis.title.text, "Estimated true class")
