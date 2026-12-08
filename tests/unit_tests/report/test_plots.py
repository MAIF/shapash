import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd

from shapash.plots.plot_univariate import (
    plot_distribution,
    plot_categorical_distribution,
    plot_continuous_distribution,
)

from plotly import graph_objects as go

from shapash.style.style_utils import colors_loading, define_style, get_palette

class TestPlots(unittest.TestCase):
    @patch("shapash.plots.plot_univariate.plot_continuous_distribution")
    @patch("shapash.plots.plot_univariate.plot_categorical_distribution")
    def test_plot_distribution_1(self, mock_plot_cat, mock_plot_cont):
        df = pd.DataFrame(
            {
                "string_data": ["a", "b", "c", "d", "e", np.nan],
                "data_train_test": ["train", "train", "train", "train", "test", "test"],
            }
        )

        plot_distribution(df, "string_data", "data_train_test")
        mock_plot_cat.assert_called_once()
        self.assertEqual(mock_plot_cont.call_count, 0)

    @patch("shapash.plots.plot_univariate.plot_continuous_distribution")
    @patch("shapash.plots.plot_univariate.plot_categorical_distribution")
    def test_plot_distribution_2(self, mock_plot_cat, mock_plot_cont):
        df = pd.DataFrame(
            {"int_data": list(range(300)), "data_train_test": ["train", "train", "train", "train", "test"] * 60}
        )

        plot_distribution(df, "int_data", "data_train_test")
        mock_plot_cont.assert_called_once()
        self.assertEqual(mock_plot_cat.call_count, 0)

    @patch("shapash.plots.plot_univariate.plot_continuous_distribution")
    @patch("shapash.plots.plot_univariate.plot_categorical_distribution")
    def test_plot_distribution_3(self, mock_plot_cat, mock_plot_cont):
        df = pd.DataFrame(
            {
                "int_cat_data": [10, 10, 20, 20, 20, 10],
                "data_train_test": ["train", "train", "train", "train", "test", "test"],
            }
        )

        plot_distribution(df, "int_cat_data", "data_train_test")
        mock_plot_cat.assert_called_once()
        self.assertEqual(mock_plot_cont.call_count, 0)

    def test_plot_continuous_distribution_1(self):
        df = pd.DataFrame(
            {
                "int_data": [10, 20, 30, 40, 50],
            }
        )
        fig = plot_continuous_distribution(df, "int_data")
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1
        assert fig.data[0].type == "scatter"

    def test_plot_continuous_distribution_2(self):
        df = pd.DataFrame(
            {
                "int_data": [10, 20, 30, 40, 50, 30, 20, 0, 10, 20],
                "data_train_test": ["train", "train", "train", "train", "train", "test", "test", "test", "test", "test"],
            }
        )
        fig = plot_continuous_distribution(df, "int_data", "data_train_test")
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2
        assert fig.data[0].type == "scatter"
        assert fig.data[1].type == "scatter"

    def test_plot_continuous_distribution_high_cardinality_with_colors_dict(self):
        df = pd.DataFrame(
            {
                "int_data": np.arange(201),
                "data_train_test": ["train", "test"] * 100 + ["train"],
            }
        )

        fig = plot_continuous_distribution(
            df,
            "int_data",
            hue="data_train_test",
            colors_dict={"train": "red", "test": "blue"},
        )

        assert len(fig.data) == 2
        assert {trace.name: trace.line.color for trace in fig.data} == {"train": "red", "test": "blue"}
        assert min(trace.x[0] for trace in fig.data) == 2
        assert max(trace.x[-1] for trace in fig.data) == 198

    def test_plot_continuous_distribution_uses_palette_colors(self):
        """Without explicit colors, levels take the palette's discrete colors, the same on every call."""
        discrete = colors_loading()["default"]["interaction_discrete"]
        df = pd.DataFrame({"int_data": np.arange(40), "data_train_test": ["train", "test"] * 20})

        fig = plot_continuous_distribution(df, "int_data", hue="data_train_test")
        again = plot_continuous_distribution(df, "int_data", hue="data_train_test")

        assert [trace.line.color for trace in fig.data] == discrete[:2]
        assert [trace.line.color for trace in again.data] == discrete[:2]

    def test_plot_categorical_distribution_uses_palette_colors(self):
        """Without explicit colors, bars take the palette's discrete colors, with or without hue."""
        discrete = colors_loading()["blues"]["interaction_discrete"]
        df = pd.DataFrame({"int_data": [0, 0, 0, 1, 1, 0], "data_train_test": ["train"] * 4 + ["test"] * 2})

        fig = plot_categorical_distribution(df, "int_data", "data_train_test", palette_name="blues")
        no_hue = plot_categorical_distribution(df, "int_data", palette_name="blues")

        assert [trace.marker.color for trace in fig.data] == discrete[:2]
        assert no_hue.data[0].marker.color == discrete[0]

    def test_plot_distribution_hue_colors(self):
        """hue_colors sets the color of each level, for continuous and categorical features alike."""
        hue_colors = {"train": "rgb(1, 2, 3)", "test": "rgb(4, 5, 6)"}
        continuous = pd.DataFrame({"x": np.arange(40), "split": ["train", "test"] * 20})
        categorical = pd.DataFrame({"x": [0, 1] * 4, "split": ["train"] * 4 + ["test"] * 4})

        fig_cont = plot_distribution(continuous, "x", hue="split", hue_colors=hue_colors)
        fig_cat = plot_distribution(categorical, "x", hue="split", hue_colors=hue_colors)

        assert {trace.name: trace.line.color for trace in fig_cont.data} == hue_colors
        assert {trace.name: trace.marker.color for trace in fig_cat.data} == hue_colors

    def test_plot_distribution_style_from_colors_dict(self):
        """A full style passed as colors_dict sets the title, and hue_colors wins over a level color in it."""
        style = define_style(get_palette("blues"))
        style["dict_title"]["font"]["color"] = "rgb(7, 8, 9)"
        style["train"] = "rgb(0, 0, 0)"
        df = pd.DataFrame({"x": np.arange(40), "split": ["train", "test"] * 20})

        fig = plot_distribution(df, "x", hue="split", colors_dict=style, hue_colors={"train": "rgb(1, 2, 3)"})

        assert fig.layout.title.font.color == "rgb(7, 8, 9)"
        colors = {trace.name: trace.line.color for trace in fig.data}
        assert colors["train"] == "rgb(1, 2, 3)"
        assert colors["test"] in style["interactions_discrete_colors"]
        assert "train" not in define_style(get_palette("blues"))

    def test_plot_distribution_cycles_palette_colors(self):
        """More levels than discrete colors reuse the colors in turn."""
        discrete = colors_loading()["default"]["interaction_discrete"]
        levels = [f"l{i}" for i in range(len(discrete) + 1)]
        df = pd.DataFrame({"int_data": [0, 1] * len(levels), "level": levels * 2})

        fig = plot_categorical_distribution(df, "int_data", "level", nb_hue_max=len(levels))

        assert fig.data[-1].marker.color == discrete[0]

    def test_plot_continuous_distribution_skips_a_constant_group(self):
        df = pd.DataFrame(
            {
                "feature": list(range(64)) + [0.1] * 64,
                "split": ["train"] * 64 + ["test"] * 64,
            }
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = plot_continuous_distribution(df, "feature", "split")
        self.assertIsInstance(fig, go.Figure)
        self.assertEqual([trace.name for trace in fig.data], ["train"])
        self.assertTrue(any("test" in str(item.message) for item in caught))

    def test_plot_continuous_distribution_returns_none_when_every_group_is_constant(self):
        df = pd.DataFrame(
            {
                "feature": [1.0] * 8 + [2.0] * 8,
                "split": ["train"] * 8 + ["test"] * 8,
            }
        )
        fig = plot_continuous_distribution(df, "feature", "split")
        self.assertIsNone(fig)

    def test_plot_continuous_distribution_skips_a_constant_series(self):
        df = pd.DataFrame({"feature": [0.1] * 8})
        fig = plot_continuous_distribution(df, "feature")
        self.assertIsNone(fig)

    def test_plot_categorical_distribution_1(self):
        df = pd.DataFrame(
            {"int_data": [0, 0, 0, 1, 1, 0], "data_train_test": ["train", "train", "train", "train", "test", "test"]}
        )

        fig = plot_categorical_distribution(df, "int_data", "data_train_test")

        assert len(fig.data) == 2
        assert fig.data[0].type == "bar"
        assert fig.data[1].type == "bar"
        assert len(fig.data[0]['x']) == 2

    def test_plot_categorical_distribution_no_hue(self):
        """
        Test that the plot can be generated without a hue/col_splitter column.
        """
        df = pd.DataFrame({"int_data": [0, 0, 0, 1, 1, 0]})

        fig = plot_categorical_distribution(df, "int_data")

        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1
        assert fig.data[0].type == "bar"
        assert len(fig.data[0]["x"]) == 2

    def test_plot_categorical_distribution_2(self):
        df = pd.DataFrame(
            {"int_data": [0, 0, 0, 1, 1, 0], "data_train_test": ["train", "train", "train", "train", "train", "train"]}
        )

        fig = plot_categorical_distribution(df, "int_data", "data_train_test")

        assert len(fig.data) == 1
        assert fig.data[0].type == "bar"
        assert len(fig.data[0]['x']) == 2

    def test_plot_categorical_distribution_3(self):
        """
        Test merging small categories into 'other' category
        """
        df = pd.DataFrame(
            {
                "int_data": [
                    0,
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                    2,
                    2,
                    3,
                    3,
                    3,
                    4,
                    4,
                    4,
                    5,
                    5,
                    5,
                    6,
                    6,
                    6,
                    7,
                    7,
                    7,
                    8,
                    8,
                    8,
                    9,
                    10,
                    11,
                ],
                "data_train_test": ["train"] * 30,
            }
        )

        fig = plot_categorical_distribution(df, "int_data", "data_train_test", nb_cat_max=7)

        assert len(fig.data) == 1
        assert fig.data[0].type == "bar"
        assert len(fig.data[0]['x']) == 8

    def test_plot_categorical_distribution_4(self):
        """
        Test merging small categories into 'other' category
        """
        df = pd.DataFrame(
            {
                "int_data": [
                    0,
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                    2,
                    2,
                    3,
                    3,
                    3,
                    4,
                    4,
                    4,
                    5,
                    5,
                    5,
                    6,
                    6,
                    6,
                    7,
                    7,
                    7,
                    8,
                    8,
                    8,
                    9,
                    10,
                    11,
                ],
                "data_train_test": ["train"] * 20 + ["test"] * 10,
            }
        )

        fig = plot_categorical_distribution(df, "int_data", "data_train_test", nb_cat_max=7)

        # Number of bars (multiplied by two as we have train + test for each cat)
        assert len(fig.data) == 2
        assert fig.data[0].type == "bar"
        assert fig.data[1].type == "bar"
        assert len(fig.data[0]['x']) == 8

    def test_plot_categorical_distribution_5(self):
        """
        Test merging small categories into 'other' category
        """
        df = pd.DataFrame({"int_data": [k for k in range(10) for _ in range(k)], "data_train_test": ["train"] * 45})

        fig = plot_categorical_distribution(df, "int_data", "data_train_test", nb_cat_max=7)

        assert len(fig.data) == 1
        assert fig.data[0].type == "bar"
        assert len(fig.data[0]['x']) == 8

    def test_plot_categorical_distribution_6(self):
        """
        Test merging small categories into 'other' category
        """
        df = pd.DataFrame(
            {
                "int_data": [k for k in range(10) for _ in range(k)],
                "data_train_test": ["train"] * 10 + ["test"] * 10 + ["train"] * 25,
            }
        )

        fig = plot_categorical_distribution(df, "int_data", "data_train_test", nb_cat_max=7)

        # Number of bars (multiplied by two as we have train + test for each cat)
        assert len(fig.data) == 2
        assert fig.data[0].type == "bar"
        assert fig.data[1].type == "bar"
        assert len(fig.data[0]['x']) == 8
