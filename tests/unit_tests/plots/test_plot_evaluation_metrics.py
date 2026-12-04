import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

import shapash.plots.plot_evaluation_metrics as evaluation_metrics
from shapash.style.style_utils import define_style, get_palette, resolve_colors


def _patch_cluster_geometry(monkeypatch, polygon):
    monkeypatch.setattr(evaluation_metrics, "move_points_towards_centroid", lambda points, *_args, **_kwargs: points)
    monkeypatch.setattr(evaluation_metrics, "compute_concave_hull", lambda *_args, **_kwargs: polygon)
    monkeypatch.setattr(evaluation_metrics, "smooth_polygon_contour", lambda shape: shape)
    monkeypatch.setattr(
        evaluation_metrics,
        "expand_polygons_independently",
        lambda polygons, *_args, **_kwargs: (polygons, np.ones(len(polygons))),
    )
    monkeypatch.setattr(evaluation_metrics, "scale_points_within_cluster", lambda points, *_args: points)


def _plot_one_cluster(monkeypatch, style_dict, active_cluster=None):
    projections = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    _patch_cluster_geometry(monkeypatch, Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]))
    return evaluation_metrics.plot_clustering_by_explainability(
        values_to_project=pd.DataFrame(index=range(len(projections))),
        hv_text={"clusters": ["cluster detail"], "points": [["point"] * len(projections)]},
        color_value=[pd.DataFrame({"color": [0.0, 0.25, 0.75, 1.0]})],
        projections=projections,
        labels=np.zeros(len(projections), dtype=int),
        centers=np.array([[0.5, 0.5]]),
        style_dict=style_dict,
        show_clusters=True,
        active_cluster=active_cluster,
    )


def test_plot_clustering_by_explainability_draws_clusters_when_enabled(monkeypatch):
    fig = _plot_one_cluster(monkeypatch, define_style(get_palette("default")))

    assert len(fig.data) == 2
    assert fig.data[0].fill == "toself"
    assert fig.data[0].name == "Cluster 0"
    assert fig.data[1].mode == "markers"


@pytest.mark.parametrize(("active_cluster", "state"), [(0, "active"), (None, "inactive")])
def test_plot_clustering_by_explainability_uses_palette_cluster_colors(monkeypatch, active_cluster, state):
    """The selected cluster and the other ones take the palette's clustering colors, overrides included."""
    style_dict = define_style(resolve_colors("default", {"clustering": {f"{state}_fill": "#00ff00"}}))

    fig = _plot_one_cluster(monkeypatch, style_dict, active_cluster=active_cluster)

    assert fig.data[0].fillcolor == "rgb(0, 255, 0)"
    assert fig.data[0].line.color == get_palette("default")["clustering"][f"{state}_line"]


def test_prediction_regression_plot_trims_outliers_above_500_rows():
    rng = np.random.default_rng(0)
    index = pd.RangeIndex(501)
    y_target = pd.DataFrame({"target": 10 + rng.normal(size=len(index))}, index=index)
    y_pred = pd.DataFrame({"target": y_target["target"] + rng.normal(0, 0.1, size=len(index))}, index=index)
    prediction_error = ((y_target - y_pred).abs() / y_target).rename(columns={"target": "error"})

    fig, _ = evaluation_metrics._prediction_regression_plot(
        y_target=y_target,
        y_pred=y_pred,
        prediction_error=prediction_error,
        list_ind=index.tolist(),
        style_dict=define_style(get_palette("default")),
        round_digit=2,
    )

    assert len(fig.data[1].x) < len(index)


def test_plot_errors_found_checks_the_least_confident_first():
    confidence = np.linspace(0.5, 0.995, 100)
    correct = np.ones(100, dtype=bool)
    correct[[0, 4, 8, 50]] = False  # three of the four errors are among the 10 least confident

    fig = evaluation_metrics.plot_errors_found(confidence, correct, define_style(get_palette("default")))

    curve = fig.data[0]
    assert curve.y[[0, 1, 10, 51, 100]].tolist() == [0, 25, 75, 100, 100]
    assert (
        curve.hovertext[0] == "<b>0 texts checked</b><br>0 of 4 errors found<br>Accuracy on the 100 other texts: 96.0%"
    )
    assert curve.hovertext[10] == (
        "<b>10 texts checked</b> (predicted probability up to 0.545)<br>3 of 4 errors found"
        "<br>Accuracy on the 90 other texts: 98.9%"
    )
    assert "other texts" not in curve.hovertext[100]


def test_plot_errors_found_places_points_at_whole_samples():
    correct = np.array([False, True, True, True, True, True])
    fig = evaluation_metrics.plot_errors_found(np.linspace(0.5, 1, 6), correct, define_style(get_palette("default")))
    assert fig.data[0].x[10] == pytest.approx(100 / 6)


def test_plot_calibration_matches_counts_to_bins():
    # 0.6 is an edge: it belongs to the range below it. The last value exceeds 1 as a float32 softmax can.
    confidence = np.array([0.55, 0.6, 0.85, 0.95, 0.95, 1.0000001])
    correct = np.array([True, False, True, True, True, False])
    curve = evaluation_metrics.plot_calibration(confidence, correct, define_style(get_palette("default"))).data[0]
    assert curve.x == pytest.approx([57.5, 85, 290 / 3])
    assert curve.y == pytest.approx([50, 100, 200 / 3])
    assert [text.split("<br>")[0] for text in curve.hovertext] == ["<b>2 texts</b>", "<b>1 texts</b>", "<b>3 texts</b>"]
    assert list(curve.text) == ["2", "1", "3"]
    assert curve.marker.size[2] > curve.marker.size[0] > curve.marker.size[1]


def test_plot_errors_found_needs_an_error():
    with pytest.raises(ValueError, match="no positive samples"):
        evaluation_metrics.plot_errors_found(np.ones(3), np.ones(3, dtype=bool), define_style(get_palette("default")))
