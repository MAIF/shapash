from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from plotly import graph_objs as go
from plotly.offline import plot
from plotly.subplots import make_subplots
from sklearn.calibration import calibration_curve
from sklearn.neighbors import KernelDensity

from shapash.style.style_utils import define_style, get_palette
from shapash.utils.clustering import (
    build_tsne_title,
    compute_concave_hull,
    compute_kmeans_labels,
    compute_tsne_projection,
    encode_color_value,
    expand_polygons_independently,
    move_points_towards_centroid,
    scale_points_within_cluster,
    smooth_polygon_contour,
    value_to_rgba,
)
from shapash.utils.sampling import subset_sampling
from shapash.utils.utils import adjust_title_height, truncate_str, tuning_colorscale


def _compute_lift_curve(
    y_true_binary: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    nb: int = 100,
    target_fraction: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute lift curve coordinates and the capture rate at 10% of the population.

    Parameters
    ----------
    y_true_binary : numpy.ndarray or pandas.Series
        Binary ground-truth labels where positive samples are encoded as 1.
    y_score : numpy.ndarray or pandas.Series
        Predicted scores or probabilities used to rank samples from most to least likely
        to belong to the positive class.
    nb : int, optional
        Number of evenly spaced population fractions used to evaluate the curve.
    target_fraction : float, optional
        Share of the ranked population used to compute the summary capture metric.
        The default value of ``0.1`` corresponds to the top 10% of samples.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, float]
        Population fractions, cumulative share of positives captured at each fraction,
        and the share of positives captured within the requested top fraction.

    Raises
    ------
    ValueError
        If the selected label contains no positive samples.
    ValueError
        If ``target_fraction`` is not strictly between 0 and 1.
    """
    if not 0 < target_fraction < 1:
        raise ValueError("target_fraction must be strictly between 0 and 1.")

    y_true_binary = np.asarray(y_true_binary).astype(int)
    y_score = np.asarray(y_score).astype(float)

    order = np.argsort(y_score)[::-1]
    y_sorted = y_true_binary[order]

    total_positive = y_sorted.sum()
    if total_positive == 0:
        raise ValueError("Unable to compute lift curve: no positive samples found for the selected label.")

    cum_positive = np.concatenate(([0], np.cumsum(y_sorted)))
    fractions = np.linspace(0.0, 1.0, nb + 1)
    cutoffs = np.rint(fractions * y_sorted.shape[0]).astype(int)
    cutoffs = np.clip(cutoffs, 0, y_sorted.shape[0])

    lift_curve = cum_positive[cutoffs] / total_positive

    target_count = max(1, int(round(y_sorted.shape[0] * target_fraction)))
    target_capture = cum_positive[target_count] / total_positive

    return fractions, lift_curve, target_capture


def plot_lift_curve(
    x_data: pd.DataFrame,
    y_target: pd.Series | pd.DataFrame | None,
    y_proba_values: pd.DataFrame,
    style_dict: dict[str, Any],
    selection: list[Any] | None = None,
    label_num: int | None = None,
    label_code: Any | None = None,
    label_value: Any | None = None,
    nb: int = 100,
    target_fraction: float = 0.1,
    max_points: int = 2000,
    width: int = 900,
    height: int = 600,
    file_name: str | None = None,
    auto_open: bool = False,
) -> go.Figure:
    """
    Generate a Plotly lift curve for classification probabilities.

    Parameters
    ----------
    x_data : pandas.DataFrame
        Feature dataset used to align sampling indices.
    y_target : pandas.Series, pandas.DataFrame, or None
        True target values. If None, a placeholder figure is returned.
    y_proba_values : pandas.DataFrame
        Predicted probabilities for each class.
    style_dict : dict
        Dictionary containing style settings used in Shapash plots.
        Lift curve colors can be customized through ``style_dict["lift_curve_colors"]``
        with keys ``curve``, ``random``, and ``perfect``.
    selection : list, optional
        Subset of indices to display.
    label_num : int, optional
        Numeric class index in probability columns.
    label_code : object, optional
        Class code in original target space.
    label_value : str, optional
        Human-readable label for plot subtitle.
    nb : int, optional
        Number of intervals used to compute the curve.
    target_fraction : float, optional
        Share of the ranked population used to compute the summary capture metric.
        The default value of ``0.1`` corresponds to Lift@10%.
    max_points : int, optional
        Maximum number of observations used in plot.
    width : int, optional
        Plotly figure width.
    height : int, optional
        Plotly figure height.
    file_name : str, optional
        File path to save html output.
    auto_open : bool, optional
        Whether to open the saved plot automatically.

    Returns
    -------
    go.Figure
        Plotly lift curve figure.
    """
    if y_target is None:
        fig = go.Figure()
        fig.update_layout(
            xaxis={"visible": False},
            yaxis={"visible": False},
            annotations=[
                {
                    "text": "Provide the y_target argument in the compile() method to display this plot.",
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "font": {"size": 14},
                }
            ],
        )
        return fig

    if label_num is None or label_code is None:
        raise ValueError("Label information is required to compute the lift curve.")

    list_ind, addnote = subset_sampling(x_data, selection, max_points)

    if isinstance(y_target, pd.DataFrame):
        y_true = y_target.iloc[:, 0].loc[list_ind]
    else:
        y_true = y_target.loc[list_ind]

    y_score = y_proba_values.iloc[:, label_num].loc[list_ind]
    y_true_binary = (y_true == label_code).astype(int)

    fractions, curve_values, target_capture = _compute_lift_curve(
        y_true_binary=y_true_binary,
        y_score=y_score,
        nb=nb,
        target_fraction=target_fraction,
    )

    positive_rate = y_true_binary.mean() * 100
    target_percentage = target_fraction * 100
    subtitle = f"Response: <b>{label_value}</b> - Lift@{target_percentage:g}%: <b>{target_capture:.3f}</b>"
    if addnote:
        subtitle += f" - {addnote}"

    lift_curve_colors = style_dict.get("lift_curve_colors", {})
    lift_curve_color = lift_curve_colors.get("curve", style_dict["prediction_plot"][1])
    random_model_color = lift_curve_colors.get("random", style_dict["prediction_plot"][0])
    perfect_model_color = lift_curve_colors.get("perfect", style_dict["dict_stability_bar_colors"][0])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=100 * fractions,
            y=curve_values,
            mode="lines",
            name="Lift curve",
            line={"color": lift_curve_color, "width": 3},
            hovertemplate="Population: %{x:.1f}%<br>Positives captured: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 1],
            mode="lines",
            name="Random model",
            line={"color": random_model_color, "dash": "dot", "width": 2},
            hovertemplate="Population: %{x:.1f}%<br>Positives captured: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, positive_rate, 100],
            y=[0, 1, 1],
            mode="lines",
            name="Perfect model",
            line={"color": perfect_model_color, "dash": "dash", "width": 2},
            hovertemplate="Population: %{x:.1f}%<br>Positives captured: %{y:.3f}<extra></extra>",
        )
    )

    title = "Lift Curve"
    title += f"<br><sup>{subtitle}</sup>"
    dict_t = style_dict["dict_title"] | {"text": title, "y": adjust_title_height(height)}
    dict_xaxis = style_dict["dict_xaxis"] | {"text": "Share of population targeted (%)"}
    dict_yaxis = style_dict["dict_yaxis"] | {"text": "Share of positives captured"}

    fig.update_layout(
        template="none",
        title=dict_t,
        width=width,
        height=height,
        xaxis_title=dict_xaxis,
        yaxis_title=dict_yaxis,
        hovermode="closest",
    )

    fig.update_yaxes(range=[0, 1.05], automargin=True)
    fig.update_xaxes(range=[0, 100], automargin=True)

    if file_name:
        plot(fig, filename=file_name, auto_open=auto_open)

    return fig


def _plot_against_diagonal(
    curve: go.Scatter, diagonal_name: str, title: str, xaxis: str, yaxis: str, style_dict: dict[str, Any], height: int
) -> go.Figure:
    """Draw a curve in percent on both axes, with the diagonal as its reference."""
    diagonal = go.Scatter(
        x=[0, 100],
        y=[0, 100],
        mode="lines",
        name=diagonal_name,
        line={"color": "rgb(150, 150, 150)", "dash": "dot", "width": 2},
        hoverinfo="skip",
    )
    curve.update(line={"color": style_dict["lift_curve_colors"]["curve"], "width": 2}, hoverinfo="text")
    fig = go.Figure([curve, diagonal])
    fig.update_layout(
        template="none",
        height=height,
        # On the left: plotly's toolbar covers a centred title on a half-width figure.
        title=style_dict["dict_title"]
        | {"text": title, "x": 0, "xref": "paper", "xanchor": "left", "y": 0.95, "font": {"size": 16}},
        xaxis_title=style_dict["dict_xaxis"] | {"text": xaxis},
        yaxis_title=style_dict["dict_yaxis"] | {"text": yaxis},
        hovermode="closest",
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        margin={"l": 60, "r": 20, "t": 80, "b": 60},
    )
    fig.update_xaxes(range=[0, 103], gridcolor="rgb(235, 235, 235)", automargin=True)
    fig.update_yaxes(range=[0, 105], gridcolor="rgb(235, 235, 235)", automargin=True)
    return fig


def plot_calibration(
    confidence: np.ndarray, correct: np.ndarray, style_dict: dict[str, Any], n_bins: int = 10, height: int = 450
) -> go.Figure:
    """
    Plot the accuracy of the predictions against their predicted probability.

    Parameters
    ----------
    confidence : numpy.ndarray
        Probability of the predicted class, per sample.
    correct : numpy.ndarray
        Whether each prediction is right (boolean).
    style_dict : dict
        Dictionary containing style settings used in Shapash plots.
    n_bins : int, optional
        Number of probability ranges of equal width between 0 and 1. Empty ones are not drawn.
    height : int, optional
        Plotly figure height.

    Returns
    -------
    go.Figure
        One point per range, with its number of samples, and the diagonal of a perfect calibration.
    """
    confidence = np.clip(confidence, 0, 1)  # a float32 softmax can exceed 1 by rounding
    accuracy, mean_confidence = calibration_curve(correct.astype(int), confidence, n_bins=n_bins)
    # calibration_curve() does not return the size of its bins: same edges, right side included.
    counts = np.bincount(np.searchsorted(np.linspace(0, 1, n_bins + 1)[1:-1], confidence))
    counts = counts[counts > 0]
    curve = go.Scatter(
        x=100 * mean_confidence,
        y=100 * accuracy,
        mode="markers+text",
        name="Model",
        marker={"size": 6 + 12 * np.sqrt(counts / counts.max())},
        text=[f"{count:,}" for count in counts],
        textposition="top center",
        cliponaxis=False,
        hovertext=[
            f"<b>{count} texts</b><br>Mean predicted probability: {prob:.1%}<br>Accuracy: {acc:.1%}"
            for count, prob, acc in zip(counts, mean_confidence, accuracy, strict=True)
        ],
    )
    return _plot_against_diagonal(
        curve,
        "Perfect calibration",
        "Calibration",
        "Mean predicted probability (%)",
        "Accuracy (%)",
        style_dict,
        height,
    )


def plot_errors_found(
    confidence: np.ndarray, correct: np.ndarray, style_dict: dict[str, Any], height: int = 450
) -> go.Figure:
    """
    Plot the share of errors found by checking predictions by hand, the lowest predicted probabilities first.

    Parameters
    ----------
    confidence : numpy.ndarray
        Probability of the predicted class, per sample.
    correct : numpy.ndarray
        Whether each prediction is right (boolean). At least one has to be wrong.
    style_dict : dict
        Dictionary containing style settings used in Shapash plots.
    height : int, optional
        Plotly figure height.

    Returns
    -------
    go.Figure
        Curve of the errors found against the samples checked, with the result of a random order.

    Raises
    ------
    ValueError
        If every prediction is right.
    """
    fractions, found, _ = _compute_lift_curve(y_true_binary=~correct, y_score=-confidence)
    n_samples, n_errors = len(correct), int((~correct).sum())
    n_checked = np.rint(fractions * n_samples).astype(int)
    n_found = np.rint(found * n_errors).astype(int)
    # Highest probability among the checked samples: the threshold below which predictions are sent to a check.
    threshold = np.sort(confidence)[np.maximum(n_checked, 1) - 1]
    n_left = n_samples - n_checked
    accuracy_left = 1 - (n_errors - n_found) / np.maximum(n_left, 1)
    hover = [
        f"<b>{checked} texts checked</b>"
        + (f" (predicted probability up to {limit:.3f})" if checked else "")
        + f"<br>{errors} of {n_errors} errors found"
        + (f"<br>Accuracy on the {left} other texts: {accuracy:.1%}" if left else "")
        for checked, limit, errors, left, accuracy in zip(
            n_checked, threshold, n_found, n_left, accuracy_left, strict=True
        )
    ]
    curve = go.Scatter(
        x=100 * n_checked / n_samples,  # the fractions, rounded to whole samples
        y=100 * found,
        mode="lines",
        name="Lowest probability first",
        hovertext=hover,
    )
    fig = _plot_against_diagonal(
        curve,
        "In random order",
        "Errors found by checking",
        "Texts checked (%)",
        "Errors found (%)",
        style_dict,
        height,
    )
    return fig.update_layout(hovermode="x")


def plot_scatter_prediction(
    x_data: pd.DataFrame,
    y_pred: pd.DataFrame,
    y_proba_values: pd.DataFrame | None,
    y_target: pd.DataFrame | None,
    prediction_error: pd.DataFrame | None,
    case: Literal["classification", "regression"],
    style_dict: dict[str, Any],
    round_digit: int,
    label_dict: dict[Any, str] | None = None,
    selection: list[Any] | None = None,
    label_num: int | None = None,
    label_value: str | None = None,
    max_points: int = 2000,
    width: int = 900,
    height: int = 600,
    file_name: str | None = None,
    auto_open: bool = False,
) -> go.Figure:
    """
    Generate a scatter or violin plot of predictions versus target values to visually compare the model's predictions.

    This plot allows the user to understand the distribution of predictions in comparison to the target variable.
    With the web app, it is possible to select the wrong or correct predictions or a subset of predictions.

    Parameters
    ----------
    x_data : pandas.DataFrame
        The input dataset used for predictions. Contains feature values for each observation.
    y_pred : pandas.DataFrame
        DataFrame of predicted values generated by the model.
    y_proba_values : pandas.DataFrame or None
        Predicted probabilities for classification tasks, or None for regression.
    y_target : pandas.DataFrame or None
        DataFrame of true target values for each observation.
    prediction_error : pandas.DataFrame or None
        Prediction errors for regression tasks, or None when unavailable.
    case : str
        Defines the type of task. Accepts either "classification" or "regression".
    style_dict : dict[str, Any]
        Dictionary containing style settings (e.g., colors, title fonts, etc.) for customizing the plot.
    round_digit : int
        Number of decimal places to round numeric values in the plot.
    label_dict : dict or None, optional
        Dictionary containing labels for the target classes (classification) or other custom labels for the plot, by default None.
    selection : list or None, optional
        List of indices representing a subset of data to plot. If None, the entire dataset or a sample (based on `max_points`) is used, by default None.
    label_num : int or None, optional
        Specific numeric label for filtering or categorizing the dataset, by default None.
    label_value : str or None, optional
        Specific string label for filtering or categorizing the dataset, by default None.
    max_points : int, optional
        Maximum number of data points to plot. If the dataset exceeds this number, a random sample is selected, by default 2000.
    width : int, optional
        Width of the plot, by default 900.
    height : int, optional
        Height of the plot, by default 600.
    file_name : str or None, optional
        Path to save the plot as an HTML file. If None, the plot will not be saved, by default None.
    auto_open : bool, optional
        If True, the plot will automatically open in a web browser after being generated, by default False.

    Returns
    -------
    plotly.graph_objects.Figure
        A Plotly figure object containing the scatter or violin plot of true versus predicted values.

    Raises
    ------
    ValueError
        If `case` is not one of "classification" or "regression".

    Examples
    --------
    >>> plot_scatter_prediction(
            x_data=x_data_df,
            y_pred=predictions,
            y_proba_values=proba_values,
            y_target=true_values,
            prediction_error=errors,
            case="classification",
            style_dict=style_dict,
            round_digit=2
        )
    """
    if y_target is not None:
        # Sampling
        list_ind, addnote = subset_sampling(x_data, selection, max_points)
        subtitle: str | None = None

        # Classification Case
        if case == "classification":
            fig, subtitle = _prediction_classification_plot(
                y_target, y_pred, y_proba_values, list_ind, style_dict, label_dict, label_num, label_value
            )

        # Regression Case
        elif case == "regression":
            fig, subtitle = _prediction_regression_plot(
                y_target, y_pred, prediction_error, list_ind, style_dict, round_digit
            )

        # Add traces, title and template
        title = "True Values Vs Predicted Values"
        if subtitle and addnote:
            title += "<br><sup>" + subtitle + " - " + addnote + "</sup>"
        elif subtitle:
            title += "<br><sup>" + subtitle + "</sup>"
        elif addnote:
            title += "<br><sup>" + addnote + "</sup>"
        dict_t = style_dict["dict_title"] | {"text": title, "y": adjust_title_height(height)}
        dict_xaxis = style_dict["dict_xaxis"] | {"text": truncate_str("True Values", 110)}
        dict_yaxis = style_dict["dict_yaxis"] | {"text": "Predicted Values"}

        fig.update_traces(marker={"size": 10, "opacity": 0.8, "line": {"width": 0.8, "color": "white"}})

        fig.update_layout(
            template="none",
            title=dict_t,
            width=width,
            height=height,
            xaxis_title=dict_xaxis,
            yaxis_title=dict_yaxis,
            hovermode="closest",
        )

        fig.update_yaxes(automargin=True)
        fig.update_xaxes(automargin=True)
        if file_name:
            plot(fig, filename=file_name, auto_open=auto_open)

    else:
        fig = go.Figure()
        fig.update_layout(
            xaxis={"visible": False},
            yaxis={"visible": False},
            annotations=[
                {
                    "text": "Provide the y_target argument in the compile() method to display this plot.",
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "font": {"size": 14},
                }
            ],
        )

    return fig


def _prediction_classification_plot(
    y_target: pd.DataFrame,
    y_pred: pd.DataFrame,
    y_proba_values: pd.DataFrame,
    list_ind: list[Any] | np.ndarray,
    style_dict: dict[str, Any],
    label_dict: dict[Any, str] | None,
    label_num: int | None,
    label_value: str | None,
) -> tuple[go.Figure, str]:
    """
    _prediction_classification_plot displays a Plotly violin plot of predictions in comparison to the target variable.

    This plot represents Trues Values versus Predicted Values.

    This plot allows the user to understand the distribution of predictions in comparison to the target variable.
    With the web app, it is possible to select the wrong or correct predictions or a subset of predictions.

    Parameters
    ----------
    y_target : pandas.DataFrame
        DataFrame containing the true target values for each observation.
    y_pred : pandas.DataFrame
        DataFrame containing the predicted class labels for each observation.
    y_proba_values : pandas.DataFrame
        DataFrame containing the predicted probabilities for each observation, with one column per class.
    list_ind : list or numpy.ndarray
        List of indices representing the subset of data points to be plotted.
    style_dict : dict[str, Any]
        Dictionary containing styling options (e.g., colors, line styles) for the plot.
    label_dict : dict or None
        Dictionary mapping the target class labels to human-readable names, used for the x-axis.
    label_num : int or None
        Index of the class in `y_proba_values` to plot the probability values for (e.g., 0 for class 0, 1 for class 1, etc.).
    label_value : str or None
        The human-readable name of the class corresponding to `label_num`, used in the plot's subtitle.

    Returns
    -------
    fig : plotly.graph_objects.Figure
        The Plotly figure containing the violin and scatter plot of predictions.
    subtitle : str
        A subtitle for the plot, providing additional information about the plotted class.

    Raises
    ------
    Exception
        Raised if `label_num` or `label_value` is not provided or invalid.

    Notes
    -----
    - Correct predictions are marked in one color, and incorrect predictions are marked in another.
    - Hovering over a data point reveals detailed information about that observation, including predicted value, true value, and prediction class.
    - The x-axis can be customized to display class labels if `label_dict` is provided.
    """
    fig = go.Figure()

    if label_num is None or label_value is None:
        raise Exception({"message": "Label not found"})

    # predict
    if y_proba_values is not None:
        # Assign proba values of the target
        y_proba_values["proba_target"] = y_proba_values.iloc[:, label_num]
        y_proba_values = y_proba_values[["proba_target"]]
        # Proba subset:
        y_proba_values = y_proba_values.loc[list_ind, :]
        target = y_target.loc[list_ind, :]
        y_pred = y_pred.loc[list_ind, :]
        df_pred = pd.concat(
            [y_proba_values.reset_index(), y_pred.reset_index(drop=True), target.reset_index(drop=True)], axis=1
        )
        df_pred.set_index(df_pred.columns[0], inplace=True)
        df_pred.columns = ["proba_values", "predict_class", "target"]
        df_pred["wrong_predict"] = 1
        df_pred.loc[(df_pred["predict_class"] == df_pred["target"]), "wrong_predict"] = 0
        subtitle = f"Response: <b>{label_value}</b>"

    # Plot distribution
    fig.add_trace(
        go.Violin(
            x=df_pred["target"].values.flatten(),
            y=df_pred["proba_values"].values.flatten(),
            points=False,
            legendgroup="M",
            scalegroup="M",
            name="Correct Prediction",
            line_color=style_dict["violin_area_classif"][1],
            pointpos=-0.1,
            showlegend=False,
            jitter=0.075,
            meanline_visible=True,
            spanmode="hard",
            customdata=df_pred["proba_values"].index.values.tolist(),
            scalemode="count",
        )
    )

    # Plot points depending if wrong or correct prediction
    df_correct_predict = df_pred[(df_pred["wrong_predict"] == 0)]
    df_wrong_predict = df_pred[(df_pred["wrong_predict"] == 1)]
    hv_text_correct_predict = [
        f"Id: {x}<br />Predicted Values: {y:.3f}<br />Predicted class: {w}<br />True Values: {z}<br />"
        for x, y, w, z in zip(
            df_correct_predict.index,
            df_correct_predict.proba_values.values.round(3).flatten(),
            df_correct_predict.predict_class.values.flatten(),
            df_correct_predict.target.values.flatten(),
            strict=False,
        )
    ]
    hv_text_wrong_predict = [
        f"Id: {x}<br />Predicted Values: {y:.3f}<br />Predicted class: {w}<br />True Values: {z}<br />"
        for x, y, w, z in zip(
            df_wrong_predict.index,
            df_wrong_predict.proba_values.values.round(3).flatten(),
            df_wrong_predict.predict_class.values.flatten(),
            df_wrong_predict.target.values.flatten(),
            strict=False,
        )
    ]
    rng = np.random.default_rng(seed=79)
    fig.add_trace(
        go.Scatter(
            x=df_correct_predict["target"].values.flatten() + rng.normal(0, 0.02, len(df_correct_predict)),
            y=df_correct_predict["proba_values"].values.flatten(),
            mode="markers",
            marker_color=style_dict["prediction_plot"][1],
            showlegend=True,
            name="Correct Prediction",
            hovertext=hv_text_correct_predict,
            hovertemplate="<b>%{hovertext}</b><br />",
            customdata=df_correct_predict["proba_values"].index.values.tolist(),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df_wrong_predict["target"].values.flatten() + rng.normal(0, 0.02, len(df_wrong_predict)),
            y=df_wrong_predict["proba_values"].values.flatten(),
            mode="markers",
            marker_color=style_dict["prediction_plot"][0],
            showlegend=True,
            name="Wrong Prediction",
            hovertext=hv_text_wrong_predict,
            hovertemplate="<b>%{hovertext}</b><br />",
            customdata=df_wrong_predict["proba_values"].index.values.tolist(),
        )
    )

    fig.update_layout(violingap=0, violinmode="overlay")
    if label_dict is not None:
        fig.update_xaxes(
            tickmode="array",
            tickvals=list(df_pred["target"].unique()),
            ticktext=list(df_pred["target"].apply(lambda x: label_dict[x]).unique()),
        )
    if label_dict is None:
        fig.update_xaxes(tickvals=sorted(list(df_pred["target"].unique())))

    return fig, subtitle


def _prediction_regression_plot(
    y_target: pd.DataFrame,
    y_pred: pd.DataFrame,
    prediction_error: pd.DataFrame,
    list_ind: list[Any] | np.ndarray,
    style_dict: dict[str, Any],
    round_digit: int,
) -> tuple[go.Figure, str | None]:
    """
    _prediction_regression_plot displays a Plotly scatter plot of predictions in comparison to the target variable.

    This plot represents Trues Values versus Predicted Values.

    This plot allows the user to understand the distribution of predictions in comparison to the target variable.
    With the web app, it is possible to select the wrong or correct predictions or a subset of predictions.

    Parameters
    ----------
    y_target : pandas.DataFrame
        DataFrame containing the true target values for each observation.
    y_pred : pandas.DataFrame
        DataFrame containing the predicted values for each observation.
    prediction_error : pandas.DataFrame
        DataFrame containing the prediction error values (e.g., absolute or relative error) for each observation.
    list_ind : list or numpy.ndarray
        List of indices representing the subset of data points to be plotted.
    style_dict : dict[str, Any]
        Dictionary containing styling options (e.g., colors, line styles) for the plot.
    round_digit : int
        Number of decimal places to round the predicted values for display purposes.

    Returns
    -------
    fig : plotly.graph_objects.Figure
        The Plotly figure containing the scatter plot of predicted versus true values, with an optional density plot.
    subtitle : str or None
        A subtitle for the plot describing the type of prediction error (e.g., absolute or relative).

    Raises
    ------
    Exception
        If certain required values for the plot (e.g., prediction errors) are missing or invalid.

    Notes
    -----
    - The plot is created by first calculating the prediction error and categorizing it into bins. The color of each point reflects the size of the error.
    - If the target distribution has a large number of points, the function applies outlier trimming (removes extreme points) to focus on the bulk of the data.
    - A density plot is added as a background to the scatter plot to show the distribution of the true values.
    - The scatter plot includes hover text that displays detailed information for each point, such as the ID, true value, predicted value, and prediction error.
    - The x- and y-axes are automatically scaled to match the range of the true and predicted values.
    - A diagonal reference line (y = x) is included to indicate the ideal case where predictions exactly match the true values.
    """
    fig = go.Figure()

    subtitle = None
    if prediction_error is not None:
        if (y_target == 0).any().iloc[0]:
            subtitle = "Prediction Error = abs(True Values - Predicted Values)"
        else:
            subtitle = "Prediction Error = abs(True Values - Predicted Values) / True Values"
        df_equal_bins = prediction_error.describe(percentiles=np.arange(0.1, 1, 0.1).tolist())
        equal_bins = df_equal_bins.loc[~df_equal_bins.index.isin(["count", "mean", "std"])].values
        equal_bins = np.unique(equal_bins)
        bins_list = [i for i in equal_bins]
        values = pd.DataFrame(pd.cut([val[0] for val in prediction_error.values], bins=bins_list, labels=False))
        col_scale, _, _ = tuning_colorscale(
            init_colorscale=style_dict["init_contrib_colorscale"], values=values, keep_quantile=(0.05, 0.95)
        )

        y_target = y_target.loc[list_ind]
        if len(y_target) > 500:
            lower_quantile = y_target.iloc[:, 0].quantile(0.005)
            upper_quantile = y_target.iloc[:, 0].quantile(0.995)
            y_target_tmp = y_target.iloc[:, 0][
                (y_target.iloc[:, 0] > lower_quantile) & (y_target.iloc[:, 0] < upper_quantile)
            ]
            if len(y_target_tmp) > 0.95 * len(y_target):
                y_target = y_target_tmp
            else:
                y_target_tmp = y_target.iloc[:, 0][(y_target.iloc[:, 0] < upper_quantile)]
                if len(y_target_tmp) > 0.95 * len(y_target):
                    y_target = y_target_tmp
                else:
                    y_target_tmp = y_target.iloc[:, 0][(y_target.iloc[:, 0] > lower_quantile)]
                    if len(y_target_tmp) > 0.95 * len(y_target):
                        y_target = y_target_tmp

        y_target_values = y_target.values.flatten()

        y_pred = y_pred.loc[y_target.index]
        prediction_error = np.array(prediction_error.loc[y_target.index])

        feature_values_array = y_target_values
        if len(feature_values_array) > 2:
            y_pred_flatten = y_pred.values.flatten()
            y_pred_flatten_min = min(y_pred_flatten)

            h = max(y_pred_flatten) - y_pred_flatten_min

            feature_values_min, feature_values_max = min(feature_values_array), max(feature_values_array)
            val_inter = feature_values_max - feature_values_min

            feature_np = np.array(feature_values_array)
            feature_np = feature_np[~np.isnan(feature_np)][:, None]
            kde = KernelDensity(bandwidth=val_inter / 300, kernel="epanechnikov").fit(feature_np)
            xs = np.linspace(feature_values_min, feature_values_max, 1000)
            log_dens = kde.score_samples(xs[:, None])
            y_upper = np.exp(log_dens) * h / (np.max(np.exp(log_dens)) * 3) + y_pred_flatten_min
            y_lower = np.full_like(y_upper, y_pred_flatten_min)

            # Create the density plot
            density_plot = go.Scatter(
                x=np.concatenate([xs, xs[::-1]]),
                y=np.concatenate([y_upper, y_lower[::-1]]),
                fill="toself",
                hoverinfo="none",
                showlegend=False,
                line={"color": style_dict["contrib_distribution"]},
            )
            # Add density plot
            fig.add_trace(density_plot)

        # round predict
        y_pred = y_pred.map(lambda x: round(x, round_digit))
        y_pred_flatten = y_pred.values.flatten()

        range_axis = [
            min(y_target_values.min(), y_pred_flatten.min()),
            max(y_target_values.max(), y_pred_flatten.max()),
        ]

        hv_text = [
            f"Id: {x}<br />True Values: {y:,.2f}<br />Predicted Values: {z:,.2f}<br />Prediction Error: {w:,.2f}"
            for x, y, z, w in zip(
                y_target.index, y_target_values, y_pred.values.flatten(), prediction_error.flatten(), strict=False
            )
        ]

        fig.add_scatter(
            x=y_target_values,
            y=y_pred_flatten,
            mode="markers",
            hovertext=hv_text,
            hovertemplate="<b>%{hovertext}</b><br />",
            customdata=y_pred.index.values.tolist(),
            showlegend=False,
        )

        colorpoints = pd.cut([val[0] for val in prediction_error], bins=bins_list, labels=False) / 10
        colorbar_title = "Prediction Error"
        fig.data[-1].marker.color = colorpoints.flatten()
        fig.data[-1].marker.coloraxis = "coloraxis"
        fig.layout.coloraxis.colorscale = col_scale
        fig.layout.coloraxis.colorbar = {
            "title": {"text": colorbar_title},
            "tickvals": [col_scale[0][0], col_scale[-1][0] - 0.15],
            "ticktext": [float(f"{equal_bins[0]:0.3f}"), float(f"{equal_bins[-2]:0.3f}")],
            "tickformat": ".2s",
            "yanchor": "top",
            "y": 1.1,
        }
        # Reference diagonal y = x, in data coordinates so it stays exact after zoom / autorange reset
        fig.add_trace(
            go.Scatter(
                x=range_axis,
                y=range_axis,
                mode="lines",
                line={"color": "grey", "width": 1, "dash": "dot"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.update_xaxes(range=range_axis)
        fig.update_yaxes(range=range_axis)

    return fig, subtitle


def plot_confusion_matrix(
    y_true: np.ndarray | pd.Series | list[Any],
    y_pred: np.ndarray | pd.Series | list[Any],
    colors_dict: dict[str, Any] | None = None,
    width: int = 700,
    height: int = 500,
    color_quantile_cap: float | None = None,
    palette_name: str = "default",
    file_name: str | None = None,
    auto_open: bool = False,
) -> go.Figure:
    """
    Creates an interactive confusion matrix using Plotly.

    Parameters
    ----------
    y_true : numpy.ndarray, pandas.Series, or list
        Ground truth (correct) target values.
    y_pred : numpy.ndarray, pandas.Series, or list
        Estimated targets as returned by a classifier.
    colors_dict : dict[str, Any] or None, optional
        Custom colors for the confusion matrix.
    width : int, optional
        The width of the figure in pixels.
    height : int, optional
        The height of the figure in pixels.
    color_quantile_cap : float, optional
        Upper quantile used to cap the cell color. If None (default),the full value range is used.
    palette_name : str, optional
        The color palette to use for the heatmap.
    file_name : str or None, optional
        Specify the save path of html files. If None, no file will be saved.
    auto_open : bool, optional
        Automatically open the plot.

    Returns
    -------
    go.Figure
        The generated confusion matrix as a Plotly figure.
    """
    # Create a confusion matrix as a DataFrame
    labels = sorted(set(y_true).union(set(y_pred)))
    se_y_true = pd.Series(y_true, name="Actual")
    se_y_pred = pd.Series(y_pred, name="Predicted")
    df_cm = pd.crosstab(se_y_true, se_y_pred).reindex(index=labels, columns=labels, fill_value=0)

    if colors_dict:
        style_dict = {}
        keys = ["dict_title", "init_confusion_matrix_colorscale", "dict_xaxis", "dict_yaxis"]
        if any(key not in colors_dict for key in keys):
            style_dict = define_style(get_palette(palette_name))
        style_dict.update(colors_dict)
    else:
        style_dict = define_style(get_palette(palette_name))

    init_colorscale = style_dict["init_confusion_matrix_colorscale"]
    linspace = np.linspace(0, 1, len(init_colorscale))
    col_scale = [(value, color) for value, color in zip(linspace, init_colorscale, strict=False)]

    # Convert the DataFrame to a NumPy array
    # Cast labels to strings so Plotly treats them as categories, not a continuous numeric range
    x_labels = [str(label) for label in df_cm.columns]
    y_labels = [str(label) for label in df_cm.index]
    z = df_cm.values

    title = "Confusion Matrix"
    dict_t = style_dict["dict_title"] | {"text": title, "y": adjust_title_height(height)}
    dict_xaxis = style_dict["dict_xaxis"] | {"text": se_y_pred.name}
    dict_yaxis = style_dict["dict_yaxis"] | {"text": se_y_true.name}

    # Determine if labels are numeric
    x_numeric = all(label.isdigit() for label in x_labels)
    y_numeric = all(label.isdigit() for label in y_labels)

    hv_text = [
        [f"Actual: {y}<br>Predicted: {x}<br>Count: {value}" for x, value in zip(x_labels, row, strict=False)]
        for y, row in zip(y_labels, z, strict=False)
    ]

    if not x_numeric:
        if len(x_labels) < 6:
            k = 10
        else:
            k = 6

        # Shorten labels that exceed the threshold
        x_labels = [x.replace(x[k + k // 2 : -k + k // 2], "...") if len(x) > 2 * k + 3 else x for x in x_labels]

    if not y_numeric:
        if len(y_labels) < 6:
            k = 10
        else:
            k = 6

        # Shorten labels that exceed the threshold
        y_labels = [x.replace(x[k + k // 2 : -k + k // 2], "...") if len(x) > 2 * k + 3 else x for x in y_labels]
    # Cap the cell colors at the given quantile: colors saturate at the cap,
    # while the colorbar ticks keep showing the true value range
    color_zmax = z.max()
    colorbar = None
    if color_quantile_cap is not None:
        capped_zmax = np.quantile(z, color_quantile_cap)
        if 0 < capped_zmax < color_zmax:
            colorbar = dict(
                tickmode="array",
                tickvals=np.linspace(0, capped_zmax, 6),
                ticktext=[f"{v:.0f}" for v in np.linspace(0, color_zmax, 6)],
            )
            color_zmax = capped_zmax

    # Create the heatmap using go.Heatmap
    heatmap = go.Heatmap(
        z=z,
        x=x_labels,
        y=y_labels,
        colorscale=col_scale,
        zmin=0,
        zmax=color_zmax,
        colorbar=colorbar,
        hovertext=hv_text,
        hovertemplate="%{hovertext}<extra></extra>",
        showscale=True,
    )
    fig = go.Figure(data=[heatmap])

    # Add cell annotations positioned by index, not label: on a category axis a
    # numeric looking label could be read as a position and land off-grid
    annotations = []
    for i in range(len(y_labels)):
        for j in range(len(x_labels)):
            annotations.append(
                dict(
                    x=j,
                    y=i,
                    text=str(z[i][j]),
                    showarrow=False,
                    font=dict(color="black" if z[i][j] < color_zmax / 2 else "white"),
                )
            )

    # Update layout
    fig.update_layout(
        annotations=annotations,
        title=dict_t,
        xaxis=dict(
            title=dict_xaxis,
            tickangle=45,
            tickmode="array" if x_numeric else "linear",
            tickvals=[int(label) for label in x_labels] if x_numeric else None,
            ticktext=x_labels if x_numeric else None,
        ),
        yaxis=dict(
            title=dict_yaxis,
            autorange="reversed",  # Reverse y-axis to match conventional confusion matrix
            tickmode="array" if y_numeric else "linear",
            tickvals=[int(label) for label in y_labels] if y_numeric else None,
            ticktext=y_labels if y_numeric else None,
        ),
        width=width,
        height=height,
        margin=dict(l=150, r=20, t=100, b=70),
    )

    if file_name:
        plot(fig, filename=file_name, auto_open=auto_open)

    return fig


def plot_clustering_by_explainability(
    values_to_project: pd.DataFrame,
    hv_text: dict[str, list[Any]],
    color_value: list[pd.DataFrame],
    show_clusters: bool = True,
    show_points: bool = True,
    active_cluster: int | None = None,
    n_clusters: int = 10,
    projections: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    centers: np.ndarray | None = None,
    keep_quantile: tuple[float, float] | None = None,
    random_state: int = 79,
    marker_size: int = 10,
    style_dict: dict[str, Any] | None = None,
    opacity: float = 0.8,
    width: int = 900,
    height: int = 600,
    title: str | None = None,
    subtitle: str | None = None,
    addnote: str | None = None,
    colorbar_title: list[str] | None = None,
    file_name: str | None = None,
    auto_open: bool = False,
) -> go.Figure:
    """
    Generate a 2D scatter plot using TSNE projection of high-dimensional data.

    This visualization helps to explore data structure by reducing dimensions and highlighting clusters or relationships.
    Data points are colored according to a specified variable and include hover text for additional context.

    Parameters
    ----------
    values_to_project : pd.DataFrame
        DataFrame containing the high-dimensional data to be projected.
    hv_text : dict[str, list[Any]]
        Hover text grouped under ``points`` and ``clusters``.
    color_value : list of pandas.DataFrame
        DataFrames containing values used to determine the color of each marker.
    show_clusters : bool, optional, default=True
        Whether to display cluster boundaries on the plot.
    show_points : bool, optional, default=True
        Whether to display individual data points on the plot.
    active_cluster : int or None, optional, default=None
        Index of the cluster to highlight. If None, no cluster is highlighted.
    n_clusters : int, optional, default=10
        Number of clusters to form using KMeans clustering.
    projections : numpy.ndarray or None, optional, default=None
        Precomputed 2D TSNE projections. If None, projections will be computed within the function.
    labels : numpy.ndarray or None, optional, default=None
        Precomputed cluster label for each projection.
    centers : numpy.ndarray or None, optional, default=None
        Precomputed cluster centers.
    keep_quantile : tuple[float, float] or None, optional, default=None
        Quantiles to retain for color scaling, helping to manage outliers.
    random_state : int, optional, default=79
        Random seed for reproducibility of the TSNE projection.
    marker_size : int, optional, default=10
        Size of the data point markers in the plot.
    style_dict : dict[str, Any] or None, optional, default=None
        Resolved style, such as ``SmartExplainer.plot._style_dict``. Its ``clustering`` entry
        colors the selected cluster and the other ones. The default palette is used when None.
    opacity : float, optional, default=0.8
        Opacity of the data point markers (between 0 and 1).
    width : int, optional, default=900
        Width of the plot in pixels.
    height : int, optional, default=600
        Height of the plot in pixels.
    title : str or None, optional, default=None
        Main title of the plot.
    subtitle : str or None, optional, default=None
        Subtitle shown under the main title.
    addnote : str or None, optional, default=None
        Additional text note to be displayed.
    colorbar_title : list[str] or None, optional, default=None
        Titles for the colorbars/subplots (if applicable).
    file_name : str or None, optional, default=None
        Path to save the interactive plot as an HTML file. If None, the plot is not saved.
    auto_open : bool, optional, default=False
        Whether to open the plot automatically in a web browser after saving.

    Returns
    -------
    plotly.graph_objects.Figure
        A Plotly Figure object representing the 2D TSNE projection.

    Examples
    --------
    >>> plot_clustering_by_explainability(
            values_to_project=data,
            hv_text=hover_labels,
            color_value=cluster_labels,
            random_state=79
        )
    """
    if style_dict is None:
        style_dict = define_style(get_palette("default"))
    cluster_colors = style_dict["clustering"]

    dict_title = build_tsne_title(title, subtitle, addnote, style_dict=style_dict, height=height)

    ### Dimensional Reduction with TSNE
    if projections is None:
        projections = cast(
            np.ndarray,
            compute_tsne_projection(
                values_to_project=values_to_project,
                random_state=random_state,
            ),
        )

    if (labels is None) or (centers is None):
        labels, centers = compute_kmeans_labels(projections, n_clusters=n_clusters)

    projections_moved = move_points_towards_centroid(projections, labels, centers, factor=1.0)

    figures = []

    color_series, _, _ = encode_color_value(color_value[0].iloc[:, 0])
    colorscale, cmin, cmax = tuning_colorscale(
        init_colorscale=style_dict["init_contrib_colorscale"],
        values=pd.DataFrame(color_series),
        keep_quantile=keep_quantile,
        quantile_linearization=True,
    )
    if colorbar_title and len(colorbar_title) == 1:
        colorbar_dict = dict(title={"text": colorbar_title[0]})
    else:
        colorbar_dict = dict(title={"text": ""})

    n_figs = len(color_value)

    for i, color_value_el in enumerate(color_value, start=1):
        showscale_flag = i == 1

        ### Plotting
        fig = go.Figure()

        raw_polys = []
        centroids = []
        valid_labels = []
        cluster_color = []

        color_series, _, _ = encode_color_value(color_value_el.iloc[:, 0])
        point_values = color_series.values
        for c in sorted(np.unique(labels)):
            pts = projections_moved[labels == c]
            cluster_color.append(point_values[labels == c].mean())

            if pts.shape[0] < 3:
                continue

            poly = compute_concave_hull(pts, alpha=5)
            if poly is None:
                continue

            poly = smooth_polygon_contour(poly)

            raw_polys.append(poly)
            centroids.append(pts.mean(axis=0))
            valid_labels.append(c)

        valid_labels_array = np.array(valid_labels)
        cluster_label_to_index = {label: i for i, label in enumerate(valid_labels_array)}

        expanded_polys, scales = expand_polygons_independently(
            raw_polys,
            centroids,
            eps=0.02,
            max_iter=600,
        )

        projections_final = scale_points_within_cluster(
            projections_moved, labels, centers, scales * 0.8, cluster_label_to_index
        )

        if show_clusters:
            for c, poly in enumerate(expanded_polys):
                sx, sy = map(list, smooth_polygon_contour(poly).exterior.xy)

                # Couleurs dynamiques pour le hover
                c_n = c  # curve number
                if c_n == active_cluster:
                    fill = cluster_colors["active_fill"]
                    line_color = cluster_colors["active_line"]
                else:
                    if show_points:
                        fill = cluster_colors["inactive_fill"]
                        line_color = cluster_colors["inactive_line"]
                    else:
                        fill = value_to_rgba(float(cluster_color[c]), colorscale, float(cmin), float(cmax), alpha=0.99)
                        line_color = value_to_rgba(
                            float(cluster_color[c]), colorscale, float(cmin), float(cmax), alpha=1
                        )

                # Zone (patate)
                fig.add_trace(
                    go.Scatter(
                        x=sx,
                        y=sy,
                        fill="toself",
                        fillcolor=fill,
                        line=dict(color=line_color, width=2),
                        mode="lines",
                        hoveron="fills",
                        hoverinfo="text",
                        text=hv_text["clusters"][c],
                        hovertemplate="<b>%{text}</b><extra></extra>",
                        name=f"Cluster {c}",
                    )
                )

        # Plot parameters
        marker_dict = dict(
            size=marker_size,
            color=point_values if show_points else [cmin, cmax],
            colorscale=colorscale,
            cmin=cmin,
            cmax=cmax,
            showscale=showscale_flag,
            colorbar=colorbar_dict if showscale_flag else None,
            opacity=opacity,
        )

        # Displaying plot
        fig.add_trace(
            go.Scatter(
                x=projections_final.T[0] if show_points else [None],
                y=projections_final.T[1] if show_points else [None],
                mode="markers",
                marker=marker_dict,
                hovertext=hv_text["points"][i - 1] if show_points else None,
                hovertemplate="<b>%{hovertext}</b><br />" if show_points else None,
                name="",
                customdata=values_to_project.index.values.tolist() if show_points else None,
            )
        )

        fig.update_layout(
            template="none",
            width=(width - 100) // n_figs + 100,
            height=(height - 200) // n_figs + 200,
            hovermode="closest",
        )

        figures.append(fig)

    ### Combine all figures into a single subplot

    # Create a subplot with 1 row and N columns
    combined_fig = make_subplots(
        rows=1, cols=n_figs, subplot_titles=colorbar_title if (colorbar_title and n_figs > 1) else [""] * n_figs
    )

    # Add each figure's traces to the combined figure
    for i, fig in enumerate(figures, start=1):
        for trace in fig.data:
            combined_fig.add_trace(trace, row=1, col=i)
        # Also copy layout updates like axis titles if needed:
        combined_fig.update_xaxes(automargin=True, showticklabels=False, zeroline=False, showline=False, row=1, col=i)
        combined_fig.update_yaxes(automargin=True, showticklabels=False, zeroline=False, showline=False, row=1, col=i)

    # Optional: update global layout
    combined_fig.update_layout(
        template="none", width=width, height=(height - 200) // n_figs + 200, title=dict_title, showlegend=False
    )

    if file_name:
        plot(combined_fig, filename=file_name, auto_open=auto_open)

    return combined_fig
