"""Report runtime for text classification, rendered from an ``NlpExplanation`` alone."""

from __future__ import annotations

import re
from dataclasses import replace
from itertools import combinations
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import panel as pn

from shapash.explainer.nlp_comparison import predicted_label_idx
from shapash.explainer.nlp_explanation import WORD_AGGREGATIONS, aggregate_word_contributions
from shapash.plots.plot_confusion_matrix import plot_confusion_matrix
from shapash.plots.plot_evaluation_metrics import plot_calibration, plot_errors_found
from shapash.plots.plot_univariate import plot_distribution
from shapash.report.blocks import BaseReportBlocks, BlockContent, _title_below, block
from shapash.report.common import VarType
from shapash.report.data_analysis import perform_univariate_dataframe_analysis
from shapash.report.panel_support import _coerce_viewable, build_plotly_pane
from shapash.report.validation import stats_to_table
from shapash.style.style_utils import define_style, resolve_colors
from shapash.webapp.utils.dash_to_html import dash_component_to_html

if TYPE_CHECKING:
    from shapash.explainer.nlp_explanation import NlpExplanation

NO_GROUND_TRUTH = (
    "*Not available: this explanation has no ground truth. Pass the labels to `explain()` as `y`, "
    "or attach them with `explanation.relabelled(explanation.texts, y_true=...)`.*"
)
NO_PROBABILITIES = "*Not available: this explanation has no predicted probabilities.*"
NO_COUNTERFACTUALS = (
    "*Not computed: pass `counterfactuals=explainer.counterfactual_audit(explanation)` to `generate_report()`.*"
)
NO_NEIGHBORS = (
    "*Training examples not computed: pass `neighbors=explainer.neighbor_audit(explanation)` to `generate_report()`.*"
)
SELECTIONS = ("misclassified", "confident", "uncertain", "prototype", "first")
ALL_CLASSES = "All classes"
NEAR_BOTH = "Near both classes"
# Characters a table shows of one text: reviews and articles would otherwise fill the page.
_EXCERPT_WIDTH = 300


def _escape(value: Any) -> str:
    """``value`` as literal text in markdown: class names such as ``__label__1`` are not formatting."""
    return re.sub(r"([\\`*_\[\]<>~&])", r"\\\1", str(value))


def _excerpt(text: str, word: str = "") -> str:
    """At most ``_EXCERPT_WIDTH`` characters of ``text``, around the first occurrence of ``word``."""
    if len(text) <= _EXCERPT_WIDTH:
        return text
    start = max(0, text.lower().find(word.lower()) - _EXCERPT_WIDTH // 2)
    end = start + _EXCERPT_WIDTH
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def _main_classes(explanation: NlpExplanation, max_classes: int) -> list[str]:
    """The ``max_classes`` classes with the most texts, predicted or labelled, in the model's order."""
    names = list(explanation.label_to_idx)
    if len(names) <= max_classes:
        return names
    labels = explanation.y_pred.astype(str).tolist()
    if explanation.y_true is not None:
        labels += explanation.y_true.astype(str).tolist()
    counts = pd.Series(labels).value_counts().reindex(names, fill_value=0).to_numpy()
    return [names[i] for i in sorted(np.argsort(-counts, kind="stable")[:max_classes])]


def _shown_classes_note(n_shown: int, n_classes: int, which: str = "with the most texts") -> list[str]:
    """A note when only some of the classes are shown, else nothing."""
    return [f"*Showing the {n_shown} classes {which}, of {n_classes}.*"] if n_shown < n_classes else []


def _confidence(explanation: NlpExplanation) -> np.ndarray | None:
    """Top-class probability per sample, or ``None`` without probabilities."""
    return None if explanation.y_prob is None else explanation.y_prob.max(axis=1).to_numpy()


def _outcomes(explanation: NlpExplanation) -> tuple[np.ndarray, np.ndarray] | None:
    """Which predictions are right and which are wrong (labels compared as strings), or ``None``.

    Two masks rather than one: a text whose true label is missing is neither.
    """
    if explanation.y_true is None:
        return None
    correct = explanation.y_true.astype(str).to_numpy() == explanation.y_pred.astype(str).to_numpy()
    return correct, explanation.y_true.notna().to_numpy() & ~correct


def select_rows(explanation: NlpExplanation, selection: str, n: int, max_classes: int | None = None) -> list[int]:
    """Positions of the samples a report shows for ``selection``.

    Parameters
    ----------
    explanation : NlpExplanation
        The explained batch.
    selection : {"misclassified", "confident", "uncertain", "prototype", "first"}
        ``"misclassified"``: wrong predictions, most confident first when probabilities are known.
        ``"confident"`` / ``"uncertain"``: highest / lowest top-class probability.
        ``"prototype"``: for each predicted class, its most confident predictions, correct ones
        only when ground truth is known.
        ``"first"``: the first samples.
    n : int
        Maximum number of positions returned, per class for ``"prototype"``.
    max_classes : int, optional
        For ``"prototype"``, keep only the classes with the most texts. All of them by default.

    Returns
    -------
    list[int]
        Positional row indices.

    Raises
    ------
    ValueError
        If ``selection`` is unknown, or needs ground truth or probabilities the explanation lacks.
    """
    if selection not in SELECTIONS:
        raise ValueError(f"Unknown selection {selection!r}. Choose one of {SELECTIONS}.")
    rows = np.arange(explanation.n_samples)
    if selection == "first":
        return rows[:n].tolist()

    confidence = _confidence(explanation)
    outcomes = _outcomes(explanation)
    if selection == "misclassified":
        if outcomes is None:
            raise ValueError("selection='misclassified' needs ground truth (y_true).")
        rows = rows[outcomes[1]]
        if confidence is not None:
            rows = rows[np.argsort(-confidence[rows], kind="stable")]
        return rows[:n].tolist()

    if confidence is None:
        raise ValueError(f"selection={selection!r} needs predicted probabilities (y_prob).")
    if selection == "prototype":
        candidates = rows if outcomes is None else rows[outcomes[0]]
        ranked = candidates[np.argsort(-confidence[candidates], kind="stable")]
        predicted = explanation.y_pred.astype(str).to_numpy()[ranked]
        labels = _main_classes(explanation, max_classes or explanation.n_classes)
        return [int(row) for label in labels for row in ranked[predicted == label][:n]]
    order = np.argsort(confidence if selection == "uncertain" else -confidence, kind="stable")
    return order[:n].tolist()


def _check_audit(explanation: NlpExplanation, audit: pd.DataFrame | None, name: str) -> None:
    """Refuse an audit whose rows do not point at the same texts in ``explanation``."""
    if audit is None or audit.empty:
        return
    samples = audit["sample"].to_numpy()
    if (
        samples.max() >= explanation.n_samples
        or (explanation.texts.iloc[samples].astype(str).to_numpy() != audit["text"].to_numpy()).any()
    ):
        raise ValueError(f"`{name}` was computed on other texts than this explanation's.")


def _top_two(explanation: NlpExplanation) -> tuple[np.ndarray, np.ndarray] | None:
    """Two most probable classes per sample, ``(n, 2)`` sorted by index, and the gap between them.

    ``None`` without one probability column per class.
    """
    names = list(explanation.label_to_idx)
    if explanation.y_prob is None or len(names) < 2 or [str(c) for c in explanation.y_prob.columns] != names:
        return None
    prob = explanation.y_prob.to_numpy(dtype=float)
    ranked = np.sort(prob, axis=1)
    return np.sort(np.argsort(-prob, axis=1, kind="stable")[:, :2], axis=1), ranked[:, -1] - ranked[:, -2]


def _tabs(panels: dict[str, Any]) -> pn.Tabs:
    """One tab per entry of ``panels``.

    Tabs rather than a select widget: tabs switch in the browser, while an embedded select stores
    every combination of every select in the report, which multiplies the file size.
    """
    return pn.Tabs(
        *[(name, _coerce_viewable(item)) for name, item in panels.items()],
        sizing_mode="stretch_width",
        stylesheets=[".bk-headers-wrapper { flex-wrap: wrap; }"],  # tabs past the first line are hidden otherwise
    )


def _table(df: pd.DataFrame) -> pn.pane.DataFrame:
    """Full-width table without its index."""
    return pn.pane.DataFrame(df, index=False, sizing_mode="stretch_width")


def _behind_button(panel: pn.viewable.Viewable, name: str) -> pn.Column:
    """``panel``, hidden until the button called ``name`` is pressed. Runs in the browser, without a server."""
    panel.visible = False
    button = pn.widgets.Toggle(name=name, value=False, width=160)
    button.jslink(panel, value="visible")
    return pn.Column(button, panel, sizing_mode="stretch_width")


class NlpReportBlocks(BaseReportBlocks):
    """Report blocks for a text classification :class:`~shapash.explainer.nlp_explanation.NlpExplanation`.

    Needs no model: every block reads the explanation, so a report can be built from a file
    reloaded with :meth:`~shapash.explainer.nlp_explanation.NlpExplanation.load`.

    Parameters
    ----------
    explanation : NlpExplanation
        The explained batch to report on.
    palette_name : str, default="default"
        Shapash palette used by the distribution plots.
    counterfactuals : pandas.DataFrame, optional
        Result of :meth:`~shapash.explainer.nlp_explainer.NlpExplainer.counterfactual_audit`.
    neighbors : pandas.DataFrame, optional
        Result of :meth:`~shapash.explainer.nlp_explainer.NlpExplainer.neighbor_audit`.

    Raises
    ------
    ValueError
        If an audit was computed on other texts than the explanation's.
    """

    def __init__(
        self,
        explanation: NlpExplanation,
        palette_name: str = "default",
        counterfactuals: pd.DataFrame | None = None,
        neighbors: pd.DataFrame | None = None,
    ) -> None:
        super().__init__()
        _check_audit(explanation, counterfactuals, "counterfactuals")
        _check_audit(explanation, neighbors, "neighbors")
        if explanation.y_true is not None and explanation.y_true.isna().all():
            explanation = replace(explanation, y_true=None)
        self.explanation = explanation
        self.counterfactuals = counterfactuals
        self.neighbors = neighbors
        self.style_dict = define_style(resolve_colors(palette_name))
        # What performance_metrics compares: string forms, the same matching confusion_matrix() uses, on
        # the labelled texts only.
        labelled = slice(None) if explanation.y_true is None else explanation.y_true.notna()
        self.y_pred = explanation.y_pred[labelled].astype(str).tolist()
        if explanation.y_true is not None:
            self.y_test = explanation.y_true[labelled].astype(str).tolist()

    # ── helpers ─────────────────────────────────────────────────────────────────────────
    def _names(self) -> list[str]:
        """Class names in the model's order."""
        return list(self.explanation.label_to_idx)

    def _confusion(self, normalize: str | None, max_classes: int) -> list[Any]:
        """The confusion matrix, limited to the classes with the most errors when there are many."""
        cm = self.explanation.confusion_matrix()
        if normalize:
            max_classes = len(cm)  # a recall over some of the columns only would be too high
        errors = cm.sum(axis=0) + cm.sum(axis=1) - 2 * np.diag(cm)
        shown = np.sort(np.argsort(-errors, kind="stable")[:max_classes])
        labels = [self._names()[i] for i in shown]
        pane = build_plotly_pane(plot_confusion_matrix(cm[np.ix_(shown, shown)], labels, normalize=normalize, title=""))
        pane.height = max(450, 28 * len(labels) + 200)
        return [pane, *_shown_classes_note(len(labels), len(cm), "with the most errors")]

    def _neighbor_table(self, row: int, n: int = 3) -> list[Any]:
        """The ``n`` training examples nearest to a sample, or nothing when it was not audited."""
        if self.neighbors is None:
            return []
        found = self.neighbors[self.neighbors["sample"] == row].nsmallest(n, "rank")
        if found.empty:
            return []
        table = pd.DataFrame(
            {
                "Nearest training examples": found["neighbor_text"].map(_excerpt),
                "Label": found["neighbor_label"],
                "Similarity": found["score"].map("{:.3f}".format),
            }
        )
        return [_table(table)]

    def _neighbor_share(self, label: np.ndarray | str) -> pd.Series:
        """Share of each audited sample's neighbours labelled ``label``: one class, or one label per sample."""
        assert self.neighbors is not None  # noqa: S101 - checked by the callers
        samples = self.neighbors["sample"].to_numpy()
        wanted = np.broadcast_to(label, self.explanation.n_samples)[samples]
        return pd.Series(self.neighbors["neighbor_label"].to_numpy() == wanted).groupby(samples).mean()

    def _neighbors_of_errors(self, true: np.ndarray, pred: np.ndarray, cells: list[tuple[str, str]]) -> list[Any]:
        """How the training examples nearest to the errors are labelled, overall and per (true, predicted) cell."""
        heading = "### Training examples nearest to the errors"
        if self.neighbors is None or self.neighbors.empty:
            return [heading, NO_NEIGHBORS]
        shares = pd.DataFrame({"pred": self._neighbor_share(pred), "true": self._neighbor_share(true)})
        right_rows, wrong_rows = _outcomes(self.explanation)  # type: ignore[misc]  # the caller has ground truth
        errors, correct = shares[wrong_rows[shares.index]], shares[right_rows[shares.index]]
        if errors.empty:
            return [heading, "*The neighbour audit covers no misclassified text.*"]

        k = int(self.neighbors["rank"].max())
        majority = k // 2 + 1
        unanimous, right = (errors["pred"] == 1).sum(), (errors["true"] > 0.5).sum()
        summary = (
            f"Of the {k} training examples nearest to a misclassified text, on average **{errors['pred'].mean():.0%}** "
            f"carry the predicted (wrong) label and **{errors['true'].mean():.0%}** the true one."
        )
        if not correct.empty:
            summary += f" For correct predictions, **{correct['pred'].mean():.0%}** carry the predicted label."
        summary += (
            f"\n\n- **{unanimous} of {len(errors)} errors ({unanimous / len(errors):.0%})**: all {k} carry the "
            "predicted label."
            f"\n- **{right} of {len(errors)} errors ({right / len(errors):.0%})**: at least {majority} of {k} carry "
            "the true label."
        )
        groups = {"All errors": errors} | {
            f"{t} → {p}": errors[(true[errors.index] == t) & (pred[errors.index] == p)] for t, p in cells
        }
        table = pd.DataFrame(
            [
                {
                    "Error (true → predicted)": name,
                    "Texts": len(group),
                    "Training examples with the predicted label": f"{group['pred'].mean():.0%}",
                    "With the true label": f"{group['true'].mean():.0%}",
                    f"Texts where all {k} have the predicted label": int((group["pred"] == 1).sum()),
                    f"Texts where at least {majority} of {k} have the true label": int((group["true"] > 0.5).sum()),
                }
                for name, group in groups.items()
                if not group.empty
            ]
        )
        return [
            heading,
            pn.pane.Markdown(summary, css_classes=["shapash-callout"]),
            _table(table),
            "*Similarity is measured in the model's own representation, so neighbours tend to share the predicted "
            "label. They show what the model takes the text for, not which label is right.*",
        ]

    def _neighbors_of_pair(self, a: str, b: str, contested: np.ndarray, others: np.ndarray) -> dict[str, str]:
        """How the training examples nearest to the texts contested between two classes are labelled."""
        shares = pd.DataFrame({"a": self._neighbor_share(a), "b": self._neighbor_share(b)})
        both = (shares > 0).all(axis=1)
        audited, rest = shares.index.intersection(contested), shares.index.intersection(others)
        if audited.empty:
            return {"Nearest training examples": "-", NEAR_BOTH: "-"}
        mean = shares.loc[audited].mean()
        nearby = f"{both[audited].mean():.0%}"
        if not rest.empty:
            nearby += f" (other texts: {both[rest].mean():.0%})"
        return {"Nearest training examples": f"{a} {mean['a']:.0%}, {b} {mean['b']:.0%}", NEAR_BOTH: nearby}

    def _example(self, row: int, show_neighbors: bool = True) -> list[Any]:
        """One sample: its labels, its tokens shaded toward the predicted class, its nearest training examples."""
        exp = self.explanation
        summary = f"**Sample {_escape(exp.texts.index[row])}**: predicted **{_escape(exp.y_pred.iloc[row])}**"
        if exp.y_prob is not None:
            summary += f" ({exp.y_prob.iloc[row].max():.2f})"
        if exp.y_true is not None and pd.notna(exp.y_true.iloc[row]):
            summary += f", true **{_escape(exp.y_true.iloc[row])}**"
        sentence = exp.plot.sentence(row=row, label_idx=predicted_label_idx(exp, row))
        items: list[Any] = [summary, pn.pane.HTML(dash_component_to_html(sentence))]
        return items + self._neighbor_table(row) if show_neighbors else items

    # ── blocks ──────────────────────────────────────────────────────────────────────────
    @block
    def block_model_analysis(self, title: str = "Model information", max_classes: int = 20) -> BlockContent:
        """Render the model and explanation method that produced the explanation.

        Parameters
        ----------
        title : str, default="Model information"
            Section title.
        max_classes : int, default=20
            Number of class names listed.

        Returns
        -------
        pn.Column
            Section container with the model and method details.
        """
        exp = self.explanation
        names = self._names()
        rows = {
            "Model": exp.model_id or "unknown",
            "Architecture": exp.architecture or "unknown",
            "Explanation method": exp.backend_name,
            "Explained output": exp.output_space,
            "Additive contributions": "yes" if exp.is_additive else "no",
            "Signed contributions": "yes" if exp.is_signed else "no",
            "Baseline token": exp.baseline_token or "none",
            "Number of classes": len(names),
            "Classes": ", ".join(names[:max_classes]) + ("…" if len(names) > max_classes else ""),
            "Explained samples": f"{exp.n_samples:,}",
        }
        return title, ["  \n".join(f"**{key}**: {_escape(value)}" for key, value in rows.items())]

    @block
    def block_dataset_analysis(
        self, title: str = "Dataset analysis", width: int = 700, height: int = 500, show_index: bool = True
    ) -> BlockContent:
        """Render text length statistics and the distribution of words per text.

        Parameters
        ----------
        title : str, default="Dataset analysis"
            Section title.
        width, height : int, default=700, 500
            Plot size in pixels.
        show_index : bool, default=True
            Whether the statistics table displays its row index.

        Returns
        -------
        pn.Column
            Section container with the statistics table and the distribution plot.
        """
        texts = self.explanation.texts.astype(str)
        lengths = pd.DataFrame({"Words": texts.str.split().str.len(), "Characters": texts.str.len()})
        # Lengths are counts: numeric even when a small corpus has few distinct values.
        stats = perform_univariate_dataframe_analysis(lengths, col_types=dict.fromkeys(lengths, VarType.TYPE_NUM))
        table = pd.concat([stats_to_table(test_stats=stats[col], names=[col]) for col in lengths.columns], axis=1)
        # describe()'s "count" is the number of texts, which reads as a word or character count here.
        table = table.drop(index="count")
        fig = plot_distribution(
            df_all=lengths,
            col="Words",
            colors_dict=self.style_dict,
            hue_colors={"Words": self.style_dict["report_feature_distribution"]["test"]},
            cat_num_threshold=0,
            width=width,
            height=height,
        )
        if fig is not None:
            _title_below(fig)
        table_pane = pn.pane.DataFrame(table, index=show_index, width_policy="min", sizing_mode="stretch_width")
        return title, [(table_pane, fig)]

    @block
    def block_label_distribution(
        self, title: str = "Label distribution", width: int = 700, height: int = 500, max_classes: int = 20
    ) -> BlockContent:
        """Render predicted labels against true labels, when ground truth is known.

        Parameters
        ----------
        title : str, default="Label distribution"
            Section title.
        width, height : int, default=700, 500
            Plot size in pixels.
        max_classes : int, default=20
            Number of classes shown; the less frequent ones are grouped as "Other".

        Returns
        -------
        pn.Column
            Section container with the label distribution plot.
        """
        frames = [pd.DataFrame({"label": self.explanation.y_pred.astype(str)}).assign(Labels="pred")]
        if self.y_test is not None:
            frames.append(pd.DataFrame({"label": self.y_test}).assign(Labels="true"))
        fig = plot_distribution(
            df_all=pd.concat(frames, ignore_index=True),
            col="label",
            hue="Labels",
            colors_dict=self.style_dict,
            hue_colors=self.style_dict["report_feature_distribution"],
            width=width,
            height=height,
            nb_cat_max=max_classes,
        )
        pane = build_plotly_pane(fig)
        pane.height = max(450, 28 * min(self.explanation.n_classes, max_classes) + 200)
        return title, [pane]

    def block_performance_metrics(
        self,
        title: str = "Model performance",
        color: str = "orange",
        metrics: list[dict[str, Any]] | None = None,
    ) -> pn.Column:
        """Render evaluation metrics, or a note when there is no ground truth.

        See :meth:`~shapash.report.blocks.BaseReportBlocks.block_performance_metrics` for the parameters.
        """
        if not self.explanation.has_ground_truth:
            return self.block_text(title=title, content=NO_GROUND_TRUTH)
        return super().block_performance_metrics(title=title, color=color, metrics=metrics)

    @block
    def block_prediction_confidence(self, title: str = "Predicted probabilities") -> BlockContent:
        """Render how far the probability of the predicted class can be trusted.

        Side by side: the calibration chart, and the errors found by checking by hand the predictions
        with the lowest probability.

        Parameters
        ----------
        title : str, default="Predicted probabilities"
            Section title.

        Returns
        -------
        pn.Column
            Section container with the two charts, or a note without probabilities or ground truth.
        """
        confidence, outcomes = _confidence(self.explanation), _outcomes(self.explanation)
        if confidence is None:
            return title, [NO_PROBABILITIES]
        if outcomes is None:
            return title, [NO_GROUND_TRUTH]
        labelled = outcomes[0] | outcomes[1]
        confidence, correct = confidence[labelled], outcomes[0][labelled]
        calibration = plot_calibration(confidence, correct, self.style_dict)
        calibration_note = (
            "- **Calibration**: when the model predicts a class with a probability of 80%, is it right 80% of the time? "
            "Texts are grouped by the probability of their predicted class (0-10%, 10-20%, …), and each point is one "
            "group, with its number of texts. Below the diagonal, the model is right less often than its "
            "probabilities say. Points with few texts are not reliable, and groups without texts are not drawn."
        )
        if correct.all():
            return title, [calibration_note, calibration, "*No misclassified sample.*"]
        return title, [
            calibration_note
            + "\n- **Errors found by checking**: if someone checks the predictions by hand, starting with the "
            "lowest probabilities, how many of the errors do they find?",
            (calibration, plot_errors_found(confidence, correct, self.style_dict)),
        ]

    @block
    def block_word_importance(
        self,
        title: str = "Word importance",
        n_top: int = 20,
        max_classes: int = 20,
        min_occurrences: int = 1,
        **kwargs: Any,
    ) -> BlockContent:
        """Render corpus-level word importance, with one tab per class.

        "All classes" ranks words by how hard they push the model toward any class (a magnitude);
        each class then shows the signed contributions toward it.

        Parameters
        ----------
        title : str, default="Word importance"
            Section title.
        n_top : int, default=20
            Number of words per chart.
        max_classes : int, default=20
            Number of classes with a tab, those with the most texts.
        min_occurrences : int, default=1
            Words seen fewer times are left out: above 1, words seen once do not dominate the ranking.
        **kwargs
            Forwarded to :meth:`~shapash.explainer.nlp_plotter.NlpPlotter.word_importance`.

        Returns
        -------
        pn.Column
            Section container with one chart per tab.
        """
        exp = self.explanation
        kwargs |= {"n_top": n_top, "min_occurrences": min_occurrences}
        note = f"The words that influence the model most, up to {n_top} per chart"
        note += f", among those seen at least {min_occurrences} times." if min_occurrences > 1 else "."
        direction = " Positive values push toward the class, negative values away from it." if exp.is_signed else ""
        if exp.n_classes == 1:
            return title, [note + direction, exp.plot.word_importance(label_idx=0, **kwargs)]
        note += f' "{ALL_CLASSES}" ranks them by their strongest effect on any class; the other tabs show one class.'
        charts = {ALL_CLASSES: exp.plot.word_importance(label_idx=None, **kwargs)}
        shown = _main_classes(exp, max_classes)
        for name in shown:
            charts[name] = exp.plot.word_importance(label_idx=exp.label_to_idx[name], **kwargs)
        return title, [note + direction, _tabs(charts), *_shown_classes_note(len(shown), exp.n_classes)]

    @block
    def block_word_profiles(
        self,
        title: str = "Word profiles",
        n_words: int = 15,
        min_occurrences: int = 3,
        agg: str = "mean",
        max_classes: int = 10,
    ) -> BlockContent:
        """Render, for the most influential words, their contribution to every class at once.

        Complements :meth:`block_word_importance`: the error bars show whether a word pushes the
        same way in every text (a fixed signal) or depends on its context.

        Parameters
        ----------
        title : str, default="Word profiles"
            Section title.
        n_words : int, default=15
            Number of words offered, taken from the all-classes word importance ranking.
        min_occurrences : int, default=3
            Words seen fewer times are not offered: a profile over one or two occurrences says
            little about the model.
        agg : {"mean", "sum", "mean_abs", "sum_abs"}, default="mean"
            How each word's occurrences collapse into one number per class.
        max_classes : int, default=10
            Number of classes per chart, those the word moves the most.

        Returns
        -------
        pn.Column
            Section container with one profile per tab.
        """
        exp = self.explanation
        words = exp.word_importance(label_idx=None, n_top=n_words, min_occurrences=min_occurrences).index
        if len(words) == 0:
            return title, [f"*No word occurs at least {min_occurrences} times.*"]
        profiles = {str(word): exp.plot.word_profile(str(word), agg=agg, max_classes=max_classes) for word in words}
        is_mean = WORD_AGGREGATIONS[agg][2] == "mean"
        note = (
            f"The most influential words (up to {n_words}, seen at least {min_occurrences} times), one tab each, with "
            f"their {'average' if is_mean else 'total'} contribution to each class."
        )
        if is_mean:
            note += (
                " Error bars show how much it varies between occurrences: when they are short, the word acts the "
                "same way in every text."
            )
        shown = _shown_classes_note(min(max_classes, exp.n_classes), exp.n_classes, "each word moves the most")
        return title, [note, _tabs(profiles), *shown]

    @block
    def block_confusion_matrix(
        self, title: str = "Confusion matrix", normalize: str | None = None, max_classes: int = 20
    ) -> BlockContent:
        """Render predictions against ground truth.

        Parameters
        ----------
        title : str, default="Confusion matrix"
            Section title.
        normalize : {None, "true"}, default=None
            ``"true"`` shows each row as recall instead of counts.
        max_classes : int, default=20
            Number of classes shown, those with the most errors. All of them with ``normalize="true"``.

        Returns
        -------
        pn.Column
            Section container with the confusion matrix, or a note when there is no ground truth.
        """
        if not self.explanation.has_ground_truth:
            return title, [NO_GROUND_TRUTH]
        return title, self._confusion(normalize, max_classes)

    @block
    def block_error_analysis(
        self,
        title: str = "Error analysis",
        n_cells: int = 5,
        n_top: int = 15,
        n_examples: int = 2,
        normalize: str | None = None,
        max_classes: int = 20,
    ) -> BlockContent:
        """Render the confusion matrix and, for its most frequent errors, the words behind them.

        Each of the ``n_cells`` largest off-diagonal cells (true class, predicted class) gets the
        words pushing toward the predicted class and toward the true one, computed on that cell's
        samples only, and its most confident examples. With a neighbour audit, a summary tells which
        labels the training examples nearest to the errors carry.

        Parameters
        ----------
        title : str, default="Error analysis"
            Section title.
        n_cells : int, default=5
            Number of error cells, one tab each, labelled ``true → predicted (count)``.
        n_top : int, default=15
            Number of words per chart.
        n_examples : int, default=2
            Number of example sentences per cell.
        normalize : {None, "true"}, default=None
            ``"true"`` shows the confusion matrix rows as recall instead of counts.
        max_classes : int, default=20
            Number of classes in the confusion matrix, those with the most errors. All of them with
            ``normalize="true"``.

        Returns
        -------
        pn.Column
            Section container with the matrix and the cell tabs, or a note without ground truth.
        """
        exp = self.explanation
        if not exp.has_ground_truth:
            return title, [NO_GROUND_TRUTH]
        content = self._confusion(normalize, max_classes)

        names = self._names()
        cm = exp.confusion_matrix()
        np.fill_diagonal(cm, 0)
        cells = [divmod(int(i), cm.shape[1]) for i in np.argsort(-cm, axis=None, kind="stable")[:n_cells]]
        cells = [(t, p) for t, p in cells if cm[t, p] > 0]
        if not cells:
            wrong = select_rows(exp, "misclassified", 1)
            note = "Every error is on a label the model does not have." if wrong else "No misclassified sample."
            return title, [*content, f"*{note}*"]

        true = exp.y_true.astype(str).to_numpy()  # type: ignore[union-attr]
        pred = exp.y_pred.astype(str).to_numpy()
        content += self._neighbors_of_errors(true, pred, [(names[t], names[p]) for t, p in cells])
        confidence = _confidence(exp)
        content += [
            "### Words and examples per error type",
            "One tab per type of error (true → predicted), the most frequent first, with its number of texts. On the "
            "left, the words that influence the predicted class most in these texts; on the right, the same for the "
            f"true class. Below, up to {n_examples} of these texts"
            + (", those with the highest predicted probability." if confidence is not None else "."),
        ]
        panels: dict[str, Any] = {}
        for t, p in cells:
            rows = np.flatnonzero((true == names[t]) & (pred == names[p]))
            indices = rows.tolist()
            # Word counts within the cell, so a bar shows how much evidence it rests on there.
            charts = tuple(
                exp.plot.word_importance(
                    label_idx=idx,
                    n_top=n_top,
                    sample_indices=indices,
                    title=f"Influential words for {kind}: {names[idx]}",
                ).update_layout(title={"x": 0, "xanchor": "left"})  # centred, the toolbar covers it
                for kind, idx in (("predicted", p), ("true", t))
            )
            if confidence is not None:
                rows = rows[np.argsort(-confidence[rows], kind="stable")]
            examples = [item for row in rows[:n_examples] for item in self._example(int(row))]
            caveat = " Few samples: interpret with caution." if len(rows) < 5 else ""
            panels[f"{names[t]} → {names[p]} ({len(rows)})"] = pn.Column(
                f"**{len(rows)} sample(s)** labelled *{_escape(names[t])}* and predicted "
                f"*{_escape(names[p])}*.{caveat}",
                pn.GridBox(*(build_plotly_pane(chart) for chart in charts), ncols=2, sizing_mode="stretch_width"),
                *examples,
                sizing_mode="stretch_width",
            )
        return title, [*content, _tabs(panels)]

    @block
    def block_class_overlap(
        self,
        title: str = "Class overlap",
        n_pairs: int = 5,
        margin: float = 0.5,
        n_words: int = 5,
        min_occurrences: int = 3,
        n_examples: int = 3,
    ) -> BlockContent:
        """Render the pairs of classes the model separates least, which may overlap by definition.

        A text is *contested* between two classes when they are its two most probable ones with a
        gap below ``margin`` (*borderline*), or when it is labelled with one and predicted as the other.
        With a neighbour audit, also tells whether training examples of both classes lie next to them.

        Parameters
        ----------
        title : str, default="Class overlap"
            Section title.
        n_pairs : int, default=5
            Number of pairs, those with the largest share of contested texts.
        margin : float, default=0.5
            Probability gap between the two most probable classes below which a text is borderline.
        n_words : int, default=5
            Number of shared words per pair: words whose mean contribution is positive toward both
            classes, and at least 5% of the strongest one's.
        min_occurrences : int, default=3
            Words seen fewer times are not listed.
        n_examples : int, default=3
            Number of contested texts shown per pair, smallest gap first, behind a button.

        Returns
        -------
        pn.Column
            Section container with one row per pair and one tab of examples per pair.
        """
        exp = self.explanation
        top_two = _top_two(exp)
        if len(exp.label_to_idx) < 2 or (top_two is None and not exp.has_ground_truth):
            return title, ["*Not available: needs several classes, and either their probabilities or ground truth.*"]
        names = np.array(list(exp.label_to_idx))
        pred = exp.y_pred.astype(str).to_numpy()
        true = pred if exp.y_true is None else exp.y_true.astype(str).to_numpy()
        toward = pd.DataFrame(
            {
                idx: exp.word_importance(label_idx=idx, n_top=len(exp.word_counts()), min_occurrences=min_occurrences)
                for idx in range(len(names))
            }
        )
        floor = 0.05 * toward.abs().to_numpy().max(initial=0)

        pairs = []
        for a, b in combinations(range(len(names)), 2):
            a_to_b = (true == names[a]) & (pred == names[b])
            b_to_a = (true == names[b]) & (pred == names[a])
            borderline = np.zeros(exp.n_samples, dtype=bool)
            if top_two is not None:
                borderline = (top_two[0] == (a, b)).all(axis=1) & (top_two[1] < margin)
            rows = np.flatnonzero(borderline | a_to_b | b_to_a)
            if len(rows) == 0:
                continue
            if top_two is not None:
                rows = rows[np.argsort(top_two[1][rows], kind="stable")]
            either = np.isin(true, names[[a, b]]) | np.isin(pred, names[[a, b]])
            share = len(rows) / either.sum()
            both = toward[[a, b]].min(axis=1).nlargest(n_words)
            record = {
                "Classes": f"{names[a]} / {names[b]}",
                "Contested texts": f"{len(rows)} ({share:.0%})",
                "Borderline texts": int(borderline.sum()),
                "Errors (true → predicted)": f"{names[a]} → {names[b]}: {a_to_b.sum()}, "
                f"{names[b]} → {names[a]}: {b_to_a.sum()}",
                "Words pushing toward both": ", ".join(both[both > floor].index) or "-",
            }
            if self.neighbors is not None and not self.neighbors.empty:
                record |= self._neighbors_of_pair(names[a], names[b], rows, np.setdiff1d(np.flatnonzero(either), rows))
            pairs.append((share, record, rows))
        if not pairs:
            return title, ["*No text is contested between two classes.*"]

        pairs = sorted(pairs, key=lambda pair: -pair[0])[:n_pairs]
        table = pd.DataFrame([record for _, record, _ in pairs])
        if top_two is None:
            table = table.drop(columns="Borderline texts")
        if not exp.has_ground_truth:
            table = table.drop(columns="Errors (true → predicted)")
        known = exp.has_ground_truth
        contested = ["borderline"] if top_two is not None else []
        contested += ["labelled with one class and predicted as the other"] if known else []
        legend = {
            "Contested texts": f"{', or '.join(contested)}. The percentage is over the texts "
            f"{'labelled or ' if known else ''}predicted as either class.",
            "Borderline texts": f"the two classes are the model's two most probable ones, less than {margin:.2f} apart "
            f"(for instance {0.5 + margin / 4:.2f} against {0.5 - margin / 4:.2f}).",
            "Errors (true → predicted)": "texts labelled with one class and predicted as the other, in each direction.",
            "Words pushing toward both": f"words with a positive average contribution to both classes, seen at least "
            f"{min_occurrences} times.",
            "Nearest training examples": "the labels of the training examples nearest to the contested texts, on average.",
            NEAR_BOTH: "share of the contested texts whose nearest training examples include both classes. A high "
            "share means that training texts the model sees as similar carry either label. In brackets, the same share "
            "for the other texts of the two classes, to compare.",
        }
        intro = (
            "\n".join(f"- **{column}**: {meaning}" for column, meaning in legend.items() if column in table)
            + f"\n\n{'Errors in both directions and shared words' if known else 'Shared words'} suggest that the "
            "definitions of the two classes overlap."
        )
        examples = {
            str(record["Classes"]): pn.Column(
                *[item for row in rows[:n_examples] for item in self._example(int(row))],
                sizing_mode="stretch_width",
            )
            for _, record, rows in pairs
        }
        return title, [intro, _table(table), _behind_button(_tabs(examples), "Show examples")]

    @block
    def block_counterfactual_robustness(
        self, title: str = "Robustness", n_top: int = 10, n_examples: int = 5, max_classes: int = 20
    ) -> BlockContent:
        """Render how few words have to change for the model to change its prediction.

        Reads the counterfactual audit given to the constructor; nothing is computed on the model here.

        Parameters
        ----------
        title : str, default="Robustness"
            Section title.
        n_top : int, default=10
            Number of words listed, the ones whose edit changes the most predictions.
        n_examples : int, default=5
            Number of examples, the ones edited on the most common words first: a prediction should not
            hang on a word found in many texts.
        max_classes : int, default=20
            Number of predicted classes with their own row, those with the most texts.

        Returns
        -------
        pn.Column
            Section container with the share of changed predictions per class, the most frequent
            words and the least expected changes, or a note without an audit.
        """
        audit = self.counterfactuals
        if audit is None or audit.empty:
            return title, [NO_COUNTERFACTUALS]
        changed = audit[audit["n_edits"] > 0]
        if changed.empty:
            return title, [f"*No edit changing the prediction was found on the {len(audit)} audited texts.*"]

        sizes = range(1, int(changed["n_edits"].max()) + 1)
        groups = {ALL_CLASSES: audit} | {
            name: audit[audit["label"] == name]
            for name in _main_classes(self.explanation, max_classes)
            if name in set(audit["label"])
        }
        shares = pd.DataFrame(
            [
                {"Predicted class": name, "Texts": len(group)}
                | {
                    f"Changed by {'1 word' if k == 1 else f'up to {k} words'}": (
                        f"{group['n_edits'].between(1, k).mean():.0%}"
                    )
                    for k in sizes
                }
                for name, group in groups.items()
            ]
        )
        # In how many audited texts each word occurs: a word changes many predictions only relative to that.
        containing = self.explanation.word_counts(lowercase=True, sample_indices=audit["sample"].tolist())["n_samples"]
        edited = changed[["words", "label", "new_label"]].explode("words")
        edited["change"] = edited["label"] + " → " + edited["new_label"]
        frequent = (
            edited.groupby("words")["change"]
            .agg(**{"Predictions changed": "size", "Most often": lambda change: change.mode().iloc[0]})
            .sort_values("Predictions changed", ascending=False, kind="stable")
            .head(n_top)
        )
        # An edited piece is not always a word of its own in the explanation, as "n" in "n'est".
        texts_with = [int(containing[word]) if word in containing else "-" for word in frequent.index]
        frequent.insert(1, "Texts with the word", texts_with)
        frequent = frequent.rename_axis("Word").reset_index()

        # A word found in many texts carries little meaning of its own: changing a prediction through it is
        # the least expected. One example per edit, so that a single word does not fill the table.
        examples = changed.assign(
            edit=changed["edits"].map(", ".join),
            common=changed["words"].map(lambda words: containing.reindex(words).fillna(0).min()),
        )
        examples = examples.sort_values(["common", "prob"], ascending=False, kind="stable")
        examples = examples.drop_duplicates("edit").head(n_examples)
        examples = pd.DataFrame(
            {
                "Sample": self.explanation.texts.index[examples["sample"]],
                "Text": [
                    _excerpt(text, words[0]) for text, words in zip(examples["text"], examples["words"], strict=True)
                ],
                "Edit": examples["edit"].to_numpy(),
                "Before": [f"{la} ({p:.2f})" for la, p in zip(examples["label"], examples["prob"], strict=True)],
                "After": [f"{la} ({p:.2f})" for la, p in zip(examples["new_label"], examples["new_prob"], strict=True)],
            }
        )
        return title, [
            f"The fewest words to edit to change the prediction, searched on {len(audit)} texts (−word: the word is "
            "removed). Predictions should not depend on words unrelated to the class.",
            "**Share of predictions changed**, by number of words edited. A high share for one word means that "
            "predictions often depend on a single word.",
            _table(shares),
            "**Words that change the most predictions** when edited, alone or with others, and the change of class "
            "they cause most often.",
            _table(frequent),
            "**Least expected changes**: those caused by the words found in the most texts, which should matter least.",
            _table(examples),
        ]

    @block
    def block_suspicious_words(
        self,
        title: str = "Suspicious words",
        n_top: int = 20,
        min_share: float = 0.3,
        error_ratio: float = 2.0,
        min_error_texts: int = 3,
    ) -> BlockContent:
        """Render influential words with a property that makes their influence worth checking.

        Language-agnostic: the rules use frequencies and characters, not word lists. A word is listed
        when it is:

        - **frequent**: among the ``n_top`` words with the largest total contribution and in at least
          ``min_share`` of the texts. Function words (pronouns, articles, negations) and phrasings
          shared by the whole corpus land here; a model leaning on them may have learnt a shortcut
          of the dataset rather than of the task.
        - **non-alphabetic**: among those same drivers, with digits, symbols or markup. Apostrophes and
          hyphens are part of a word.
        - **error-enriched**: among the ``n_top`` words most influential on misclassified texts (seen
          in at least ``min_error_texts`` of them), and at least ``error_ratio`` times more
          influential there than on correctly classified ones (needs ground truth).

        Parameters
        ----------
        title : str, default="Suspicious words"
            Section title.
        n_top : int, default=20
            Number of candidates taken from each rule's ranking.
        min_share : float, default=0.3
            Share of texts from which a driver is flagged as frequent. High enough for long texts, where words
            that do carry the meaning ("great" in movie reviews) are found in one text out of five.
        error_ratio : float, default=2.0
            Influence on errors over influence on correct predictions from which a word is flagged
            as error-enriched. A word absent from correct predictions has an infinite ratio.
        min_error_texts : int, default=3
            Misclassified texts with the word below which it is not judged error-enriched. Texts rather than
            occurrences: one long text repeats many words.

        Returns
        -------
        pn.Column
            Section container with the flagged words, or a note when none is flagged.
        """
        exp = self.explanation
        counts = exp.word_counts()
        reasons: dict[str, list[str]] = {}
        on_errors = pd.Series(dtype=float)

        for word in exp.word_importance(label_idx=None, n_top=n_top, rank_by="sum").index:
            share = counts.loc[word, "n_samples"] / exp.n_samples
            if share >= min_share:
                reasons.setdefault(word, []).append(f"frequent ({share:.0%} of texts)")
            if not re.sub("['’-]", "", str(word)).isalpha():
                reasons.setdefault(word, []).append("non-alphabetic")

        correct, wrong = _outcomes(exp) or (np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
        if correct.any() and wrong.any():
            vocabulary = len(counts)
            wrong_rows = np.flatnonzero(wrong).tolist()
            on_errors = exp.word_importance(label_idx=None, n_top=vocabulary, sample_indices=wrong_rows).abs()
            n_error_texts = exp.word_counts(sample_indices=wrong_rows)["n_samples"]
            on_errors = on_errors[n_error_texts.reindex(on_errors.index) >= min_error_texts]
            on_correct = exp.word_importance(
                label_idx=None, n_top=vocabulary, sample_indices=np.flatnonzero(correct).tolist()
            ).abs()
            # Judged among the words most influential on errors only: a ratio of two tiny influences is noise.
            top_errors = on_errors.head(n_top)
            ratio = (top_errors / on_correct.reindex(top_errors.index)).fillna(np.inf)
            for word in top_errors[ratio >= error_ratio].index:
                factor = "only on errors" if np.isinf(ratio[word]) else f"×{ratio[word]:.1f} on errors"
                reasons.setdefault(word, []).append(f"error-enriched ({factor})")

        if not reasons:
            return title, ["*No influential word is flagged.*"]
        mean = exp.word_importance(label_idx=None, n_top=len(counts))
        names = list(exp.label_to_idx)
        rows = []
        for word, why in sorted(reasons.items(), key=lambda item: -mean[item[0]]):
            profile = aggregate_word_contributions(exp.word_occurrences(word))
            rows.append(
                {
                    "Word": word,
                    "Pushes toward": names[int(profile.idxmax())],
                    # Significant digits: contributions are spread over many more words in long texts.
                    "Influence": f"{mean[word]:.2g}",
                    "Influence on errors": f"{on_errors[word]:.2g}" if word in on_errors else "-",
                    "Occurrences": int(counts.loc[word, "n_occurrences"]),
                    "Why it is listed": ", ".join(why),
                }
            )
        table = pd.DataFrame(rows)
        if on_errors.empty:
            table = table.drop(columns="Influence on errors")
        legend = [
            f"**frequent**: among the {n_top} words with the largest total influence, and in at least {min_share:.0%} of "
            "the texts. The model may rely on how the texts are phrased rather than on what they say.",
            f"**non-alphabetic**: among the same {n_top} words, with digits, symbols or markup.",
        ]
        if not on_errors.empty:
            legend.append(
                f"**error-enriched**: at least {error_ratio:g} times more influential in misclassified texts than in "
                f"correct ones, and in at least {min_error_texts} misclassified texts."
            )
        intro = (
            "Influential words worth checking, though not always a problem:\n\n"
            + "\n".join(f"- {reason}" for reason in legend)
            + "\n\n**Influence** is the size of the word's average contribution to the class it affects most"
            + ("." if on_errors.empty else "; **influence on errors** is the same in misclassified texts only.")
        )
        return title, [intro, _table(table)]

    @block
    def block_local_examples(
        self,
        title: str = "Examples",
        selection: str = "misclassified",
        n: int = 5,
        show_neighbors: bool = True,
        max_classes: int = 20,
    ) -> BlockContent:
        """Render selected samples with their tokens shaded by contribution to the predicted class.

        Parameters
        ----------
        title : str, default="Examples"
            Section title.
        selection : {"misclassified", "confident", "uncertain", "prototype", "first"}, default="misclassified"
            Which samples to show; see :func:`select_rows`.
        n : int, default=5
            Maximum number of samples, per class for ``"prototype"``.
        show_neighbors : bool, default=True
            Add the nearest training examples under each sample the neighbour audit covers.
        max_classes : int, default=20
            Number of classes shown for ``"prototype"``, those with the most texts.

        Returns
        -------
        pn.Column
            Section container with one entry per selected sample.
        """
        exp = self.explanation
        if selection == "misclassified" and not exp.has_ground_truth:
            return title, [NO_GROUND_TRUTH]
        if selection in ("confident", "uncertain", "prototype") and exp.y_prob is None:
            return title, [NO_PROBABILITIES]
        rows = select_rows(exp, selection, n, max_classes)
        if not rows:
            return title, ["*No sample matches this selection.*"]
        content = [item for row in rows for item in self._example(row, show_neighbors)]
        if selection == "prototype":
            kind = "correct predictions" if exp.has_ground_truth else "predictions"
            content.insert(0, f"For each class, the {kind} with the highest probability ({n} per class).")
            content += _shown_classes_note(min(max_classes, exp.n_classes), exp.n_classes)
        return title, content
