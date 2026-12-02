"""Report runtime for text classification, rendered from an ``NlpExplanation`` alone."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import panel as pn

from shapash.explainer.nlp_comparison import predicted_label_idx
from shapash.explainer.nlp_explanation import aggregate_word_contributions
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
SELECTIONS = ("misclassified", "confident", "uncertain", "prototype", "first")
ALL_CLASSES = "All classes"


def _confidence(explanation: NlpExplanation) -> np.ndarray | None:
    """Top-class probability per sample, or ``None`` without probabilities."""
    return None if explanation.y_prob is None else explanation.y_prob.max(axis=1).to_numpy()


def _is_correct(explanation: NlpExplanation) -> np.ndarray | None:
    """Whether each prediction matches the ground truth (labels compared as strings), or ``None``."""
    if explanation.y_true is None:
        return None
    return explanation.y_true.astype(str).to_numpy() == explanation.y_pred.astype(str).to_numpy()


def select_rows(explanation: NlpExplanation, selection: str, n: int) -> list[int]:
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
    correct = _is_correct(explanation)
    if selection == "misclassified":
        if correct is None:
            raise ValueError("selection='misclassified' needs ground truth (y_true).")
        rows = rows[~correct]
        if confidence is not None:
            rows = rows[np.argsort(-confidence[rows], kind="stable")]
        return rows[:n].tolist()

    if confidence is None:
        raise ValueError(f"selection={selection!r} needs predicted probabilities (y_prob).")
    if selection == "prototype":
        candidates = rows if correct is None else rows[correct]
        ranked = candidates[np.argsort(-confidence[candidates], kind="stable")]
        predicted = explanation.y_pred.astype(str).to_numpy()[ranked]
        return [int(row) for label in explanation.label_to_idx for row in ranked[predicted == label][:n]]
    order = np.argsort(confidence if selection == "uncertain" else -confidence, kind="stable")
    return order[:n].tolist()


def _tabs(panels: dict[str, Any]) -> pn.Tabs:
    """One tab per entry of ``panels``.

    Tabs rather than a select widget: tabs switch in the browser, while an embedded select stores
    every combination of every select in the report, which multiplies the file size.
    """
    return pn.Tabs(*[(name, _coerce_viewable(item)) for name, item in panels.items()], sizing_mode="stretch_width")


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
    """

    def __init__(self, explanation: NlpExplanation, palette_name: str = "default") -> None:
        super().__init__()
        self.explanation = explanation
        self.style_dict = define_style(resolve_colors(palette_name))
        # String forms, the same matching confusion_matrix() uses between labels and class names.
        self.y_pred = [str(v) for v in explanation.y_pred.tolist()]
        if explanation.y_true is not None:
            self.y_test = [str(v) for v in explanation.y_true.tolist()]

    # ── helpers ─────────────────────────────────────────────────────────────────────────
    def _example(self, row: int, show_waterfall: bool) -> list[Any]:
        """One sample: its labels, its tokens shaded toward the predicted class, optionally a waterfall."""
        exp = self.explanation
        label_idx = predicted_label_idx(exp, row)
        summary = f"**Sample {exp.texts.index[row]}**: predicted **{exp.y_pred.iloc[row]}**"
        if exp.y_prob is not None:
            summary += f" ({exp.y_prob.iloc[row].max():.2f})"
        if exp.y_true is not None:
            summary += f", true **{exp.y_true.iloc[row]}**"
        items: list[Any] = [
            summary,
            pn.pane.HTML(dash_component_to_html(exp.plot.sentence(row=row, label_idx=label_idx))),
        ]
        # A waterfall's running total only means something for additive contributions.
        if show_waterfall and exp.is_additive:
            items.append(exp.plot.waterfall(row=row, label_idx=label_idx))
        return items

    # ── blocks ──────────────────────────────────────────────────────────────────────────
    @block
    def block_model_analysis(self, title: str = "Model information") -> BlockContent:
        """Render the model and explanation method that produced the explanation.

        Parameters
        ----------
        title : str, default="Model information"
            Section title.

        Returns
        -------
        pn.Column
            Section container with the model and method details.
        """
        exp = self.explanation
        rows = {
            "Model": exp.model_id or "unknown",
            "Architecture": exp.architecture or "unknown",
            "Explanation method": exp.backend_name,
            "Explained output": exp.output_space,
            "Additive contributions": "yes" if exp.is_additive else "no",
            "Signed contributions": "yes" if exp.is_signed else "no",
            "Reference": exp.reference_kind,
            "Baseline token": exp.baseline_token or "none",
            "Classes": ", ".join(exp.label_to_idx),
            "Explained samples": f"{exp.n_samples:,}",
        }
        return title, ["  \n".join(f"**{key}**: {value}" for key, value in rows.items())]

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
        self, title: str = "Label distribution", width: int = 700, height: int = 500
    ) -> BlockContent:
        """Render predicted labels against true labels, when ground truth is known.

        Parameters
        ----------
        title : str, default="Label distribution"
            Section title.
        width, height : int, default=700, 500
            Plot size in pixels.

        Returns
        -------
        pn.Column
            Section container with the label distribution plot.
        """
        frames = [pd.DataFrame({"label": self.y_pred}).assign(Labels="pred")]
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
        )
        return title, [fig]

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
    def block_confidence_distribution(
        self, title: str = "Prediction confidence", width: int = 700, height: int = 500
    ) -> BlockContent:
        """Render the top-class probability, split into correct and wrong predictions when ground truth is known.

        Tells whether errors are made with low confidence, where a threshold could route them to a
        human, or with high confidence, where it could not.

        Parameters
        ----------
        title : str, default="Prediction confidence"
            Section title.
        width, height : int, default=700, 500
            Plot size in pixels.

        Returns
        -------
        pn.Column
            Section container with the confidence distribution plot.
        """
        confidence = _confidence(self.explanation)
        if confidence is None:
            return title, [NO_PROBABILITIES]
        df = pd.DataFrame({"Confidence": confidence})
        hue = None
        dataset_colors = self.style_dict["report_feature_distribution"]
        correct = _is_correct(self.explanation)
        if correct is not None:
            hue = "Prediction"
            df[hue] = np.where(correct, "correct", "wrong")
        fig = plot_distribution(
            df_all=df,
            col="Confidence",
            hue=hue,
            colors_dict=self.style_dict,
            hue_colors={"correct": dataset_colors["train"], "wrong": dataset_colors["test"]},
            cat_num_threshold=0,
            width=width,
            height=height,
        )
        if fig is None:
            return title, ["*Too few samples to draw a distribution.*"]
        _title_below(fig)
        return title, [fig]

    @block
    def block_word_importance(self, title: str = "Word importance", n_top: int = 20, **kwargs: Any) -> BlockContent:
        """Render corpus-level word importance, with one tab per class.

        "All classes" ranks words by how hard they push the model toward any class (a magnitude);
        each class then shows the signed contributions toward it.

        Parameters
        ----------
        title : str, default="Word importance"
            Section title.
        n_top : int, default=20
            Number of words per chart.
        **kwargs
            Forwarded to :meth:`~shapash.explainer.nlp_plotter.NlpPlotter.word_importance`, e.g.
            ``min_occurrences: 3`` for a ranking that is not dominated by words seen once.

        Returns
        -------
        pn.Column
            Section container with one chart per tab.
        """
        exp = self.explanation
        if exp.n_classes == 1:
            return title, [exp.plot.word_importance(label_idx=0, n_top=n_top, **kwargs)]
        charts = {ALL_CLASSES: exp.plot.word_importance(label_idx=None, n_top=n_top, **kwargs)}
        for name, label_idx in exp.label_to_idx.items():
            charts[name] = exp.plot.word_importance(label_idx=label_idx, n_top=n_top, **kwargs)
        return title, [_tabs(charts)]

    @block
    def block_word_profiles(
        self, title: str = "Word profiles", n_words: int = 10, min_occurrences: int = 3, agg: str = "mean"
    ) -> BlockContent:
        """Render, for the most influential words, their contribution to every class at once.

        Complements :meth:`block_word_importance`: the error bars show whether a word pushes the
        same way in every text (a fixed signal) or depends on its context.

        Parameters
        ----------
        title : str, default="Word profiles"
            Section title.
        n_words : int, default=10
            Number of words offered, taken from the all-classes word importance ranking.
        min_occurrences : int, default=3
            Words seen fewer times are not offered: a profile over one or two occurrences says
            little about the model.
        agg : {"mean", "sum", "mean_abs", "sum_abs"}, default="mean"
            How each word's occurrences collapse into one number per class.

        Returns
        -------
        pn.Column
            Section container with one profile per tab.
        """
        exp = self.explanation
        words = exp.word_importance(label_idx=None, n_top=n_words, min_occurrences=min_occurrences).index
        if len(words) == 0:
            return title, [f"*No word occurs at least {min_occurrences} times.*"]
        profiles = {str(word): exp.plot.word_profile(str(word), agg=agg) for word in words}
        return title, [_tabs(profiles)]

    @block
    def block_confusion_matrix(self, title: str = "Confusion matrix", normalize: str | None = None) -> BlockContent:
        """Render predictions against ground truth.

        Parameters
        ----------
        title : str, default="Confusion matrix"
            Section title.
        normalize : {None, "true"}, default=None
            ``"true"`` shows each row as recall instead of counts.

        Returns
        -------
        pn.Column
            Section container with the confusion matrix, or a note when there is no ground truth.
        """
        if not self.explanation.has_ground_truth:
            return title, [NO_GROUND_TRUTH]
        return title, [self.explanation.plot.confusion(normalize=normalize, title="")]

    @block
    def block_error_analysis(
        self,
        title: str = "Error analysis",
        n_cells: int = 5,
        n_top: int = 15,
        n_examples: int = 2,
        normalize: str | None = None,
    ) -> BlockContent:
        """Render the confusion matrix and, for its most frequent errors, the words behind them.

        Each of the ``n_cells`` largest off-diagonal cells (true class, predicted class) gets the
        words pushing toward the predicted class and toward the true one, computed on that cell's
        samples only, and its most confident examples.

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

        Returns
        -------
        pn.Column
            Section container with the matrix and the cell tabs, or a note without ground truth.
        """
        exp = self.explanation
        if not exp.has_ground_truth:
            return title, [NO_GROUND_TRUTH]
        content: list[Any] = [exp.plot.confusion(normalize=normalize, title="")]

        names = list(exp.label_to_idx)
        cm = exp.confusion_matrix()
        np.fill_diagonal(cm, 0)
        cells = [divmod(int(i), cm.shape[1]) for i in np.argsort(-cm, axis=None, kind="stable")[:n_cells]]
        cells = [(t, p) for t, p in cells if cm[t, p] > 0]
        if not cells:
            return title, [*content, "*No misclassified sample.*"]

        true = exp.y_true.astype(str).to_numpy()  # type: ignore[union-attr]
        pred = exp.y_pred.astype(str).to_numpy()
        confidence = _confidence(exp)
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
                    title=f"Words toward {kind}: {names[idx]}",
                )
                for kind, idx in (("predicted", p), ("true", t))
            )
            if confidence is not None:
                rows = rows[np.argsort(-confidence[rows], kind="stable")]
            examples = [item for row in rows[:n_examples] for item in self._example(int(row), show_waterfall=False)]
            caveat = " Few samples: interpret with caution." if len(rows) < 5 else ""
            panels[f"{names[t]} → {names[p]} ({len(rows)})"] = pn.Column(
                f"**{len(rows)} sample(s)** labelled *{names[t]}* and predicted *{names[p]}*.{caveat}",
                pn.GridBox(*(build_plotly_pane(chart) for chart in charts), ncols=2, sizing_mode="stretch_width"),
                *examples,
                sizing_mode="stretch_width",
            )
        return title, [*content, _tabs(panels)]

    @block
    def block_suspicious_words(
        self,
        title: str = "Suspicious words",
        n_top: int = 20,
        min_share: float = 0.1,
        error_ratio: float = 2.0,
        min_error_occurrences: int = 3,
    ) -> BlockContent:
        """Render influential words with a property that makes their influence worth checking.

        Language-agnostic: the rules use frequencies and characters, not word lists. A word is listed
        when it is:

        - **frequent**: among the ``n_top`` words with the largest total contribution and in at least
          ``min_share`` of the texts. Function words (pronouns, articles, negations) and phrasings
          shared by the whole corpus land here; a model leaning on them may have learnt a shortcut
          of the dataset rather than of the task.
        - **non-alphabetic**: among those same drivers, with digits, symbols or markup.
        - **error-enriched**: among the ``n_top`` words most influential on misclassified texts (seen
          there at least ``min_error_occurrences`` times), and at least ``error_ratio`` times more
          influential there than on correctly classified ones (needs ground truth).

        Parameters
        ----------
        title : str, default="Suspicious words"
            Section title.
        n_top : int, default=20
            Number of candidates taken from each rule's ranking.
        min_share : float, default=0.1
            Share of texts from which a driver is flagged as frequent.
        error_ratio : float, default=2.0
            Influence on errors over influence on correct predictions from which a word is flagged
            as error-enriched. A word absent from correct predictions has an infinite ratio.
        min_error_occurrences : int, default=3
            Occurrences in misclassified texts below which a word is not judged error-enriched.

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
            if not str(word).isalpha():
                reasons.setdefault(word, []).append("non-alphabetic")

        correct = _is_correct(exp)
        if correct is not None and 0 < correct.sum() < len(correct):
            vocabulary = len(counts)
            on_errors = exp.word_importance(
                label_idx=None,
                n_top=vocabulary,
                sample_indices=np.flatnonzero(~correct).tolist(),
                min_occurrences=min_error_occurrences,
            ).abs()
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
        for word, why in reasons.items():
            profile = aggregate_word_contributions(exp.word_occurrences(word))
            rows.append(
                {
                    "Word": word,
                    "Pushes toward": names[int(profile.idxmax())],
                    "Influence": round(float(mean[word]), 3),
                    "Influence on errors": round(float(on_errors[word]), 3) if word in on_errors else "-",
                    "Occurrences": int(counts.loc[word, "n_occurrences"]),
                    "Why it is listed": ", ".join(why),
                }
            )
        table = pd.DataFrame(rows).sort_values("Influence", ascending=False)
        if on_errors.empty:
            table = table.drop(columns="Influence on errors")
        return title, [pn.pane.DataFrame(table, index=False, sizing_mode="stretch_width")]

    @block
    def block_local_examples(
        self,
        title: str = "Examples",
        selection: str = "misclassified",
        n: int = 5,
        show_waterfall: bool = True,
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
        show_waterfall : bool, default=True
            Add a waterfall under each sample. Skipped for a non-additive method, whose
            contributions do not sum to the prediction.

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
        rows = select_rows(exp, selection, n)
        if not rows:
            return title, ["*No sample matches this selection.*"]
        return title, [item for row in rows for item in self._example(row, show_waterfall)]
