"""Unit tests for the NLP report runtime and ``NlpExplanation.generate_report``."""

import logging
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import panel as pn
import pytest

from shapash.explainer.nlp_explanation import NlpExplanation
from shapash.report import ReportTemplate, export_report_yml
from shapash.report.blocks import BaseReportBlocks, block
from shapash.report.nlp_blocks import (
    NO_COUNTERFACTUALS,
    NO_GROUND_TRUTH,
    NO_NEIGHBORS,
    NO_PROBABILITIES,
    NlpReportBlocks,
    _escape,
    _excerpt,
    select_rows,
)

LABELS = ["neg", "neu", "pos"]


def _explanation(n_classes: int = 3, with_true: bool = True, with_prob: bool = True) -> NlpExplanation:
    """Six samples; rows 1 and 4 are misclassified, row 4 with the higher confidence."""
    labels = LABELS[-n_classes:] if n_classes > 1 else ["neg", "pos"]
    texts = pd.Series(
        ["good movie", "bad plot", "really good fun", "boring and bad", "fine 10", "good good"],
        index=[f"s{i}" for i in range(6)],
    )
    tokens = [t.split() for t in texts]
    rng = np.random.default_rng(0)
    n_cols = max(n_classes, 1)
    values = [rng.normal(size=(len(t), n_cols)) if n_classes > 1 else rng.normal(size=len(t)) for t in tokens]
    base = np.full((6, n_cols), 1 / n_cols) if n_classes > 1 else np.full(6, 0.5)
    y_pred = pd.Series([labels[-1], labels[-1], labels[-1], labels[0], labels[0], labels[-1]], index=texts.index)
    y_true = pd.Series([labels[-1], labels[0], labels[-1], labels[0], labels[-1], labels[-1]], index=texts.index)
    confidence = [0.9, 0.6, 0.8, 0.7, 0.95, 0.55]
    prob = pd.DataFrame({"top": confidence, "rest": [1 - c for c in confidence]}, index=texts.index)
    return NlpExplanation(
        texts=texts,
        token_strings=tokens,
        values=values,
        base_values=base,
        y_pred=y_pred,
        y_prob=prob if with_prob else None,
        y_true=y_true if with_true else None,
        label_names=labels if n_classes > 1 else None,
        folds_case=True,
        backend_name="nlp_shap",
        is_additive=True,
        reference_kind="distribution",
        output_space="probability",
        model_id="org/model",
    )


def _markdown(column: pn.Column) -> str:
    """All markdown and HTML text inside a rendered block."""
    texts = []
    for obj in column.select(pn.pane.Markdown) + column.select(pn.pane.HTML):
        texts.append(str(obj.object))
    return "\n".join(texts)


def _figures(column: pn.Column) -> list:
    return [pane.object for pane in column.select(pn.pane.Plotly)]


def _with_class_probabilities(exp: NlpExplanation) -> NlpExplanation:
    """One probability column per class; row 0 is borderline between ``neu`` and ``pos``."""
    prob = pd.DataFrame(
        [[0.1, 0.4, 0.5], [0.0, 0.1, 0.9], [0.0, 0.1, 0.9], [0.9, 0.1, 0.0], [0.95, 0.05, 0.0], [0.0, 0.1, 0.9]],
        index=exp.texts.index,
        columns=LABELS,
    )
    return replace(exp, y_prob=prob)


def _counterfactuals(exp: NlpExplanation) -> pd.DataFrame:
    """Rows 0 and 5 change without "good", row 3 without two words, row 2 does not change."""
    return pd.DataFrame(
        {
            "sample": [0, 2, 3, 5],
            "text": exp.texts.iloc[[0, 2, 3, 5]].tolist(),
            "label": ["pos", "pos", "neg", "pos"],
            "prob": [0.9, 0.8, 0.7, 0.55],
            "n_edits": [1, 0, 2, 1],
            "words": [["good"], [], ["boring", "bad"], ["good"]],
            "edits": [["−good"], [], ["−boring", "−bad"], ["−good"]],
            "new_text": ["movie", None, "and", "good"],
            "new_label": ["neg", None, "pos", "neg"],
            "new_prob": [0.6, np.nan, 0.7, 0.8],
        }
    )


def _neighbors(exp: NlpExplanation) -> pd.DataFrame:
    """Both errors audited: row 1's neighbours carry its predicted label, row 4's its true one."""
    return pd.DataFrame(
        {
            "sample": [1, 1, 4, 4],
            "text": exp.texts.iloc[[1, 1, 4, 4]].tolist(),
            "rank": [1, 2, 1, 2],
            "score": [0.99, 0.98, 0.97, 0.96],
            "neighbor_text": ["train a", "train b", "train c", "train d"],
            "neighbor_label": ["pos", "pos", "pos", "pos"],
        }
    )


def _tables(column: pn.Column) -> list[pd.DataFrame]:
    return [pane.object for pane in column.select(pn.pane.DataFrame)]


class TestSelectRows:
    def test_first(self):
        assert select_rows(_explanation(), "first", 2) == [0, 1]

    def test_misclassified_most_confident_first(self):
        assert select_rows(_explanation(), "misclassified", 5) == [4, 1]

    def test_misclassified_keeps_order_without_probabilities(self):
        assert select_rows(_explanation(with_prob=False), "misclassified", 5) == [1, 4]

    def test_confident_and_uncertain(self):
        exp = _explanation()
        assert select_rows(exp, "confident", 2) == [4, 0]
        assert select_rows(exp, "uncertain", 2) == [5, 1]

    def test_prototype_is_the_most_confident_correct_prediction_per_class(self):
        assert select_rows(_explanation(), "prototype", 1) == [3, 0]
        assert select_rows(_explanation(), "prototype", 2) == [3, 0, 2]

    def test_prototype_without_ground_truth_uses_every_prediction(self):
        assert select_rows(_explanation(with_true=False), "prototype", 1) == [4, 0]

    @pytest.mark.parametrize(
        ("kwargs", "selection", "match"),
        [
            ({}, "random", "Unknown selection"),
            ({"with_true": False}, "misclassified", "ground truth"),
            ({"with_prob": False}, "confident", "probabilities"),
            ({"with_prob": False}, "prototype", "probabilities"),
        ],
    )
    def test_refuses(self, kwargs, selection, match):
        with pytest.raises(ValueError, match=match):
            select_rows(_explanation(**kwargs), selection, 3)


class TestRuntime:
    def test_labels_are_compared_as_strings(self):
        runtime = NlpReportBlocks(_explanation())
        assert runtime.y_pred[0] == "pos"
        assert runtime.y_test is not None

    def test_no_ground_truth_leaves_y_test_unset(self):
        assert NlpReportBlocks(_explanation(with_true=False)).y_test is None


class TestBlocks:
    def test_model_analysis(self):
        text = _markdown(NlpReportBlocks(_explanation()).block_model_analysis())
        assert "org/model" in text
        assert r"nlp\_shap" in text
        assert "neg, neu, pos" in text

    def test_dataset_analysis(self):
        column = NlpReportBlocks(_explanation()).block_dataset_analysis()
        table = column.select(pn.pane.DataFrame)[0].object
        assert list(table.columns) == ["Words", "Characters"]
        assert table.loc["max", "Words"] == "3"
        # describe()'s count is the number of texts, not of words: it is not shown.
        assert "count" not in table.index
        assert len(_figures(column)) == 1

    @pytest.mark.parametrize(("with_true", "n_traces"), [(True, 2), (False, 1)])
    def test_label_distribution(self, with_true, n_traces):
        column = NlpReportBlocks(_explanation(with_true=with_true)).block_label_distribution()
        assert len(_figures(column)[0].data) == n_traces

    def test_word_importance_has_a_tab_for_all_classes_then_each_class(self):
        column = NlpReportBlocks(_explanation()).block_word_importance(min_occurrences=1)
        tabs = column.select(pn.Tabs)[0]
        assert tabs._names == ["All classes", *LABELS]
        assert len(_figures(column)) == 4
        assert "up to 20 per chart." in _markdown(column)

    def test_word_importance_describes_its_parameters(self):
        exp = _explanation()
        text = _markdown(NlpReportBlocks(exp).block_word_importance(n_top=5, min_occurrences=2))
        assert "up to 5 per chart, among those seen at least 2 times." in text
        assert "Positive values push toward the class" in text
        text = _markdown(NlpReportBlocks(replace(exp, is_signed=False)).block_word_importance())
        assert "Positive values" not in text

    def test_single_output_model(self):
        runtime = NlpReportBlocks(_explanation(n_classes=1))
        column = runtime.block_word_importance()
        assert column.select(pn.Tabs) == []
        assert len(_figures(column)) == 1
        assert "Sample s0" in _markdown(runtime.block_local_examples(selection="first", n=1))

    def test_word_profiles(self):
        column = NlpReportBlocks(_explanation()).block_word_profiles(min_occurrences=2)
        assert column.select(pn.Tabs)[0]._names == ["good", "bad"]
        assert len(_figures(column)) == 2
        assert "average contribution to each class. Error bars" in _markdown(column)
        text = _markdown(NlpReportBlocks(_explanation()).block_word_profiles(min_occurrences=2, agg="sum"))
        assert "total contribution to each class." in text
        assert "Error bars" not in text

    def test_word_profiles_without_frequent_word(self):
        column = NlpReportBlocks(_explanation()).block_word_profiles(min_occurrences=10)
        assert "No word occurs at least 10 times" in _markdown(column)

    def test_prediction_confidence(self):
        column = NlpReportBlocks(_explanation()).block_prediction_confidence()
        assert [fig.layout.title.text for fig in _figures(column)] == ["Calibration", "Errors found by checking"]

    def test_prediction_confidence_follows_what_the_explanation_holds(self):
        column = NlpReportBlocks(_explanation(with_prob=False)).block_prediction_confidence()
        assert NO_PROBABILITIES in _markdown(column)
        exp = _explanation()
        column = NlpReportBlocks(replace(exp, y_true=exp.y_pred.copy())).block_prediction_confidence()
        assert "No misclassified sample" in _markdown(column)
        assert len(_figures(column)) == 1

    def test_error_analysis_has_a_tab_per_error_cell(self):
        column = NlpReportBlocks(_explanation()).block_error_analysis(n_examples=1)
        assert column.select(pn.Tabs)[0]._names == ["neg → pos (1)", "pos → neg (1)"]
        # Confusion matrix, then two word charts per cell.
        assert len(_figures(column)) == 5
        text = _markdown(column)
        assert "Sample s1" in text
        assert "Few samples" in text
        assert "up to 1 of these texts, those with the highest predicted probability." in text
        text = _markdown(NlpReportBlocks(_explanation(with_prob=False)).block_error_analysis())
        assert "up to 2 of these texts." in text

    def test_error_analysis_without_errors(self):
        exp = _explanation()
        column = NlpReportBlocks(replace(exp, y_true=exp.y_pred.copy())).block_error_analysis()
        assert "No misclassified sample" in _markdown(column)
        assert len(_figures(column)) == 1

    def test_suspicious_words(self):
        column = NlpReportBlocks(_explanation()).block_suspicious_words(min_share=0.4, min_error_texts=1)
        table = column.select(pn.pane.DataFrame)[0].object.set_index("Word")
        assert table.loc["good", "Why it is listed"] == "frequent (50% of texts)"
        assert "non-alphabetic" in table.loc["10", "Why it is listed"]
        assert "error-enriched (only on errors)" in table.loc["plot", "Why it is listed"]
        assert table.loc["good", "Pushes toward"] in LABELS
        text = _markdown(column)
        assert "in at least 40% of the texts" in text
        assert "**error-enriched**: at least 2 times more influential in misclassified texts" in text

    def test_word_repeated_in_one_error_is_not_error_enriched(self):
        exp = _explanation()
        tokens = [["plot"] * 3 if i == 1 else t for i, t in enumerate(exp.token_strings)]
        values = [np.ones((3, 3)) if i == 1 else v for i, v in enumerate(exp.values)]
        runtime = NlpReportBlocks(replace(exp, token_strings=tokens, values=values))
        column = runtime.block_suspicious_words(min_share=0.1, min_error_texts=2)
        why = _tables(column)[0].set_index("Word")["Why it is listed"]
        assert why["plot"] == "frequent (17% of texts)"

    def test_apostrophes_and_hyphens_are_part_of_a_word(self):
        exp = _explanation(with_true=False)
        tokens = [["don't", "well-known", "nul!"]] + exp.token_strings[1:]
        values = [np.full((3, 3), 5.0)] + exp.values[1:]
        column = NlpReportBlocks(replace(exp, token_strings=tokens, values=values)).block_suspicious_words(min_share=1)
        assert {"nul!"} == {"don't", "well-known", "nul!"} & set(_tables(column)[0]["Word"])

    def test_suspicious_words_without_ground_truth(self):
        column = NlpReportBlocks(_explanation(with_true=False)).block_suspicious_words(min_share=0.4)
        table = column.select(pn.pane.DataFrame)[0].object
        assert "Influence on errors" not in table.columns
        assert "plot" not in set(table["Word"])
        assert "misclassified" not in _markdown(column)

    def test_suspicious_words_none_flagged(self):
        column = NlpReportBlocks(_explanation(with_true=False)).block_suspicious_words(n_top=0)
        assert "No influential word is flagged" in _markdown(column)

    def test_confusion_matrix(self):
        assert len(_figures(NlpReportBlocks(_explanation()).block_confusion_matrix(normalize="true"))) == 1

    def test_performance_metrics_forwards_metric_params(self):
        column = NlpReportBlocks(_explanation()).block_performance_metrics(
            metrics=[
                {"path": "sklearn.metrics.accuracy_score", "name": "Accuracy"},
                {"path": "sklearn.metrics.f1_score", "name": "F1", "params": {"average": "macro"}},
            ]
        )
        text = _markdown(column)
        assert "**Accuracy**: 0.67" in text
        assert "**F1**" in text

    @pytest.mark.parametrize(
        "method",
        [
            "block_confusion_matrix",
            "block_performance_metrics",
            "block_prediction_confidence",
            "block_local_examples",
            "block_error_analysis",
        ],
    )
    def test_ground_truth_blocks_show_a_note_without_it(self, method):
        column = getattr(NlpReportBlocks(_explanation(with_true=False)), method)()
        assert NO_GROUND_TRUTH in _markdown(column)
        assert _figures(column) == []

    def test_local_examples_misclassified(self):
        column = NlpReportBlocks(_explanation()).block_local_examples(n=5)
        text = _markdown(column)
        assert text.index("Sample s4") < text.index("Sample s1")
        assert "(0.95), true **pos**" in text
        assert len(column.select(pn.pane.HTML)) >= 2
        assert _figures(column) == []

    def test_local_examples_most_confident_per_class(self):
        text = _markdown(NlpReportBlocks(_explanation()).block_local_examples(selection="prototype", n=1))
        assert "For each class, the correct predictions with the highest probability (1 per class)." in text
        column = NlpReportBlocks(_explanation(with_true=False)).block_local_examples(selection="prototype", n=1)
        assert "For each class, the predictions with the highest probability" in _markdown(column)

    def test_local_examples_without_probabilities(self):
        column = NlpReportBlocks(_explanation(with_prob=False)).block_local_examples(selection="uncertain")
        assert NO_PROBABILITIES in _markdown(column)

    def test_local_examples_without_match(self):
        exp = _explanation()
        exp = replace(exp, y_true=exp.y_pred.copy())
        column = NlpReportBlocks(exp).block_local_examples()
        assert "No sample matches" in _markdown(column)


class TestClassOverlap:
    @pytest.mark.parametrize("kwargs", [{}, {"with_true": False}, {"with_prob": False}])
    def test_every_column_is_explained(self, kwargs):
        exp = _explanation(**kwargs)
        if exp.y_prob is not None:
            exp = _with_class_probabilities(exp)
        column = NlpReportBlocks(exp, neighbors=_neighbors(exp)).block_class_overlap()
        text = _markdown(column)
        explained = re.findall(r"- \*\*(.+?)\*\*: ", text)
        assert explained == list(_tables(column)[0].columns[1:])
        assert ("labelled" in text) == exp.has_ground_truth

    def test_contested_texts_are_borderline_or_confused(self):
        exp = _with_class_probabilities(_explanation())
        column = NlpReportBlocks(exp).block_class_overlap(min_occurrences=1)
        table = _tables(column)[0].set_index("Classes")
        # neg/pos: rows 1 and 4 are confused, one each way. neu/pos: row 0 is borderline.
        assert table.loc["neg / pos", "Contested texts"] == "2 (33%)"
        assert table.loc["neg / pos", "Errors (true → predicted)"] == "neg → pos: 1, pos → neg: 1"
        assert table.loc["neu / pos", "Borderline texts"] == 1
        assert "neg / neu" not in table.index
        assert column.select(pn.Tabs)[0]._names == list(table.index)
        assert "Sample s0" in _markdown(column)

    def test_shared_words_push_toward_both_classes(self):
        exp = _with_class_probabilities(_explanation())
        values = [
            np.full((len(t), 3), [0.5, -0.1, 0.4]) if "good" not in t else np.zeros((len(t), 3))
            for t in exp.token_strings
        ]
        column = NlpReportBlocks(replace(exp, values=values)).block_class_overlap(min_occurrences=1, n_words=20)
        table = _tables(column)[0].set_index("Classes")["Words pushing toward both"]
        assert set(table["neg / pos"].split(", ")) == {"bad", "plot", "boring", "and", "fine", "10"}
        assert table["neu / pos"] == "-"

    def test_columns_follow_what_the_explanation_holds(self):
        without_truth = _with_class_probabilities(_explanation(with_true=False))
        table = _tables(NlpReportBlocks(without_truth).block_class_overlap())[0]
        assert list(table["Classes"]) == ["neu / pos"]
        assert "Errors (true → predicted)" not in table.columns
        table = _tables(NlpReportBlocks(_explanation(with_prob=False)).block_class_overlap())[0]
        assert "Borderline texts" not in table.columns

    def test_neighbors_of_contested_texts(self):
        exp = _with_class_probabilities(_explanation())
        neighbors = _neighbors(exp)
        neighbors["neighbor_label"] = ["pos", "neg", "pos", "pos"]
        column = NlpReportBlocks(exp, neighbors=neighbors).block_class_overlap()
        table = _tables(column)[0].set_index("Classes")
        # neg/pos is contested on rows 1 and 4; no other text was audited.
        assert table.loc["neg / pos", "Nearest training examples"] == "neg 25%, pos 75%"
        assert table.loc["neg / pos", "Near both classes"] == "50%"
        assert table.loc["neu / pos", "Near both classes"] == "-"
        more = neighbors.iloc[:2].assign(sample=2, text=exp.texts.iloc[2])
        column = NlpReportBlocks(exp, neighbors=pd.concat([neighbors, more])).block_class_overlap()
        assert _tables(column)[0].set_index("Classes").loc["neg / pos", "Near both classes"] == (
            "50% (other texts: 100%)"
        )

    def test_examples_are_hidden_behind_a_button(self):
        column = NlpReportBlocks(_with_class_probabilities(_explanation())).block_class_overlap()
        assert [button.name for button in column.select(pn.widgets.Toggle)] == ["Show examples"]
        assert not column.select(pn.Tabs)[0].visible

    @pytest.mark.parametrize("kwargs", [{"with_true": False, "with_prob": False}, {"n_classes": 1}])
    def test_not_available(self, kwargs):
        assert "Not available" in _markdown(NlpReportBlocks(_explanation(**kwargs)).block_class_overlap())

    def test_nothing_contested(self):
        exp = _explanation(with_prob=False)
        column = NlpReportBlocks(replace(exp, y_true=exp.y_pred.copy())).block_class_overlap()
        assert "No text is contested" in _markdown(column)


class TestAudits:
    def test_robustness(self):
        exp = _explanation()
        column = NlpReportBlocks(exp, counterfactuals=_counterfactuals(exp)).block_counterfactual_robustness()
        assert "searched on 4 texts" in _markdown(column)
        shares, words, examples = _tables(column)
        shares = shares.set_index("Predicted class")
        assert shares.loc["All classes"].tolist() == [4, "50%", "75%"]
        assert shares.loc["pos"].tolist() == [3, "67%", "67%"]
        assert "neu" not in shares.index
        assert words.iloc[0].tolist() == ["good", 2, 3, "pos → neg"]
        # One row per edit, the most common word first.
        assert examples["Edit"].tolist() == ["−good", "−boring, −bad"]
        assert examples["Sample"].tolist() == ["s0", "s3"]
        assert examples["After"].tolist() == ["neg (0.60)", "pos (0.70)"]

    def test_robustness_without_audit_or_change(self):
        exp = _explanation()
        assert NO_COUNTERFACTUALS in _markdown(NlpReportBlocks(exp).block_counterfactual_robustness())
        unchanged = _counterfactuals(exp).assign(n_edits=0)
        column = NlpReportBlocks(exp, counterfactuals=unchanged).block_counterfactual_robustness()
        assert "No edit changing the prediction" in _markdown(column)

    def test_error_analysis_tells_what_the_neighbors_are_labelled(self):
        exp = _explanation()
        column = NlpReportBlocks(exp, neighbors=_neighbors(exp)).block_error_analysis()
        text = _markdown(column)
        assert "**1 of 2 errors (50%)**: all 2 carry the predicted label" in text
        assert "**1 of 2 errors (50%)**: at least 2 of 2 carry the true label" in text
        assert "For correct predictions" not in text
        summary, *examples = _tables(column)
        assert summary.to_numpy().tolist() == [
            ["All errors", 2, "50%", "50%", 1, 1],
            ["neg → pos", 1, "100%", "0%", 1, 0],
            ["pos → neg", 1, "0%", "100%", 0, 1],
        ]
        assert [table["Label"].tolist() for table in examples] == [["pos", "pos"], ["pos", "pos"]]
        assert NO_NEIGHBORS in _markdown(NlpReportBlocks(exp).block_error_analysis())

    def test_error_analysis_compares_with_correct_predictions(self):
        exp = _explanation()
        correct = _neighbors(exp).iloc[:2].assign(sample=0, text=exp.texts.iloc[0], neighbor_label=["pos", "neg"])
        neighbors = pd.concat([_neighbors(exp), correct])
        text = _markdown(NlpReportBlocks(exp, neighbors=neighbors).block_error_analysis())
        assert "For correct predictions, **50%** carry the predicted label" in text
        text = _markdown(NlpReportBlocks(exp, neighbors=correct).block_error_analysis())
        assert "covers no misclassified text" in text

    def test_examples_show_neighbors_of_audited_samples_only(self):
        exp = _explanation()
        runtime = NlpReportBlocks(exp, neighbors=_neighbors(exp))
        assert len(_tables(runtime.block_local_examples(selection="misclassified"))) == 2
        assert _tables(runtime.block_local_examples(selection="misclassified", show_neighbors=False)) == []
        assert _tables(runtime.block_local_examples(selection="first", n=1)) == []

    @pytest.mark.parametrize("name", ["counterfactuals", "neighbors"])
    def test_refuses_an_audit_of_other_texts(self, name):
        exp = _explanation()
        audit = {"counterfactuals": _counterfactuals, "neighbors": _neighbors}[name](exp)
        with pytest.raises(ValueError, match=name):
            NlpReportBlocks(exp, **{name: audit.assign(text="other")})
        with pytest.raises(ValueError, match=name):
            NlpReportBlocks(exp, **{name: audit.assign(sample=99)})


class TestAnyExplanation:
    """What another dataset or model brings: labels, languages and sizes unlike the demo's."""

    def _many_classes(self, n: int = 30) -> NlpExplanation:
        """``n`` classes with one text each, class ``i`` predicted as ``i + 1`` for the first three."""
        names = [f"c{i:02d}" for i in range(n)]
        texts = pd.Series([f"word{i}" + " shared" * (1 + i % 2) for i in range(n)])
        prob = pd.DataFrame(np.eye(n)[[1, 2, 3, *range(3, n)]], columns=names)
        return NlpExplanation(
            texts=texts,
            token_strings=[t.split() for t in texts],
            values=[np.random.default_rng(i).normal(size=(2 + i % 2, n)) for i in range(n)],
            base_values=np.zeros((n, n)),
            y_pred=prob.idxmax(axis=1),
            y_prob=prob,
            y_true=pd.Series(names),
            label_names=names,
            folds_case=True,
            backend_name="nlp_shap",
            is_additive=True,
            reference_kind="point",
            output_space="probability",
        )

    def test_missing_labels_are_neither_right_nor_wrong(self):
        exp = _explanation()
        exp = replace(exp, y_true=exp.y_true.where(exp.texts.index != "s4"))
        runtime = NlpReportBlocks(exp)
        assert len(runtime.y_test) == len(runtime.y_pred) == 5
        assert select_rows(exp, "misclassified", 5) == [1]
        assert len(_figures(runtime.block_label_distribution())[0].data) == 2
        assert "nan" not in _markdown(runtime.block_local_examples(selection="first", n=6))
        assert "5 texts checked" in str(_figures(runtime.block_prediction_confidence())[1].data[0].hovertext)
        assert NlpReportBlocks(replace(exp, y_true=exp.y_true.where([False] * 6))).y_test is None

    def test_errors_on_unknown_labels_only_are_still_errors(self):
        exp = _explanation()
        exp = replace(exp, y_true=exp.y_pred.where(exp.texts.index != "s4", "other"))
        text = _markdown(NlpReportBlocks(exp).block_error_analysis())
        assert "Every error is on a label the model does not have" in text
        assert "No misclassified sample" not in text

    def test_many_classes_are_capped(self):
        exp = self._many_classes()
        runtime = NlpReportBlocks(exp)
        column = runtime.block_word_importance(max_classes=5)
        # c03 is predicted twice and labelled once; ties keep the model's order.
        assert column.select(pn.Tabs)[0]._names == ["All classes", "c01", "c02", "c03", "c04", "c05"]
        assert "Showing the 5 classes with the most texts, of 30" in _markdown(column)
        matrix = _figures(runtime.block_confusion_matrix(max_classes=4))[0]
        assert list(matrix.data[0].x) == ["c00", "c01", "c02", "c03"]
        recall = _figures(runtime.block_confusion_matrix(max_classes=4, normalize="true"))[0]
        assert len(recall.data[0].x) == 30  # over four columns only, it would be too high
        profile = _figures(runtime.block_word_profiles(min_occurrences=1, n_words=1, max_classes=3))[0]
        assert len(profile.data[0].y) == 3
        information = _markdown(runtime.block_model_analysis(max_classes=2))
        assert "**Number of classes**: 30" in information
        assert "**Classes**: c00, c01…" in information
        assert select_rows(exp, "prototype", 1, max_classes=4) == [3, 4]
        assert len(_figures(runtime.block_label_distribution(max_classes=4))[0].data[0].y) == 5

    def test_default_template_on_many_classes(self, tmp_path, caplog):
        self._many_classes().generate_report(tmp_path / "report.html")
        assert caplog.records == []

    def test_class_names_are_shown_literally(self):
        exp = _explanation()
        exp = replace(exp, label_names=["__a__", "b*c*", "<i>"], y_pred=exp.y_pred.map({"pos": "__a__", "neg": "<i>"}))
        text = _markdown(NlpReportBlocks(replace(exp, y_true=None)).block_local_examples(selection="first", n=1))
        assert r"predicted **\_\_a\_\_**" in text
        assert _escape("<i>") == r"\<i\>"

    def test_excerpt_is_centred_on_the_edited_word(self):
        text = "a " * 400 + "Target" + " b" * 400
        excerpt = _excerpt(text, "target")
        assert "Target" in excerpt
        assert excerpt.startswith("…") and excerpt.endswith("…")
        assert len(excerpt) <= 302
        assert _excerpt("short", "absent") == "short"

    def test_two_reports_hold_the_same_content(self):
        def content() -> str:
            exp = _explanation()
            runtime = NlpReportBlocks(exp, counterfactuals=_counterfactuals(exp), neighbors=_neighbors(exp))
            parts = []
            for name in ("word_importance", "word_profiles", "error_analysis", "class_overlap", "suspicious_words"):
                column = getattr(runtime, f"block_{name}")()
                parts += [_markdown(column), *(t.to_json() for t in _tables(column))]
                parts += [figure.to_json() for figure in _figures(column)]
            return "\n".join(parts)

        assert content() == content()


class TestBaseReportBlocks:
    def test_performance_metrics_reads_y_test_and_y_pred(self):
        runtime = BaseReportBlocks()
        with pytest.raises(ValueError, match="requires y_test"):
            runtime.block_performance_metrics()
        runtime.y_test, runtime.y_pred = [0, 1, 1], [0, 1, 0]
        column = runtime.block_performance_metrics(
            metrics=[{"path": "sklearn.metrics.recall_score", "name": "Recall", "params": {"pos_label": 0}}]
        )
        assert "**Recall**: 1.00" in _markdown(column)


class TestGenerateReport:
    def test_default_template(self, tmp_path, caplog):
        output = tmp_path / "nested" / "report.html"
        with caplog.at_level(logging.ERROR):
            _explanation().generate_report(output)
        assert caplog.records == []
        html_text = output.read_text(encoding="utf-8")
        for title in ("Model analysis", "Word importance", "Error analysis", "Suspicious words", "Most confident"):
            assert title in html_text

    def test_audits(self, tmp_path):
        exp = _explanation()
        output = tmp_path / "report.html"
        exp.generate_report(output, counterfactuals=_counterfactuals(exp), neighbors=_neighbors(exp))
        html_text = output.read_text(encoding="utf-8")
        assert "Least expected changes" in html_text
        assert "train a" in html_text
        with pytest.raises(ValueError, match="block_instance"):
            exp.generate_report(output, block_instance=NlpReportBlocks(exp), neighbors=_neighbors(exp))

    def test_custom_runtime_and_template(self, tmp_path):
        class CustomBlocks(NlpReportBlocks):
            @block
            def block_corpus_size(self, title: str = "Corpus size"):
                return title, [f"{self.explanation.n_samples} texts"]

        config = tmp_path / "report.yml"
        config.write_text("sections:\n  - type: corpus_size\n", encoding="utf-8")
        output = tmp_path / "report.html"
        exp = _explanation()
        exp.generate_report(output, yaml_path=config, block_instance=CustomBlocks(exp))
        assert "6 texts" in output.read_text(encoding="utf-8")

    def test_missing_report_extra(self, monkeypatch):
        def _missing(name, extra=""):
            raise ImportError(f'Missing optional dependency "{name}". {extra}')

        monkeypatch.setattr("shapash.explainer.nlp_explanation.import_optional_module", _missing)
        with pytest.raises(ImportError, match=r"shapash\[report\]"):
            _explanation().generate_report("unused.html")

    def test_template_is_exportable(self, tmp_path):
        export_report_yml(ReportTemplate.DEFAULT_NLP, str(tmp_path))
        assert (tmp_path / "default_nlp_report.yml").exists()
