"""Unit tests for the NLP report runtime and ``NlpExplanation.generate_report``."""

import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import panel as pn
import pytest

from shapash.explainer.nlp_explanation import NlpExplanation
from shapash.report import ReportTemplate, export_report_yml
from shapash.report.blocks import BaseReportBlocks, block
from shapash.report.nlp_blocks import NO_GROUND_TRUTH, NO_PROBABILITIES, NlpReportBlocks, select_rows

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
        assert "nlp_shap" in text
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

    def test_error_analysis_without_errors(self):
        exp = _explanation()
        column = NlpReportBlocks(replace(exp, y_true=exp.y_pred.copy())).block_error_analysis()
        assert "No misclassified sample" in _markdown(column)
        assert len(_figures(column)) == 1

    def test_suspicious_words(self):
        column = NlpReportBlocks(_explanation()).block_suspicious_words(min_share=0.4, min_error_occurrences=1)
        table = column.select(pn.pane.DataFrame)[0].object.set_index("Word")
        assert table.loc["good", "Why it is listed"] == "frequent (50% of texts)"
        assert "non-alphabetic" in table.loc["10", "Why it is listed"]
        assert "error-enriched (only on errors)" in table.loc["plot", "Why it is listed"]
        assert table.loc["good", "Pushes toward"] in LABELS

    def test_suspicious_words_without_ground_truth(self):
        column = NlpReportBlocks(_explanation(with_true=False)).block_suspicious_words(min_share=0.4)
        table = column.select(pn.pane.DataFrame)[0].object
        assert "Influence on errors" not in table.columns
        assert "plot" not in set(table["Word"])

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

    def test_local_examples_without_probabilities(self):
        column = NlpReportBlocks(_explanation(with_prob=False)).block_local_examples(selection="uncertain")
        assert NO_PROBABILITIES in _markdown(column)

    def test_local_examples_without_match(self):
        exp = _explanation()
        exp = replace(exp, y_true=exp.y_pred.copy())
        column = NlpReportBlocks(exp).block_local_examples()
        assert "No sample matches" in _markdown(column)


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
        for title in ("Model analysis", "Word importance", "Error analysis", "Suspicious words", "Class prototypes"):
            assert title in html_text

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
