"""Integration test of the NLP report: real model, both audits, then the default report without the model."""

import logging

import pytest

transformers = pytest.importorskip("transformers")
pytest.importorskip("torch")
pytest.importorskip("panel")
pytestmark = pytest.mark.nlp

from shapash.explainer.nlp_explainer import NlpExplainer  # noqa: E402
from shapash.explainer.nlp_explanation import NlpExplanation  # noqa: E402
from shapash.model import HFClassifierModel  # noqa: E402

MODEL_NAME = "bhadresh-savani/distilbert-base-uncased-emotion"
TRAINING = {
    "i feel happy and proud": "joy",
    "it was a joyful evening": "joy",
    "i feel terrified of the dark": "fear",
    "i am scared and anxious": "fear",
    "i am furious with them": "anger",
    "i feel sad and lonely": "sadness",
}
TEXTS = {
    "i am so happy today": "joy",
    "i feel terrified and alone": "fear",
    "i feel furious about this": "anger",
    "what a wonderful and joyful day, isn't it?": "joy",
    "i am scared of the dark": "fear",
    "i feel sad since 2020": "sadness",
    "i feel thrilled with the result": "anger",  # wrong on purpose: the error sections need an error
}


def test_default_report_from_a_real_model(tmp_path, caplog):
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_NAME)
        classifier = transformers.AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    except Exception as exc:  # network / cache miss
        pytest.skip(f"model unavailable: {exc}")
    xpl = NlpExplainer(HFClassifierModel(classifier, tokenizer)).fit(list(TRAINING), y=list(TRAINING.values()))
    explanation = xpl.explain(list(TEXTS), y=list(TEXTS.values()))
    counterfactuals, neighbors = xpl.counterfactual_audit(explanation), xpl.neighbor_audit(explanation)
    explanation.save(tmp_path / "explanation.xpl")
    reloaded = NlpExplanation.load(tmp_path / "explanation.xpl")

    output = tmp_path / "report.html"
    with caplog.at_level(logging.ERROR, logger="shapash.report"):
        reloaded.generate_report(output, counterfactuals=counterfactuals, neighbors=neighbors)

    # A block that fails is logged and replaced by an error box: the file is written all the same.
    assert [record.getMessage() for record in caplog.records if record.name.startswith("shapash.report")] == []
    html = output.read_text(encoding="utf-8")
    # Lists rather than `in html`: on a failure, pytest takes minutes to compare with such a long text.
    notes = ["Not available", "ot computed", "No misclassified sample", "No edit changing the prediction"]
    assert [note for note in notes if note in html] == []
    contents = ["Calibration", "Training examples nearest to the errors", "Near both classes", "Least expected"]
    assert [content for content in contents if content not in html] == []
