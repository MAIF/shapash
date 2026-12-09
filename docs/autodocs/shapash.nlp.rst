Text data (NLP)
===============

Explainability for text classifiers, with its own entry point: ``NlpExplainer``. It needs the ``nlp``
extra (``pip install shapash[nlp]``).

Explainer and explanation
-------------------------

.. autoclass:: shapash.explainer.nlp_explainer.NlpExplainer

.. autoclass:: shapash.explainer.nlp_explanation.NlpExplanation

.. autoclass:: shapash.explainer.nlp_plotter.NlpPlotter

.. autofunction:: shapash.explainer.nlp_comparison.corpus_agreement

.. autoclass:: shapash.compute.embeddings.Embedding

Webapp
------

.. autoclass:: shapash.webapp.nlp_app.NlpWebApp

Report
------

:meth:`NlpExplanation.generate_report <shapash.explainer.nlp_explanation.NlpExplanation.generate_report>`
writes a standalone HTML report from an explanation; it needs the ``report`` extra. Export the
default layout with ``export_report_yml(ReportTemplate.DEFAULT_NLP)`` to edit it, or subclass
:class:`~shapash.report.nlp_blocks.NlpReportBlocks` to add blocks. See :doc:`shapash.report`.

Text models
-----------

.. autoclass:: shapash.model.HFClassifierModel

.. autoclass:: shapash.model.HFPipelineModel

.. autoclass:: shapash.model.EncoderClassifierModel

.. autoclass:: shapash.model.TorchClassifierModel

.. autoclass:: shapash.model.SentenceTransformerModel

.. autoclass:: shapash.model.TextModel

.. autofunction:: shapash.model.has_capabilities

Backends
--------

.. autoclass:: shapash.backend.NlpBackend
   :exclude-members: set_fit_request

.. autoclass:: shapash.backend.NlpShapBackend
   :exclude-members: set_fit_request

.. autoclass:: shapash.backend.NlpLimeBackend
   :exclude-members: set_fit_request

.. autoclass:: shapash.backend.NlpCaptumLigBackend
   :exclude-members: set_fit_request
