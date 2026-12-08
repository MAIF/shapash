"""Prototype NLP explainer for text classification models.

``NlpExplainer`` follows a ``fit``/``explain`` seam: ``fit(X_reference, y=None)`` learns
reference state (the similar-example / label-noise-probe corpus) and
``explain(X, y=None)`` runs the backend and returns an immutable
:class:`~shapash.explainer.nlp_explanation.NlpExplanation` — the explainer
itself keeps no compiled batch.
"""

from __future__ import annotations

import logging
import re
import threading
import warnings
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from shapash.__version__ import __version__
from shapash.backend.nlp_backend import NlpBackend, NlpContributions
from shapash.backend.nlp_shap_backend import NlpShapBackend
from shapash.compute.diagnostics.label_noise import (
    LabelNoiseReport,
    detect_label_issues,
    has_usable_probabilities,
)
from shapash.compute.diagnostics.label_probe import LabelProbe
from shapash.compute.embedding_store import EmbeddingStore
from shapash.compute.embeddings import Embedding
from shapash.compute.generators.ablation_flip import AblationFlipGenerator
from shapash.compute.generators.base import Counterfactual, CounterfactualGenerator, Field
from shapash.compute.generators.cf_utils import display_form, format_edit
from shapash.compute.generators.hotflip import HotFlipGenerator
from shapash.compute.hashing import hash_corpus
from shapash.compute.retrieval.similar_examples import Neighbor, SimilarExampleRetriever
from shapash.explainer.nlp_explanation import NlpExplanation
from shapash.model.base import (
    SupportsEmbeddings,
    SupportsTokenization,
    TextModel,
    has_capabilities,
    resolve_class_names,
)
from shapash.model.hf import HFPipelineModel, _probs_from_pipeline_output
from shapash.webapp.nlp_app import NlpWebApp
from shapash.webapp.utils.launch import RunningApp

logger = logging.getLogger(__name__)

# Built-in counterfactual generators, in preference order: HotFlip (gradient-based, richer
# substitutions) first, AblationFlip (forward-pass-only removal) as the broader fallback. Every entry
# compatible with the bound model is offered in the webapp's method selector.
_BUILTIN_CF_GENERATORS: tuple[type[CounterfactualGenerator], ...] = (HotFlipGenerator, AblationFlipGenerator)


def _looks_like_pipeline(model: object) -> bool:
    """Heuristic: a HuggingFace ``text-classification`` pipeline is callable and has a tokenizer."""
    return callable(model) and hasattr(model, "tokenizer")


def _cache_file(data_hash: str, cache_dir: Path) -> Path:
    return cache_dir / f"{data_hash}.xpl"


_RELEASE_RE = re.compile(r"\d+\.\d+\.\d+")


def _cache_release() -> str:
    """The shapash release (``major.minor.patch``) that scopes explanation cache entries.

    Every release, patch releases included, gets its own entries: a patch may fix how a backend
    computes, and a stale entry looks exactly like a correct one. Anything after the patch number is
    dropped, so a release candidate shares the final release's entries, and a development build
    (``2.10.1.dev13+g<hash>.d<date>``) keeps one key across commits and days instead of missing on
    each. A source tree that was never installed has no parsable version and falls back to the raw
    string.
    """
    match = _RELEASE_RE.match(__version__)
    return match.group() if match else __version__


def _load_cached(cache_path: Path | None) -> NlpExplanation | None:
    """Read a cached explanation, or return ``None`` when the entry cannot be read.

    An unreadable entry is a **miss, not a failure**: a damaged file, or one written by a shapash
    build whose layout this reader cannot parse (the key changes with every release, not with every
    commit), and a cache exists so the caller need not care whether the answer was on disk.
    :meth:`NlpExplanation.load` called directly still raises.

    Scoped to the errors a stale or damaged entry produces (a missing meta key or parquet member,
    a truncated zip) rather than bare ``Exception``, so a genuine reader bug still surfaces.
    """
    if cache_path is None or not cache_path.exists():
        return None
    try:
        return NlpExplanation.load(cache_path)
    except (KeyError, ValueError, OSError, zipfile.BadZipFile) as exc:
        logger.warning("Ignoring unreadable explanation cache entry %s (%s) — recomputing.", cache_path, exc)
        return None


def _canonical(value: Any) -> Any:
    """``value`` with every dict replaced by its sorted items, recursively — for a stable cache key.

    Two logically identical settings written in a different order (``{"x": 1, "y": 2}`` and
    ``{"y": 2, "x": 1}``) then have the same ``repr``.
    """
    if isinstance(value, dict):
        return tuple(sorted(((str(k), _canonical(v)) for k, v in value.items()), key=lambda kv: kv[0]))
    if isinstance(value, list | tuple):
        return tuple(_canonical(v) for v in value)
    return value


def _prediction_frame(probs: np.ndarray, label_names: list[str] | None, index: pd.Index) -> pd.DataFrame:
    """The predicted class (``"prediction"``), then one probability column per class."""
    names = list(label_names) if label_names else [str(i) for i in range(probs.shape[1])]
    if len(names) != probs.shape[1]:
        raise ValueError(f"label_names has {len(names)} entries but the model returned {probs.shape[1]} columns.")
    result = pd.DataFrame(probs, index=index, columns=names)
    result.insert(0, "prediction", pd.Series([names[i] for i in probs.argmax(axis=1)], index=index))
    return result


class NlpExplainer:
    """Minimal explainer for text classification — token-level contributions.

    Uses ``NlpShapBackend`` by default.  Pass a backend instance to switch to a different
    explanation method (e.g. ``NlpLimeBackend``) or to change its settings. A backend holds settings
    only: the explainer binds a fresh copy of it to ``model`` (and ``label_names``), so the instance
    passed in is never modified and can be reused across explainers.

    Parameters
    ----------
    model : TextModel or callable
        A ``TextModel`` adapter, a ``transformers`` text-classification pipeline, or a bare scoring
        callable ``f(texts: list[str]) -> np.ndarray`` of shape ``(n_texts, n_classes)`` holding class
        probabilities (then pass ``label_names`` in the same column order). A bare callable cannot
        drive the What-if Lab or similar-examples panels, which need a ``TextModel``.
    label_names : list[str], optional
        Class names in the order of the model's output columns, used in plot titles and the webapp class
        selector. Only needed when ``model`` does not know them, as a bare callable. Nothing can check
        their order then.
    backend : NlpBackend, optional
        The explanation method and its settings, e.g. ``NlpShapBackend(output_space="logit")`` or
        ``NlpLimeBackend(explainer_compute_args={"num_samples": 3000})``. Defaults to
        ``NlpShapBackend()``.
    cf_generator : CounterfactualGenerator, optional
        Counterfactual generator driving the webapp's "What-if Lab" panel and
        :meth:`generate_counterfactuals` — finds the smallest text edit that flips the model's
        prediction. When given, used verbatim as the sole (active) generator — no auto-discovery.
        When ``None`` (default), every built-in generator compatible with the model — checked via
        capabilities, e.g. gradient-based ``HotFlipGenerator`` needs ``SupportsGradients``, while
        forward-pass-only ``AblationFlipGenerator`` works even on a prediction-only pipeline — is
        auto-registered (see :meth:`available_cf_generators`), so the webapp can switch between
        them live; the first one becomes the default/active generator (:attr:`cf_generator`).

    Attributes
    ----------
    backend : NlpBackend
        The backend bound to ``model``: a fitted copy of the one passed in.

    Raises
    ------
    TypeError
        If the backend cannot explain ``model`` (a missing capability, or a logit space the model
        cannot return).
    ValueError
        If ``label_names`` has duplicates, or is not exactly the class names of a model that has its own,
        in the same order.

    Examples
    --------
    >>> import transformers
    >>> pipe = transformers.pipeline("text-classification", model="...", return_all_scores=True)
    >>> xpl = NlpExplainer(pipe, label_names=["sadness", "joy", "love", "anger", "fear", "surprise"])
    >>> xpl.fit(reference_texts, y=reference_labels)  # optional — see fit()
    >>> explanation = xpl.explain(texts)
    >>> xpl.run_app(explanation, port=8050)

    A bare scoring function works too — any callable mapping ``list[str]`` to an
    ``(n_texts, n_classes)`` probability array — here an sklearn text classifier explained with LIME.
    ``label_names`` must follow the array's column order:

    >>> from sklearn.feature_extraction.text import TfidfVectorizer
    >>> from sklearn.linear_model import LogisticRegression
    >>> from sklearn.pipeline import make_pipeline
    >>> from shapash.backend.nlp_lime_backend import NlpLimeBackend
    >>> clf = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(train_texts, train_labels)
    >>> classifier_fn = clf.predict_proba
    >>> label_names = list(clf.classes_)
    >>> xpl = NlpExplainer(classifier_fn, label_names=label_names, backend=NlpLimeBackend())
    >>> explanation = xpl.explain(texts)
    """

    def __init__(
        self,
        model: Any,
        label_names: list[str] | None = None,
        backend: NlpBackend | None = None,
        cf_generator: CounterfactualGenerator | None = None,
    ) -> None:
        self.model = model

        # Wrap the model in a capability-aware TextModel adapter when possible. A raw HuggingFace
        # pipeline becomes an HFPipelineModel (predict-only); a TextModel is used as-is; anything
        # else (e.g. a LIME classifier_fn) leaves _text_model as None and the legacy path is kept.
        if isinstance(model, TextModel):
            self._text_model: TextModel | None = model
        elif _looks_like_pipeline(model):
            self._text_model = HFPipelineModel(model, label_names)
        else:
            self._text_model = None
        self.label_names = resolve_class_names(label_names, getattr(self._text_model, "label_names", None))

        # The explainer owns the model: the backend is bound here, once, on a fresh copy built from
        # its settings — never the caller's instance, which stays unbound and reusable. A copy from
        # get_params, not sklearn's clone: clone deep-copies every setting, and a masker (holding a
        # tokenizer) or an explainer_args model would be duplicated in memory for nothing.
        settings = backend if backend is not None else NlpShapBackend()
        target = self._text_model if self._text_model is not None else model
        self.backend: NlpBackend = type(settings)(**settings.get_params(deep=False)).fit(target, self.label_names)

        # Counterfactual generators: explicit > auto-discovered > none. An explicit ``cf_generator``
        # is used verbatim (no surprise additions). Otherwise every built-in compatible with the model
        # is offered — so the webapp can switch methods live — with HotFlip preferred and AblationFlip
        # (forward-pass-only) covering prediction-only models such as a plain pipeline. ``cf_generator``
        # stays the *active/default* generator for callers that don't select one.
        if cf_generator is not None:
            generators: list[CounterfactualGenerator] = [cf_generator]
        elif self._text_model is not None:
            generators = [
                cls(self._text_model) for cls in _BUILTIN_CF_GENERATORS if cls.is_compatible(self._text_model)
            ]
        else:
            generators = []
        self.cf_generators: dict[str, CounterfactualGenerator] = {g.name: g for g in generators}
        self.cf_generator: CounterfactualGenerator | None = generators[0] if generators else None

        # Reference state (similar-example retrieval / label-noise probe corpus) is *fit-time*, not
        # constructor-time — see fit(). Not initialized here at all: every reader already goes through
        # getattr(self, "_retriever"/"reference_"/"_label_probe", None) (see can_find_similar,
        # can_probe_labels, _attach_probe), which is also what keeps the object.__new__ bypass some
        # tests use working without ever calling __init__ or fit().

        # Private memoization for explain() — (hash, NlpExplanation), never assigned to public state
        # otherwise (the compiled batch is only ever returned, never stored on self beyond this key).
        # Excludes anything not determined by (texts, model, backend) — ground truth, class names —
        # so a keyed cache entry can never carry a stale y (explain() overrides texts/y_true on read).
        self._computed_cache: tuple[str, NlpExplanation] | None = None

        # Serializes the live compute ops (predict / explain_text / find_similar / generate) — the
        # webapp runs Dash callbacks on Werkzeug's threaded server, and the shared HF fast tokenizer
        # (used directly *and* via the SHAP pipeline) is not thread-safe: concurrent calls raise
        # "Already borrowed". Re-entrant so explain_text can nest predict on the same thread.
        self._compute_lock = threading.RLock()

    def fit(
        self,
        X_reference: list[str] | pd.Series | None = None,
        y: list[str] | pd.Series | None = None,
        cache_dir: str | Path | None = None,
        precompute: bool = True,
    ) -> NlpExplainer:
        """Learn reference state: the similar-example / label-noise-probe corpus.

        None of the three built-in backends (SHAP, LIME, Captum LIG) have fit-time reference needs
        of their own — see ``NlpBackend.reference_kind`` on each (``"none"``/``"point"``: a masker
        that infers itself, or a point constructed by the tokenizer, neither learned from data). So
        calling ``fit`` is optional; :meth:`explain` works standalone, exactly as ``compile`` did.
        What *is* fit-time reference state for text is the corpus this method learns:

        Parameters
        ----------
        X_reference : list[str] or pd.Series, optional
            Reference pool for similar-example retrieval — typically the model's training set.
            When given *and* the model supports embeddings, the webapp gains a "Similar Examples"
            panel that retrieves the most similar reference examples for the selected/edited text.
            Ignored when the model cannot embed (e.g. a prediction-only pipeline).
            Neighbours are compared in the model's own ``embedding_space``. To compare in a
            different space, set the model's ``embedding_space`` — that moves the neighbours and
            any scatter built by :meth:`compute_projection` together, since both read the space
            through the same store.
        y : list[str] or pd.Series, optional
            Labels for ``X_reference``. When given, this corpus additionally trains the label-noise
            panel's independent probe (:meth:`can_probe_labels`), which needs no model and so is
            available even when retrieval is not.
        cache_dir : str or Path, optional
            When given, the reference embedding bank is persisted here and reloaded on later runs,
            so only the first call pays the (one-off) cost of embedding the reference corpus.
        precompute : bool, optional
            Embed the reference corpus here rather than on first use (default). The bank is the
            expensive, amortizable half of retrieval — one forward pass per reference example — and
            paying it in ``fit`` is what makes ``fit`` actually *fit*: the cost, and any failure
            (a corpus the model cannot encode, an unwritable ``cache_dir``), surface at the call
            that asked for them instead of inside the first webapp callback that happens to touch
            the panel. Set ``False`` to keep the old lazy behaviour — worth it for a large corpus
            behind a feature you may never open. No effect when no retriever was built.

        Returns
        -------
        NlpExplainer
            ``self``, following the scikit-learn ``fit`` convention.

        Notes
        -----
        Sets ``self.reference_`` (the ``(texts, labels)`` pair, or ``None``) and ``self.classes_``
        (label names — from the model when known, else derived from ``y``) with the sklearn
        trailing-underscore convention for fitted state. Does not subclass ``BaseEstimator``: text
        models here are HuggingFace pipelines / torch models, not sklearn estimators, so there is no
        ``Pipeline``/skrub interop need to justify full conformance (``get_params``/``clone``) the
        way there is for the tabular explainer.
        """
        ref_texts = list(X_reference) if X_reference is not None else None
        ref_labels = list(y) if y is not None else None
        if ref_texts is not None and ref_labels is not None and len(ref_texts) != len(ref_labels):
            raise ValueError(f"y length ({len(ref_labels)}) must match X_reference length ({len(ref_texts)}).")

        self._retriever: SimilarExampleRetriever | None = None
        if ref_texts is not None and has_capabilities(self._text_model, SupportsEmbeddings):
            self._retriever = SimilarExampleRetriever(
                self._text_model,  # type: ignore[arg-type]  # has_capabilities narrows the capability
                reference_texts=ref_texts,
                reference_labels=ref_labels,
                cache_dir=cache_dir,
            )
        self._label_probe: LabelProbe | None = None  # fit lazily on first use, then reused

        # Kept as plain data, not inside the retriever: the label probe (can_probe_labels,
        # _attach_probe) needs only labelled text and no model at all, so it must stay available for
        # a prediction-only pipeline that cannot embed — exactly the case the retriever above
        # declines to build for.
        self.reference_ = (ref_texts, ref_labels) if ref_texts is not None else None
        self.classes_ = self._resolve_classes(ref_labels)

        # Deliberately last: building the bank runs the model over the whole corpus and may raise
        # (OOM, an unencodable corpus, an unwritable cache_dir). Assigning reference_/classes_ first
        # means such a failure costs only retrieval — the label probe, which needs no model at all,
        # is already usable on the half-fitted object.
        if precompute and self._retriever is not None:
            self._retriever.build()
        return self

    def _resolve_classes(self, y: list[str] | None) -> list[str] | None:
        """Label names known from the model/constructor, else derived from ``y``."""
        text_model = getattr(self, "_text_model", None)
        if text_model is not None and text_model.label_names is not None:
            return list(text_model.label_names)
        if self.label_names is not None:
            return list(self.label_names)
        return sorted(set(y)) if y else None

    def explain(
        self,
        X: list[str] | pd.Series,
        y: list | pd.Series | None = None,
        cache_dir: str | Path | None = None,
        recompute: bool = False,
    ) -> NlpExplanation:
        """Compute token-level contributions and model predictions, and return them as an artifact.

        Results are memoized in memory, keyed by the input texts *together with the model and
        backend that score them* (see :meth:`_compute_key`), so calling ``explain`` again with the
        same data on the same instance skips the expensive explainer run — while changing the
        model, the backend or ``label_names`` correctly recomputes. The explainer keeps nothing
        else: every call returns a fresh
        :class:`~shapash.explainer.nlp_explanation.NlpExplanation`; ``y`` (ground truth) travels
        only on that returned artifact, never on ``self``. "Fresh" means a new object, not a deep
        copy — it is derived from the memoized artifact via
        :meth:`~shapash.explainer.nlp_explanation.NlpExplanation.relabelled` and shares its
        contribution arrays with it. Those arrays are sealed read-only by
        :meth:`~shapash.explainer.nlp_explanation.NlpExplanation.__post_init__`, so the sharing is
        safe: an in-place edit raises rather than quietly rewriting the memo. Derive variants with
        ``dataclasses.replace``. For persistence across kernel restarts
        (or across processes), pass a ``cache_dir`` path to enable an opt-in disk cache — it is
        keyed by hash automatically rather than by an explicit path, but on disk it is exactly a
        :meth:`~shapash.explainer.nlp_explanation.NlpExplanation.save` file, so it stays one format
        whether you let ``explain`` manage it or call ``save``/``load`` yourself.

        Parameters
        ----------
        X : list[str] or pd.Series
            Text samples to explain.
        y : list or pd.Series, optional
            Ground-truth labels for each sample, carried on the returned artifact
            (``NlpExplanation.y_true``). When provided, the webapp will show a "Ground Truth"
            column alongside "Prediction" in the dataset table, making it easy to spot
            misclassifications.
        cache_dir : str or Path, optional
            If provided, the computed explanation is also persisted to
            ``<cache_dir>/<hash>.xpl`` (an :class:`~shapash.explainer.nlp_explanation.NlpExplanation`
            file) and reloaded on subsequent calls — even after a kernel restart. Disabled by
            default. One directory can be shared across models and backends: the hash identifies
            them, so entries cannot collide. Needs a model with an identity — a ``TextModel`` or a
            pipeline; a bare scoring callable raises ``ValueError``.
        recompute : bool, optional
            Skip both the in-memory and the disk cache and run the backend again, then store the
            fresh result in their place. The previous entry is only overwritten once the new one is
            computed, so a failed recompute leaves it in place. Use it when a cached result may be
            stale, for example after changing backend code on a development build, whose version
            does not change between commits, or to draw again from a sampling backend such as LIME.
            Default ``False``.

        Returns
        -------
        NlpExplanation
            The computed contributions, predictions and ground truth for this batch.
        """
        if cache_dir is not None and getattr(self, "_text_model", None) is None:
            # The disk key needs the model's identity, and a bare callable has none: every function
            # would hash alike, so a second model pointed at the same cache_dir reloads the first's results.
            raise ValueError(
                "cache_dir needs a model with a stable identity, and a bare callable has none — two "
                "different callables would share cache entries. Wrap the model in a TextModel adapter "
                "(its model_id enters the key), or call explain() without cache_dir."
            )
        texts = X if isinstance(X, pd.Series) else pd.Series(X)
        text_list = texts.tolist()
        new_hash = self._compute_key(text_list)

        # ``computed`` is an NlpExplanation because that is the one on-disk format, but only its
        # ``_COMPUTED_FIELDS`` half is meaningful here — its own texts/index/y_true belong to
        # whoever computed it first. See ``relabelled`` at the return below.
        cached = getattr(self, "_computed_cache", None)
        if not recompute and cached is not None and cached[0] == new_hash:
            computed = cached[1]
        else:
            cache_path = _cache_file(new_hash, Path(cache_dir)) if cache_dir is not None else None
            computed = None if recompute else _load_cached(cache_path)

            if computed is None:
                # First, because it is fast and checks the class names against the model's outputs.
                pred_df = self._predict(text_list, texts.index)
                contributions = self.backend.run_explainer(text_list)
                y_pred, y_prob = pred_df["prediction"], pred_df.drop(columns=["prediction"])
                backend_cls = type(self.backend)
                computed = NlpExplanation(
                    texts=texts,
                    token_strings=contributions.token_strings,
                    values=contributions.values,
                    base_values=contributions.base_values,
                    token_spans=contributions.token_spans,
                    y_pred=y_pred,
                    y_prob=y_prob,
                    y_true=None,
                    # A pipeline whose config names no class only reveals them with its first prediction.
                    label_names=self.label_names or getattr(getattr(self, "_text_model", None), "label_names", None),
                    folds_case=self._folds_case(),
                    backend_name=backend_cls.name,
                    is_additive=backend_cls.is_additive,
                    reference_kind=backend_cls.reference_kind,
                    # Off the instance, not the class: a backend may choose its space per instance.
                    output_space=self.backend.output_space,
                    is_signed=backend_cls.is_signed,
                    baseline_token=self.backend.baseline_token_,
                    model_id=getattr(self._text_model, "checkpoint", None),
                    architecture=getattr(self._text_model, "architecture", None),
                )
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    computed.save(cache_path)

            self._computed_cache = (new_hash, computed)

        if y is None:
            y_series = None
        elif isinstance(y, pd.Series):
            # Aligned to the texts, or refused. Silently reindexing a labelled Series onto
            # texts.index would pair rows positionally under the appearance of index alignment,
            # which is exactly how ground truth ends up attached to the wrong sample.
            if not y.index.equals(texts.index):
                raise ValueError(
                    "y is a Series indexed differently from X, so its labels cannot be matched to "
                    f"the texts: X.index starts {list(texts.index[:3])!r} while y.index starts "
                    f"{list(y.index[:3])!r} (lengths {len(texts.index)} and {len(y.index)}). "
                    "Reindex y onto X.index, or pass it as a plain list to be taken in order."
                )
            y_series = y
        else:
            y_series = pd.Series(y, index=texts.index, name="ground_truth")

        # ``computed`` is whatever the cache key covers, so on a hit it still carries the index and
        # the ground truth of whichever call populated it. ``relabelled`` swaps in this caller's:
        # NlpExplanation owns the split between the fields a content key determines and the fields
        # it cannot, so that list stays next to the fields rather than being restated here.
        explanation = computed.relabelled(texts, y_true=y_series)
        if y_series is not None:
            known = {*explanation.label_to_idx, *explanation.y_pred.astype(str)}
            unknown = sorted(set(y_series.dropna().astype(str)) - known)
            if unknown:
                warnings.warn(
                    f"{len(unknown)} ground truth label(s) are not classes of the model, so no prediction can "
                    f"match them: {unknown[:10]!r}. The classes are {list(explanation.label_to_idx)[:10]!r}.",
                    stacklevel=2,
                )
        return explanation

    def cache_path(self, x: list[str] | pd.Series, cache_dir: str | Path) -> Path:
        """Return the file :meth:`explain` would read/write for ``x`` under ``cache_dir``.

        Lets a caller report a cache hit or drop a stale entry without reconstructing the key, which
        depends on the bound model and backend and is the explainer's to own (see :meth:`_compute_key`).

        Parameters
        ----------
        x : list[str] or pd.Series
            The same texts that would be passed to :meth:`explain`.
        cache_dir : str or Path
            The same directory that would be passed to :meth:`explain`.

        Returns
        -------
        Path
            The cache file's location (an :class:`~shapash.explainer.nlp_explanation.NlpExplanation`
            file). It need not exist.
        """
        text_list = x.tolist() if isinstance(x, pd.Series) else list(x)
        return _cache_file(self._compute_key(text_list), Path(cache_dir))

    def clear_cache(self, x: list[str] | pd.Series, cache_dir: str | Path) -> None:
        """Drop the cached :meth:`explain` result for ``x``, in memory and on disk.

        The counterpart of :meth:`~shapash.compute.embedding_store.EmbeddingStore.clear` for
        contributions: use it to force a fresh explainer run. Only *this* model+backend's entry is
        removed — another backend's cache for the same texts is left intact.
        """
        self.cache_path(x, cache_dir).unlink(missing_ok=True)
        self._computed_cache = None

    def compute_embeddings(
        self,
        explanation: NlpExplanation,
        cache_dir: str | Path | None = None,
        recompute: bool = False,
    ) -> Embedding:
        """Embed ``explanation``'s texts with the bound model, cached.

        The expensive half of the scatter: it needs the live model and a pass over every text. The
        result is model-free and can be reduced any number of times with :meth:`Embedding.project`.

        Parameters
        ----------
        explanation : NlpExplanation
            The result of :meth:`explain` for the batch to embed.
        cache_dir : str or Path, optional
            When given, the vectors are persisted here and reloaded on later runs. The key covers
            the model, the effective space and the texts — the same key
            :meth:`find_similar`'s reference bank uses, so the scatter and the neighbours share one
            embedding space and, when the corpora coincide, one file.
        recompute : bool, optional
            Drop this text set's cached embeddings first, forcing a fresh embed.

        Returns
        -------
        Embedding
            ``(n_samples, hidden_dim)`` vectors carrying the model, space and corpus they came
            from. Its ``corpus_id`` equals ``explanation.corpus_id``.

        Raises
        ------
        TypeError
            If the bound model cannot produce embeddings (no ``SupportsEmbeddings``).

        Examples
        --------
        >>> emb = xpl.compute_embeddings(explanation, cache_dir="cache/")   # doctest: +SKIP
        >>> emb.project(pacmap.PaCMAP(n_components=2), init="pca")         # doctest: +SKIP
        """
        text_model = self._require_text_model()
        if not has_capabilities(text_model, SupportsEmbeddings):
            raise TypeError(
                f"{type(text_model).__name__} does not support embeddings (SupportsEmbeddings); "
                "pass pre-computed coordinates to run_app(projection=...) instead."
            )
        store = EmbeddingStore(
            text_model,  # type: ignore[arg-type]  # has_capabilities narrows the capability
            explanation.texts.tolist(),
            cache_dir=cache_dir,
        )
        if recompute:
            store.clear()
        with self._compute_guard():  # embed() tokenizes — serialize against the live compute ops
            return store.embedding()

    def compute_projection(
        self,
        explanation: NlpExplanation,
        reducer: Any = None,
        cache_dir: str | Path | None = None,
        recompute: bool = False,
        **fit_transform_kwargs: Any,
    ) -> Embedding:
        """Return a 2-D projection of ``explanation``'s texts, ready to pass to :meth:`run_app`.

        Shorthand for ``compute_embeddings(explanation, cache_dir, recompute).project(reducer)``. The
        embeddings go through the model's current ``embedding_space``, so the scatter and the
        similar-example neighbours sit in the same space. Only the embeddings are cached: reducing is
        cheap, and most reducers are stochastic, so :meth:`Embedding.save` a layout you want to keep.

        Parameters
        ----------
        explanation : NlpExplanation
            The result of :meth:`explain` for the batch to project.
        reducer : object, optional
            Anything with ``fit_transform(X) -> (n_samples, 2)`` — ``sklearn`` PCA/TSNE, ``pacmap``,
            ``umap``. Defaults to ``PCA(n_components=2)``.
        cache_dir : str or Path, optional
            Where the embeddings are cached (see :meth:`compute_embeddings`).
        recompute : bool, optional
            Drop the cached embeddings first.
        **fit_transform_kwargs
            Forwarded to ``reducer.fit_transform`` — e.g. PaCMAP's ``init="pca"``.

        Returns
        -------
        Embedding
            ``(n_samples, 2)`` coordinates aligned with the explanation's texts.

        Examples
        --------
        >>> explanation = xpl.explain(texts)
        >>> projection = xpl.compute_projection(explanation, reducer=pacmap.PaCMAP(n_components=2), init="pca")
        >>> xpl.run_app(explanation, projection=projection)
        """
        # The reducer runs outside the compute lock (taken inside compute_embeddings): it is pure CPU
        # over vectors already in hand and must not block live what-if predictions.
        return self.compute_embeddings(explanation, cache_dir, recompute).project(reducer, **fit_transform_kwargs)

    def run_app(
        self,
        explanation: NlpExplanation,
        port: int = 8050,
        debug: bool = False,
        host: str = "127.0.0.1",
        projection: Embedding | np.ndarray | None = None,
        url_base_pathname: str | None = None,
        palette_name: str = "default",
        colors_dict: dict[str, str] | None = None,
        info: dict[str, str] | None = None,
    ) -> RunningApp | None:
        """Launch the NLP explanation webapp for ``explanation``.

        The webapp reads ``explanation`` directly — it never writes to it, so the artifact it renders
        stays the one that was computed — and reaches back to ``self`` (as an :class:`~shapash.explainer.interactive.InteractiveEngine`)
        only for live what-if actions (re-predicting edited text, generating counterfactuals,
        similar-example retrieval, label-noise detection) — a snapshot loaded via
        :meth:`~shapash.explainer.nlp_explanation.NlpExplanation.load` has no such engine and serves
        this same method with ``engine=None`` passed to :class:`~shapash.webapp.nlp_app.NlpWebApp`
        directly, self-disabling those panels.

        Parameters
        ----------
        explanation : NlpExplanation
            The result of :meth:`explain` (or a loaded one — see
            :meth:`~shapash.explainer.nlp_explanation.NlpExplanation.load`) to serve.
        port : int
            Port for the Dash development server.
        debug : bool
            Enable Dash debug mode (hot reload, error overlay).
        projection : Embedding, optional
            Pre-computed 2-D projection of the text samples, normally from
            :meth:`compute_projection` or :meth:`Embedding.project`. When provided, a scatter panel
            appears in the webapp that can be used to lasso/box-select a subset of samples,
            filtering both the dataset table and the global word importance plot to that subset.

            An :class:`~shapash.compute.embeddings.Embedding` built from different texts is refused.
            A bare ``(n_samples, 2)`` array is accepted on its shape alone, for coordinates produced
            outside shapash.
        url_base_pathname : str, optional
            Mount the app under a URL prefix instead of the server root — for a reverse proxy that
            routes a subpath (e.g. ``"/shapash-nlp-explainer/"``) to this process. Must match the
            proxied path exactly; see :class:`~shapash.webapp.nlp_app.NlpWebApp`. ``None`` serves
            at ``/``.
        palette_name, colors_dict
            Theme the webapp's header band — see :class:`~shapash.webapp.nlp_app.NlpWebApp`.
        info : dict[str, str], optional
            Extra facts shown in the header's "ⓘ" popover, layered on top of what this call already
            knows: ``explanation`` carries the model checkpoint/architecture
            (:attr:`~shapash.explainer.nlp_explanation.NlpExplanation.model_id`/``architecture`` —
            see :meth:`explain`) and sample/class counts, and — when :meth:`fit` was called with a
            reference corpus — this adds "Train samples" from it. Pass *info* for anything neither
            source can know — e.g. ``{"Dataset": "dair-ai/emotion"}`` for a caller-supplied dataset
            label — or to override a value from either.

        Returns
        -------
        RunningApp or None
            In a notebook, the app is served in the background and this returns immediately with a
            handle — call ``.kill()`` on it to stop the app. Anywhere else, this blocks until the
            server is stopped (Ctrl+C) and returns ``None`` — see :meth:`~shapash.webapp.nlp_app.NlpWebApp.run`.
        """
        # fit() is the one place that knows the reference corpus, so its size is added here rather
        # than living on `explanation` (which is model-free and never sees the training set at all).
        reference = getattr(self, "reference_", None)
        engine_info = {"Train samples": str(len(reference[0]))} if reference is not None else {}
        return NlpWebApp(
            explanation,
            engine=self,
            projection=projection,
            url_base_pathname=url_base_pathname,
            palette_name=palette_name,
            colors_dict=colors_dict,
            info={**engine_info, **(info or {})},
        ).run(port=port, debug=debug, host=host)

    # ------------------------------------------------------------------
    # InteractiveEngine — live what-if surface (see explainer/interactive.py)
    # ------------------------------------------------------------------

    def _compute_guard(self) -> threading.RLock:
        """Return the lock serializing live model compute (lazily created for ``__new__``/snapshot paths)."""
        lock = getattr(self, "_compute_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._compute_lock = lock
        return lock

    def can_edit(self) -> bool:
        """Whether edited text can be re-predicted and re-explained live.

        Requires a capability-aware model adapter (``False`` for a bare LIME ``classifier_fn`` with
        no ``TextModel`` wrapper). An :class:`~shapash.explainer.nlp_explanation.NlpExplanation`
        loaded via :meth:`~shapash.explainer.nlp_explanation.NlpExplanation.load` carries no engine
        at all — :class:`~shapash.webapp.nlp_app.NlpWebApp` is served with ``engine=None`` in that
        case, and this method is never reached.
        """
        return getattr(self, "_text_model", None) is not None and getattr(self, "backend", None) is not None

    def can_counterfactual(self) -> bool:
        """Whether a counterfactual generator is bound and ready."""
        return getattr(self, "cf_generator", None) is not None

    def can_find_similar(self) -> bool:
        """Whether similar-example retrieval is available (a reference corpus + embedding-capable model).

        ``False`` when :meth:`fit` was never called with an ``X_reference``, or the model cannot embed.
        """
        return getattr(self, "_retriever", None) is not None

    def find_similar(self, text: str, top_k: int = 5) -> list[Neighbor]:
        """Return the reference examples most similar to ``text`` in the model's embedding space.

        Parameters
        ----------
        text : str
            Query text (a selected dataset row, an edited sentence, or a counterfactual).
        top_k : int
            Number of neighbours to return.

        Returns
        -------
        list[Neighbor]
            Reference examples ordered by descending similarity.
        """
        retriever = getattr(self, "_retriever", None)
        if retriever is None:
            raise RuntimeError(
                "find_similar() requires a reference_corpus and an embedding-capable model (unavailable on a snapshot)."
            )
        with self._compute_guard():  # embed() tokenizes — serialize against explain_text/predict
            return retriever.query(text, top_k=top_k)

    def find_similar_threshold(self, text: str, threshold: float = 0.95, limit: int = 50) -> tuple[list[Neighbor], int]:
        """Return reference examples scoring above ``threshold``, in the model's embedding space.

        Companion to :meth:`find_similar` for the webapp's threshold-filter mode: rather than a fixed
        count, every reference example that exceeds ``threshold`` qualifies. ``limit`` caps how many
        are actually returned (a low threshold can otherwise match most of the corpus); the second
        return value is the *total* count that cleared the threshold, so a caller can report e.g.
        "showing 50 of 138".

        Parameters
        ----------
        text : str
            Query text (a selected dataset row, an edited sentence, or a counterfactual).
        threshold : float
            Minimum cosine similarity a reference example must exceed to qualify.
        limit : int
            Maximum neighbours to return, most-similar first.

        Returns
        -------
        tuple[list[Neighbor], int]
            Matching neighbours (capped to ``limit``) and the total number that cleared ``threshold``.
        """
        retriever = getattr(self, "_retriever", None)
        if retriever is None:
            raise RuntimeError(
                "find_similar_threshold() requires a reference_corpus and an embedding-capable model "
                "(unavailable on a snapshot)."
            )
        with self._compute_guard():  # embed() tokenizes — serialize against explain_text/predict
            return retriever.query_threshold(text, threshold=threshold, limit=limit)

    def can_detect_label_noise(self, explanation: NlpExplanation) -> bool:
        """Whether label-noise detection can run on ``explanation``.

        Needs ground truth plus one probability column per class — nothing else. In particular it
        needs **no model**, so unlike the other capability flags this stays usable on an
        :class:`~shapash.explainer.nlp_explanation.NlpExplanation` loaded from disk (no live model);
        only the optional neighbour corroboration in :meth:`detect_label_noise` requires a live
        embedding-capable model.

        ``False`` when ``explanation`` carries no ``y_true``, and when the bound model is a raw
        pipeline that reports only the winning class's confidence (a single ``probability`` column).
        """
        return explanation.y_true is not None and has_usable_probabilities(explanation.y_prob)

    def can_probe_labels(self) -> bool:
        """Whether the model-independent label probe can run (needs a *labelled* reference corpus).

        The probe is fit on the reference corpus, so unlike :meth:`can_find_similar` it needs no
        model — a prediction-only pipeline still gets it. It is ``False`` before :meth:`fit` is
        called with a labelled ``X_reference``.
        """
        reference = getattr(self, "reference_", None)
        return reference is not None and reference[1] is not None

    def detect_label_noise(
        self, explanation: NlpExplanation, top_n: int = 50, score: str = "self_confidence", probe: bool = True
    ) -> LabelNoiseReport:
        """Rank ``explanation``'s samples whose ground-truth label is probably wrong.

        Runs confident learning (see :mod:`shapash.compute.diagnostics.label_noise`) over the
        probabilities and labels carried on ``explanation``, then attaches a model-independent
        second opinion to each flagged sample.

        Parameters
        ----------
        explanation : NlpExplanation
            The result of :meth:`explain` for the batch to audit — must carry ``y_true`` and
            per-class ``y_prob`` (see :meth:`can_detect_label_noise`).
        top_n : int
            Maximum number of issues to return, worst first.
        score : {"self_confidence", "normalized_margin"}
            Ranking method for the flagged samples.
        probe : bool, optional
            Attach a :class:`~shapash.compute.diagnostics.label_probe.ProbeVerdict` to each returned
            issue — a second opinion from a bag-of-words classifier fit on the reference corpus,
            which owes nothing to the audited model. Silently skipped when
            :meth:`can_probe_labels` is ``False``. The probe judges only the issues actually
            returned, so cost scales with ``top_n``, not the corpus.

        Returns
        -------
        LabelNoiseReport
            The ranked issues plus the estimated class-to-class noise matrix.

        Raises
        ------
        RuntimeError
            If the batch carries no ground truth or no per-class probabilities.

        Notes
        -----
        Confident learning assumes the probabilities are **out-of-sample** — compiled on data the
        model did not train on. On a model's own training split it will under-report. See the module
        docstring of :mod:`shapash.compute.diagnostics.label_noise`.

        Confident learning cannot tell a wrong *label* from a confidently wrong *model* — both look
        like "the model disagrees with the label". The probe verdict is what separates them, and it
        is reported alongside the ranking rather than folded into it: a high
        ``issue.probe.given_prob`` means the reference corpus backs the label, so the row is
        probably the model's mistake, not the corpus's. Only the probe can say this, because it is
        the one signal here that does not come from the audited model.

        Examples
        --------
        >>> explanation = xpl.explain(texts, y=labels)
        >>> report = xpl.detect_label_noise(explanation, top_n=20)
        >>> report.noise_rate
        0.062
        >>> report.issues[0].probe.backs_given  # corpus sides with the label -> suspect the model
        True
        """
        if not self.can_detect_label_noise(explanation):
            raise RuntimeError(
                "detect_label_noise() needs ground-truth labels (pass y= to explain()) and "
                "per-class probabilities (a model reporting every class's score, not just the "
                "predicted one)."
            )
        # id() is safe here because the cache only needs to survive while the caller keeps holding
        # this exact explanation (the webapp's typical pattern — NlpWebApp holds one for its lifetime);
        # a garbage-collected explanation can't collide because nothing still holds its id then.
        cache_key = (id(explanation), top_n, score, probe)
        cached = getattr(self, "_label_noise_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cast("LabelNoiseReport", cached[1])

        y_prob = cast("pd.DataFrame", explanation.y_prob)
        y_true = cast("pd.Series", explanation.y_true)
        texts = explanation.texts
        report = detect_label_issues(
            y_prob.to_numpy(dtype=float),
            [str(v) for v in y_true.tolist()],
            [str(t) for t in texts.tolist()],
            [str(c) for c in y_prob.columns],
            top_n=top_n,
            score=score,
        )
        if probe and report.issues and self.can_probe_labels():
            report = replace(report, issues=self._attach_probe(report.issues))

        self._label_noise_cache = (cache_key, report)
        return report

    def _attach_probe(self, issues: list) -> list:
        """Return ``issues`` with each carrying the independent probe's verdict on its given label.

        The probe is fit once and kept: it costs seconds over a few thousand reference texts, and a
        panel re-detecting on every control change would otherwise pay that each time. No compute
        guard is taken — this is scikit-learn over plain strings, touching neither the shared
        tokenizer nor the model.
        """
        probe = getattr(self, "_label_probe", None)
        if probe is None:
            ref_texts, ref_labels = cast("tuple[list[str], list[str]]", self.reference_)
            probe = LabelProbe(ref_texts, ref_labels)
            self._label_probe = probe
        verdicts = probe.verdicts([iss.text for iss in issues], [iss.given_label for iss in issues])
        return [replace(issue, probe=verdict) for issue, verdict in zip(issues, verdicts, strict=True)]

    def predict(self, text: str) -> tuple[str, dict[str, float]]:
        """Predict a single text, returning ``(label, {label: probability})``."""
        text_model = self._require_text_model()
        with self._compute_guard():
            probs = text_model.predict([text])[0]
        names = text_model.label_names or self.label_names or [str(i) for i in range(len(probs))]
        idx = int(probs.argmax())
        return names[idx], {name: float(p) for name, p in zip(names, probs, strict=False)}

    def explain_text(self, text: str) -> tuple[NlpContributions, str, dict[str, float]]:
        """Re-explain one (possibly edited) text: contributions + prediction + probabilities.

        Bypasses the batch hash cache — this is a single, on-demand explanation of new input.
        """
        if getattr(self, "backend", None) is None:
            raise RuntimeError("explain_text() requires a live backend (unavailable on a snapshot).")
        # Hold the lock across the whole op: run_explainer drives the SHAP pipeline (which tokenizes)
        # and predict tokenizes again — both must be serialized against a concurrent find_similar.
        with self._compute_guard():
            contributions = self.backend.run_explainer([text])
            label, probabilities = self.predict(text)  # re-entrant: same thread re-acquires the RLock
        return contributions, label, probabilities

    def available_cf_generators(self) -> list[tuple[str, str]]:
        """Return ``(name, display_name)`` for each bound generator, in preference order.

        Drives the webapp's counterfactual-method selector; empty when no generator is configured
        (e.g. a snapshot-restored explainer).
        """
        return [(g.name, g.display_name) for g in getattr(self, "cf_generators", {}).values()]

    def generate_counterfactuals(
        self, text: str, config: dict | None = None, generator: str | None = None
    ) -> list[Counterfactual]:
        """Generate counterfactuals for ``text`` via the selected (or active) generator.

        Parameters
        ----------
        text : str
            Text to perturb.
        config : dict, optional
            Overrides for the generator's config spec.
        generator : str, optional
            ``name`` of one of :meth:`available_cf_generators`. Defaults to the active generator.
        """
        gen = self._select_cf_generator(generator)
        if gen is None:
            raise RuntimeError("No counterfactual generator is configured for this explainer.")
        with self._compute_guard():  # generators tokenize / run the model — same serialization
            return gen.generate(text, config=config)

    def counterfactual_audit(
        self,
        explanation: NlpExplanation,
        n: int = 100,
        generator: str = "ablation_flip",
        max_ablations: int = 3,
        seed: int = 0,
    ) -> pd.DataFrame:
        """Search the smallest edit that changes the prediction, on a random sample of texts.

        The model-dependent half of the report's robustness block: run it once, then pass the result
        to :meth:`NlpExplanation.generate_report(counterfactuals=...)
        <shapash.explainer.nlp_explanation.NlpExplanation.generate_report>`, which needs no model.

        Parameters
        ----------
        explanation : NlpExplanation
            The result of :meth:`explain` for the batch to audit.
        n : int, default=100
            Number of texts, drawn at random so that the share of changed predictions estimates the
            whole batch's. All of them when the batch is smaller.
        generator : str, default="ablation_flip"
            ``name`` of one of :meth:`available_cf_generators`. The default removes words and needs
            forward passes only.
        max_ablations : int, default=3
            Most words edited at once in a text.
        seed : int, default=0
            Seed of the random draw.

        Returns
        -------
        pandas.DataFrame
            One row per audited text: ``sample`` (its position in ``explanation``), ``text``,
            ``label`` and ``prob`` (the original prediction), ``n_edits`` (``0`` when no edit of up to
            ``max_ablations`` words was found to change it), ``words`` (the edited words, lowercase),
            ``edits`` (the same as displayed, e.g. ``["−hated"]``), ``new_text``, ``new_label`` and
            ``new_prob``.

        Notes
        -----
        The search is limited to the generator's ``max_candidate_positions`` most promising words, so
        ``n_edits == 0`` means "none found", not "none exists".

        Examples
        --------
        >>> audit = xpl.counterfactual_audit(explanation)                      # doctest: +SKIP
        >>> explanation.generate_report("report.html", counterfactuals=audit)  # doctest: +SKIP
        """
        gen = self._select_cf_generator(generator)
        # Each generator reads its own name for the size limit and ignores the other one.
        config = {"num_examples": 1, "max_ablations": max_ablations, "max_flips": max_ablations}
        rng = np.random.default_rng(seed)
        samples = np.sort(rng.choice(explanation.n_samples, size=min(n, explanation.n_samples), replace=False))
        records = []
        for sample in samples:
            text = str(explanation.texts.iloc[sample])
            found = self.generate_counterfactuals(text, config=config, generator=generator)
            record = {
                "sample": int(sample),
                "text": text,
                "label": str(explanation.y_pred.iloc[sample]),
                "prob": float("nan") if explanation.y_prob is None else float(explanation.y_prob.iloc[sample].max()),
                "n_edits": 0,
                "words": [],
                "edits": [],
                "new_text": None,
                "new_label": None,
                "new_prob": float("nan"),
            }
            if found:
                cf = found[0]
                model = cast("SupportsTokenization", cast("CounterfactualGenerator", gen).model)
                words = [display_form(model, old) for _, old, _ in cf.substitutions]
                replacements = [display_form(model, new) if new else "" for _, _, new in cf.substitutions]
                record |= {
                    "n_edits": len(words),
                    "words": words,
                    "edits": [format_edit(old, new) for old, new in zip(words, replacements, strict=True)],
                    "new_text": cf.new_text,
                    "new_label": cf.new_label,
                    "new_prob": cf.new_prob,
                }
            records.append(record)
        return pd.DataFrame(records)

    def neighbor_audit(
        self, explanation: NlpExplanation, rows: list[int] | None = None, top_k: int = 5
    ) -> pd.DataFrame:
        """Retrieve the labelled reference examples nearest to each explained text.

        The model-dependent half of the report's similar training examples: run it once, then pass
        the result to :meth:`NlpExplanation.generate_report(neighbors=...)
        <shapash.explainer.nlp_explanation.NlpExplanation.generate_report>`, which needs no model.

        Parameters
        ----------
        explanation : NlpExplanation
            The result of :meth:`explain` for the batch to audit.
        rows : list of int, optional
            Positions of the texts to look up. Defaults to all of them: the report compares the errors
            with the correct predictions.
        top_k : int, default=5
            Neighbours per text. A reference example with the very same text is skipped.

        Returns
        -------
        pandas.DataFrame
            One row per (text, neighbour), nearest first: ``sample`` (position in ``explanation``),
            ``text``, ``rank`` (from 1), ``score`` (cosine similarity), ``neighbor_text`` and
            ``neighbor_label``.

        Raises
        ------
        RuntimeError
            If :meth:`fit` was not given a labelled reference corpus, or the model cannot embed.

        Notes
        -----
        Neighbours are compared in the model's own ``embedding_space``, the one that feeds its
        classifier head by default, so they mostly carry the label it predicts, right or wrong. They
        explain a prediction; they do not confirm it.

        Examples
        --------
        >>> xpl.fit(train_texts, y=train_labels)                        # doctest: +SKIP
        >>> audit = xpl.neighbor_audit(explanation)                     # doctest: +SKIP
        >>> explanation.generate_report("report.html", neighbors=audit)  # doctest: +SKIP
        """
        retriever = getattr(self, "_retriever", None)
        if retriever is None or retriever.reference_labels is None:
            raise RuntimeError(
                "neighbor_audit() needs a labelled reference corpus and an embedding-capable model: "
                "call fit(train_texts, y=train_labels) first."
            )
        if rows is None:
            rows = list(range(explanation.n_samples))
        texts = [str(explanation.texts.iloc[row]) for row in rows]
        with self._compute_guard():  # embed() tokenizes — serialize against the live compute ops
            found = retriever.query_many(texts, top_k=top_k, exclude_self=True)
        return pd.DataFrame(
            [
                (int(row), text, rank, neighbor.score, neighbor.text, str(neighbor.label))
                for row, text, neighbors in zip(rows, texts, found, strict=True)
                for rank, neighbor in enumerate(neighbors, start=1)
            ],
            columns=["sample", "text", "rank", "score", "neighbor_text", "neighbor_label"],
        )

    def cf_config_spec(self, generator: str | None = None) -> dict[str, Field]:
        """Return the tunable config spec of the selected (or active) generator, empty when none."""
        gen = self._select_cf_generator(generator)
        return gen.config_spec() if gen is not None else {}

    def _select_cf_generator(self, generator: str | None) -> CounterfactualGenerator | None:
        """Resolve a generator by ``name`` (or the active one when ``generator`` is ``None``)."""
        generators = getattr(self, "cf_generators", {})
        if generator is not None:
            if generator not in generators:
                raise KeyError(f"Unknown counterfactual generator {generator!r}; available: {list(generators)}.")
            return generators[generator]
        return getattr(self, "cf_generator", None)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _compute_key(self, text_list: list[str]) -> str:
        """Return the cache key for explaining ``text_list`` with *this* model and backend.

        The cached explanation is a function of the texts **and** of everything that scores them,
        so all of it belongs in the key: the model's own identity declaration
        (:attr:`~shapash.model.base.TextModel.model_id` — checkpoint, pooling, normalization, head
        weights), the backend's registered ``name`` and its settings (``get_params``: everything
        else the backend does follows from them and the model), and ``label_names`` (which fixes the
        column order of ``y_prob``). A setting that is an object without a stable ``repr`` (a custom
        ``masker=``) changes the key from one session to the next: such an entry is recomputed, never
        mixed up with another. The shapash release (``major.minor.patch``, see :func:`_cache_release`)
        is in it too: any release may change how backends compute or cut units, and must not read an
        older one's entries.

        Keying on the texts alone — as this once did — means swapping the backend (SHAP -> LIG),
        the model, or the label order and pointing at the same ``cache_dir`` silently reloads the
        previous run's contributions. It also defeats the in-memory guard in :meth:`explain`, so even
        without a ``cache_dir`` a re-``explain`` after changing the backend was a no-op. Callers
        currently work around this by hand-partitioning ``cache_dir`` per model and per backend; with
        the identity in the key that is no longer necessary or possible to get wrong.
        """
        text_model = getattr(self, "_text_model", None)
        model_id = text_model.model_id if text_model is not None else type(self.model).__name__
        backend = getattr(self, "backend", None)
        backend_id = "none"
        if backend is not None:
            # Display-only settings (a progress bar) never change the numbers, so they stay out.
            params = {k: v for k, v in backend.get_params(deep=False).items() if k not in type(backend).display_params}
            backend_id = f"{type(backend).name}:{_canonical(params)!r}"
        return hash_corpus(text_list, f"{_cache_release()}|{model_id}|{backend_id}|{self.label_names!r}")

    def _require_text_model(self) -> TextModel:
        text_model = getattr(self, "_text_model", None)
        if text_model is None:
            raise RuntimeError("Live prediction requires a TextModel-backed explainer (unavailable on a snapshot).")
        return text_model

    def _folds_case(self) -> bool | None:
        """Whether this model's tokenizer normalises case away, or ``None`` when it cannot be asked.

        ``None`` for a model with no tokenization capability (a bare LIME ``classifier_fn``, or a
        prediction-only adapter) — the honest answer, which
        :meth:`~shapash.backend.nlp_backend.NlpContributions.resolve_lowercase` turns into a default.
        """
        text_model = getattr(self, "_text_model", None)
        if text_model is None or not has_capabilities(text_model, SupportsTokenization):
            return None
        return cast("SupportsTokenization", text_model).folds_case()

    def _predict(self, text_list: list[str], index: pd.Index) -> pd.DataFrame:
        """Run the pipeline and return a unified DataFrame of predictions and probabilities.

        The first column is always ``"prediction"`` (the argmax label).
        Subsequent columns hold class probabilities: one per class when the
        pipeline returns all scores (``return_all_scores=True``), or a single
        ``"probability"`` column (the winning class confidence) otherwise.

        Handles a ``TextModel``, a probability ``np.ndarray`` from a bare scoring callable
        (``label_names`` names the columns), and both ``return_all_scores=True`` (list of lists of
        dicts) and single-prediction (list of dicts) pipeline output formats.
        """
        text_model = getattr(self, "_text_model", None)
        if text_model is not None:
            probs = text_model.predict(text_list)
            return _prediction_frame(probs, text_model.label_names or self.label_names, index)

        raw = self.model(text_list)
        if isinstance(raw, np.ndarray):
            # A bare scoring callable (e.g. sklearn's ``predict_proba``): a probability matrix, with
            # no label information of its own — the columns are named by ``label_names``.
            if raw.ndim != 2:
                raise ValueError(f"The model must return an (n_texts, n_classes) array, got shape {raw.shape}.")
            return _prediction_frame(raw, self.label_names, index)
        if raw and isinstance(raw[0], list):
            emitted = [str(d["label"]) for d in raw[0]]
            names = self.label_names or emitted
            if set(names) != set(emitted):
                raise ValueError(f"label_names {names!r} do not match the labels the model returned: {emitted!r}.")
            # By label, not by position: a pipeline sorts the scores of each text.
            return _prediction_frame(_probs_from_pipeline_output(raw, names), names, index)
        labels = [p["label"] for p in raw]
        result = pd.DataFrame({"probability": [p["score"] for p in raw]}, index=index)
        result.insert(0, "prediction", pd.Series(labels, index=index))
        return result
