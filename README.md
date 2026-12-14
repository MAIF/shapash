<p align="center">
<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-resize.png" width="300" title="shapash-logo">
</p>

<p align="center">
  <!-- Tests -->
  <a href="https://github.com/MAIF/shapash/actions/workflows/main.yml"><img src="https://github.com/MAIF/shapash/workflows/CI/badge.svg" alt="tests"></a>
  <!-- Codecov -->
  <a href="https://codecov.io/gh/MAIF/shapash"><img src="https://codecov.io/gh/MAIF/shapash/branch/master/graph/badge.svg" alt="codecov"></a>
  <!-- PyPi -->
  <a href="https://pypi.org/project/shapash/"><img src="https://img.shields.io/pypi/v/shapash" alt="pypi"></a>
  <!-- Downloads -->
  <a href="https://pepy.tech/projects/shapash"><img src="https://static.pepy.tech/personalized-badge/shapash?period=total&units=international_system&left_color=grey&right_color=orange&left_text=Downloads" alt="downloads"></a>
  <!-- Python Version -->
  <a href="https://pypi.org/project/shapash/"><img src="https://img.shields.io/pypi/pyversions/shapash" alt="pyversion"></a>
  <!-- License -->
  <a href="https://github.com/MAIF/shapash/blob/master/LICENSE"><img src="https://img.shields.io/pypi/l/shapash" alt="license"></a>
  <!-- Doc -->
  <a href="https://shapash.readthedocs.io/en/stable/"><img src="https://readthedocs.org/projects/shapash/badge/?version=stable" alt="doc"></a>
</p>

## 🔍 Overview

Shapash is a Python library designed to **make machine learning interpretable and comprehensible for everyone**. It offers various visualizations with clear and explicit labels that are easily understood by all.

With Shapash, you can generate a **Webapp** that simplifies the comprehension of **interactions between the model's features**, and allows **seamless navigation between local and global explainability**. This Webapp enables Data Scientists to effortlessly understand their models and **share their results with both data scientists and non-data experts**.

Additionally, Shapash contributes to data science auditing by **presenting valuable information** about any model and data **in a comprehensive report**.

Shapash is suitable for Regression, Binary Classification and Multiclass problems. It is **compatible with numerous models**, including Catboost, Xgboost, LightGBM, Sklearn Ensemble, Linear models, and SVM. For other models, solutions to integrate Shapash are available; more details can be found [here](https://github.com/MAIF/shapash#how_shapash_works).

> [!NOTE]
> If you want to give us feedback : [Feedback form](https://framaforms.org/shapash-collecting-your-feedback-and-use-cases-1687456776)

[Shapash App Demo](https://shapash-demo.ossbymaif.fr/)

<p align="center">
  <img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash_global.gif" width="800">
</p>

## 🌱 Documentation and resources

- Readthedocs: [![documentation badge](https://readthedocs.org/projects/shapash/badge/?version=stable)](https://shapash.readthedocs.io/en/stable/)
- [Project showcase](https://maif.github.io/shapash/)
- [Video presentation for french speakers](https://www.youtube.com/watch?v=r1R_A9B9apk)
- Articles:
  - [Understand your model with Shapash - Towards AI](https://pub.towardsai.net/shapash-making-ml-models-understandable-by-everyone-8f96ad469eb3)
  - [Model auditability - Towards DS](https://towardsdatascience.com/shapash-1-3-2-announcing-new-features-for-more-auditable-ai-64a6db71c919)
  - [Group of features - Towards AI](https://pub.towardsai.net/machine-learning-6011d5d9a444)
  - [Building confidence on explainability - Towards DS](https://towardsdatascience.com/building-confidence-on-explainability-methods-66b9ee575514)
  - [Picking Examples to Understand Machine Learning Model](https://www.kdnuggets.com/2022/11/picking-examples-understand-machine-learning-model.html)
  - [Enhancing Webapp Built-In Features for Comprehensive Machine Learning Model Interpretation](https://pub.towardsai.net/shapash-2-3-0-comprehensive-model-interpretation-40b50157c2fb)


## 🎉 What's new?

A selection of the most notable features introduced in Shapash. See the [GitHub Releases](https://github.com/MAIF/shapash/releases) for the full details.

| Version | New Feature | Description | Tutorial |
|:-------:|:-----------:|:-----------:|:--------:|
| 2.11.x | NLP explainability | Explain text classifiers with a webapp, an HTML report, a What-if Lab (counterfactuals) and label-noise detection. Opt-in: `pip install shapash[nlp]` | [notebook](https://github.com/MAIF/shapash/blob/develop/tutorial/nlp/overview.ipynb) |
| 2.10.x | Smart Report redesign <br> Waterfall local plot | Modular block-based report with default classification and regression layouts, configurable via YAML. <br>`local_plot` can display contributions as a waterfall from the model baseline. New contribution-weighted correlation plot and lift curve | [<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/report-icon.png" width="50" title="shapash-report">](https://github.com/MAIF/shapash/blob/master/tutorial/generate_report/tuto-shapash-regression-report.ipynb) |
| 2.8.x | WebApp explainability views <br> [Demo](https://shapash-demo.ossbymaif.fr/) | New Global–Local Feature Importance and Clusters by Explainability views in the webapp | [<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/webapp.png" width="50" title="webapp">](https://github.com/MAIF/shapash/blob/master/tutorial/tutorial01-Shapash-Overview-Launch-WebApp.ipynb) |
| 2.7.x | Feature importance by subpopulation | Pagination over all features, local importance divergence metric and feature importance curve | [notebook](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot03-features-importance.ipynb) |
| 2.4.x | Any SHAP model | Shapley values computed through SHAP for any model SHAP supports. Support for Python 3.11 | [notebook](https://github.com/MAIF/shapash/blob/master/tutorial/explainer_and_backend/tuto-expl01-Shapash-Viz-using-Shap-contributions.ipynb) |
| 2.3.x | Additional dataset columns <br> Identity card <br> [Demo](https://shapash-demo.ossbymaif.fr/) <br> [Article](https://pub.towardsai.net/shapash-2-3-0-comprehensive-model-interpretation-40b50157c2fb) | In Webapp: target and error columns added to the dataset, possibility to add features outside the model for more filtering options, and a new identity card summarizing the selected sample | [<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/add_column_icon.png" width="50" title="add_column">](https://github.com/MAIF/shapash/blob/master/tutorial/generate_webapp/tuto-webapp01-additional-data.ipynb) |
| 2.2.x | Picking samples <br> Dataset Filter <br> [Article](https://www.kdnuggets.com/2022/11/picking-examples-understand-machine-learning-model.html) | New webapp tabs to pick samples on a "True Values Vs Predicted Values" graph and to filter data. Several improvements in the webapp: subtitles, labels, screen adjustments | [<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/picking.png" width="50" title="picking">](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot06-prediction_plot.ipynb) |
| 2.1.x | Correlation matrix clustering | Clustering of the correlation matrix to visualize correlated variables easily. Support for Python 3.10 | [notebook](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot07-additional_plots_visualizations.ipynb) |
| 2.0.x | Refactoring Shapash | Refactoring attributes of compile methods and init. Refactoring implementation for new backends | [<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/modular.png" width="50" title="modular">](https://github.com/MAIF/shapash/blob/master/tutorial/explainer_and_backend/tuto-expl06-Shapash-custom-backend.ipynb) |
| 1.7.x | Variabilize Colors | Giving possibility to have your own colour palette for outputs adapted to your design | [<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/variabilize-colors.png" width="50" title="variabilize-colors">](https://github.com/MAIF/shapash/blob/master/tutorial/common/tuto-common02-colors.ipynb) |
| 1.6.x | Explainability Quality Metrics <br> [Article](https://towardsdatascience.com/building-confidence-on-explainability-methods-66b9ee575514) | To help increase confidence in explainability methods, you can evaluate the relevance of your explainability using 3 metrics: **Stability**, **Consistency** and **Compacity** | [<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/quality-metrics.png" width="50" title="quality-metrics">](https://github.com/MAIF/shapash/blob/master/tutorial/explainability_quality/tuto-quality01-Builing-confidence-explainability.ipynb) |
| 1.4.x | Groups of features <br> [Demo](https://shapash-demo2.ossbymaif.fr/) <br> [Article](https://pub.towardsai.net/machine-learning-6011d5d9a444) | You can now regroup features that share common properties together. <br>This option can be useful if your model has a lot of features. | [<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/groups_features.gif" width="120" title="groups-features">](https://github.com/MAIF/shapash/blob/master/tutorial/common/tuto-common01-groups_of_features.ipynb) |
| 1.3.x | Shapash Report <br> [Demo](https://shapash.readthedocs.io/en/stable/report.html) <br> [Article](https://towardsdatascience.com/shapash-1-3-2-announcing-new-features-for-more-auditable-ai-64a6db71c919) | A standalone HTML report that constitutes a basis of an audit document. | [<img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/report-icon.png" width="50" title="shapash-report">](https://github.com/MAIF/shapash/blob/master/tutorial/generate_report/tuto-shapash-regression-report.ipynb) |

## 🔥 Features

- Display clear and understandable results: plots and outputs use **explicit labels** for each feature and its values

<p align="center">
  <img align="left" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-grid-images-02.png" width="28%"/>
  <img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-grid-images-06.png" width="28%" />
  <img align="right" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-grid-images-04.png" width="28%" />
</p>

<p align="center">
  <img align="left" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-grid-images-01.png" width="28%" />
  <img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-resize.png" width="18%" />
  <img align="right" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-grid-images-13.png" width="28%" />
</p>

<p align="center">
  <img align="left" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-grid-images-12.png" width="33%" />
  <img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-grid-images-03.png" width="28%" />
  <img align="right" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-grid-images-10.png" width="25%" />
</p>


- Allow Data Scientists to quickly understand their models using a **webapp** to easily navigate between global and local explainability, and understand how the different features contribute: [Live Demo Shapash-Monitor](https://shapash-demo.ossbymaif.fr/)

- **Summarize and export** local explanation
> **Shapash** provides concise and clear local explanations, enabling users of any data background to understand a local prediction of a supervised model through a summarized and explicit explanation.


- **Evaluate** the quality of your explainability with various metrics

- Effortlessly share and discuss results with non-Data users

- Select subsets for in-depth analysis of explainability by filtering based on explanatory and additional features, as well as correct or wrong predictions. [Picking Examples to Understand Machine Learning Model](https://www.kdnuggets.com/2022/11/picking-examples-understand-machine-learning-model.html)

- Deploy interpretability part of your project: From model training to deployment (API or Batch Mode)

- Contribute to the **auditability of your model** by generating a **standalone HTML report** of your projects. [Report Example](https://shapash.readthedocs.io/en/stable/report.html)
>We believe that this report will offer valuable support for auditing models and data, leading to improved AI governance.
Data Scientists can now provide anyone interested in their project with **a document that captures various aspects of their work as the foundation for an audit report**.
This document can be easily shared among teams (internal audit, DPO, risk, compliance...).

<p align="center">
  <img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-report-demo.gif" width="800">
</p>

<a name="how_shapash_works"></a>
## ⚙️ How Shapash works
**Shapash** is an overlay package for libraries focused on model interpretability. It uses Shap or Lime backend
to compute contributions.
**Shapash** builds upon the various steps required to create a machine learning model, making the results more understandable.

<p align="center">
  <img src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/shapash-diagram.png" width="700" title="diagram">
</p>

If your model is not in the list of compatible models, it is possible to provide Shapash with local contributions calculated with shap or another method. [Here's](https://github.com/MAIF/shapash/blob/master/tutorial/explainer_and_backend/tuto-expl06-Shapash-custom-backend.ipynb) an example of how to plug your own contributions into Shapash. An [issue](https://github.com/MAIF/shapash/issues/488) has been created to enhance this use case.

Shapash can use category-encoders object, sklearn ColumnTransformer or simply features dictionary. <br />
- Category_encoder: *OneHotEncoder*, *OrdinalEncoder*, *BaseNEncoder*, *BinaryEncoder*, *TargetEncoder*
- Sklearn ColumnTransformer: *OneHotEncoder*, *OrdinalEncoder*, *StandardScaler*, *QuantileTransformer*, *PowerTransformer*

## 🔤 Text / NLP Explainability (preview)

Shapash also makes **text classifiers** explainable: see which words drove a prediction, why the model chose one label over another, and how the prediction changes when the text does.
The NLP stack (`NlpExplainer`, `NlpExplanation`, `NlpWebApp`) is a standalone, opt-in module that lives alongside `SmartExplainer`:
the tabular API is unchanged and the default install pulls no NLP dependency.

- **Token-level explanations** for a text classifier: which words pushed the prediction towards which label. Choose between SHAP, LIME and Captum (Integrated Gradients) backends
- **Local and global views**: sentence highlights and waterfall plots for one text; word importance, word profiles and a confusion matrix with per-error word analysis for the whole corpus
- **What-if Lab**: edit a text and see the live prediction, and get auto-generated minimal word changes (counterfactuals) that flip it
- **Dataset exploration**: embeddings scatter plot, similar examples, and label-noise detection that tells label errors from model errors
- **HTML report**: a standalone document on the model, its performance, its most influential words, its errors, the classes it confuses and its robustness to small edits. The layout is configurable via YAML
- **Portable results**: `explain()` returns a model-free artifact that can be saved and reloaded on its own (no pickle), and explored in a dedicated Dash webapp

<p align="center">
  <img src="https://raw.githubusercontent.com/MAIF/shapash/develop/docs/_static/nlp_webapp_demo.gif" width="800" alt="NLP webapp demo">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/MAIF/shapash/develop/docs/_static/nlp_report.gif" width="800" alt="NLP report demo">
</p>

Works with encoder-based single-label classifiers (BERT, DistilBERT, RoBERTa, DeBERTa, CamemBERT, XLM-R...) from Hugging Face,
sentence-transformers or plain PyTorch.

```python
from shapash.model.hf import HFClassifierModel
from shapash.explainer.nlp_explainer import NlpExplainer

labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]
model = HFClassifierModel.from_pretrained("bhadresh-savani/distilbert-base-uncased-emotion", label_names=labels)

xpl = NlpExplainer(model, label_names=labels)
explanations = xpl.explain(["i am so happy today", "i feel terrified"])

explanations.plot.word_importance()  # corpus-level word importance
explanations.generate_report("report.html")  # standalone HTML report
xpl.run_app(explanations)  # interactive webapp
```

Install it with `pip install "shapash[nlp]"`, or `pip install "shapash[nlp,report]"` to generate the report too.
Pass the true labels to `explain()` as `y` to get the performance and error sections.

Learn more in the [overview notebook](https://github.com/MAIF/shapash/blob/develop/tutorial/nlp/overview.ipynb),
the [technical documentation](https://github.com/MAIF/shapash/blob/develop/docs/wiki/NLP-Explainability.md)
and the [serving script](https://github.com/MAIF/shapash/blob/develop/scripts/nlp/README.md).

## 🛠 Installation

Shapash is intended to work with Python versions 3.11 to 3.14. Installation can be done with pip:

```bash
pip install shapash
```

In order to generate the Shapash Report some extra requirements are needed.
You can install these using the following command :  
```bash
pip install "shapash[report]"
```

To explain text models, install the NLP extra (torch, transformers, captum...):
```bash
pip install "shapash[nlp]"
```

If you encounter **compatibility issues** you may check the corresponding section in the Shapash documentation [here](https://shapash.readthedocs.io/en/stable/installation-instructions/index.html).

## 🕐 Quickstart

The 5 steps to display results:

- Step 1: Declare SmartExplainer Object
  > There is 1 mandatory parameter: Model
  > You can declare features dict here to specify the labels to display

```python
from shapash import SmartExplainer

xpl = SmartExplainer(
    model=regressor,
    features_dict=house_dict,  # Optional parameter
    preprocessing=encoder,  # Optional: compile step can use inverse_transform method
    postprocessing=postprocess,  # Optional: see tutorial postprocessing
)
```

- Step 2: Compile Dataset, ...
  > There is 1 mandatory parameter in compile method: Dataset

```python
xpl.compile(
    x=xtest,
    y_pred=y_pred,  # Optional: for your own prediction (by default: model.predict)
    y_target=yTest,  # Optional: allows to display True Values vs Predicted Values
    additional_data=xadditional,  # Optional: additional dataset of features for Webapp
    additional_features_dict=features_dict_additional,  # Optional: dict additional data
)
```  

- Step 3: Display output
  > There are several outputs and plots available. for example, you can launch the web app:

```python
app = xpl.run_app()
```

- Step 4: Generate the Shapash Report
  > This step generates a standalone HTML report from a block-based layout.
  You can optionally provide a YAML file to customize report sections and blocks.

```python
xpl.generate_report(
    output_file="path/to/output/report.html",
    project_info_file="path/to/project_info.yml",
    x_train=xtrain,
    y_train=ytrain,
    y_test=ytest,
    yaml_path="path/to/report_config.yml",  # Optional: custom block configuration
    title_story="House prices report",
    title_description="""This document is a data science report of the kaggle house prices tutorial project.
        It was generated using the Shapash library.""",
    metrics=[{"name": "MSE", "path": "sklearn.metrics.mean_squared_error"}],
)
```

[Report Example](https://shapash.readthedocs.io/en/stable/report.html)

- Step 5: From training to deployment : SmartPredictor Object
  > Shapash provides a SmartPredictor object to deploy the summary of local explanation for the operational needs.
  It is an object dedicated to deployment, lighter than SmartExplainer with additional consistency checks.
  SmartPredictor can be used with an API or in batch mode. It provides predictions, detailed or summarized local
  explainability using appropriate wording.

```python
predictor = xpl.to_smartpredictor()
```
See the tutorial part to know how to use the SmartPredictor object

## 📖  Tutorials
This github repository offers many tutorials to allow you to easily get started with Shapash.

<details><summary><b>Overview</b> </summary>

- [Launch the webapp with a concrete use case](https://github.com/MAIF/shapash/blob/master/tutorial/tutorial01-Shapash-Overview-Launch-WebApp.ipynb)
- [Jupyter Overviews - The main outputs and methods available with the SmartExplainer object](https://github.com/MAIF/shapash/blob/master/tutorial/tutorial02-Shapash-overview-in-Jupyter.ipynb)
- [Use groups of features](https://github.com/MAIF/shapash/blob/master/tutorial/common/tuto-common01-groups_of_features.ipynb)

</details>

<details><summary><b>Charts and plots</b> </summary>

- [**Shapash** Features Importance](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot03-features-importance.ipynb)
- [Contribution plot to understand how one feature affects a prediction](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot02-contribution_plot.ipynb)
- [Summarize, display and export local contribution using filter and local_plot method](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot01-local_plot-and-to_pandas.ipynb)
- [Contributions Comparing plot to understand why predictions on several individuals are different](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot04-compare_plot.ipynb)
- [Visualize interactions between couple of variables](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot05-interactions-plot.ipynb)
- [Display True Values Vs Predicted Values](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot06-prediction_plot.ipynb)
- [Explore data distributions, correlations and additional visualizations](https://github.com/MAIF/shapash/blob/master/tutorial/plots_and_charts/tuto-plot07-additional_plots_visualizations.ipynb)
- [Customize colors in Webapp, plots and report](https://github.com/MAIF/shapash/blob/master/tutorial/common/tuto-common02-colors.ipynb)

</details>

<details><summary><b>Different ways to use Encoders and Dictionaries</b> </summary>

- [Use Category_Encoder & inverse transformation](https://github.com/MAIF/shapash/blob/master/tutorial/use_encoders/tuto-encoder01-using-category_encoder.ipynb)
- [Use ColumnTransformers](https://github.com/MAIF/shapash/blob/master/tutorial/use_encoders/tuto-encoder02-using-columntransformer.ipynb)
- [Use Simple Python Dictionaries](https://github.com/MAIF/shapash/blob/master/tutorial/use_encoders/tuto-encoder03-using-dict.ipynb)

</details>

<details><summary><b>Displaying data with postprocessing</b> </summary>

- [Using postprocessing parameter in compile method](https://github.com/MAIF/shapash/blob/master/tutorial/postprocess/tuto-postprocess01.ipynb)

</details>

<details><summary><b>Using different backends</b> </summary>

- [Compute Shapley Contributions using **Shap**](https://github.com/MAIF/shapash/blob/master/tutorial/explainer_and_backend/tuto-expl01-Shapash-Viz-using-Shap-contributions.ipynb)
- [Use **Lime** to compute local explanation, Summarize-it with **Shapash**](https://github.com/MAIF/shapash/blob/master/tutorial/explainer_and_backend/tuto-expl02-Shapash-Viz-using-Lime-contributions.ipynb)
- [Compile faster Lime and consistency of contributions](https://github.com/MAIF/shapash/blob/master/tutorial/explainer_and_backend/tuto-expl04-Shapash-compute-Lime-faster.ipynb)
- [Use Class Shapash Backend](https://github.com/MAIF/shapash/blob/master/tutorial/explainer_and_backend/tuto-expl06-Shapash-custom-backend.ipynb)
- [Use **ShapIQ** to compute contributions](https://github.com/MAIF/shapash/blob/master/tutorial/explainer_and_backend/tuto-expl07-Shapash-using-ShapIQ.ipynb)

</details>

<details><summary><b>Evaluating the quality of your explainability</b> </summary>

- [Building confidence on explainability methods using **Stability**, **Consistency** and **Compacity** metrics](https://github.com/MAIF/shapash/blob/master/tutorial/explainability_quality/tuto-quality01-Builing-confidence-explainability.ipynb)

</details>

<details><summary><b>Generate a report of your project</b> </summary>

- [Generate a standalone HTML report of your project with generate_report](https://github.com/MAIF/shapash/blob/master/tutorial/generate_report/tuto-shapash-regression-report.ipynb)

</details>

<details><summary><b>Analysing your model via Shapash WebApp</b> </summary>

- [Add features outside of the model for more exploration options](https://github.com/MAIF/shapash/blob/master/tutorial/generate_webapp/tuto-webapp01-additional-data.ipynb)

</details>

<details><summary><b>Debugging and what-if analysis</b> </summary>

- [Debug a model with explainability](https://github.com/MAIF/shapash/blob/master/tutorial/debug_and_what_if/tuto-debug01-debug-model-with-explainability.ipynb)
- [Recourse and what-if simulation](https://github.com/MAIF/shapash/blob/master/tutorial/debug_and_what_if/tuto-debug02-recourse-what-if-simulation.ipynb)
- [Counterfactual business scenarios](https://github.com/MAIF/shapash/blob/master/tutorial/debug_and_what_if/tuto-debug03-counterfactual-business-scenarios.ipynb)

</details>

<details><summary><b>From training to production</b> </summary>

- [Shapash in production: From model training to deployment (API or Batch Mode)](https://github.com/MAIF/shapash/blob/master/tutorial/production_and_ops/tuto-prod01-overview-model-in-production.ipynb)
- [Deploy local explainability in production with SmartPredictor](https://github.com/MAIF/shapash/blob/master/tutorial/predictor_to_production/tuto-smartpredictor-introduction-to-SmartPredictor.ipynb)
- [Real-time inference and explainability with **FastAPI**](https://github.com/MAIF/shapash/blob/master/tutorial/production_and_ops/tuto-prod02-fastapi-inference-and-explainability.ipynb)
- [Batch scoring with parquet files](https://github.com/MAIF/shapash/blob/master/tutorial/production_and_ops/tuto-prod03-batch-scoring-parquet.ipynb)

</details>

<details><summary><b>Domain examples</b> </summary>

- [Keras classification](https://github.com/MAIF/shapash/blob/master/tutorial/domain_examples/tuto-domain01-keras-classification.ipynb)
- [GLM regression](https://github.com/MAIF/shapash/blob/master/tutorial/domain_examples/tuto-domain02-glm-regression.ipynb)
- [TabICL regression](https://github.com/MAIF/shapash/blob/master/tutorial/domain_examples/tuto-domain03-tabicl-regression-explainability.ipynb)
- [Imbalanced classification](https://github.com/MAIF/shapash/blob/master/tutorial/domain_examples/tuto-domain04-imbalanced-classification.ipynb)
- [Time series tabular forecasting](https://github.com/MAIF/shapash/blob/master/tutorial/domain_examples/tuto-domain05-time-series-tabular-forecasting.ipynb)
- [Text classification with TF-IDF features](https://github.com/MAIF/shapash/blob/master/tutorial/domain_examples/tuto-domain06-nlp-tfidf-classification-explainability.ipynb)

</details>

<details><summary><b>Text / NLP explainability (preview)</b> </summary>

- [NLP Explainer overview](https://github.com/MAIF/shapash/blob/develop/tutorial/nlp/overview.ipynb)
- [Compare NLP backends](https://github.com/MAIF/shapash/blob/develop/tutorial/nlp/compare_backends.ipynb)

</details>

## 🤝 Contributors

<p align="left">
  <a href="https://maif.github.io/projets.html" title="MAIF"><img align="middle" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/logo_maif.png" width="18%" alt="Logo MAIF" /></a>
  <a href="https://p16.inria.fr" title="Projet P16 Inria"><img align="middle" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/logo_P16.png" width="18%" alt="Logo P16 Inria" /></a>
  <a href="https://www.inria.fr" title="Inria"><img align="middle" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/logo_inria.png" width="18%" alt="Logo Inria" /></a>
  <a href="https://www.quantmetry.com/" title="Quantmetry"><img align="middle" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/logo_quantmetry.png" width="18%" alt="Logo Quantmetry" /></a>
  <img align="middle" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/logo_societe_generale.png" width="18%" alt="Logo Societe Generale" />
  <img align="middle" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/logo_groupe_vyv.png" width="18%" alt="Logo Groupe VYV" />
  <a href="https://www.sixfoissept.com/en/" title="SixFoisSept"><img align="middle" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/logo_SixfoisSept.png" width="18%" alt="Logo SixFoisSept" /></a>
</p>

## 🏆 Awards

<a href="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/awards-argus-or.png"><img align="left" src="https://raw.githubusercontent.com/MAIF/shapash/master/docs/_static/awards-argus-or.png" width="180" /></a>

<a href="https://www.kdnuggets.com/2021/04/shapash-machine-learning-models-understandable.html"><img src="https://www.kdnuggets.com/images/tkb-2104-g.png?raw=true" width="65" /></a>
