"""
Unit test for smart explainer
"""

import os
import sys
import types
import unittest
from os import path
from pathlib import Path
from unittest.mock import Mock, patch

import catboost as cb
import category_encoders as ce
import numpy as np
import pandas as pd
import pytest
import shap
from catboost import CatBoostClassifier, CatBoostRegressor
from pandas.testing import assert_frame_equal
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from shapash import SmartExplainer
from shapash.backend import ShapBackend
from shapash.explainer.multi_decorator import MultiDecorator
from shapash.explainer.smart_state import SmartState
from shapash.utils.check import check_model
from shapash.report.blocks import ReportBlockMixin
from shapash.style.style_utils import colors_loading


def init_sme_to_pickle_test():
    """
    Init sme to pickle test
    TODO: Docstring
    Returns
    -------
    [type]
        [description]
    """
    current = Path(path.abspath(__file__)).parent.parent.parent
    pkl_file = path.join(current, "data/xpl.pkl")
    contributions = pd.DataFrame([[-0.1, 0.2, -0.3], [0.1, -0.2, 0.3]])
    y_pred = pd.DataFrame(data=np.array([1, 2]), columns=["pred"])
    dataframe_x = pd.DataFrame([[1, 2, 3], [1, 2, 3]])
    model = DecisionTreeRegressor().fit(dataframe_x, y_pred)
    xpl = SmartExplainer(model=model)
    xpl.compile(contributions=contributions, x=dataframe_x, y_pred=y_pred)
    xpl.filter(max_contrib=2)
    return pkl_file, xpl


class TestSmartExplainer(unittest.TestCase):
    """
    Unit test smart explainer
    TODO: Docstring
    """

    def setUp(self) -> None:
        x_init = pd.DataFrame([[1, 2], [3, 4]], columns=["Col1", "Col2"], index=["Id1", "Id2"])
        self.model = CatBoostRegressor().fit(x_init, [0, 1])

    def test_init(self):
        """
        test init smart explainer
        """
        xpl = SmartExplainer(self.model)
        assert hasattr(xpl, "plot")

    def assertRaisesWithMessage(self, msg, func, *args, **kwargs):
        try:
            func(*args, **kwargs)
            self.assertFail()
        except Exception as inst:
            self.assertEqual(inst.args[0]["message"], msg)

    def test_modify_postprocessing_1(self):
        """
        Unit test modify postprocessing 1
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.x_init = pd.DataFrame([[1, 2], [3, 4]], columns=["Col1", "Col2"], index=["Id1", "Id2"])
        xpl.explainer.features_dict = {"Col1": "Column1", "Col2": "Column2"}
        xpl.explainer.columns_dict = {0: "Col1", 1: "Col2"}
        xpl.explainer.inv_features_dict = {"Column1": "Col1", "Column2": "Col2"}
        postprocessing = {0: {"type": "suffix", "rule": " t"}, "Column2": {"type": "prefix", "rule": "test"}}

        expected_output = {"Col1": {"type": "suffix", "rule": " t"}, "Col2": {"type": "prefix", "rule": "test"}}
        output = xpl.explainer.modify_postprocessing(postprocessing)
        assert output == expected_output

    def test_modify_postprocessing_2(self):
        """
        Unit test modify postprocessing 2
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.x_init = pd.DataFrame([[1, 2], [3, 4]], columns=["Col1", "Col2"], index=["Id1", "Id2"])
        xpl.explainer.features_dict = {"Col1": "Column1", "Col2": "Column2"}
        xpl.explainer.columns_dict = {0: "Col1", 1: "Col2"}
        xpl.explainer.inv_features_dict = {"Column1": "Col1", "Column2": "Col2"}
        postprocessing = {"Error": {"type": "suffix", "rule": " t"}}
        with self.assertRaises(ValueError):
            xpl.explainer.modify_postprocessing(postprocessing)

    def test_apply_postprocessing_1(self):
        """
        Unit test apply_postprocessing 1
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.x_init = pd.DataFrame([[1, 2], [3, 4]], columns=["Col1", "Col2"], index=["Id1", "Id2"])
        xpl.explainer.features_dict = {"Col1": "Column1", "Col2": "Column2"}
        xpl.explainer.columns_dict = {0: "Col1", 1: "Col2"}
        xpl.explainer.inv_features_dict = {"Column1": "Col1", "Column2": "Col2"}
        assert np.array_equal(xpl.explainer.x_init, xpl.explainer.apply_postprocessing())

    def test_apply_postprocessing_2(self):
        """
        Unit test apply_postprocessing 2
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.x_init = pd.DataFrame([[1, 2], [3, 4]], columns=["Col1", "Col2"], index=["Id1", "Id2"])
        xpl.explainer.features_dict = {"Col1": "Column1", "Col2": "Column2"}
        xpl.explainer.columns_dict = {0: "Col1", 1: "Col2"}
        xpl.explainer.inv_features_dict = {"Column1": "Col1", "Column2": "Col2"}
        postprocessing = {"Col1": {"type": "suffix", "rule": " t"}, "Col2": {"type": "prefix", "rule": "test"}}
        expected_output = pd.DataFrame(
            data=[["1 t", "test2"], ["3 t", "test4"]], columns=["Col1", "Col2"], index=["Id1", "Id2"]
        )
        output = xpl.explainer.apply_postprocessing(postprocessing)
        assert np.array_equal(output, expected_output)

    def test_check_contributions_1(self):
        """
        Unit test check contributions 1
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.contributions, xpl.explainer.x_init = Mock(), Mock()
        xpl.explainer.state = Mock()
        xpl.explainer.check_contributions()
        xpl.explainer.state.check_contributions.assert_called_with(xpl.explainer.contributions, xpl.explainer.x_init)

    def test_check_contributions_2(self):
        """
        Unit test check contributions 2
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.contributions, xpl.explainer.x_init = Mock(), Mock()
        mockstate = Mock()
        mockstate.check_contributions.return_value = False
        xpl.explainer.state = mockstate
        with self.assertRaises(ValueError):
            xpl.explainer.check_contributions()

    def test_check_label_dict_1(self):
        """
        Unit test check label dict 1
        """
        xpl = SmartExplainer(self.model, label_dict={1: "Yes", 0: "No"})
        xpl.explainer._classes = [0, 1]
        xpl.explainer._case = "classification"
        xpl.explainer.check_label_dict()

    def test_check_label_dict_2(self):
        """
        Unit test check label dict 2
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer._case = "regression"
        xpl.explainer.check_label_dict()

    def test_check_features_dict_1(self):
        """
        Unit test check features dict 1
        """
        xpl = SmartExplainer(self.model, features_dict={"Age": "Age (Years Old)", "Place": "Place of Residence"})
        xpl.explainer.columns_dict = {0: "Age", 1: "Education", 2: "Sex"}
        xpl.explainer.check_features_dict()
        assert len(xpl.explainer.features_dict) == 3
        assert xpl.explainer.features_dict["Age"] == "Age (Years Old)"
        assert xpl.explainer.features_dict["Education"] == "Education"

    @staticmethod
    def _compile_with_groups(compile_kwargs=None, **kwargs):
        x = pd.DataFrame({"a": [1, 2, 3, 4], "b": [3, 1, 2, 5], "c": [1, 0, 1, 0]})
        model = DecisionTreeRegressor(random_state=0).fit(x, [1, 2, 3, 4])
        xpl = SmartExplainer(model, features_groups={"g": ["a", "b"]}, **kwargs)
        xpl.compile(x=x, **(compile_kwargs or {}))
        return xpl

    def test_features_dict_labels_additional_data(self):
        """Labels of additional_data columns given in features_dict are used by compile and add."""
        extra = pd.DataFrame({"extra": range(4), "other": range(4)})
        features_dict = {"extra": "Extra label"}
        expected = {"_extra": "_Extra label", "_other": "_other"}

        xpl = self._compile_with_groups({"additional_data": extra}, features_dict=features_dict)
        assert xpl.explainer.additional_features_dict == expected
        assert "extra" not in xpl.explainer.features_dict

        xpl.compile(x=xpl.explainer.x_init, additional_data=extra)
        assert xpl.explainer.additional_features_dict == expected

        xpl.add(features_dict={"extra": "New label"})
        assert xpl.explainer.additional_features_dict["_extra"] == "_New label"

        xpl = self._compile_with_groups(features_dict=features_dict)
        xpl.add(additional_data=extra)
        assert xpl.explainer.additional_features_dict == expected

    def test_additional_features_dict_overrides_features_dict(self):
        """An explicit additional_features_dict label wins over the features_dict one."""
        xpl = self._compile_with_groups(
            {
                "additional_data": pd.DataFrame({"extra": range(4)}),
                "additional_features_dict": {"extra": "Explicit"},
            },
            features_dict={"extra": "Extra label"},
        )
        assert xpl.explainer.additional_features_dict == {"_extra": "_Explicit"}

    def test_additional_data_named_like_group(self):
        """An additional_data column named like a group does not remove the group label."""
        xpl = self._compile_with_groups(
            {"additional_data": pd.DataFrame({"g": range(4)})}, features_dict={"g": "Group label"}
        )
        assert xpl.explainer.features_dict["g"] == "Group label"
        assert xpl.explainer.additional_features_dict == {"_g": "_g"}

    def test_add_labels_on_older_pickle(self):
        """Explainers pickled before _unmatched_labels existed still accept new labels and data."""
        xpl = self._compile_with_groups()
        del xpl.explainer._unmatched_labels
        xpl.add(additional_data=pd.DataFrame({"extra": range(4)}))
        assert xpl.explainer.additional_features_dict == {"_extra": "_extra"}
        xpl.add(features_dict={"extra": "Extra label"})
        assert xpl.explainer.additional_features_dict == {"_extra": "_Extra label"}

    def test_features_groups_label_compile(self):
        """The label given to a group is kept by compile and shown in plots."""
        xpl = self._compile_with_groups(features_dict={"a": "A label", "g": "Group label", "unknown": "Unknown"})

        assert xpl.explainer.features_dict == {"a": "A label", "b": "b", "c": "c", "g": "Group label"}
        assert xpl.explainer.inv_features_dict["Group label"] == "g"
        assert "<b>Group label" in xpl.plot.features_importance().data[0].y

    def test_features_groups_label_add(self):
        """Calling add keeps the group in features_dict, with or without a label for it."""
        for new_dict, label in (({"g": "New label"}, "New label"), ({"a": "New a"}, "g")):
            with self.subTest(new_dict=new_dict):
                xpl = self._compile_with_groups(features_dict={"g": "Group label"})
                xpl.add(features_dict=new_dict)

                assert xpl.explainer.features_dict["g"] == label
                assert xpl.explainer.inv_features_dict[label] == "g"
                assert f"<b>{label}" in xpl.plot.features_importance().data[0].y

    def test_add_does_not_modify_input_features_dict(self):
        """Calling add works on a copy of the given features_dict."""
        xpl = self._compile_with_groups()
        features_dict = {"a": "A label", "unknown": "Unknown"}
        xpl.add(features_dict=features_dict)
        assert features_dict == {"a": "A label", "unknown": "Unknown"}

    def test_postprocessing_on_group_raises(self):
        """Postprocessing applies to dataset columns only, so a group key or label is rejected."""
        for key in ("g", "Group label"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "not found in the dataset"):
                self._compile_with_groups(
                    features_dict={"g": "Group label"},
                    postprocessing={key: {"type": "suffix", "rule": "!"}},
                )

    def test_compile_features_groups_1(self):
        """Unit test _compile_features_groups happy path."""
        xpl = SmartExplainer(self.model)
        xpl.explainer.backend = Mock()
        xpl.explainer.backend.support_groups = True
        xpl.explainer.state = Mock()
        xpl.explainer.contributions = pd.DataFrame([[0.1, 0.2], [0.3, 0.4]], columns=["A", "B"], index=[0, 1])
        xpl.explainer.x_init = pd.DataFrame([[1, 2], [3, 4]], columns=["A", "B"], index=[0, 1])
        xpl.explainer.x_encoded = xpl.explainer.x_init.copy()
        xpl.explainer.preprocessing = None
        xpl.explainer.features_dict = {"A": "A", "B": "B"}
        xpl.explainer.inv_features_dict = {"A": "A", "B": "B"}
        xpl.explainer.features_desc = {"A": 2, "B": 2}
        xpl.explainer.state.compute_grouped_contributions.return_value = pd.DataFrame(
            [[0.3], [0.7]], columns=["G1"], index=[0, 1]
        )
        ranked_groups = {"contrib_sorted": pd.DataFrame([[0.3], [0.7]], columns=["contribution_0"], index=[0, 1])}
        assigned_groups = {
            "contrib_sorted": pd.DataFrame([[0.3], [0.7]], columns=["contribution_0"], index=[0, 1]),
            "x_sorted": pd.DataFrame([[3], [7]], columns=["feature_0"], index=[0, 1]),
            "var_dict": pd.DataFrame([[0], [0]], columns=["feature_0"], index=[0, 1]),
        }
        xpl.explainer.state.rank_contributions.return_value = ranked_groups
        xpl.explainer.state.assign_contributions.return_value = assigned_groups
        grouped_x = pd.DataFrame([[3], [7]], columns=["G1"], index=[0, 1])
        features_groups = {"G1": ["A", "B"]}

        with patch("shapash.explainer.explainer.create_grouped_features_values", return_value=grouped_x):
            xpl.explainer._compile_features_groups(features_groups)

        assert "G1" in xpl.explainer.features_dict
        assert xpl.explainer.features_desc["G1"] == 1000
        assert isinstance(xpl.explainer.data_groups, dict)
        assert xpl.explainer.columns_dict_groups == {0: "G1"}

    def test_compile_features_groups_2(self):
        """Unit test _compile_features_groups backend capability guard."""
        xpl = SmartExplainer(self.model)
        xpl.explainer.backend = Mock()
        xpl.explainer.backend.support_groups = False
        xpl.explainer.backend.name = "dummy"

        with self.assertRaises(AssertionError):
            xpl.explainer._compile_features_groups({"G1": ["A", "B"]})

    def test_compile_columns_order_1(self):
        """Unit test _compile_columns_order nominal behavior with additional columns."""
        xpl = SmartExplainer(self.model)
        xpl.explainer.x_encoded = pd.DataFrame([[1, 2]], columns=["A", "B"])
        xpl.explainer.additional_features_dict = {"_extra": "_extra"}

        output = xpl.explainer._compile_columns_order(["A", "B", "extra"])

        assert output == ["A", "B", "_extra"]

    def test_compile_columns_order_2(self):
        """Unit test _compile_columns_order missing and extra guards."""
        xpl = SmartExplainer(self.model)
        xpl.explainer.x_encoded = pd.DataFrame([[1, 2]], columns=["A", "B"])
        xpl.explainer.additional_features_dict = {"_extra": "_extra"}

        with self.assertRaisesRegex(ValueError, "missing from columns_order"):
            xpl.explainer._compile_columns_order(["A"])

        with self.assertRaisesRegex(ValueError, "do not exist in x or additional data"):
            xpl.explainer._compile_columns_order(["A", "B", "unknown"])

    def test_add_4(self):
        """Unit test add with metadata updates and additional data."""
        xpl = SmartExplainer(self.model)
        xpl.explainer._case = "classification"
        xpl.explainer._classes = [0, 1]
        xpl.explainer.x_init = pd.DataFrame([[1, 2], [3, 4]], columns=["A", "B"], index=[0, 1])
        xpl.explainer.x_encoded = xpl.explainer.x_init.copy()
        xpl.explainer.columns_dict = {0: "A", 1: "B"}
        xpl.explainer.features_dict = {"A": "A", "B": "B"}
        xpl.explainer.y_pred = pd.Series([0, 1], index=[0, 1], name="pred")
        y_target = pd.Series([0, 1], index=[0, 1], name="target")
        additional_data = pd.DataFrame({"extra": [10, 20]}, index=[0, 1])

        xpl.explainer.add(
            y_target=y_target,
            label_dict={0: "zero", 1: "one"},
            features_dict={"A": "Age"},
            title_story="story",
            additional_features_dict={"extra": "Extra"},
            additional_data=additional_data,
            columns_order=["A", "B", "extra"],
        )

        assert xpl.explainer.title_story == "story"
        assert xpl.explainer.label_dict[1] == "one"
        assert xpl.explainer.features_dict["A"] == "Age"
        assert "_extra" in xpl.explainer.additional_features_dict
        assert "_extra" in xpl.explainer.columns_order
        assert xpl.explainer.prediction_error is not None

    def test_add_5(self):
        """Unit test add input validation for dict parameters."""
        xpl = SmartExplainer(self.model)
        xpl.explainer.x_init = pd.DataFrame([[1, 2], [3, 4]], columns=["A", "B"], index=[0, 1])

        with self.assertRaisesRegex(ValueError, "label_dict must be a dict"):
            xpl.explainer.add(label_dict=[("a", "b")])

        with self.assertRaisesRegex(ValueError, "features_dict must be a dict"):
            xpl.explainer.add(features_dict=[("a", "b")])

    def test_compile_1(self):
        """
        Unit test compile 1
        checking compile method without model
        """
        df = pd.DataFrame(range(0, 21), columns=["id"])
        df["y"] = df["id"].apply(lambda x: 1 if x < 10 else 0)
        df["x1"] = np.random.randint(1, 123, df.shape[0])
        df["x2"] = np.random.randint(1, 3, df.shape[0])
        df = df.set_index("id")
        clf = cb.CatBoostClassifier(n_estimators=1).fit(df[["x1", "x2"]], df["y"])
        xpl = SmartExplainer(clf)
        xpl.compile(x=df[["x1", "x2"]])
        assert xpl.explainer._case == "classification"
        self.assertListEqual(xpl.explainer._classes, [0, 1])

    def test_compile_duplicated_columns(self):
        """
        compile raises a clear error when x has duplicated column names
        """
        x = pd.DataFrame(np.random.rand(10, 3), columns=["x1", "x2", "x1"])
        model = DecisionTreeRegressor().fit(x.values, np.random.rand(10))
        xpl = SmartExplainer(model)
        with self.assertRaisesRegex(ValueError, r"Duplicated columns: \['x1'\]"):
            xpl.compile(x=x, y_pred=pd.Series(model.predict(x.values), index=x.index))

    def test_compile_2(self):
        """
        Unit test compile 2
        checking new attributes added to the compile method
        """
        df = pd.DataFrame(range(0, 5), columns=["id"])
        df["y"] = df["id"].apply(lambda x: 1 if x < 2 else 0)
        df["x1"] = np.random.randint(1, 123, df.shape[0])
        df["x2"] = ["S", "M", "S", "D", "M"]
        df = df.set_index("id")
        encoder = ce.OrdinalEncoder(cols=["x2"], handle_unknown="return_nan")
        encoder_fitted = encoder.fit(df)
        df_encoded = encoder_fitted.transform(df)
        output = df[["x1", "x2"]].copy()
        output["x2"] = ["single", "married", "single", "divorced", "married"]
        clf = cb.CatBoostClassifier(n_estimators=1).fit(df_encoded[["x1", "x2"]], df_encoded["y"])

        postprocessing_1 = {"x2": {"type": "transcoding", "rule": {"S": "single", "M": "married", "D": "divorced"}}}
        postprocessing_2 = {
            "family_situation": {"type": "transcoding", "rule": {"S": "single", "M": "married", "D": "divorced"}}
        }

        xpl_postprocessing1 = SmartExplainer(clf, preprocessing=encoder_fitted, postprocessing=postprocessing_1)
        xpl_postprocessing2 = SmartExplainer(
            clf,
            features_dict={"x1": "age", "x2": "family_situation"},
            preprocessing=encoder_fitted,
            postprocessing=postprocessing_2,
        )
        xpl_postprocessing3 = SmartExplainer(clf, preprocessing=None, postprocessing=None)

        xpl_postprocessing1.compile(x=df_encoded[["x1", "x2"]])
        xpl_postprocessing2.compile(x=df_encoded[["x1", "x2"]])
        xpl_postprocessing3.compile(x=df_encoded[["x1", "x2"]])

        assert hasattr(xpl_postprocessing1.explainer, "preprocessing")
        assert hasattr(xpl_postprocessing1.explainer, "postprocessing")
        assert hasattr(xpl_postprocessing2.explainer, "preprocessing")
        assert hasattr(xpl_postprocessing2.explainer, "postprocessing")
        assert hasattr(xpl_postprocessing3.explainer, "preprocessing")
        assert hasattr(xpl_postprocessing3.explainer, "postprocessing")
        pd.testing.assert_frame_equal(xpl_postprocessing1.explainer.x_init, output)
        pd.testing.assert_frame_equal(xpl_postprocessing2.explainer.x_init, output)
        assert xpl_postprocessing1.explainer.preprocessing == encoder_fitted
        assert xpl_postprocessing2.explainer.preprocessing == encoder_fitted
        assert xpl_postprocessing1.explainer.postprocessing == postprocessing_1
        assert xpl_postprocessing2.explainer.postprocessing == postprocessing_1

    def test_compile_3(self):
        """
        Unit test compile 3
        checking compile method without model
        """
        df = pd.DataFrame(range(0, 21), columns=["id"])
        df["y"] = df["id"].apply(lambda x: 1 if x < 10 else 0)
        df["x1"] = np.random.randint(1, 123, df.shape[0])
        df["x2"] = np.random.randint(1, 3, df.shape[0])
        df = df.set_index("id")
        clf = cb.CatBoostClassifier(n_estimators=1).fit(df[["x1", "x2"]], df["y"])

        contrib = pd.DataFrame(
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            columns=["contribution_0", "contribution_1", "contribution_2", "contribution_3"],
            index=[0, 1, 2],
        )

        xpl = SmartExplainer(clf)
        with self.assertRaises(ValueError):
            xpl.compile(x=df[["x1", "x2"]], contributions=contrib)

    def test_compile_4(self):
        """
        Unit test compile 4
        checking compile method with lime backend
        """
        np.random.seed(1)
        df = pd.DataFrame(range(0, 5), columns=["id"])
        df["y"] = df["id"].apply(lambda x: 1 if x < 2 else 0)
        df["x1"] = np.random.randint(1, 123, df.shape[0])
        df["x2"] = np.random.randint(1, 3, df.shape[0])
        df = df.set_index("id")
        clf = RandomForestClassifier(n_estimators=1).fit(df[["x1", "x2"]], df["y"])

        xpl = SmartExplainer(clf, data=df[["x1", "x2"]], backend="lime")
        xpl.compile(x=df[["x1", "x2"]])

    def test_compile_5(self):
        """
        Unit test compile 5
        checking compile method with y_target
        """
        df = pd.DataFrame(range(0, 21), columns=["id"])
        df["y"] = df["id"].apply(lambda x: 1 if x < 10 else 0)
        df["x1"] = np.random.randint(1, 123, df.shape[0])
        df["x2"] = np.random.randint(1, 3, df.shape[0])
        df = df.set_index("id")
        clf = cb.CatBoostClassifier(n_estimators=1).fit(df[["x1", "x2"]], df["y"])
        xpl = SmartExplainer(clf)
        xpl.compile(x=df[["x1", "x2"]], y_target=df["y"])
        assert xpl.explainer._case == "classification"
        assert_frame_equal(xpl.explainer.y_target, df[["y"]])
        self.assertListEqual(xpl.explainer._classes, [0, 1])

    def test_compile_6(self):
        """
        Unit test compile 6
        checking compile method with additional_data
        """
        np.random.seed(1)
        df = pd.DataFrame(range(0, 5), columns=["id"])
        df["y"] = df["id"].apply(lambda x: 1 if x < 2 else 0)
        df["x1"] = np.random.randint(1, 123, df.shape[0])
        df["x2"] = np.random.randint(1, 3, df.shape[0])
        df["x3"] = np.random.randint(1, 3, df.shape[0])
        df = df.set_index("id")
        clf = RandomForestClassifier(n_estimators=1).fit(df[["x1", "x2"]], df["y"])

        xpl = SmartExplainer(clf)
        xpl.compile(x=df[["x1", "x2"]], additional_data=df[["x3"]])
        assert len(xpl.explainer.additional_features_dict) == 1

    def test_compile_7_with_explain_data_dict(self):
        """
        Unit test compile 7
        checking compile method with explain_data-like dict
        """
        np.random.seed(1)
        df = pd.DataFrame(range(0, 8), columns=["id"])
        df["y"] = df["id"] % 2
        df["x1"] = np.random.randint(1, 10, df.shape[0])
        df["x2"] = np.random.randint(1, 4, df.shape[0])
        df = df.set_index("id")

        clf = RandomForestClassifier(n_estimators=5, random_state=1).fit(df[["x1", "x2"]], df["y"])

        raw_contrib = pd.DataFrame(
            np.random.normal(0, 0.1, size=(df.shape[0], 2)),
            columns=["x1", "x2"],
            index=df.index,
        )
        base_values = np.column_stack(
            [np.full(df.shape[0], -0.2, dtype=float), np.full(df.shape[0], 0.2, dtype=float)]
        )

        explain_data = {"contributions": raw_contrib, "base_values": base_values}

        xpl = SmartExplainer(clf)
        xpl.compile(x=df[["x1", "x2"]], contributions=explain_data)

        assert isinstance(xpl.explainer.explain_data, dict)
        assert "base_values" in xpl.explainer.explain_data
        assert np.array_equal(xpl.explainer.explain_data["base_values"], base_values)
        assert isinstance(xpl.explainer.contributions, list)
        assert len(xpl.explainer.contributions) == 2

    def test_filter_0(self):
        """
        Unit test filter 0
        """
        xpl = SmartExplainer(self.model)
        mock_data = {"var_dict": 1, "contrib_sorted": 2, "x_sorted": 3}
        xpl.explainer.data = mock_data
        mockstate = Mock()
        xpl.explainer.state = mockstate
        xpl.filter()
        mockstate.init_mask.assert_called()
        mockstate.hide_contributions.assert_not_called()
        mockstate.cap_contributions.assert_not_called()
        mockstate.sign_contributions.assert_not_called()
        mockstate.combine_masks.assert_called()
        mockstate.cutoff_contributions.assert_not_called()
        assert hasattr(xpl.explainer, "mask")
        mockstate.compute_masked_contributions.assert_called()
        assert hasattr(xpl.explainer, "masked_contributions")

    @patch("shapash.explainer.explainer.Explainer.check_features_name")
    def test_filter_1(self, mock_check_features_name):
        """
        Unit test filter 1
        Parameters
        ----------
        mock_check_features_name : [type]
            [description]
        """
        xpl = SmartExplainer(self.model)
        mock_check_features_name.return_value = [1, 2]
        mock_data = {"var_dict": 1, "contrib_sorted": 2, "x_sorted": 3}
        xpl.explainer.data = mock_data
        mockstate = Mock()
        xpl.explainer.state = mockstate
        xpl.filter(features_to_hide=["X1", "X2"])
        mockstate.init_mask.assert_called()
        mockstate.hide_contributions.assert_called()
        mockstate.cap_contributions.assert_not_called()
        mockstate.sign_contributions.assert_not_called()
        mockstate.combine_masks.assert_called()
        mockstate.cutoff_contributions.assert_not_called()
        assert hasattr(xpl.explainer, "mask")
        mockstate.compute_masked_contributions.assert_called()
        assert hasattr(xpl.explainer, "masked_contributions")

    def test_filter_2(self):
        """
        Unit test filter 2
        """
        xpl = SmartExplainer(self.model)
        mock_data = {"var_dict": 1, "contrib_sorted": 2, "x_sorted": 3}
        xpl.explainer.data = mock_data
        mockstate = Mock()
        xpl.explainer.state = mockstate
        xpl.filter(threshold=0.1)
        mockstate.init_mask.assert_called()
        mockstate.hide_contributions.assert_not_called()
        mockstate.cap_contributions.assert_called()
        mockstate.sign_contributions.assert_not_called()
        mockstate.combine_masks.assert_called()
        mockstate.cutoff_contributions.assert_not_called()
        assert hasattr(xpl.explainer, "mask")
        mockstate.compute_masked_contributions.assert_called()
        assert hasattr(xpl.explainer, "masked_contributions")

    def test_filter_3(self):
        """
        Unit test filter 3
        """
        xpl = SmartExplainer(self.model)
        mock_data = {"var_dict": 1, "contrib_sorted": 2, "x_sorted": 3}
        xpl.explainer.data = mock_data
        mockstate = Mock()
        xpl.explainer.state = mockstate
        xpl.filter(positive=True)
        mockstate.init_mask.assert_called()
        mockstate.hide_contributions.assert_not_called()
        mockstate.cap_contributions.assert_not_called()
        mockstate.sign_contributions.assert_called()
        mockstate.combine_masks.assert_called()
        mockstate.cutoff_contributions.assert_not_called()
        assert hasattr(xpl.explainer, "mask")
        mockstate.compute_masked_contributions.assert_called()
        assert hasattr(xpl.explainer, "masked_contributions")

    def test_filter_4(self):
        """
        Unit test filter 4
        """
        xpl = SmartExplainer(self.model)
        mock_data = {"var_dict": 1, "contrib_sorted": 2, "x_sorted": 3}
        xpl.explainer.data = mock_data
        mockstate = Mock()
        xpl.explainer.state = mockstate
        xpl.filter(max_contrib=10)
        mockstate.init_mask.assert_called()
        mockstate.hide_contributions.assert_not_called()
        mockstate.cap_contributions.assert_not_called()
        mockstate.sign_contributions.assert_not_called()
        mockstate.combine_masks.assert_called()
        mockstate.cutoff_contributions.assert_called()
        assert hasattr(xpl.explainer, "mask")
        mockstate.compute_masked_contributions.assert_called()
        assert hasattr(xpl.explainer, "masked_contributions")

    def test_filter_5(self):
        """
        Unit test filter 5
        """
        xpl = SmartExplainer(self.model)
        mock_data = {"var_dict": 1, "contrib_sorted": 2, "x_sorted": 3}
        xpl.explainer.data = mock_data
        mockstate = Mock()
        xpl.explainer.state = mockstate
        xpl.filter(positive=True, max_contrib=10)
        mockstate.init_mask.assert_called()
        mockstate.hide_contributions.assert_not_called()
        mockstate.cap_contributions.assert_not_called()
        mockstate.sign_contributions.assert_called()
        mockstate.combine_masks.assert_called()
        mockstate.cutoff_contributions.assert_called()
        assert hasattr(xpl.explainer, "mask")
        mockstate.compute_masked_contributions.assert_called()
        assert hasattr(xpl.explainer, "masked_contributions")

    def test_filter_6(self):
        """
        Unit test filter 6
        """
        xpl = SmartExplainer(self.model)
        mock_data = {"var_dict": 1, "contrib_sorted": 2, "x_sorted": 3}
        xpl.explainer.data = mock_data
        mockstate = Mock()
        xpl.explainer.state = mockstate
        xpl.filter()
        mockstate.init_mask.assert_called()
        mockstate.hide_contributions.assert_not_called()
        mockstate.cap_contributions.assert_not_called()
        mockstate.sign_contributions.assert_not_called()
        mockstate.combine_masks.assert_called()
        mockstate.cutoff_contributions.assert_not_called()
        assert hasattr(xpl.explainer, "mask")
        mockstate.compute_masked_contributions.assert_called()
        assert hasattr(xpl.explainer, "masked_contributions")

    def test_filter_7(self):
        """
        Unit test filter 7
        """
        xpl = SmartExplainer(self.model)
        contributions = [
            pd.DataFrame(data=[[0.5, 0.4, 0.3], [0.9, 0.8, 0.7]], columns=["Col1", "Col2", "Col3"]),
            pd.DataFrame(data=[[0.3, 0.2, 0.1], [0.6, 0.5, 0.4]], columns=["Col1", "Col2", "Col3"]),
        ]
        xpl.explainer.data = {"var_dict": 1, "contrib_sorted": contributions, "x_sorted": 3}
        xpl.explainer.state = MultiDecorator(SmartState())
        xpl.filter(threshold=0.5, max_contrib=2)
        expected_mask = [
            pd.DataFrame(
                data=[[True, False, False], [True, True, False]], columns=["contrib_1", "contrib_2", "contrib_3"]
            ),
            pd.DataFrame(
                data=[[False, False, False], [True, True, False]], columns=["contrib_1", "contrib_2", "contrib_3"]
            ),
        ]
        assert len(expected_mask) == len(xpl.explainer.mask)
        test_list = [pd.testing.assert_frame_equal(e, m) for e, m in zip(expected_mask, xpl.explainer.mask)]
        assert all(x is None for x in test_list)
        expected_masked_contributions = [
            pd.DataFrame(data=[[0.0, 0.7], [0.0, 0.7]], columns=["masked_neg", "masked_pos"]),
            pd.DataFrame(data=[[0.0, 0.6], [0.0, 0.4]], columns=["masked_neg", "masked_pos"]),
        ]
        assert len(expected_masked_contributions) == len(xpl.explainer.masked_contributions)
        test_list = [
            pd.testing.assert_frame_equal(e, m) for e, m in zip(expected_masked_contributions, xpl.explainer.masked_contributions)
        ]
        assert all(x is None for x in test_list)
        expected_param_dict = {"features_to_hide": None, "threshold": 0.5, "positive": None, "max_contrib": 2}
        self.assertDictEqual(expected_param_dict, xpl.explainer.mask_params)

    def test_local_plot_does_not_mutate_explainer(self):
        """
        Regression test for issue #752: drawing a plot must not store a mask on the explainer,
        since that silently changes what to_pandas() returns for anyone using the object
        afterwards (see the issue's "drawing a chart changes to_pandas()" reproduction).
        """
        rng = np.random.default_rng(0)
        n = 30
        x = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(25)})
        y = pd.Series((x["x0"] + rng.normal(size=n) * 0.3 > 0).astype(int), name="y", index=x.index)
        model = cb.CatBoostClassifier(n_estimators=5).fit(x, y)

        def make_explainer():
            xpl = SmartExplainer(model)
            xpl.compile(x=x, y_pred=pd.Series(model.predict(x), index=x.index, name="pred"))
            return xpl

        baseline_pandas = make_explainer().to_pandas()
        # sanity check: with 25 features and no explicit max_contrib, nothing is hidden yet
        assert (baseline_pandas.shape[1] - 1) // 3 == 25

        xpl = make_explainer()
        xpl.plot.local_plot(row_num=0)

        assert not hasattr(xpl, "mask")
        assert not hasattr(xpl, "masked_contributions")
        assert not hasattr(xpl, "mask_params")
        assert_frame_equal(baseline_pandas, xpl.to_pandas())

    def test_to_pandas_does_not_mutate_explainer(self):
        """
        Regression test for issue #752 (mirror image): exporting to_pandas() with its own
        filtering arguments must not persist a mask on the explainer, since that would silently
        change what a later local_plot() (without an explicit mask_state) draws.
        """
        rng = np.random.default_rng(0)
        n = 30
        x = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(25)})
        y = pd.Series((x["x0"] + rng.normal(size=n) * 0.3 > 0).astype(int), name="y", index=x.index)
        model = cb.CatBoostClassifier(n_estimators=5).fit(x, y)

        def make_explainer():
            xpl = SmartExplainer(model)
            xpl.compile(x=x, y_pred=pd.Series(model.predict(x), index=x.index, name="pred"))
            return xpl

        baseline_fig = make_explainer().plot.local_plot(row_num=0)

        xpl = make_explainer()
        xpl.to_pandas(max_contrib=2)

        assert xpl.explainer.mask_params == {
            "features_to_hide": None,
            "threshold": None,
            "positive": None,
            "max_contrib": None,
        }
        fig_after_to_pandas = xpl.plot.local_plot(row_num=0)
        assert len(fig_after_to_pandas.data) == len(baseline_fig.data)

    def test_check_label_name_1(self):
        """
        Unit test check label name 1
        """
        label_dict = {1: "Age", 2: "Education"}
        xpl = SmartExplainer(self.model, label_dict=label_dict)
        xpl.explainer.inv_label_dict = {v: k for k, v in xpl.explainer.label_dict.items()}
        xpl.explainer._classes = [1, 2]
        entry = "Age"
        expected_num = 0
        expected_code = 1
        expected_value = "Age"
        label_num, label_code, label_value = xpl.explainer.check_label_name(entry, "value")
        assert expected_num == label_num
        assert expected_code == label_code
        assert expected_value == label_value

    def test_check_label_name_2(self):
        """
        Unit test check label name 2
        """
        xpl = SmartExplainer(self.model, label_dict=None)
        xpl.explainer._classes = [1, 2]
        entry = 1
        expected_num = 0
        expected_code = 1
        expected_value = 1
        label_num, label_code, label_value = xpl.explainer.check_label_name(entry, "code")
        assert expected_num == label_num
        assert expected_code == label_code
        assert expected_value == label_value

    def test_check_label_name_3(self):
        """
        Unit test check label name 3
        """
        label_dict = {1: "Age", 2: "Education"}
        xpl = SmartExplainer(self.model, label_dict=label_dict)
        xpl.explainer.inv_label_dict = {v: k for k, v in xpl.explainer.label_dict.items()}
        xpl.explainer._classes = [1, 2]
        entry = 0
        expected_num = 0
        expected_code = 1
        expected_value = "Age"
        label_num, label_code, label_value = xpl.explainer.check_label_name(entry, "num")
        assert expected_num == label_num
        assert expected_code == label_code
        assert expected_value == label_value

    def test_check_label_name_4(self):
        """
        Unit test check label name 4
        """
        xpl = SmartExplainer(self.model)
        label = 0
        origin = "error"
        expected_msg = "Origin must be 'num', 'code' or 'value'."
        self.assertRaisesWithMessage(expected_msg, xpl.explainer.check_label_name, **{"label": label, "origin": origin})

    def test_check_label_name_5(self):
        """
        Unit test check label name 5
        """
        label_dict = {1: "Age", 2: "Education"}
        xpl = SmartExplainer(self.model, label_dict=label_dict)
        xpl.explainer.inv_label_dict = {v: k for k, v in xpl.explainer.label_dict.items()}
        xpl.explainer._classes = [1, 2]
        label = "Absent"
        expected_msg = f"Label (Absent) not found for origin (value)"
        origin = "value"
        self.assertRaisesWithMessage(expected_msg, xpl.explainer.check_label_name, **{"label": label, "origin": origin})

    def test_check_features_name_1(self):
        """
        Unit test check features name 1
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.features_dict = {"tech_0": "domain_0", "tech_1": "domain_1", "tech_2": "domain_2"}
        xpl.explainer.inv_features_dict = {v: k for k, v in xpl.explainer.features_dict.items()}
        xpl.explainer.columns_dict = {0: "tech_0", 1: "tech_1", 2: "tech_2"}
        xpl.explainer.inv_columns_dict = {v: k for k, v in xpl.explainer.columns_dict.items()}
        feature_list_1 = ["domain_0", "tech_1"]
        feature_list_2 = ["domain_0", 0]
        self.assertRaises(ValueError, xpl.explainer.check_features_name, feature_list_1)
        self.assertRaises(ValueError, xpl.explainer.check_features_name, feature_list_2)

    def test_check_features_name_2(self):
        """
        Unit test check features name 2
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.features_dict = {"tech_0": "domain_0", "tech_1": "domain_1", "tech_2": "domain_2"}
        xpl.explainer.inv_features_dict = {v: k for k, v in xpl.explainer.features_dict.items()}
        xpl.explainer.columns_dict = {0: "tech_0", 1: "tech_1", 2: "tech_2"}
        xpl.explainer.inv_columns_dict = {v: k for k, v in xpl.explainer.columns_dict.items()}
        feature_list = ["domain_0", "domain_2"]
        output = xpl.explainer.check_features_name(feature_list)
        expected_output = [0, 2]
        np.testing.assert_array_equal(output, expected_output)

    def test_check_features_name_3(self):
        """
        Unit test check features name 3
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.columns_dict = {0: "tech_0", 1: "tech_1", 2: "tech_2"}
        xpl.explainer.inv_columns_dict = {v: k for k, v in xpl.explainer.columns_dict.items()}
        feature_list = ["tech_2"]
        output = xpl.explainer.check_features_name(feature_list)
        expected_output = [2]
        np.testing.assert_array_equal(output, expected_output)

    def test_check_features_name_4(self):
        """
        Unit test check features name 4
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.columns_dict = None
        xpl.explainer.features_dict = None
        feature_list = [1, 2, 4]
        output = xpl.explainer.check_features_name(feature_list)
        expected_output = feature_list
        np.testing.assert_array_equal(output, expected_output)

    def test_save_1(self):
        """
        Unit test save 1
        """
        pkl_file, xpl = init_sme_to_pickle_test()
        xpl.save(pkl_file)
        assert path.exists(pkl_file)
        os.remove(pkl_file)

    def test_load_1(self):
        """
        Unit test load 1
        """
        temp, xpl = init_sme_to_pickle_test()

        current = Path(path.abspath(__file__)).parent.parent.parent
        if sys.version_info[:2] == (3, 11):
            pkl_file = path.join(current, "data/xpl_to_load_311.pkl")
        elif sys.version_info[:2] == (3, 12):
            pkl_file = path.join(current, "data/xpl_to_load_312.pkl")
        elif sys.version_info[:2] == (3, 13):
            pkl_file = path.join(current, "data/xpl_to_load_313.pkl")
        elif sys.version_info[:2] == (3, 14):
            pkl_file = path.join(current, "data/xpl_to_load_314.pkl")
        else:
            raise NotImplementedError

        xpl.save(pkl_file)
        xpl2 = SmartExplainer.load(pkl_file)

        attrib_xpl = [element for element in xpl.__dict__.keys()]
        attrib_xpl2 = [element for element in xpl2.__dict__.keys()]

        assert all(attrib in attrib_xpl2 for attrib in attrib_xpl)
        assert all(attrib2 in attrib_xpl for attrib2 in attrib_xpl2)
        os.remove(pkl_file)

    def test_save_load(self):
        """
        Test save + load methods
        """
        pkl_file, xpl = init_sme_to_pickle_test()
        xpl.save(pkl_file)
        xpl2 = SmartExplainer.load(pkl_file)

        attrib_xpl = [element for element in xpl.__dict__.keys()]
        attrib_xpl2 = [element for element in xpl2.__dict__.keys()]

        assert all(attrib in attrib_xpl2 for attrib in attrib_xpl)
        assert all(attrib2 in attrib_xpl for attrib2 in attrib_xpl2)
        os.remove(pkl_file)

    def test_predict_1(self):
        """
        Test predict method 1
        """
        X = pd.DataFrame([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
        y_true = pd.DataFrame(data=np.array([1, 2, 3]), columns=["pred"])
        y_false = pd.DataFrame(data=np.array([1, 2, 4]), columns=["pred"])
        model = DecisionTreeRegressor().fit(X, y_true)
        xpl = SmartExplainer(model)
        xpl.compile(x=X, y_pred=y_false)
        xpl.explainer.predict()  # y_false should be replaced by predictions which are equal to y_true

        pd.testing.assert_frame_equal(xpl.explainer.y_pred, y_true, check_dtype=False)

    def test_predict_2(self):
        """
        Test predict method 2
        """
        X = pd.DataFrame([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
        y_true = pd.DataFrame(data=np.array([1, 2, 3]), columns=["pred"])
        model = DecisionTreeRegressor().fit(X, y_true)
        xpl = SmartExplainer(model)
        xpl.compile(x=X)
        xpl.explainer.predict()

        pd.testing.assert_frame_equal(xpl.explainer.y_pred, y_true, check_dtype=False)

    def test_predict_3(self):
        """
        Test predict method 3
        """
        X = pd.DataFrame([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
        y_target = pd.DataFrame(data=np.array([1, 2, 3]), columns=["pred"])
        model = DecisionTreeRegressor().fit(X, y_target)
        xpl = SmartExplainer(model)
        xpl.compile(x=X, y_target=y_target)
        xpl.explainer.predict()  # prediction errors should be computed

        assert xpl.explainer.prediction_error is not None

    def test_add_1(self):
        xpl = SmartExplainer(self.model)
        dataframe_yp = pd.Series([1, 3, 1], name="pred", index=[0, 1, 2])
        xpl.explainer.x_init = dataframe_yp
        xpl.add(y_pred=dataframe_yp)
        expected = SmartExplainer(self.model)
        expected.y_pred = dataframe_yp.to_frame()
        assert not pd.testing.assert_frame_equal(xpl.explainer.y_pred, expected.y_pred)

    def test_add_2(self):
        """
        Unit test add 2
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer._classes = [0, 1]
        xpl.explainer._case = "classification"
        xpl.add(label_dict={0: "Zero", 1: "One"})
        assert xpl.explainer.label_dict[0] == "Zero"
        assert xpl.explainer.label_dict[1] == "One"

    def test_add_3(self):
        """
        Unit test add 3
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.columns_dict = {0: "Age", 1: "Education", 2: "Sex"}
        xpl.add(features_dict={"Age": "Age (Years Old)"})
        assert xpl.explainer.features_dict["Age"] == "Age (Years Old)"
        assert xpl.explainer.features_dict["Education"] == "Education"

    def test_define_style_1(self):
        """Unit test define_style update and forwarding to plot."""
        xpl = SmartExplainer(self.model)
        xpl.plot.define_style_attributes = Mock()

        with patch("shapash.explainer.smart_explainer.colors_loading", return_value={"dummy": {}}), patch(
            "shapash.explainer.smart_explainer.select_palette", return_value={"color_1": "blue", "color_2": "red"}
        ):
            with pytest.warns(UserWarning, match="Unknown color key 'color_3'"):
                xpl.define_style(palette_name="custom", colors_dict={"color_2": "green", "color_3": "black"})

        assert xpl.colors_dict["color_1"] == "blue"
        assert xpl.colors_dict["color_2"] == "rgb(0, 128, 0)"
        assert xpl.colors_dict["color_3"] == "rgb(0, 0, 0)"
        xpl.plot.define_style_attributes.assert_called_once_with(colors_dict=xpl.colors_dict)

    def test_define_style_2(self):
        """Unit test define_style requires one argument."""
        xpl = SmartExplainer(self.model)
        with self.assertRaisesRegex(ValueError, "At least one of palette_name or colors_dict parameters must be defined"):
            xpl.define_style()

    def test_define_style_override_keeps_palette(self):
        """An override-only call keeps the palette chosen earlier."""
        palettes = colors_loading()
        xpl = SmartExplainer(self.model)
        xpl.define_style(palette_name="blues")
        xpl.define_style(colors_dict={"title_color": "rgb(1, 2, 3)"})

        assert xpl.palette_name == "blues"
        assert xpl.colors_dict["webapp_title"] == palettes["blues"]["webapp_title"]
        assert xpl.colors_dict["title_color"] == "rgb(1, 2, 3)"
        assert xpl.plot._style_dict["dict_title"]["font"]["color"] == "rgb(1, 2, 3)"

    def test_define_style_overrides_accumulate(self):
        """Successive override-only calls keep the earlier overrides, constructor ones included."""
        xpl = SmartExplainer(self.model, colors_dict={"title_color": "rgb(1, 2, 3)"})
        xpl.define_style(colors_dict={"axis_color": "rgb(4, 5, 6)"})

        assert xpl.colors_dict["title_color"] == "rgb(1, 2, 3)"
        assert xpl.colors_dict["axis_color"] == "rgb(4, 5, 6)"

    def test_define_style_palette_switch_resets_overrides(self):
        """Switching palette discards earlier overrides and applies the ones given with it."""
        palettes = colors_loading()
        xpl = SmartExplainer(self.model, colors_dict={"title_color": "rgb(1, 2, 3)"})
        xpl.define_style(palette_name="blues", colors_dict={"axis_color": "rgb(4, 5, 6)"})

        assert xpl.colors_dict["title_color"] == palettes["blues"]["title_color"]
        assert xpl.colors_dict["axis_color"] == "rgb(4, 5, 6)"
        assert xpl.colors_dict["webapp_title"] == palettes["blues"]["webapp_title"]

    def test_define_style_unknown_palette_keeps_state(self):
        """An unknown palette raises and leaves the current palette in place."""
        xpl = SmartExplainer(self.model)
        with self.assertRaisesRegex(ValueError, "Palette unknown not found"):
            xpl.define_style(palette_name="unknown")
        assert xpl.palette_name == "default"

    def test_partial_nested_colors_dict(self):
        """A partial nested override in the constructor keeps the palette's other colors."""
        default = colors_loading()["default"]
        xpl = SmartExplainer(self.model, colors_dict={"featureimp_bar": {"1": "rgb(1, 2, 3)"}})

        assert xpl.colors_dict["featureimp_bar"] == {**default["featureimp_bar"], "1": "rgb(1, 2, 3)"}
        assert xpl.plot._style_dict["dict_featimp_colors"][1]["color"] == "rgb(1, 2, 3)"

    def test_check_x_y_attributes_1(self):
        """Unit test check_x_y_attributes with existing and missing attributes."""
        xpl = SmartExplainer(self.model)
        xpl.explainer.x_encoded = "X"
        xpl.explainer.y_pred = "Y"

        assert xpl.check_x_y_attributes("x_encoded", "y_pred") == ["X", "Y"]
        assert xpl.check_x_y_attributes("x_encoded", "unknown") == ["X", None]

    def test_check_x_y_attributes_2(self):
        """Unit test check_x_y_attributes input validation."""
        xpl = SmartExplainer(self.model)
        with self.assertRaises(ValueError):
            xpl.check_x_y_attributes(1, "y_pred")

    def test_local_pred_1(self):
        """Unit test _local_pred classification branch."""
        xpl = SmartExplainer(self.model)
        xpl.explainer._case = "classification"
        xpl.explainer.proba_values = pd.DataFrame([[0.2, 0.8], [0.6, 0.4]], columns=[0, 1], index=[10, 11])

        assert xpl.explainer._local_pred(index=10, label=1) == 0.8

        xpl.explainer.proba_values = None
        assert xpl.explainer._local_pred(index=10, label=1) is None

    def test_local_pred_2(self):
        """Unit test _local_pred regression branch with stored y_pred."""
        xpl = SmartExplainer(self.model)
        xpl.explainer._case = "regression"
        xpl.explainer.y_pred = pd.DataFrame({"pred": [1.5, 2.5]}, index=[0, 1])

        assert xpl.explainer._local_pred(index=1) == 2.5

    def test_local_pred_3(self):
        """Unit test _local_pred regression branch with model fallback."""
        xpl = SmartExplainer(self.model)
        xpl.explainer._case = "regression"
        xpl.explainer.y_pred = None
        xpl.explainer.x_encoded = pd.DataFrame({"a": [10, 20]}, index=[0, 1])
        xpl.explainer.model = Mock()
        xpl.explainer.model.predict.return_value = np.array([42.0])

        output = xpl.explainer._local_pred(index=1)

        assert output == 42.0
        xpl.explainer.model.predict.assert_called_once()
        assert_frame_equal(xpl.explainer.model.predict.call_args.args[0], xpl.explainer.x_encoded.loc[[1]])

    def test_to_pandas_1(self):
        """
        Unit test to pandas 1
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.state = SmartState()
        data = {}
        data["contrib_sorted"] = pd.DataFrame(
            [
                [0.32230754, 0.1550689, 0.10183475, 0.05471339],
                [-0.58547512, -0.37050409, -0.07249285, 0.00171975],
                [-0.48666675, 0.25507156, -0.16968889, 0.0757443],
            ],
            columns=["contribution_0", "contribution_1", "contribution_2", "contribution_3"],
            index=[0, 1, 2],
        )
        data["var_dict"] = pd.DataFrame(
            [[1, 0, 2, 3], [1, 0, 3, 2], [1, 0, 2, 3]],
            columns=["feature_0", "feature_1", "feature_2", "feature_3"],
            index=[0, 1, 2],
        )
        data["x_sorted"] = pd.DataFrame(
            [[1.0, 3.0, 22.0, 1.0], [2.0, 1.0, 2.0, 38.0], [2.0, 3.0, 26.0, 1.0]],
            columns=["feature_0", "feature_1", "feature_2", "feature_3"],
            index=[0, 1, 2],
        )
        xpl.explainer.data = data
        xpl.explainer.columns_dict = {0: "Pclass", 1: "Sex", 2: "Age", 3: "Embarked"}
        xpl.explainer.features_dict = {"Pclass": "Pclass", "Sex": "Sex", "Age": "Age", "Embarked": "Embarked"}
        xpl.x = pd.DataFrame(
            [[3.0, 1.0, 22.0, 1.0], [1.0, 2.0, 38.0, 2.0], [3.0, 2.0, 26.0, 1.0]],
            columns=["Pclass", "Sex", "Age", "Embarked"],
            index=[0, 1, 2],
        )
        xpl.explainer.x_init = xpl.x
        xpl.explainer.contributions = data["contrib_sorted"]
        xpl.explainer.y_pred = pd.DataFrame([1, 2, 3], columns=["pred"], index=[0, 1, 2])
        model = lambda: None
        model.predict = types.MethodType(self.predict, model)
        xpl.model = model
        xpl.explainer._case, xpl.explainer._classes = check_model(model)
        xpl.explainer.state = SmartState()
        output = xpl.to_pandas(max_contrib=2)
        expected = pd.DataFrame(
            [
                [1, "Sex", 1.0, 0.32230754, "Pclass", 3.0, 0.1550689],
                [2, "Sex", 2.0, -0.58547512, "Pclass", 1.0, -0.37050409],
                [3, "Sex", 2.0, -0.48666675, "Pclass", 3.0, 0.25507156],
            ],
            columns=["pred", "feature_1", "value_1", "contribution_1", "feature_2", "value_2", "contribution_2"],
            index=[0, 1, 2],
            dtype=object,
        )
        expected["pred"] = expected["pred"].astype(int)
        pd.testing.assert_frame_equal(expected, output, check_dtype=False)

    def predict_proba(self, arg1, arg2):
        """
        predict_proba method
        """
        matrx = np.array([[0.2, 0.8], [0.3, 0.7], [0.4, 0.6]])
        return matrx

    def predict(self, arg1, arg2):
        """
        predict method
        """
        matrx = np.array([12, 3, 7])
        return matrx

    def test_to_pandas_2(self):
        """
        Unit test to_pandas :
        test to_pandas method in classification case with
        predict_proba output and column_dict attribute
        """
        contrib = pd.DataFrame(
            [
                [0.32230754, 0.1550689, 0.10183475, 0.05471339],
                [-0.58547512, -0.37050409, -0.07249285, 0.00171975],
                [-0.48666675, 0.25507156, -0.16968889, 0.0757443],
            ],
            index=[0, 1, 2],
        )
        x = pd.DataFrame([[3.0, 1.0, 22.0, 1.0], [1.0, 2.0, 38.0, 2.0], [3.0, 2.0, 26.0, 1.0]], index=[0, 1, 2])
        pred = pd.DataFrame([3, 1, 1], columns=["pred"], index=[0, 1, 2])
        model = CatBoostClassifier().fit(x, pred)
        xpl = SmartExplainer(model)
        xpl.compile(contributions=contrib, x=x, y_pred=pred)
        xpl.explainer.columns_dict = {0: "Pclass", 1: "Sex", 2: "Age", 3: "Embarked"}
        xpl.explainer.features_dict = {"Pclass": "Pclass", "Sex": "Sex", "Age": "Age", "Embarked": "Embarked"}
        output = xpl.to_pandas(max_contrib=3, positive=True, proba=True)
        expected = pd.DataFrame(
            [
                [3, 0.8, "Pclass", 3.0, 0.32230754, "Sex", 1.0, 0.1550689, "Age", 22.0, 0.10183475],
                [1, 0.3, "Pclass", 1.0, 0.58547512, "Sex", 2.0, 0.37050409, "Age", 38.0, 0.07249285],
                [1, 0.4, "Pclass", 3.0, 0.48666675, "Age", 26.0, 0.16968889, np.nan, np.nan, np.nan],
            ],
            columns=[
                "pred",
                "proba",
                "feature_1",
                "value_1",
                "contribution_1",
                "feature_2",
                "value_2",
                "contribution_2",
                "feature_3",
                "value_3",
                "contribution_3",
            ],
            index=[0, 1, 2],
            dtype=object,
        )
        expected["pred"] = expected["pred"].astype(int)
        expected["proba"] = expected["proba"].astype(float)
        pd.testing.assert_series_equal(expected.dtypes, output.dtypes)

    def test_to_pandas_3(self):
        """
        Unit test to pandas 3 with groups of features
        """
        xpl = SmartExplainer(self.model)
        xpl.explainer.state = SmartState()
        data = {}
        data["contrib_sorted"] = pd.DataFrame(
            [
                [0.32230754, 0.1550689, 0.10183475, 0.05471339],
                [-0.58547512, -0.37050409, -0.07249285, 0.00171975],
                [-0.48666675, 0.25507156, -0.16968889, 0.0757443],
            ],
            columns=["contribution_0", "contribution_1", "contribution_2", "contribution_3"],
            index=[0, 1, 2],
        )
        data["var_dict"] = pd.DataFrame(
            [[1, 0, 2, 3], [1, 0, 3, 2], [1, 0, 2, 3]],
            columns=["feature_0", "feature_1", "feature_2", "feature_3"],
            index=[0, 1, 2],
        )
        data["x_sorted"] = pd.DataFrame(
            [[1.0, 3.0, 22.0, 1.0], [2.0, 1.0, 2.0, 38.0], [2.0, 3.0, 26.0, 1.0]],
            columns=["feature_0", "feature_1", "feature_2", "feature_3"],
            index=[0, 1, 2],
        )

        data_groups = dict()
        data_groups["contrib_sorted"] = pd.DataFrame(
            [
                [0.32230754, 0.10183475, 0.05471339],
                [-0.58547512, -0.07249285, 0.00171975],
                [-0.48666675, -0.16968889, 0.0757443],
            ],
            columns=["contribution_0", "contribution_1", "contribution_2"],
            index=[0, 1, 2],
        )
        data_groups["var_dict"] = pd.DataFrame(
            [[0, 1, 2], [0, 2, 1], [0, 1, 2]], columns=["feature_0", "feature_1", "feature_2"], index=[0, 1, 2]
        )
        data_groups["x_sorted"] = pd.DataFrame(
            [[1.0, 22.0, 1.0], [2.0, 2.0, 38.0], [2.0, 26.0, 1.0]],
            columns=["feature_0", "feature_1", "feature_2"],
            index=[0, 1, 2],
        )

        xpl.explainer.data = data
        xpl.explainer.data_groups = data_groups
        xpl.explainer.columns_dict = {0: "Pclass", 1: "Sex", 2: "Age", 3: "Embarked"}
        xpl.explainer.features_dict = {"Pclass": "Pclass", "Sex": "Sex", "Age": "Age", "Embarked": "Embarked", "group1": "group1"}
        xpl.explainer.features_groups = {"group1": ["Pclass", "Sex"]}
        xpl.x = pd.DataFrame(
            [[3.0, 1.0, 22.0, 1.0], [1.0, 2.0, 38.0, 2.0], [3.0, 2.0, 26.0, 1.0]],
            columns=["Pclass", "Sex", "Age", "Embarked"],
            index=[0, 1, 2],
        )
        xpl.explainer.x_init_groups = pd.DataFrame(
            [[3.0, 22.0, 1.0], [1.0, 38.0, 2.0], [3.0, 26.0, 1.0]],
            columns=["group1", "Age", "Embarked"],
            index=[0, 1, 2],
        )
        xpl.explainer.x_init = xpl.x
        xpl.explainer.contributions = data["contrib_sorted"]
        xpl.explainer.y_pred = pd.DataFrame([1, 2, 3], columns=["pred"], index=[0, 1, 2])
        model = lambda: None
        model.predict = types.MethodType(self.predict, model)
        xpl.model = model
        xpl.explainer._case, xpl.explainer._classes = check_model(model)
        xpl.explainer.state = SmartState()
        output = xpl.to_pandas(max_contrib=2, use_groups=True)

        expected = pd.DataFrame(
            [
                [1, "group1", 1.0, 0.322308, "Age", 22.0, 0.101835],
                [2, "group1", 2.0, -0.585475, "Embarked", 2.0, -0.072493],
                [3, "group1", 2.0, -0.486667, "Age", 26.0, -0.169689],
            ],
            columns=["pred", "feature_1", "value_1", "contribution_1", "feature_2", "value_2", "contribution_2"],
            index=[0, 1, 2],
            dtype=object,
        )
        expected["pred"] = expected["pred"].astype(int)
        pd.testing.assert_frame_equal(expected, output, check_dtype=False)

    def test_compute_features_import_1(self):
        """
        Unit test compute_features_import 1
        Checking regression case
        """
        xpl = SmartExplainer(self.model)
        contributions = pd.DataFrame(
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            columns=["contribution_0", "contribution_1", "contribution_2", "contribution_3"],
            index=[0, 1, 2],
        )
        xpl.explainer.features_imp = None
        xpl.explainer.contributions = contributions
        xpl.explainer.backend = ShapBackend(model=DecisionTreeClassifier().fit([[0]], [[0]]))
        xpl.explainer.backend.state = SmartState()
        xpl.explainer.explain_data = None
        xpl.explainer._case = "regression"
        xpl.explainer.compute_features_import()
        expected = contributions.abs().sum().sort_values(ascending=True)
        expected = expected / expected.sum()
        assert expected.equals(xpl.explainer.features_imp)

    def test_compute_features_import_2(self):
        """
        Unit test compute_features_import 2
        Checking classification case
        """
        xpl = SmartExplainer(self.model)
        contrib1 = pd.DataFrame(
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            columns=["contribution_0", "contribution_1", "contribution_2", "contribution_3"],
            index=[0, 1, 2],
        )
        contrib2 = pd.DataFrame(
            [[13, 14, 15, 16], [17, 18, 19, 20], [21, 22, 23, 24]],
            columns=["contribution_0", "contribution_1", "contribution_2", "contribution_3"],
            index=[0, 1, 2],
        )
        contributions = [contrib1, contrib2]
        xpl.explainer.features_imp = None
        xpl.explainer.contributions = contributions
        xpl.explainer._case = "classification"
        xpl.explainer.backend = ShapBackend(model=DecisionTreeClassifier().fit([[0]], [[0]]))
        xpl.explainer.backend.state = MultiDecorator(SmartState())
        xpl.explainer.explain_data = None
        xpl.explainer.compute_features_import()
        expect1 = contrib1.abs().sum().sort_values(ascending=True)
        expect1 = expect1 / expect1.sum()
        expect2 = contrib2.abs().sum().sort_values(ascending=True)
        expect2 = expect2 / expect2.sum()
        assert expect1.round(8).equals(xpl.explainer.features_imp[0].round(8))
        assert expect2.round(8).equals(xpl.explainer.features_imp[1].round(8))

    def test_compute_features_import_force_recomputes_groups(self):
        """
        Unit test compute_features_import with force=True

        The grouped importances are cached, and `force` is documented to
        recompute even when the value already exists.
        """
        contributions = pd.DataFrame(
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            columns=["contribution_0", "contribution_1", "contribution_2", "contribution_3"],
            index=[0, 1, 2],
        )

        def build():
            xpl = SmartExplainer(self.model)
            xpl.explainer.features_imp = None
            xpl.explainer.contributions = contributions
            xpl.explainer.contributions_groups = contributions
            xpl.explainer.features_groups = {"group_0": ["contribution_0", "contribution_1"]}
            xpl.explainer.backend = ShapBackend(model=DecisionTreeClassifier().fit([[0]], [[0]]))
            xpl.explainer.backend.state = SmartState()
            xpl.explainer.state = SmartState()
            xpl.explainer.explain_data = None
            xpl.explainer._case = "regression"
            return xpl

        expected = contributions.abs().sum().sort_values(ascending=True)
        expected = expected / expected.sum()

        # force=True must refresh an already-populated cache
        xpl = build()
        xpl.explainer.features_imp_groups = "stale"
        xpl.explainer.compute_features_import(force=True)
        assert expected.equals(xpl.explainer.features_imp_groups)

        # force=False leaves an existing value alone, as before
        xpl = build()
        xpl.explainer.features_imp_groups = "stale"
        xpl.explainer.compute_features_import()
        assert xpl.explainer.features_imp_groups == "stale"

    def test_to_smartpredictor_1(self):
        """
        Unit test 1  to_smartpredictor
        """
        df = pd.DataFrame(range(0, 5), columns=["id"])
        df["y"] = df["id"].apply(lambda x: 1 if x < 2 else 0)
        df["x1"] = np.random.randint(1, 123, df.shape[0])
        df["x2"] = ["S", "M", "S", "D", "M"]
        df = df.set_index("id")
        encoder = ce.OrdinalEncoder(cols=["x2"], handle_unknown="return_nan")
        encoder_fitted = encoder.fit(df[["x1", "x2"]])
        df_encoded = encoder_fitted.transform(df[["x1", "x2"]])
        clf = cb.CatBoostClassifier(n_estimators=1).fit(df_encoded[["x1", "x2"]], df["y"])

        postprocessing = {"x2": {"type": "transcoding", "rule": {"S": "single", "M": "married", "D": "divorced"}}}
        xpl = SmartExplainer(
            clf,
            features_dict={"x1": "age", "x2": "family_situation"},
            preprocessing=encoder_fitted,
            postprocessing=postprocessing,
        )

        xpl.compile(x=df_encoded[["x1", "x2"]])
        predictor_1 = xpl.to_smartpredictor()

        xpl.explainer.mask_params = {"features_to_hide": None, "threshold": None, "positive": True, "max_contrib": 1}

        predictor_2 = xpl.to_smartpredictor()

        assert hasattr(predictor_1, "model")
        assert hasattr(predictor_1, "backend")
        assert hasattr(predictor_1, "features_dict")
        assert hasattr(predictor_1, "label_dict")
        assert hasattr(predictor_1, "_case")
        assert hasattr(predictor_1, "_classes")
        assert hasattr(predictor_1, "columns_dict")
        assert hasattr(predictor_1, "features_types")
        assert hasattr(predictor_1, "preprocessing")
        assert hasattr(predictor_1, "postprocessing")
        assert hasattr(predictor_1, "mask_params")
        assert hasattr(predictor_2, "mask_params")

        assert predictor_1.model == xpl.model
        assert predictor_1.backend == xpl.explainer.backend
        assert predictor_1.features_dict == xpl.explainer.features_dict
        assert predictor_1.label_dict == xpl.explainer.label_dict
        assert predictor_1._case == xpl.explainer._case
        assert predictor_1._classes == xpl.explainer._classes
        assert predictor_1.columns_dict == xpl.explainer.columns_dict
        assert predictor_1.preprocessing == xpl.explainer.preprocessing
        assert predictor_1.postprocessing == xpl.explainer.postprocessing
        assert all(
            predictor_1.features_types[feature] == str(xpl.explainer.x_init[feature].dtypes) for feature in xpl.explainer.x_init.columns
        )

        assert predictor_2.mask_params == xpl.explainer.mask_params

    def test_get_interaction_values_1(self):
        df = pd.DataFrame(
            {
                "y": np.random.randint(2, size=10),
                "a": np.random.rand(10) * 10,
                "b": np.random.rand(10),
            }
        )

        clf = RandomForestClassifier(n_estimators=5).fit(df[["a", "b"]], df["y"])

        xpl = SmartExplainer(
            clf, backend="shap", explainer_args={"explainer": shap.explainers.TreeExplainer, "model": clf}
        )
        xpl.compile(x=df.drop("y", axis=1))

        shap_interaction_values = xpl.explainer.get_interaction_values(n_samples_max=10)
        assert shap_interaction_values.shape[0] == 10

        shap_interaction_values = xpl.explainer.get_interaction_values()
        assert shap_interaction_values.shape[0] == df.shape[0]

    def test_get_interaction_values_rejects_empty_selection(self):
        xpl = SmartExplainer(self.model)

        with self.assertRaisesRegex(ValueError, "Parameter selection must not be empty"):
            xpl.explainer.get_interaction_values(selection=[])

    @patch("shapash.explainer.smart_explainer.SmartApp")
    @patch("shapash.explainer.smart_explainer.CustomThread")
    @patch("shapash.explainer.smart_explainer.make_server")
    def test_run_app_1(self, mock_make_server, mock_custom_thread, mock_smartapp):
        """
        Test that when y_pred is not given, y_pred is automatically computed.
        """
        X = pd.DataFrame([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
        contributions = pd.DataFrame([[0.1, -0.2, 0.3], [0.1, -0.2, 0.3], [0.1, -0.2, 0.3]])
        y_true = pd.DataFrame(data=np.array([1, 2, 3]), columns=["pred"])
        model = DecisionTreeRegressor().fit(X, y_true)
        xpl = SmartExplainer(model)
        xpl.compile(contributions=contributions, x=X)
        xpl.run_app()

        assert xpl.explainer.y_pred is not None

    @patch("shapash.explainer.smart_explainer.SmartApp")
    @patch("shapash.explainer.smart_explainer.CustomThread")
    @patch("shapash.explainer.smart_explainer.make_server")
    def test_run_app_2(self, mock_make_server, mock_custom_thread, mock_smartapp):
        """
        Test that when y_target is given
        """
        X = pd.DataFrame([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
        contributions = pd.DataFrame([[0.1, -0.2, 0.3], [0.1, -0.2, 0.3], [0.1, -0.2, 0.3]])
        y_true = pd.DataFrame(data=np.array([1, 2, 3]), columns=["pred"])
        model = DecisionTreeRegressor().fit(X, y_true)
        xpl = SmartExplainer(model)
        xpl.compile(contributions=contributions, x=X, y_target=y_true)
        xpl.run_app()
        assert xpl.explainer.y_target is not None

    @patch("shapash.explainer.smart_explainer.SmartApp")
    @patch("shapash.explainer.smart_explainer.CustomThread")
    @patch("shapash.explainer.smart_explainer.make_server")
    @patch("shapash.explainer.smart_explainer.get_host_name", return_value="myhost")
    def test_run_app_browser_urls(self, mock_get_host_name, mock_make_server, mock_custom_thread, mock_smartapp):
        xpl = SmartExplainer(self.model)
        xpl.explainer._case = "regression"
        mock_make_server.return_value.server_port = 8050
        cases = [
            (None, "127.0.0.1", "127.0.0.1"),
            ("127.0.0.1", "127.0.0.1", "127.0.0.1"),
            ("127.0.0.2", "127.0.0.2", "127.0.0.2"),
            ("localhost", "localhost", "localhost"),
            ("0.0.0.0", "0.0.0.0", "127.0.0.1"),
            ("192.0.2.10", "192.0.2.10", "192.0.2.10"),
            ("myhost", "myhost", "myhost"),
            ("::1", "::1", "[::1]"),
            ("0:0:0:0:0:0:0:1", "0:0:0:0:0:0:0:1", "[0:0:0:0:0:0:0:1]"),
            ("::", "::", "[::1]"),
            ("0:0:0:0:0:0:0:0", "0:0:0:0:0:0:0:0", "[::1]"),
            ("2001:db8::10", "2001:db8::10", "[2001:db8::10]"),
        ]
        for host, bind_host, browser_host in cases:
            with self.subTest(host=host), self.assertLogs(level="INFO") as logs:
                mock_get_host_name.reset_mock()
                app = xpl.run_app(host=host)
                mock_make_server.assert_called_with(bind_host, 8050, mock_smartapp.return_value.server)
                output = "\n".join(logs.output)
                self.assertIn(f"http://{browser_host}:8050/", output)
                self.assertNotIn("http://0.0.0.0:", output)
                self.assertNotIn("http://::", output)
                if host in ("0.0.0.0", "::", "0:0:0:0:0:0:0:0"):
                    mock_get_host_name.assert_called_once_with()
                    self.assertIn("From another machine, try http://myhost:8050/", output)
                    self.assertIn("firewall", output)
                    self.assertNotIn("proxy URL", output)
                elif host in (None, "127.0.0.1", "127.0.0.2", "localhost", "::1", "0:0:0:0:0:0:0:1"):
                    mock_get_host_name.assert_not_called()
                    self.assertIn("Only reachable from this machine", output)
                    self.assertIn("restart with host='0.0.0.0'", output)
                    self.assertNotIn("firewall", output)
                else:
                    mock_get_host_name.assert_not_called()
                    self.assertNotIn("restart", output)
                    self.assertNotIn("firewall", output)
                self.assertIn("Use the method .kill()", output)
                self.assertIs(app, mock_custom_thread.return_value)
                app.kill()
                self.assertTrue(app.killed)
        self.assertEqual(mock_custom_thread.return_value.start.call_count, len(cases))
        self.assertEqual(mock_make_server.return_value.shutdown.call_count, len(cases))
        self.assertEqual(mock_make_server.return_value.server_close.call_count, len(cases))

    @patch("shapash.explainer.smart_explainer.SmartApp")
    @patch("shapash.explainer.smart_explainer.CustomThread")
    @patch("shapash.explainer.smart_explainer.make_server")
    @patch("shapash.explainer.smart_explainer.get_host_name", return_value="myhost")
    def test_run_app_browser_url_uses_bound_port(
        self, mock_get_host_name, mock_make_server, mock_custom_thread, mock_smartapp
    ):
        xpl = SmartExplainer(self.model)
        xpl.explainer._case = "regression"
        for requested_port, bound_port in [(8060, 8060), (0, 49152)]:
            mock_make_server.return_value.server_port = bound_port
            for host in (None, "0.0.0.0", "::"):
                with self.subTest(port=requested_port, host=host), self.assertLogs(level="INFO") as logs:
                    xpl.run_app(port=requested_port, host=host)
                    mock_make_server.assert_called_with(
                        host or "127.0.0.1", requested_port, mock_smartapp.return_value.server
                    )
                    browser_host = "[::1]" if host == "::" else "127.0.0.1"
                    output = "\n".join(logs.output)
                    self.assertIn(f"http://{browser_host}:{bound_port}/", output)
                    if host in ("0.0.0.0", "::"):
                        self.assertIn(f"http://myhost:{bound_port}/", output)
                    else:
                        self.assertNotIn("myhost", output)

    @patch("shapash.explainer.smart_explainer.generate_smart_report")
    def test_generate_report(self, mock_generate_report):
        """
        Test generate report method
        """
        df = pd.DataFrame(range(0, 21), columns=["id"])
        df["y"] = df["id"].apply(lambda x: 1 if x < 10 else 0)
        df["x1"] = np.random.randint(1, 123, df.shape[0])
        df["x2"] = np.random.randint(1, 3, df.shape[0])
        df = df.set_index("id")
        clf = cb.CatBoostClassifier(n_estimators=1).fit(df[["x1", "x2"]], df["y"])
        xpl = SmartExplainer(clf)
        xpl.compile(x=df[["x1", "x2"]])
        xpl.generate_report(output_file="test")
        runtime_arg = mock_generate_report.call_args.kwargs["runtime"]
        assert runtime_arg.explainer is xpl.explainer
        mock_generate_report.assert_called_once_with(
            runtime=runtime_arg,
            config_file=unittest.mock.ANY,
            output_file="test",
        )

    @patch("shapash.explainer.smart_explainer.generate_smart_report")
    def test_generate_report_with_user_block_instance(self, mock_generate_report):
        """Custom block runtime provided by user must be passed through unchanged."""
        df = pd.DataFrame(range(0, 21), columns=["id"])
        df["y"] = df["id"].apply(lambda x: 1 if x < 10 else 0)
        df["x1"] = np.random.randint(1, 123, df.shape[0])
        df["x2"] = np.random.randint(1, 3, df.shape[0])
        df = df.set_index("id")
        clf = cb.CatBoostClassifier(n_estimators=1).fit(df[["x1", "x2"]], df["y"])
        xpl = SmartExplainer(clf)
        xpl.compile(x=df[["x1", "x2"]])

        class _UserRuntime(ReportBlockMixin):
            def __init__(self):
                super().__init__()
                self.user_initialized = True

            def render_block(self, block_cfg):
                return None

        block_instance = _UserRuntime()
        xpl.generate_report(output_file="test", block_instance=block_instance)

        runtime_arg = mock_generate_report.call_args.kwargs["runtime"]
        assert runtime_arg is block_instance
        assert runtime_arg.user_initialized is True

    @staticmethod
    def _make_stability_explainer():
        index = [f"row-{i}" for i in range(12)]
        x = pd.DataFrame(
            {
                "A": [1.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 1.0, 1.1, 12.0, 13.0],
                "B": [1.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 1.0, 1.0, 12.0, 13.0],
            },
            index=index,
        )
        contributions = pd.DataFrame(5.0, index=index, columns=x.columns)
        contributions.loc["row-0"] = [9.0, 1.0]
        contributions.loc["row-3"] = [2.0, 8.0]
        contributions.loc["row-8"] = [1.0, 9.0]
        model = DecisionTreeRegressor(random_state=0).fit(x, np.full(len(x), 10.0))
        xpl = SmartExplainer(model)
        xpl.compile(x=x, contributions=contributions)
        return xpl, contributions

    def test_compute_features_stability_multiple_rows_uses_selected_amplitudes(self):
        xpl, contributions = self._make_stability_explainer()
        selection = ["row-8", "row-3"]

        with patch("shapash.utils.explanation_metrics._get_radius", return_value=np.inf):
            xpl.explainer.compute_features_stability(selection)

        expected_amplitude = contributions.loc[selection].abs().to_numpy()
        expected_amplitude = expected_amplitude / expected_amplitude.sum(axis=1, keepdims=True)
        assert np.allclose(xpl.explainer.features_stability["amplitude"], expected_amplitude)
        assert xpl.explainer.features_stability["variability"].shape == expected_amplitude.shape

    def test_compute_features_stability_single_row_uses_selected_amplitude(self):
        xpl, contributions = self._make_stability_explainer()
        selection = ["row-8"]

        with patch("shapash.utils.explanation_metrics._get_radius", return_value=np.inf):
            xpl.explainer.compute_features_stability(selection)

        expected_amplitude = contributions.loc[selection[0]].abs().to_numpy()
        expected_amplitude = expected_amplitude / expected_amplitude.sum()
        actual_amplitude = np.abs(xpl.explainer.local_neighbors["norm_shap"][0])
        assert np.allclose(actual_amplitude, expected_amplitude)

    def test_compute_features_compacity(self):
        df = pd.DataFrame(np.random.randint(0, 100, size=(15, 4)), columns=list("ABCD"))
        selection = [1, 3]
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
        model = DecisionTreeRegressor().fit(X, y)

        distance = 0.1
        nb_features = 2

        xpl = SmartExplainer(model)
        xpl.compile(x=X)

        xpl.explainer.compute_features_compacity(selection, distance, nb_features)
        expected = len(selection)

        assert len(xpl.explainer.features_compacity["features_needed"]) == expected
        assert len(xpl.explainer.features_compacity["distance_reached"]) == expected
