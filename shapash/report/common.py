import builtins
import os
import shutil
from collections.abc import Callable, Hashable
from enum import Enum
from importlib import import_module
from numbers import Number
from typing import Any

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from shapash.utils.dtypes import is_text_like


class ReportTemplate(Enum):
    """Report templates list."""

    DEFAULT_REGRESSION = "default_regression_report.yml"
    DEFAULT_CLASSIFICATION = "default_classification_report.yml"
    DEFAULT_NLP = "default_nlp_report.yml"

    # Other templates could be available
    # MINI = "mini_report.yml"
    # FULL = "full_report.yml"
    # ...

    def __str__(self) -> str:
        return str(self.value)


def export_report_yml(template_id: ReportTemplate | str, output_path: str = ".") -> None:
    """
    Export a report template YAML file to the given output path.

    Parameters
    ----------
    template_id : ReportTemplate or str
        Identifier of the report template to export.
    output_path : str, default="."
        Destination directory or file path where the template is copied.

    Returns
    -------
    None
    """
    template_file_path = os.path.join(os.path.dirname(__file__), "assets", str(template_id))
    shutil.copy(template_file_path, output_path)


class VarType(Enum):
    """Helper class to indicate the type of a variable."""

    TYPE_CAT = "Categorical"
    TYPE_NUM = "Numeric"
    TYPE_UNSUPPORTED = "Unsupported"

    def __str__(self) -> str:
        return str(self.value)


def series_dtype(s: pd.Series, cat_num_threshold: int = 15) -> VarType:
    """
    Computes the type of a pandas series.

    Parameters
    ----------
    s : pd.Series
        The series for which we wish to determine the type.
    cat_num_threshold : int, default=15
        Threshold on the number of unique values to decide if a numeric
        series is treated as categorical or as continuous numeric.

    Returns
    -------
    VarType
        Categorical, numeric, or unsupported, according to the series dtype and cardinality.
    """
    if is_bool_dtype(s):
        return VarType.TYPE_CAT
    elif is_text_like(s, strict_object=True):
        return VarType.TYPE_CAT
    elif is_numeric_dtype(s):
        if numeric_is_continuous(s, threshold=cat_num_threshold):
            return VarType.TYPE_NUM
        else:
            return VarType.TYPE_CAT
    else:
        return VarType.TYPE_UNSUPPORTED


def numeric_is_continuous(s: pd.Series, threshold: int = 15) -> bool:
    """
    Function that returns True if a numeric pandas series is continuous and False if it is categorical.

    Parameters
    ----------
    s : pd.Series
        The input numeric series.
    threshold : int, default=15
        Minimum number of unique values required to consider the series continuous.

    Returns
    -------
    bool
        True if the series is continuous, False otherwise.
    """
    n_unique = s.nunique()
    return n_unique > threshold


def compute_col_types(df_all: pd.DataFrame | None) -> dict[Hashable, VarType]:
    """
    Computes the type of each column and stores the result in a dict.

    Parameters
    ----------
    df_all : pd.DataFrame or None
        DataFrame whose columns are classified, or None.

    Returns
    -------
    col_types : dict[Hashable, VarType]
        Mapping from each column label to its inferred variable type.
    """
    if df_all is None:
        return {}
    return {col: series_dtype(df_all[col]) for col in df_all.columns}


def get_callable(path: str) -> type | Callable[..., Any]:
    """
    Locate an object by name or dotted path, importing as necessary.

    This function is similar to the _locate function in the Hydra library.

    Parameters
    ----------
    path : str
        Dotted path to an importable object.

    Returns
    -------
    type or Callable[..., Any]
        The class or callable resolved from the path.
    """
    if path == "":
        raise ImportError("Empty path")

    parts = [part for part in path.split(".") if part]
    module = None
    for n in reversed(range(len(parts))):
        try:
            mod = ".".join(parts[:n])
            module = import_module(mod)
        except Exception as e:
            if n == 0:
                raise ImportError(f"Error loading module '{path}'") from e
            continue
        if module:
            break
    if module:
        obj = module
    else:
        obj = builtins
    for part in parts[n:]:
        mod = mod + "." + part
        if not hasattr(obj, part):
            try:
                import_module(mod)
            except Exception as e:
                raise ImportError(f"Encountered error: `{e}` when loading module '{path}'") from e
        obj = getattr(obj, part)
    if isinstance(obj, type):
        obj_type: type = obj
        return obj_type
    elif callable(obj):
        obj_callable = obj
        return obj_callable
    else:
        # dummy case
        raise ValueError(f"Invalid type ({type(obj)}) found for {path}")


def load_saved_df(path: str) -> pd.DataFrame | None:
    """
    Loads a pandas DataFrame that was saved using pd.to_csv method.

    Parameters
    ----------
    path : str
        Path to the dataframe object

    Returns
    -------
    pd.DataFrame or None
    """
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0)

    else:
        return None


def display_value(value: int | float, thousands_separator: str = ",", decimal_separator: str = ".") -> str:
    """
    Display a value as a string with specific format.

    Parameters
    ----------
    value : int or float
        Numeric value to display.
    thousands_separator : str, default=","
        The separator used to separate thousands.
    decimal_separator : str, default="."
        The separator used to separate decimal values.

    Returns
    -------
    str
        The formatted value.

    Examples
    --------
    >>> display_value(1255000, thousands_separator=',')
    '1,255,000'

    """
    if pd.isna(value):
        return "N/A"

    value_str = f"{value:,}".replace(",", "/thousands/").replace(".", "/decimal/")
    return value_str.replace("/thousands/", thousands_separator).replace("/decimal/", decimal_separator)


def replace_dict_values(obj: dict[Any, Any], replace_fn: Callable[..., Any], *args: Any) -> dict[Any, Any]:
    """
    Recursively iterates over all values of obj and changes its values using the replace_fn.

    Parameters
    ----------
    obj : dict[Any, Any]
        Dictionary whose nested values are updated in place.
    replace_fn : Callable[..., Any]
        Function applied to numeric values, with ``args`` passed as additional arguments.
    *args : Any
        Additional positional arguments forwarded to ``replace_fn``.

    Returns
    -------
    dict[Any, Any]
        The mutated input dictionary.
    """
    for k, v in obj.items():
        if isinstance(v, dict):
            obj[k] = replace_dict_values(v, replace_fn, *args)
        elif isinstance(v, Number):
            obj[k] = replace_fn(v, *args)
    return obj
