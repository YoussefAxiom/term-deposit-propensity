"""Feature groups and preprocessing.

`duration` (length of the last phone call) is deliberately excluded from the
model features: it is only known after the call, so a model that uses it is
solving a different, easier problem. One model is trained with it anyway, as a
documented upper bound a real campaign could never reach.

The five macro columns (`MACRO`) describe the national economy on the contact
date. They are the only features that move monotonically with time, which
matters when the test block sits in a different economic regime.

Prediction-time contract
------------------------
The decision point modelled here is "whom should the call centre contact in the
next batch". Everything in `FEATURES` is known before the call is placed:
client attributes, the previous campaign outcome, the number of contacts made so
far in this campaign (`campaign` counts the current contact, so it is read as
"contact number n of this campaign"), the channel and calendar slot of the
scheduled contact, and the macro series published before the contact.
`duration`, `y` and anything derived from the call outcome are not available at
that moment and are excluded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUMERIC = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
CATEGORICAL = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
LEAKY = ["duration"]

FEATURES = NUMERIC + CATEGORICAL
LEAKY_FEATURES = FEATURES + LEAKY


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """One transparent derived flag: pdays == 999 means 'never contacted before'."""
    out = df.copy()
    out["was_contacted_before"] = (out["pdays"] != 999).astype(int)
    return out


def engineered_features() -> list[str]:
    return FEATURES + ["was_contacted_before"]


def without_macro(columns: list[str]) -> list[str]:
    return [c for c in columns if c not in MACRO]


def _split_columns(columns: list[str]) -> tuple[list[str], list[str]]:
    numeric = [c for c in columns if c in NUMERIC or c in LEAKY or c == "was_contacted_before"]
    categorical = [c for c in columns if c in CATEGORICAL]
    unknown = set(columns) - set(numeric) - set(categorical)
    if unknown:
        raise ValueError(f"unclassified feature columns: {sorted(unknown)}")
    return numeric, categorical


def linear_preprocessor(columns: list[str]) -> ColumnTransformer:
    numeric, categorical = _split_columns(columns)
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
    )


def tree_preprocessor(columns: list[str]) -> ColumnTransformer:
    """Trees split raw numerics; categories are ordinal-encoded.

    `unknown_value=-1` keeps the pipeline usable when scoring data contains a
    category the training block never saw, which is normal for a later period.
    """
    numeric, categorical = _split_columns(columns)
    return ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def categorical_mask(columns: list[str]) -> np.ndarray:
    """Boolean mask over the transformed columns, marking the categorical ones.

    Numeric columns come first in both preprocessors, so the mask is
    [False] * len(numeric) + [True] * len(categorical).
    """
    numeric, categorical = _split_columns(columns)
    return np.array([False] * len(numeric) + [True] * len(categorical))


def make_pipeline(estimator, kind: str, columns: list[str]) -> Pipeline:
    if kind == "linear":
        pre = linear_preprocessor(columns)
    elif kind == "tree":
        pre = tree_preprocessor(columns)
        if hasattr(estimator, "categorical_features"):
            # Without this the tree would treat the ordinal codes as a numeric
            # ordering, which is arbitrary and handicaps the tree models.
            estimator = clone(estimator)
            estimator.set_params(categorical_features=categorical_mask(columns))
    else:
        raise ValueError(f"unknown pipeline kind: {kind}")
    return Pipeline([("prep", pre), ("model", estimator)])


def model_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Apply derived features, then keep exactly the columns the model declares."""
    return add_derived(df)[columns]
