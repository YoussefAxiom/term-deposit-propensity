"""Feature rules: the leakage exclusion and the preprocessors actually apply."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import features as F
from src.data import POSITIVE, load_raw


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_raw()


def test_duration_is_not_a_model_feature():
    assert "duration" not in F.engineered_features()
    assert "duration" in F.LEAKY_FEATURES
    assert F.without_macro(F.engineered_features()) == [
        c for c in F.engineered_features() if c not in F.MACRO
    ]


def test_model_matrix_keeps_exactly_the_declared_columns(df):
    cols = F.without_macro(F.engineered_features())
    X = F.model_matrix(df.head(50), cols)
    assert list(X.columns) == cols
    assert "duration" not in X.columns
    assert "emp.var.rate" not in X.columns
    assert "was_contacted_before" in X.columns


def test_derived_flag_marks_previous_contacts(df):
    X = F.model_matrix(df.head(500), F.engineered_features())
    raw = df.head(500)
    expected = (raw["pdays"] != 999).astype(int)
    assert (X["was_contacted_before"] == expected).all()


def test_duration_changes_the_pipeline_output(df):
    """Guards the bug where a preprocessor silently dropped an extra column."""
    X_plain = F.model_matrix(df.head(200), F.engineered_features())
    X_leaky = F.model_matrix(df.head(200), F.LEAKY_FEATURES + ["was_contacted_before"])
    assert X_leaky.shape[1] == X_plain.shape[1] + 1
    for kind in ("linear", "tree"):
        prep_plain = (
            F.linear_preprocessor(list(X_plain.columns))
            if kind == "linear"
            else F.tree_preprocessor(list(X_plain.columns))
        )
        prep_leaky = (
            F.linear_preprocessor(list(X_leaky.columns))
            if kind == "linear"
            else F.tree_preprocessor(list(X_leaky.columns))
        )
        assert prep_leaky.fit_transform(X_leaky).shape[1] > prep_plain.fit_transform(X_plain).shape[1]


def test_unseen_categories_do_not_crash(df):
    train = df.iloc[:2000]
    future = df.iloc[2000:2100].copy()
    future.loc[future.index[0], "job"] = "astronaut"  # never seen in training
    cols = F.engineered_features()
    pipe = F.make_pipeline(LogisticRegression(max_iter=200), "linear", cols)
    pipe.fit(F.model_matrix(train, cols), (train["y"] == POSITIVE).astype(int))
    scores = pipe.predict_proba(F.model_matrix(future, cols))[:, 1]
    assert scores.shape[0] == len(future)
    assert np.isfinite(scores).all()
