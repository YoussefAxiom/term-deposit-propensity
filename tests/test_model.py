"""A fast end-to-end smoke test: the pipeline trains, scores and beats chance."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import features as F
from src.data import POSITIVE, load_raw
from src.train import build_models


@pytest.fixture(scope="module")
def slice_():
    df = load_raw()
    train = df.iloc[:6000]
    test = df.iloc[6000:8000]
    return train, test


@pytest.mark.parametrize(
    "key,min_auc",
    [
        ("logreg", 0.55),
        ("histgb", 0.50),
        # this slice is the first 8,000 contacts of the 2008 crisis period and
        # carries little signal; the test only proves the pipeline learns something
        ("histgb_nomacro", 0.50),
    ],
)
def test_models_train_and_beat_chance(slice_, key, min_auc):
    train, test = slice_
    spec = next(s for s in build_models() if s["key"] == key)
    cols = spec["columns"]
    pipe = F.make_pipeline(spec["estimator"], spec["kind"], cols)
    pipe.fit(F.model_matrix(train, cols), (train["y"] == POSITIVE).astype(int))
    scores = pipe.predict_proba(F.model_matrix(test, cols))[:, 1]
    y = (test["y"] == POSITIVE).astype(int)
    assert scores.min() >= 0 and scores.max() <= 1
    assert roc_auc_score(y, scores) > min_auc


def test_model_set_covers_the_required_roles():
    keys = {s["key"] for s in build_models()}
    assert {"dummy", "logreg", "histgb", "histgb_nomacro", "histgb_duration"} <= keys
    specs = {s["key"]: s for s in build_models()}
    assert "duration" not in specs["histgb"]["columns"]
    assert "duration" in specs["histgb_duration"]["columns"]
    assert specs["histgb_duration"]["group"] == "leakage"
