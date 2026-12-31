"""End-to-end on a synthetic chronological frame.

CI checks that the committed README matches the committed results. This test
checks the other half: that the training code, on data it has never seen,
produces a complete and sane result object.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import features as F
from src.data import POSITIVE, chronological_split
from src.train import build_models, evaluate_fold, evaluate_holdout


def synthetic(n: int = 900, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    signal = np.sin(t / 60.0) + rng.normal(0, 0.8, n)
    y = (signal > 0.4).astype(int)
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 75, n),
            "campaign": rng.integers(1, 8, n),
            "pdays": rng.choice([999, 3, 6, 12], n),
            "previous": rng.integers(0, 3, n),
            "emp.var.rate": np.round(np.linspace(1.4, -1.8, n), 1),
            "cons.price.idx": np.round(93 + rng.normal(0, 0.3, n), 3),
            "cons.conf.idx": np.round(-40 + rng.normal(0, 1.5, n), 1),
            "euribor3m": np.round(np.linspace(4.9, 0.7, n), 3),
            "nr.employed": np.round(np.linspace(5228, 4991, n), 1),
            "job": rng.choice(["admin.", "technician", "services", "retired"], n),
            "marital": rng.choice(["married", "single"], n),
            "education": rng.choice(["basic.9y", "university.degree"], n),
            "default": rng.choice(["no", "unknown"], n),
            "housing": rng.choice(["yes", "no"], n),
            "loan": rng.choice(["yes", "no"], n),
            "contact": rng.choice(["cellular", "telephone"], n),
            "month": rng.choice(["may", "jun", "oct"], n),
            "day_of_week": rng.choice(["mon", "tue", "fri"], n),
            "poutcome": rng.choice(["nonexistent", "success", "failure"], n),
            "duration": rng.integers(20, 600, n),
            "y": np.where(y == 1, "yes", "no"),
        }
    )
    return df


@pytest.fixture(scope="module")
def parts():
    df = synthetic()
    return chronological_split(df, test_fraction=0.2, validation_fraction=0.1)


def test_holdout_evaluation_is_complete_on_synthetic_data(parts):
    train, val, test = parts
    spec = next(s for s in build_models() if s["key"] == "logreg")
    out = evaluate_holdout(spec, train, val, test)
    row = out["row"]
    for field in ("roc_auc", "pr_auc", "brier", "pr_auc_ci", "roc_auc_ci", "top_capacity", "threshold"):
        assert field in row
    assert 0.0 <= row["roc_auc"] <= 1.0
    assert out["scores"].shape[0] == len(test)
    assert np.isfinite(out["scores"]).all()


def test_fold_evaluation_works_on_a_synthetic_slice(parts):
    train, _, _ = parts
    spec = next(s for s in build_models() if s["key"] == "histgb")
    metrics = evaluate_fold(spec, train.iloc[:600], train.iloc[600:])
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["top_capacity"]["k"] > 0


def test_synthetic_frame_still_carries_both_classes(parts):
    _, _, test = parts
    assert (test["y"] == POSITIVE).any() and (test["y"] != POSITIVE).any()
