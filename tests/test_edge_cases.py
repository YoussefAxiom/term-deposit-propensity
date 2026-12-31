"""Edge cases the happy path never touches."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import build_report
from src.data import POSITIVE, chronological_split, load_raw, to_xy, walk_forward_folds
from src.features import model_matrix, engineered_features
from src.metrics import (
    best_f1_threshold,
    bootstrap_ci,
    calibration_table,
    headline,
    threshold_metrics,
    top_k_metrics,
)


@pytest.fixture(scope="module")
def df():
    return load_raw()


# --- data ---------------------------------------------------------------

def test_split_rejects_impossible_fractions(df):
    with pytest.raises(ValueError):
        chronological_split(df, test_fraction=0.0)
    with pytest.raises(ValueError):
        chronological_split(df, test_fraction=1.0)


def test_walk_forward_rejects_more_folds_than_data(df):
    with pytest.raises(ValueError):
        walk_forward_folds(df.head(100), n_folds=10, test_share=0.2)


def test_to_xy_on_a_single_class_block(df):
    single = df[df["y"] == POSITIVE].head(5)
    X, y = to_xy(single)
    assert y.tolist() == [1, 1, 1, 1, 1]
    assert "y" not in X.columns


def test_model_matrix_fails_loudly_on_a_missing_column(df):
    with pytest.raises(KeyError):
        model_matrix(df.head(10), engineered_features() + ["not_a_column"])


def test_loading_a_file_without_the_target_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a;b\n1;2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_raw(bad)


# --- metrics ------------------------------------------------------------

def test_top_k_with_no_positives_gives_zero_precision_and_no_lift():
    y = np.zeros(10, dtype=int)
    scores = np.linspace(0.1, 0.9, 10)
    m = top_k_metrics(y, scores, fraction=0.2)
    assert m["precision_at_k"] == 0.0
    assert m["recall_at_k"] == 0.0
    assert np.isnan(m["lift_at_k"])


def test_threshold_above_every_score_flags_nothing():
    y = np.array([1, 0, 1])
    scores = np.array([0.2, 0.3, 0.4])
    m = threshold_metrics(y, scores, 0.99)
    assert m["flagged_rate"] == 0.0
    assert m["precision"] == 0.0 and m["recall"] == 0.0


def test_threshold_exactly_on_a_score_is_inclusive():
    y = np.array([1, 0])
    scores = np.array([0.5, 0.4])
    assert threshold_metrics(y, scores, 0.5)["recall"] == 1.0


def test_best_f1_threshold_survives_constant_scores():
    y = np.array([1, 0, 0, 0])
    scores = np.full(4, 0.3)
    t = best_f1_threshold(y, scores)
    assert 0.0 <= t <= 1.0


def test_bootstrap_returns_nan_for_a_single_class_holdout():
    y = np.zeros(50, dtype=int)
    scores = np.linspace(0, 1, 50)
    lo, hi = bootstrap_ci(y, scores, "roc_auc", n_boot=20)
    assert np.isnan(lo) and np.isnan(hi)


def test_calibration_keeps_empty_bins_visible():
    y = np.array([1, 0])
    scores = np.array([0.95, 0.99])
    rows = calibration_table(y, scores, n_bins=10)
    assert sum(1 for r in rows if r["n"] == 0) == 9
    assert sum(r["n"] for r in rows) == 2


def test_headline_on_a_single_row_does_not_explode():
    with pytest.raises(ValueError):
        # a single class cannot be scored; the failure must be explicit, not silent
        headline(np.array([0]), np.array([0.2]))


# --- report -------------------------------------------------------------

def test_page_leaves_no_unresolved_placeholders():
    page = build_report.page(build_report.load())
    assert "{num(" not in page and "{best[" not in page and "{d[" not in page


def test_readme_lists_every_model_by_name():
    results = build_report.load()
    readme = build_report.readme(results)
    for m in results["models"]:
        assert m["name"] in readme


def test_report_fails_when_a_model_is_missing():
    results = build_report.load()
    broken = {**results, "models": [m for m in results["models"] if m["key"] != "histgb"]}
    with pytest.raises(KeyError):
        build_report.readme(broken)
