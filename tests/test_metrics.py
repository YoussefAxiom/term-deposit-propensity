"""Metric definitions behave the way the report says they do."""
from __future__ import annotations

import numpy as np

import pytest

from src.metrics import (
    best_f1_threshold,
    bootstrap_ci,
    calibration_table,
    headline,
    threshold_metrics,
    top_k_metrics,
)


def test_top_k_metrics_on_a_hand_built_case():
    # 10 rows, 3 positives; the model puts two positives on top and one at the bottom.
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    m = top_k_metrics(y, scores, fraction=0.2)  # k = 2
    assert m["k"] == 2
    assert m["precision_at_k"] == 1.0
    assert m["recall_at_k"] == 2 / 3
    assert m["lift_at_k"] == 1.0 / 0.3


def test_threshold_metrics_counts_flags():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.7, 0.4, 0.2])
    m = threshold_metrics(y, scores, 0.5)
    # flags rows 0 and 1: one true positive, one false positive
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["flagged_rate"] == 0.5


def test_best_f1_threshold_is_chosen_from_the_scores():
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.6, 0.4, 0.1])
    t = best_f1_threshold(y, scores)
    assert 0.4 < t <= 0.6


def test_headline_metrics_are_perfect_for_perfect_ranking():
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    m = headline(y, scores)
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0


def test_bootstrap_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    scores = np.clip(0.5 * y + rng.normal(0.25, 0.15, 500), 0, 1)
    lo, hi = bootstrap_ci(y, scores, "roc_auc", n_boot=200)
    assert lo < headline(y, scores)["roc_auc"] < hi


def test_calibration_table_is_complete_and_counts_add_up():
    y = np.array([1, 0, 1, 0, 1])
    scores = np.array([0.05, 0.15, 0.55, 0.85, 0.95])
    rows = calibration_table(y, scores, n_bins=10)
    assert len(rows) == 10
    assert sum(r["n"] for r in rows) == len(y)


def test_tied_scores_are_split_fractionally_not_by_row_order():
    """A constant-score model must score exactly the base rate, whatever the order."""
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.full(10, 0.3)
    m = top_k_metrics(y, scores, fraction=0.2)
    assert m["precision_at_k"] == pytest.approx(0.1)  # == base rate, not 0.5
    # and the same result for the reversed order
    assert top_k_metrics(y[::-1], scores, fraction=0.2)["precision_at_k"] == pytest.approx(0.1)


def test_bootstrap_rejects_an_unknown_metric():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.2, 0.7, 0.1])
    with pytest.raises(ValueError):
        bootstrap_ci(y, scores, "auc_typo", n_boot=10)


def test_top_k_rejects_bad_input():
    y = np.array([1, 0])
    scores = np.array([0.9, 0.2])
    with pytest.raises(ValueError):
        top_k_metrics(y, scores, fraction=0.0)
    with pytest.raises(ValueError):
        top_k_metrics(y, scores, fraction=1.5)
    with pytest.raises(ValueError):
        top_k_metrics(np.array([1]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        top_k_metrics(y, np.array([0.9, np.nan]))
    with pytest.raises(ValueError):
        top_k_metrics(np.array([1, 2]), scores)


def test_threshold_uses_actual_scores_not_a_rounded_grid():
    y = np.array([1, 0, 1, 0, 1, 0])
    scores = np.array([0.10001, 0.10002, 0.50003, 0.50004, 0.90005, 0.90006])
    t = best_f1_threshold(y, scores)
    assert t in set(scores.tolist())  # a real observed score, not 0.5000
