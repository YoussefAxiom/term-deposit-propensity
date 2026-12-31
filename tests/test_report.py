"""results.json is self-consistent, and the README and page match it exactly."""
from __future__ import annotations

import json

import pytest

from src import build_report
from src.data import load_raw

REQUIRED_MODEL_KEYS = {
    "key",
    "name",
    "roc_auc",
    "pr_auc",
    "brier",
    "pr_auc_ci",
    "roc_auc_ci",
    "top_capacity",
    "threshold",
    "precision",
    "recall",
    "f1",
}


@pytest.fixture(scope="module")
def results() -> dict:
    return build_report.load()


def test_results_describe_the_committed_data(results):
    df = load_raw()
    assert results["dataset"]["rows"] == len(df)
    assert results["dataset"]["sha256"] == __import__("src.data", fromlist=["sha256"]).sha256()
    assert results["split"]["train_rows"] + results["split"]["validation_rows"] + results["split"]["test_rows"] == len(df)


def test_every_model_row_is_complete(results):
    assert len(results["models"]) >= 5
    for m in results["models"]:
        missing = REQUIRED_MODEL_KEYS - set(m)
        assert not missing, f"{m.get('key')} is missing {missing}"
        assert 0.0 <= m["roc_auc"] <= 1.0
        assert 0.0 <= m["pr_auc"] <= 1.0
        lo, hi = m["pr_auc_ci"]
        assert lo <= hi
        assert m["top_capacity"]["k"] > 0
        assert m["top_capacity"]["precision_at_k"] >= 0


def test_best_model_exists_and_is_not_the_leaky_one(results):
    keys = {m["key"]: m for m in results["models"]}
    assert results["best_model"] in keys
    assert keys[results["best_model"]]["group"] != "leakage"


def test_walk_forward_covers_every_model(results):
    wf = results["walk_forward"]
    assert wf["n_folds"] == len(wf["folds"])
    for key, summary in wf["summary"].items():
        assert len(summary["roc_auc"]["values"]) == wf["n_folds"]
        assert 0.0 <= summary["roc_auc"]["mean"] <= 1.0


def test_readme_matches_results(results):
    committed = build_report.README.read_text(encoding="utf-8")
    assert committed == build_report.readme(results), (
        "README.md is out of date: run `python -m src.build_report` and commit the result"
    )


def test_page_matches_results(results):
    committed = build_report.PAGE.read_text(encoding="utf-8")
    assert committed == build_report.page(results), (
        "docs/index.html is out of date: run `python -m src.build_report` and commit the result"
    )


def test_page_contains_no_render_artifacts(results):
    """Guards the bug where a list of table rows was interpolated as a Python repr."""
    page = build_report.page(results)
    assert "['" not in page
    assert "\\'n\\'" not in page
    assert "<td class=\"n\">" in page  # rows are real markup


def test_no_number_is_hard_coded_twice(results):
    """The two documents must quote the same figures for every model."""
    readme = build_report.readme(results)
    page = build_report.page(results)
    for m in results["models"]:
        assert f"{m['roc_auc']:.4f}" in readme
        assert f"{m['roc_auc']:.4f}" in page
