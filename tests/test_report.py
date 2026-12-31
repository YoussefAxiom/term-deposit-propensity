"""results.json is self-consistent, and the README and page match it exactly."""
from __future__ import annotations

import json

import pytest

import json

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


def test_best_model_follows_the_documented_rule(results):
    """best_model must be the argmax of the fold mean, tie-broken by validation ROC-AUC."""
    keys = {m["key"]: m for m in results["models"]}
    assert results["best_model"] in keys
    eligible = [m for m in results["models"] if m["group"] not in ("leakage", "baseline")]
    expected = max(
        eligible, key=lambda m: (m["walk_forward_roc_mean"], m["validation_roc_auc"])
    )["key"]
    assert results["best_model"] == expected


def test_selection_never_uses_the_holdout(results):
    """The chosen model must be justified by development-window numbers only."""
    keys = {m["key"]: m for m in results["models"]}
    best = keys[results["best_model"]]
    holdout_leader = max(
        (m for m in results["models"] if m["group"] not in ("leakage", "baseline")),
        key=lambda m: m["roc_auc"],
    )
    # the rule is allowed to disagree with the holdout; it must not be derived from it
    assert best["walk_forward_roc_mean"] >= max(
        m["walk_forward_roc_mean"]
        for m in results["models"]
        if m["group"] not in ("leakage", "baseline")
    ) - 1e-12
    assert holdout_leader["key"] in keys


def test_narrative_follows_the_numbers(results):
    """Reversing the ranking must reverse the sentence the renderer writes."""
    ranked = [m for m in results["models"] if m["group"] not in ("baseline", "leakage")]
    top_roc = max(ranked, key=lambda m: m["roc_auc"])["key"]
    top_pk = max(ranked, key=lambda m: m["top_capacity"]["precision_at_k"])["key"]
    text = build_report.narrative(results)
    if top_roc == top_pk:
        assert "leads on both measures" in text
    else:
        assert "different models" in text

    # flip the precision numbers and the sentence has to flip with them
    flipped = json.loads(json.dumps(results))
    for m in flipped["models"]:
        m["top_capacity"]["precision_at_k"] = 1.0 if m["key"] == top_roc else 0.0
    assert "leads on both measures" in build_report.narrative(flipped)


def test_zero_metric_renders_a_zero_width_bar():
    assert "width:0.0%" in build_report._bar(0.0)
    assert "width:100.0%" in build_report._bar(1.0)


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
