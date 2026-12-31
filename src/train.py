"""Train the candidate models and evaluate them on later time blocks.

Run: python -m src.train    ->  writes reports/results.json

Evaluation design
-----------------
* The file is in contact order, so every split is chronological: nothing from
  the future ever reaches the training block.
* Development window = first 80% of rows. Inside it, the last 10% is a
  validation block used only to pick the decision threshold and the model.
* The final 20% is the holdout: no model ever trains on it, and it is scored
  once, by a model fitted on the development window only.
* Four expanding-window folds are built *inside the development window*, so
  they measure the same thing the holdout measures without touching it.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src import features as F
from src.data import (
    DATA_PATH,
    POSITIVE,
    TEST_FRACTION,
    VALIDATION_FRACTION,
    chronological_split,
    chronology_evidence,
    load_raw,
    sha256,
    walk_forward_folds,
)
from src.metrics import (
    best_f1_threshold,
    bootstrap_ci,
    calibration_table,
    headline,
    threshold_metrics,
    top_k_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "reports" / "results.json"
CAPACITY_FRACTION = 0.10
N_FOLDS = 4


def _hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    )


def build_models() -> list[dict]:
    all_features = F.engineered_features()
    no_macro = F.without_macro(all_features)
    return [
        {
            "key": "dummy",
            "name": "Dummy (training base rate)",
            "kind": "linear",
            "estimator": DummyClassifier(strategy="prior"),
            "columns": all_features,
            "group": "baseline",
            "notes": "Predicts the training positive rate for every row. The floor every real model must beat.",
        },
        {
            "key": "logreg",
            "name": "Logistic regression",
            "kind": "linear",
            "estimator": LogisticRegression(max_iter=2000, C=0.5, solver="lbfgs"),
            "columns": all_features,
            "group": "linear",
            "notes": "One-hot categoricals, standardised numerics, macro features included.",
        },
        {
            "key": "logreg_nomacro",
            "name": "Logistic regression, no macro features",
            "kind": "linear",
            "estimator": LogisticRegression(max_iter=2000, C=0.5, solver="lbfgs"),
            "columns": no_macro,
            "group": "linear",
            "notes": "Same model with the five macro columns removed.",
        },
        {
            "key": "histgb",
            "name": "Gradient boosting (all features)",
            "kind": "tree",
            "estimator": _hgb(),
            "columns": all_features,
            "group": "tree",
            "notes": "Categorical columns declared to the model as categorical, not as ordinal codes.",
        },
        {
            "key": "histgb_nomacro",
            "name": "Gradient boosting, no macro features",
            "kind": "tree",
            "estimator": _hgb(),
            "columns": no_macro,
            "group": "tree",
            "notes": "Drops the macro columns so the tree ranks on client and campaign behaviour only.",
        },
        {
            "key": "histgb_duration",
            "name": "Gradient boosting + call duration (leaky upper bound)",
            "kind": "tree",
            "estimator": _hgb(),
            "columns": F.LEAKY_FEATURES + ["was_contacted_before"],
            "group": "leakage",
            "notes": "`duration` is only known after the call ends. Shown to measure how much leakage inflates the score; not usable for targeting.",
        },
    ]


def _xy(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    return F.model_matrix(df, columns), (df["y"] == POSITIVE).astype(int)


def _fit(spec: dict, train: pd.DataFrame):
    cols = spec["columns"]
    X, y = _xy(train, cols)
    pipe = F.make_pipeline(spec["estimator"], spec["kind"], cols)
    pipe.fit(X, y)
    return pipe


def evaluate_holdout(spec: dict, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    """One model fitted on the training block, threshold from validation, scored on the holdout.

    The model that produces the threshold is the model that is scored: no refit
    on validation rows, so the threshold and the probabilities belong together.
    """
    cols = spec["columns"]
    pipe = _fit(spec, train)
    val_scores = pipe.predict_proba(F.model_matrix(val, cols))[:, 1]
    threshold = best_f1_threshold((val["y"] == POSITIVE).astype(int).to_numpy(), val_scores)

    test_scores = pipe.predict_proba(F.model_matrix(test, cols))[:, 1]
    y_true = (test["y"] == POSITIVE).astype(int).to_numpy()

    row = {
        "key": spec["key"],
        "name": spec["name"],
        "group": spec["group"],
        "notes": spec["notes"],
        "n_features": len(cols),
        "uses_duration": "duration" in cols,
        "validation_roc_auc": float(
            roc_auc_score((val["y"] == POSITIVE).astype(int), val_scores)
        ),
    }
    row.update(headline(y_true, test_scores))
    row["pr_auc_ci"] = list(bootstrap_ci(y_true, test_scores, "pr_auc"))
    row["roc_auc_ci"] = list(bootstrap_ci(y_true, test_scores, "roc_auc"))
    row["top_capacity"] = top_k_metrics(y_true, test_scores, CAPACITY_FRACTION)
    row.update(threshold_metrics(y_true, test_scores, threshold))
    return {"row": row, "scores": test_scores, "y_true": y_true}


def evaluate_fold(spec: dict, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    pipe = _fit(spec, train)
    scores = pipe.predict_proba(F.model_matrix(test, spec["columns"]))[:, 1]
    y_true = (test["y"] == POSITIVE).astype(int).to_numpy()
    out = headline(y_true, scores)
    out["top_capacity"] = top_k_metrics(y_true, scores, CAPACITY_FRACTION)
    return out


def _mean_std(values: list[float]) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "values": [float(v) for v in values]}


def main() -> None:
    t0 = time.time()
    df = load_raw()
    train, val, test = chronological_split(df)
    development = pd.concat([train, val])
    specs = build_models()

    holdouts = [evaluate_holdout(spec, train, val, test) for spec in specs]
    rows = [h["row"] for h in holdouts]
    scores = {h["row"]["key"]: h["scores"] for h in holdouts}
    y_test = holdouts[0]["y_true"]

    folds = []
    for i, (fold_train, fold_test) in enumerate(
        walk_forward_folds(development, n_folds=N_FOLDS), start=1
    ):
        per_model = {}
        for spec in specs:
            if spec["group"] == "leakage":
                continue
            per_model[spec["key"]] = evaluate_fold(spec, fold_train, fold_test)
        fold_winner = max(
            (k for k in per_model if k != "dummy"), key=lambda k: per_model[k]["roc_auc"]
        )
        folds.append(
            {
                "fold": i,
                "train_rows": int(len(fold_train)),
                "test_rows": int(len(fold_test)),
                "test_positive_rate": float((fold_test["y"] == POSITIVE).mean()),
                "winner": fold_winner,
                "models": per_model,
            }
        )

    eligible = [r for r in rows if r["group"] not in ("leakage", "baseline")]
    walk_forward = {}
    for spec in specs:
        if spec["group"] == "leakage":
            continue
        key = spec["key"]
        walk_forward[key] = {
            "name": spec["name"],
            "roc_auc": _mean_std([f["models"][key]["roc_auc"] for f in folds]),
            "pr_auc": _mean_std([f["models"][key]["pr_auc"] for f in folds]),
            "brier": _mean_std([f["models"][key]["brier"] for f in folds]),
            "precision_at_k": _mean_std([f["models"][key]["top_capacity"]["precision_at_k"] for f in folds]),
        }

    fold_mean_roc = {key: v["roc_auc"]["mean"] for key, v in walk_forward.items()}
    for row in rows:
        row["walk_forward_roc_mean"] = fold_mean_roc.get(row["key"])
    best = max(
        eligible,
        key=lambda r: (fold_mean_roc[r["key"]], r["validation_roc_auc"]),
    )

    results = {
        "dataset": {
            "name": "UCI Bank Marketing (bank-additional-full)",
            "source_url": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
            "file": DATA_PATH.name,
            "sha256": sha256(),
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "target": "y = did the client subscribe a term deposit",
            "positive_rate": float((df["y"] == POSITIVE).mean()),
            "period": "May 2008 - Nov 2010 (UCI documentation)",
            "chronology_evidence": chronology_evidence(df),
        },
        "split": {
            "policy": "chronological: earliest contacts train, latest contacts test",
            "train_rows": int(len(train)),
            "validation_rows": int(len(val)),
            "test_rows": int(len(test)),
            "test_fraction": TEST_FRACTION,
            "validation_fraction_of_train_block": VALIDATION_FRACTION,
            "train_positive_rate": float((train["y"] == POSITIVE).mean()),
            "validation_positive_rate": float((val["y"] == POSITIVE).mean()),
            "test_positive_rate": float((test["y"] == POSITIVE).mean()),
            "threshold_selection": "F1-optimal threshold on the validation block, applied unchanged to the same model scored on the holdout (no refit)",
            "model_selection": (
                "highest mean ROC-AUC across the four expanding folds inside the development window, "
                "tie-broken by validation ROC-AUC; the holdout is never used to choose a model"
            ),
        },
        "capacity_fraction": CAPACITY_FRACTION,
        "models": rows,
        "best_model": best["key"],
        "walk_forward": {"n_folds": N_FOLDS, "folds": folds, "summary": walk_forward},
        "calibration": calibration_table(y_test, scores[best["key"]]),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "generated_on": date.today().isoformat(),
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(f"wrote {RESULTS_PATH} in {results['runtime_seconds']}s; best={best['key']}")
    for r in rows:
        print(
            f"{r['key']:16s} roc={r['roc_auc']:.4f} pr={r['pr_auc']:.4f} "
            f"brier={r['brier']:.4f} p@10%={r['top_capacity']['precision_at_k']:.4f}"
        )


if __name__ == "__main__":
    main()
