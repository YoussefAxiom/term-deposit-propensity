"""Train the candidate models and evaluate them on later time blocks.

Run: python -m src.train    ->  writes reports/results.json

Evaluation design
-----------------
* The file is in contact order, so every split is chronological: nothing from
  the future ever reaches the training block.
* The last 20% of rows is the holdout, touched once for the final numbers.
* The last 10% of the training block is a validation block used only to pick
  the decision threshold and to choose the best model.
* Four expanding-window folds repeat the comparison along the timeline so the
  holdout result is not a single lucky window.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import date

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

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

RESULTS_PATH = "reports/results.json"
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
            "notes": "One-hot categoricals, standardised numerics, macro features included. Extrapolates a linear trend.",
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
            "notes": "Ordinal-encoded categoricals, fixed seed. Trees cannot extrapolate past the macro values they saw.",
        },
        {
            "key": "histgb_nomacro",
            "name": "Gradient boosting, no macro features",
            "kind": "tree",
            "estimator": _hgb(),
            "columns": no_macro,
            "group": "tree",
            "notes": "Drops the macro columns so the tree ranks on customer and campaign behaviour only.",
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


def evaluate_holdout(spec: dict, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    cols = spec["columns"]
    Xtr, ytr = _xy(train, cols)
    Xval, yval = _xy(val, cols)
    Xte, yte = _xy(test, cols)

    # 1) fit on train, use the validation block for the threshold and for model choice
    probe = F.make_pipeline(spec["estimator"], spec["kind"], cols)
    probe.fit(Xtr, ytr)
    val_scores = probe.predict_proba(Xval)[:, 1]
    threshold = best_f1_threshold(yval.to_numpy(), val_scores)

    # 2) refit on all pre-test rows, score the holdout once
    final = F.make_pipeline(spec["estimator"], spec["kind"], cols)
    final.fit(pd.concat([Xtr, Xval]), pd.concat([ytr, yval]))
    scores = final.predict_proba(Xte)[:, 1]

    y_true = yte.to_numpy()
    row = {
        "key": spec["key"],
        "name": spec["name"],
        "group": spec["group"],
        "notes": spec["notes"],
        "n_features": len(cols),
        "uses_duration": "duration" in cols,
        "validation_roc_auc": float(
            __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(yval, val_scores)
        ),
        "validation_pr_auc": float(
            __import__("sklearn.metrics", fromlist=["average_precision_score"]).average_precision_score(
                yval, val_scores
            )
        ),
    }
    row.update(headline(y_true, scores))
    row["pr_auc_ci"] = list(bootstrap_ci(y_true, scores, "pr_auc"))
    row["roc_auc_ci"] = list(bootstrap_ci(y_true, scores, "roc_auc"))
    row["top_capacity"] = top_k_metrics(y_true, scores, CAPACITY_FRACTION)
    row.update(threshold_metrics(y_true, scores, threshold))
    return {"row": row, "scores": scores, "y_true": y_true}


def evaluate_fold(spec: dict, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    cols = spec["columns"]
    Xtr, ytr = _xy(train, cols)
    Xte, yte = _xy(test, cols)
    pipe = F.make_pipeline(spec["estimator"], spec["kind"], cols)
    pipe.fit(Xtr, ytr)
    scores = pipe.predict_proba(Xte)[:, 1]
    y_true = yte.to_numpy()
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
    specs = build_models()

    holdouts = [evaluate_holdout(spec, train, val, test) for spec in specs]
    rows = [h["row"] for h in holdouts]
    scores = {h["row"]["key"]: h["scores"] for h in holdouts}
    y_test = holdouts[0]["y_true"]

    # Model choice uses the validation block only, never the holdout.
    candidates = [r for r in rows if r["group"] != "leakage" and r["key"] != "dummy"]
    best = max(candidates, key=lambda r: r["validation_roc_auc"])

    folds = []
    for i, (fold_train, fold_test) in enumerate(walk_forward_folds(df, n_folds=N_FOLDS), start=1):
        per_model = {}
        for spec in specs:
            if spec["group"] == "leakage":
                continue
            per_model[spec["key"]] = evaluate_fold(spec, fold_train, fold_test)
        folds.append(
            {
                "fold": i,
                "train_rows": int(len(fold_train)),
                "test_rows": int(len(fold_test)),
                "test_positive_rate": float((fold_test["y"] == POSITIVE).mean()),
                "models": per_model,
            }
        )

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
            "period": "May 2008 - Nov 2010 (UCI documentation); rows are in contact order",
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
            "threshold_selection": "F1-optimal threshold picked on the validation block; models then refit on train + validation",
            "model_selection": "highest validation ROC-AUC among non-leaky models",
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
