"""Metrics used in the report. Every number in the README comes from here."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


def top_k_metrics(y_true: np.ndarray, scores: np.ndarray, fraction: float = 0.10) -> dict:
    """Precision / recall / lift if only the top `fraction` of the test set is called.

    This is the metric a campaign actually cares about: a call centre has a fixed
    daily capacity, so the question is who to call first, not what threshold to use.
    """
    n = len(scores)
    k = max(1, int(round(n * fraction)))
    order = np.argsort(-scores, kind="mergesort")[:k]
    hits = int(y_true[order].sum())
    base = float(y_true.mean())
    precision = hits / k
    recall = hits / max(1, int(y_true.sum()))
    return {
        "k": k,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "lift_at_k": precision / base if base else float("nan"),
    }


def threshold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "flagged_rate": float(pred.mean()),
    }


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick the decision threshold on the validation block only."""
    candidates = np.unique(np.round(scores, 4))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        pred = (scores >= t).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(
            y_true, pred, average="binary", zero_division=0
        )
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t


def bootstrap_ci(
    y_true: np.ndarray, scores: np.ndarray, metric: str, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile bootstrap interval, resampling test rows."""
    rng = np.random.default_rng(seed)
    fn = average_precision_score if metric == "pr_auc" else roc_auc_score
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        vals.append(fn(yt, scores[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (float(lo), float(hi))


def calibration_table(y_true: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (scores >= lo) & (scores < hi) if hi < 1.0 else (scores >= lo) & (scores <= hi)
        n = int(mask.sum())
        if n == 0:
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": 0, "mean_pred": None, "observed": None})
            continue
        rows.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "n": n,
                "mean_pred": float(scores[mask].mean()),
                "observed": float(y_true[mask].mean()),
            }
        )
    return rows


def headline(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """ROC-AUC, PR-AUC and Brier for one model.

    A block with a single class cannot be scored: scikit-learn returns a
    meaningless 1.0 with a warning, so the guard is explicit here.
    """
    y_true = np.asarray(y_true)
    if y_true.size == 0 or y_true.min() == y_true.max():
        raise ValueError("headline metrics need both classes present in y_true")
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)),
    }
