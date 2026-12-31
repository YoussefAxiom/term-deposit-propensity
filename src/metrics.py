"""Metrics used in the report. Every number in the README comes from here."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

BOOTSTRAP_METRICS = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score}


def _validate(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.ndim != 1:
        raise ValueError("y_true and scores must be 1-D")
    if y.size == 0 or y.size != s.size:
        raise ValueError("y_true and scores must be non-empty and the same length")
    if not np.isfinite(s).all():
        raise ValueError("scores contain non-finite values")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("y_true must contain only 0 and 1")
    return y.astype(int), s


def top_k_metrics(y_true, scores, fraction: float = 0.10) -> dict:
    """Precision / recall / lift if only the top `fraction` of rows is called.

    Ties at the cut-off are handled by fractional credit: if the k-th score is
    shared by m rows and only j of them fit inside the budget, each contributes
    j/m. Without that rule a constant-score model (the dummy baseline) would be
    scored by row order, which is an artefact of the file, not of the model.
    """
    y, s = _validate(y_true, scores)
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    n = len(s)
    k = max(1, int(round(n * fraction)))
    order = np.argsort(-s, kind="mergesort")
    cutoff = s[order[k - 1]]
    above = s > cutoff
    ties = s == cutoff
    n_above = int(above.sum())
    n_ties = int(ties.sum())
    need = k - n_above
    credit = (y[ties].sum() * (need / n_ties)) if n_ties else 0.0
    hits = float(y[above].sum()) + float(credit)
    base = float(y.mean())
    return {
        "k": k,
        "precision_at_k": hits / k,
        "recall_at_k": hits / max(1.0, float(y.sum())),
        "lift_at_k": (hits / k) / base if base > 0 else float("nan"),
    }


def threshold_metrics(y_true, scores, threshold: float) -> dict:
    y, s = _validate(y_true, scores)
    pred = (s >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "flagged_rate": float(pred.mean()),
    }


def best_f1_threshold(y_true, scores) -> float:
    """F1-optimal cut-off over the actual observed scores (no rounding, no grid)."""
    y, s = _validate(y_true, scores)
    if y.min() == y.max():
        raise ValueError("threshold selection needs both classes in the block")
    precision, recall, thresholds = precision_recall_curve(y, s)
    if thresholds.size == 0:  # every score identical
        return float(s[0])
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(precision[:-1]),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    return float(thresholds[int(np.argmax(f1))])


def bootstrap_ci(
    y_true,
    scores,
    metric: str,
    n_boot: int = 1000,
    seed: int = 0,
    block_size: int = 200,
) -> tuple[float, float]:
    """95% moving-block bootstrap interval over the holdout rows.

    Rows are not independent: the holdout is a stretch of consecutive contacts
    and the base rate drifts inside it. Resampling contiguous blocks keeps that
    local structure, so the interval is wider (and more honest) than an IID one.
    """
    if metric not in BOOTSTRAP_METRICS:
        raise ValueError(f"unsupported metric {metric!r}; use one of {sorted(BOOTSTRAP_METRICS)}")
    y, s = _validate(y_true, scores)
    fn = BOOTSTRAP_METRICS[metric]
    rng = np.random.default_rng(seed)
    n = len(y)
    block = max(1, min(block_size, n))
    n_blocks = int(np.ceil(n / block))
    starts_max = n - block
    vals = []
    for _ in range(n_boot):
        starts = rng.integers(0, starts_max + 1, n_blocks)
        idx = np.concatenate([np.arange(st, st + block) for st in starts])[:n]
        yt = y[idx]
        if yt.min() == yt.max():
            continue
        vals.append(fn(yt, s[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (float(lo), float(hi))


def calibration_table(y_true, scores, n_bins: int = 10) -> list[dict]:
    y, s = _validate(y_true, scores)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == n_bins - 1
        mask = (s >= lo) & (s <= hi) if last else (s >= lo) & (s < hi)
        n = int(mask.sum())
        rows.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "n": n,
                "mean_pred": float(s[mask].mean()) if n else None,
                "observed": float(y[mask].mean()) if n else None,
            }
        )
    return rows


def headline(y_true, scores) -> dict:
    """ROC-AUC, PR-AUC and Brier for one model.

    ROC-AUC and PR-AUC are undefined when only one class is present in the
    block (scikit-learn warns and returns a placeholder), so the guard is
    explicit instead of letting a meaningless number reach the report.
    """
    y, s = _validate(y_true, scores)
    if y.min() == y.max():
        raise ValueError("headline metrics need both classes present in y_true")
    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "brier": float(brier_score_loss(y, s)),
        "mean_prediction": float(s.mean()),
    }
