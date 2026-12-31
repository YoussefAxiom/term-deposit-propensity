# Independent code review

- **Reviewer:** ChatGPT (a different model from the one that wrote the code), asked to read the
  public repository and return findings only.
- **Requested:** 2026-12-31, against commit `d05cdb3`.
- **Result:** 21 findings (7 major, 14 minor/nit). Every finding is either fixed or explicitly
  left open below. Nothing was dismissed without a reason.
- **Second review:** available on request from a peer Instinct account; this document records
  the first one.

Numbers in the repository changed after the fixes below, because two of the major findings
changed the evaluation itself. The current numbers are the post-review ones.

| # | Severity | Finding | Status |
| --- | --- | --- | --- |
| 1 | major | Walk-forward folds were built on the full file, so later folds trained on rows reserved for the holdout. | **Fixed.** Folds are built inside the development window only (`src/train.py`). |
| 2 | major | The F1 threshold came from a train-only model but was applied to a model refitted on train+validation, so threshold and probability scale did not belong together. | **Fixed.** The refit was removed: one model, fitted on the training block, thresholded on validation, scored on the holdout. |
| 3 | major | Bootstrap intervals assumed independent rows, ignoring temporal dependence. | **Fixed.** Moving-block bootstrap (block = 200 consecutive contacts, 1,000 resamples). |
| 4 | major | Precision@K was decided by row order when scores tie, so the dummy baseline reported the positive rate of the earliest rows. | **Fixed.** Fractional credit for the tie group at the cut-off; the dummy now reports exactly the holdout base rate. |
| 5 | major | The folds evaluate fixed specifications, not the model-selection procedure, but the report implied otherwise. | **Partly fixed.** Folds now stay inside the development window, per-fold winners are reported, and the README states that the folds do not re-run selection. Nested temporal selection is listed as future work. |
| 6 | major | Miscalibration was explained causally by the base-rate shift, which the data cannot establish. | **Fixed.** The causal sentence is gone; the report states the observed mean prediction against the observed rate and says the cause is not attributed. The refit that made the quoted prevalence ambiguous was also removed (see #2). |
| 7 | major | Prediction-time availability of `campaign`, `contact`, `month`, `day_of_week` was not defined. | **Fixed.** A prediction-time contract is documented in `src/features.py` and in the README: the decision is "whom to call next", and every kept feature is known before the call. |
| 8 | minor | Threshold candidates were rounded to four decimals, which can merge distinct scores. | **Fixed.** Thresholds come from `precision_recall_curve` over the actual observed scores. |
| 9 | minor | An unknown bootstrap metric name silently fell back to ROC-AUC. | **Fixed.** Explicit dispatch table; unsupported names raise `ValueError`. |
| 10 | minor | Top-K had no input validation (empty, mismatched, non-finite, fraction out of range). | **Fixed.** Validation in `_validate` plus a fraction range check, with tests. |
| 11 | minor | Gradient boosting treated ordinal-encoded categories as ordered numbers. | **Fixed.** The categorical columns are declared to the model as categorical (`categorical_features` mask). |
| 12 | minor | The model-comparison narrative was hard-coded in the renderer. | **Fixed.** The sentence is derived from the results (`narrative()`), and a test flips the rankings and checks the sentence flips with them. |
| 13 | minor | Zero-valued bars rendered with a visible minimum width. | **Fixed.** Width clamps to [0, 100]. |
| 14 | minor | The report tests did not verify the selection rule; the shared-number test only checked that a number appears somewhere. | **Fixed.** The test asserts `best_model == argmax(validation ROC-AUC)` over eligible models, and the narrative test covers a reversed ranking. |
| 15 | minor | Bootstrap and calibration tests were weak. | **Partly fixed.** Added deterministic tests for tie handling, metric dispatch, single-class blocks, threshold-on-actual-scores and empty calibration bins. A paired-resampling test is still missing. |
| 16 | minor | The derived-feature test repeated the implementation instead of testing its meaning. | **Fixed.** Replaced with a hand-written fixture containing the 999 sentinel and non-sentinel values. |
| 17 | minor | Chronology evidence was described as proof of row-level ordering. | **Fixed.** It is now described as a consistency check against the documented order, and the README says so. |
| 18 | minor | `RESULTS_PATH` was relative to the working directory while the renderer resolved from the repository root. | **Fixed.** Both resolve from the repository root, and the parent directory is created. |
| 19 | minor | JSON-derived strings were interpolated into HTML without escaping. | **Fixed.** `html.escape` on every JSON-derived text field. |
| 20 | nit | The docstring claimed scikit-learn returns 1.0 for a single-class block. | **Fixed.** The docstring now says ROC-AUC/PR-AUC are undefined in that case. |
| 21 | nit | CI verified results-to-report consistency but not that the training code produces those results. | **Partly fixed.** Added an end-to-end test on a synthetic chronological frame that runs the real training and evaluation path. A full reproducibility job is left as a manual `python -m src.train`, because it costs ~30s per run and the pins make drift unlikely. |

## What the review changed in the numbers

Removing the refit (#2) and restricting the folds (#1) lowered every score. That is the point:
the earlier table was slightly optimistic. The post-review holdout numbers are the ones in the
README and on the live page.
