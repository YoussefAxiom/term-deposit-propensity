# Term-deposit propensity: a time-aware benchmark

Predicting whether a bank client subscribes a term deposit after a phone
campaign, on the UCI Bank Marketing data. The point of the repository is not
a high score; it is the evaluation discipline: a chronological split, a
documented leakage rule, a dummy baseline, four candidate models, an
expanding-window check along the timeline, and every number below generated
from [`reports/results.json`](reports/results.json). Live report: https://youssefaxiom.github.io/term-deposit-propensity/

Results generated on 2026-12-31 with scikit-learn 1.7.2, numpy 2.2.6, pandas 2.3.3, Python 3.10.12. Full training run: 27.6s on one CPU.

## Headline

- Holdout is the **last 20% of contacts** (8,238 rows), never used for fitting or tuning.
- Best model by mean ROC-AUC across the four development-window folds: **Logistic regression**.
- On the holdout it reaches ROC-AUC **0.6372** (95% CI 0.5882 - 0.6783) and PR-AUC **0.4275** (95% CI 0.3881 - 0.4635), against a dummy baseline at ROC-AUC 0.5000.
- Calling the top 10% of scored clients first yields precision **48.06%** (1.56x the holdout base rate of 30.83%).
- The model with the best holdout ROC-AUC is a different one: **Logistic regression, no macro features** at 0.6899. Selection by fold mean and the holdout disagree, which is the honest picture: on this data neither rule is reliable enough to crown a winner, so both rows are reported.
- Across four expanding-window folds the same model averages ROC-AUC 0.5782 (std 0.0628) - see the drift note.
- The subscription rate is 5.65% in the training block and 30.83% in the holdout; the probabilities are badly calibrated even where the ranking works (see the calibration table).

## Dataset

- **UCI Bank Marketing (bank-additional-full)**, 41,188 rows x 21 columns, one row per outbound contact.
- Source: https://archive.ics.uci.edu/dataset/222/bank+marketing (file `bank-additional-full.csv`, SHA-256 `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`).
- Target: `y = did the client subscribe a term deposit`. Positive rate over the whole file: 11.27%.
- Period: May 2008 - Nov 2010 (UCI documentation); rows are in contact order.
- The file carries no date column. Row order is the time order per the UCI
  documentation, so the split follows row position. The check below is a
  consistency check, not a proof of row-level chronology: the macro series `nr.employed` has 11 distinct values and exactly 11 contiguous runs, i.e. each
  value appears once, in one block. Shuffled rows would scatter them.
- Months appear in this first-seen order: may, jun, jul, aug, oct, nov, dec, mar, apr, sep.

## Split design

| Block | Rows | Subscription rate | Used for |
| --- | ---: | ---: | --- |
| Train | 29,655 | 5.65% | fitting |
| Validation (last 10% of the training block) | 3,295 | 12.87% | decision threshold and model choice only |
| Holdout (last 20%) | 8,238 | 30.83% | final numbers, scored once |

- F1-optimal threshold on the validation block, applied unchanged to the same model scored on the holdout (no refit).
- Highest mean ROC-AUC across the four expanding folds inside the development window, tie-broken by validation ROC-AUC; the holdout is never used to choose a model.
- Four expanding-window folds (4 folds, 15% test blocks) repeat the comparison along the timeline.

## Prediction-time contract

The decision being modelled is *whom to call next*. Every feature is known
before the call is placed: client attributes, the previous campaign outcome,
the contact number within this campaign, the scheduled channel and slot, and
macro series published before the contact. `duration` (call length) and the
outcome are known only afterwards and are excluded.

## Leakage rule

`duration` (the length of the last call) is excluded from every model except
the one marked as a leaky upper bound: it is only known after the call, so a
model that uses it cannot decide who to call. The gap between the two is the
price of getting that rule wrong.

## Results on the holdout

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Brier | Precision@top 10% | Lift@top 10% |
| --- | --- | --- | ---: | ---: | ---: |
| Dummy (training base rate) | 0.5000 (0.5000 - 0.5000) | 0.3083 (0.2533 - 0.3639) | 0.2767 | 30.83% | 1.00x |
| Logistic regression | 0.6372 (0.5882 - 0.6783) | 0.4275 (0.3881 - 0.4635) | 0.2308 | 48.06% | 1.56x |
| Logistic regression, no macro features | 0.6899 (0.6453 - 0.7222) | 0.4660 (0.4241 - 0.5096) | 0.2498 | 48.18% | 1.56x |
| Gradient boosting (all features) | 0.6512 (0.6150 - 0.6760) | 0.4384 (0.3852 - 0.4887) | 0.2486 | 50.49% | 1.64x |
| Gradient boosting, no macro features | 0.6602 (0.6196 - 0.6871) | 0.4343 (0.3810 - 0.4819) | 0.2572 | 48.18% | 1.56x |
| *Gradient boosting + call duration (leaky upper bound)* | *0.7978* | *0.5783* | *0.2388* | *64.68%* | *2.10x* |

Intervals are 95% percentile bootstrap intervals over the holdout rows
(1,000 resamples, seed 0). The italic row is the leaky upper bound and is
not a usable model.

### At the F1-optimal threshold (chosen on the validation block)

| Model | Threshold | Precision | Recall | F1 | Share of clients flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy (training base rate) | 0.057 | 30.83% | 100.00% | 0.471 | 100.00% |
| Logistic regression | 0.118 | 43.85% | 60.79% | 0.509 | 42.74% |
| Logistic regression, no macro features | 0.127 | 51.24% | 30.12% | 0.379 | 18.12% |
| Gradient boosting (all features) | 0.101 | 46.94% | 40.71% | 0.436 | 26.74% |
| Gradient boosting, no macro features | 0.071 | 46.79% | 29.53% | 0.362 | 19.46% |

### Expanding-window check (4 folds)

| Model | ROC-AUC mean ± std | PR-AUC mean ± std | Brier mean | Precision@top 10% mean ± std |
| --- | --- | --- | ---: | --- |
| Dummy (training base rate) | 0.5000 ± 0.0000 | 0.0820 ± 0.0273 | 0.0764 | 0.0820 ± 0.0273 |
| Logistic regression | 0.5782 ± 0.0628 | 0.1404 ± 0.0757 | 0.0729 | 0.1619 ± 0.1019 |
| Logistic regression, no macro features | 0.5483 ± 0.0716 | 0.1082 ± 0.0691 | 0.0744 | 0.1073 ± 0.0810 |
| Gradient boosting (all features) | 0.5448 ± 0.0643 | 0.1074 ± 0.0587 | 0.0744 | 0.1255 ± 0.0694 |
| Gradient boosting, no macro features | 0.5425 ± 0.0581 | 0.1022 ± 0.0532 | 0.0747 | 0.1078 ± 0.0575 |

Per-fold subscription rates: fold 1 = 6.52%, fold 2 = 5.67%, fold 3 = 7.87%, fold 4 = 12.73%.

Best model in each fold by ROC-AUC: fold 1 = Logistic regression, fold 2 = Gradient boosting, no macro features, fold 3 = Logistic regression, fold 4 = Logistic regression, no macro features.
The folds compare fixed specifications; they do not re-run model selection,
so they show how stable each model is across periods, not how reliable the
selection rule is.

### What the macro features do

The five macro columns (`emp.var.rate`, `cons.price.idx`, `cons.conf.idx`,
`euribor3m`, `nr.employed`) move monotonically with the campaign period. They
help a model that can extrapolate a trend and hurt one that cannot:

| Model | Macro features | ROC-AUC | PR-AUC | Precision@top 10% |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | yes | 0.6372 | 0.4275 | 48.06% |
| Logistic regression, no macro features | no | 0.6899 | 0.4660 | 48.18% |
| Gradient boosting (all features) | yes | 0.6512 | 0.4384 | 50.49% |
| Gradient boosting, no macro features | no | 0.6602 | 0.4343 | 48.18% |

The ranking winner and the top-of-list winner are different models: Logistic regression, no macro features leads on ROC-AUC (0.6899), while Gradient boosting (all features) puts the most positives in the top 10% (50.49% against 48.18%). Which one matters depends on whether the campaign is scored by ranking quality or by a fixed daily call budget.

## Calibration of Logistic regression

| Predicted probability bin | Rows | Mean prediction | Observed rate |
| --- | ---: | ---: | ---: |
| 0.0-0.1 | 3,996 | 6.82% | 19.89% |
| 0.1-0.2 | 2,324 | 13.86% | 37.69% |
| 0.2-0.3 | 961 | 24.61% | 43.29% |
| 0.3-0.4 | 356 | 34.03% | 47.75% |
| 0.4-0.5 | 250 | 44.65% | 43.60% |
| 0.5-0.6 | 172 | 53.92% | 43.02% |
| 0.6-0.7 | 121 | 64.27% | 52.89% |
| 0.7-0.8 | 49 | 74.49% | 61.22% |
| 0.8-0.9 | 9 | 84.04% | 66.67% |
| 0.9-1.0 | 0 | - | - |

Mean predicted probability on the holdout: 15.52%; observed subscription rate: 30.83%. Brier score: 0.2308.
The gap between those two numbers is the calibration error, reported as
observed. The table above shows it row by row; the cause is not attributed
here, and a deployed model would need a recalibration step fitted on a
separate recent period before its probabilities sized a campaign.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train        # writes reports/results.json (~40s)
python -m src.build_report # regenerates README.md and docs/index.html
pytest -q
```

CI runs the test suite on every push. The suite re-renders both documents
from `reports/results.json` and fails if the committed README or page differs
by a single character, so a number cannot be edited in one place only.

## Layout

```
data/bank-additional-full.csv   raw UCI file (unmodified)
src/data.py                     loading, integrity, chronological splits
src/features.py                 feature groups, leakage rule, preprocessors
src/metrics.py                  ranking, capacity and calibration metrics
src/train.py                    model set, holdout + walk-forward evaluation
src/build_report.py             README and live page renderer
tests/                          data, model and report-consistency tests
docs/index.html                 live report published with GitHub Pages
```

## Limitations

- Single dataset from one Portuguese retail bank (2008-2010); nothing here
  transfers to another bank without refitting.
- No explicit dates: the split relies on the documented contact order, which
  is verified above but cannot be reconstructed row by row.
- Hyperparameters were set once and not tuned on the holdout; a tuning pass
  would need its own inner time split.
- The four folds are small (6,178 rows each) and their base rates swing from
  6.52% to 12.73%; the means carry that variance.

## Review and security

- [`REVIEW.md`](REVIEW.md) records an independent code review by a different
  model: 21 findings, each fixed or explicitly left open, and what changed in
  the numbers because of it.
- [`SECURITY.md`](SECURITY.md) records the pre-publish gate: dependency audit,
  static analysis, CodeQL, secret scan, and why there is no input-validation or
  authentication surface to review.

## Data licence

The dataset is distributed by UCI as CC BY 4.0; it is included unmodified
for reproducibility. Citation: Moro, S., Cortez, P., Rita, P. (2014), *A data-
driven approach to predict the success of bank telemarketing*, Decision
Support Systems 62, 22-31.

