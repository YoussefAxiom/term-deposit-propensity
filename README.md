# Term-deposit propensity: a time-aware benchmark

Predicting whether a bank client subscribes a term deposit after a phone
campaign, on the UCI Bank Marketing data. The point of the repository is not
a high score; it is the evaluation discipline: a chronological split, a
documented leakage rule, a dummy baseline, four candidate models, an
expanding-window check along the timeline, and every number below generated
from [`reports/results.json`](reports/results.json). Live report: https://youssefaxiom.github.io/term-deposit-propensity/

Results generated on 2026-12-31 with scikit-learn 1.7.2, numpy 2.2.6, pandas 2.3.3, Python 3.10.12. Full training run: 36.6s on one CPU.

## Headline

- Holdout is the **last 20% of contacts** (8,238 rows), never used for fitting or tuning.
- Best model by validation ROC-AUC: **Logistic regression, no macro features**.
- On the holdout it reaches ROC-AUC **0.7014** (95% CI 0.6896 - 0.7140) and PR-AUC **0.4980** (95% CI 0.4781 - 0.5223), against a dummy baseline at ROC-AUC 0.5000.
- Calling the top 10% of scored clients first yields precision **52.43%** (1.70x the holdout base rate of 30.83%).
- The model with the best holdout ROC-AUC is a different one: **Logistic regression** at 0.7481. Choosing between them on a 3,295-row validation block is noisy, which is what the folds below are for.
- Across four expanding-window folds the same model averages ROC-AUC 0.5829 (std 0.0810) - see the drift note.
- The subscription rate jumps from 5.65% in the training block to 30.83% in the holdout, so the probabilities are badly calibrated even where the ranking is good.

## Dataset

- **UCI Bank Marketing (bank-additional-full)**, 41,188 rows x 21 columns, one row per outbound contact.
- Source: https://archive.ics.uci.edu/dataset/222/bank+marketing (file `bank-additional-full.csv`, SHA-256 `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`).
- Target: `y = did the client subscribe a term deposit`. Positive rate over the whole file: 11.27%.
- Period: May 2008 - Nov 2010 (UCI documentation); rows are in contact order.
- The file carries no date column. Row order *is* the time order, so the
  split is made on row position and the ordering is checked rather than
  assumed: the macro series `nr.employed` has 11 distinct values and exactly 11 contiguous runs, i.e. each
  value appears once, in one block. Shuffled rows would scatter them.
- Months appear in this first-seen order: may, jun, jul, aug, oct, nov, dec, mar, apr, sep.

## Split design

| Block | Rows | Subscription rate | Used for |
| --- | ---: | ---: | --- |
| Train | 29,655 | 5.65% | fitting |
| Validation (last 10% of the training block) | 3,295 | 12.87% | decision threshold and model choice only |
| Holdout (last 20%) | 8,238 | 30.83% | final numbers, scored once |

- F1-optimal threshold picked on the validation block; models then refit on train + validation.
- Highest validation ROC-AUC among non-leaky models.
- Four expanding-window folds (4 folds, 15% test blocks) repeat the comparison along the timeline.

## Leakage rule

`duration` (the length of the last call) is excluded from every model except
the one marked as a leaky upper bound: it is only known after the call, so a
model that uses it cannot decide who to call. The gap between the two is the
price of getting that rule wrong.

## Results on the holdout

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Brier | Precision@top 10% | Lift@top 10% |
| --- | --- | --- | ---: | ---: | ---: |
| Dummy (training base rate) | 0.5000 (0.5000 - 0.5000) | 0.3083 (0.2989 - 0.3186) | 0.2731 | 7.16% | 0.23x |
| Logistic regression | 0.7481 (0.7366 - 0.7592) | 0.5284 (0.5076 - 0.5510) | 0.1906 | 57.65% | 1.87x |
| Logistic regression, no macro features | 0.7014 (0.6896 - 0.7140) | 0.4980 (0.4781 - 0.5223) | 0.2218 | 52.43% | 1.70x |
| Gradient boosting (all features) | 0.6583 (0.6450 - 0.6717) | 0.4751 (0.4546 - 0.4971) | 0.2494 | 64.44% | 2.09x |
| Gradient boosting, no macro features | 0.7044 (0.6917 - 0.7167) | 0.5303 (0.5091 - 0.5523) | 0.2137 | 62.86% | 2.04x |
| *Gradient boosting + call duration (leaky upper bound)* | *0.7969* | *0.5937* | *0.2456* | *67.72%* | *2.20x* |

Intervals are 95% percentile bootstrap intervals over the holdout rows
(1,000 resamples, seed 0). The italic row is the leaky upper bound and is
not a usable model.

### At the F1-optimal threshold (chosen on the validation block)

| Model | Threshold | Precision | Recall | F1 | Share of clients flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy (training base rate) | 0.057 | 30.83% | 100.00% | 0.471 | 100.00% |
| Logistic regression | 0.118 | 44.90% | 84.29% | 0.586 | 57.88% |
| Logistic regression, no macro features | 0.127 | 53.94% | 53.62% | 0.538 | 30.65% |
| Gradient boosting (all features) | 0.109 | 56.12% | 29.06% | 0.383 | 15.96% |
| Gradient boosting, no macro features | 0.097 | 46.62% | 63.82% | 0.539 | 42.21% |

### Expanding-window check (4 folds)

| Model | ROC-AUC mean ± std | PR-AUC mean ± std | Brier mean | Precision@top 10% mean ± std |
| --- | --- | --- | ---: | --- |
| Dummy (training base rate) | 0.5000 ± 0.0000 | 0.1592 ± 0.1313 | 0.1433 | 0.0740 ± 0.0223 |
| Logistic regression | 0.6217 ± 0.0764 | 0.2434 ± 0.1842 | 0.1146 | 0.2674 ± 0.1939 |
| Logistic regression, no macro features | 0.5829 ± 0.0810 | 0.2216 ± 0.1854 | 0.1246 | 0.2249 ± 0.1909 |
| Gradient boosting (all features) | 0.5383 ± 0.0714 | 0.2020 ± 0.1938 | 0.1325 | 0.2318 ± 0.2545 |
| Gradient boosting, no macro features | 0.5729 ± 0.0864 | 0.2354 ± 0.2011 | 0.1212 | 0.2735 ± 0.2452 |

Per-fold subscription rates: fold 1 = 5.78%, fold 2 = 8.81%, fold 3 = 10.63%, fold 4 = 38.46%.

### What the macro features do

The five macro columns (`emp.var.rate`, `cons.price.idx`, `cons.conf.idx`,
`euribor3m`, `nr.employed`) move monotonically with the campaign period. They
help a model that can extrapolate a trend and hurt one that cannot:

| Model | Macro features | ROC-AUC | PR-AUC | Precision@top 10% |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | yes | 0.7481 | 0.5284 | 57.65% |
| Logistic regression, no macro features | no | 0.7014 | 0.4980 | 52.43% |
| Gradient boosting (all features) | yes | 0.6583 | 0.4751 | 64.44% |
| Gradient boosting, no macro features | no | 0.7044 | 0.5303 | 62.86% |

A tree can only split on thresholds it has seen, so in the holdout - a
different economic regime - it loses to the linear model on ROC-AUC, while
keeping the best precision at the top of the list. That trade-off, not a
single winner, is the honest reading of this table.

## Calibration of Logistic regression, no macro features

| Predicted probability bin | Rows | Mean prediction | Observed rate |
| --- | ---: | ---: | ---: |
| 0.0-0.1 | 5,289 | 5.82% | 19.47% |
| 0.1-0.2 | 963 | 13.89% | 39.67% |
| 0.2-0.3 | 580 | 25.03% | 59.83% |
| 0.3-0.4 | 329 | 34.41% | 61.09% |
| 0.4-0.5 | 212 | 44.92% | 59.43% |
| 0.5-0.6 | 223 | 54.33% | 52.47% |
| 0.6-0.7 | 223 | 65.62% | 43.50% |
| 0.7-0.8 | 196 | 74.56% | 46.94% |
| 0.8-0.9 | 103 | 84.21% | 64.08% |
| 0.9-1.0 | 120 | 92.70% | 68.33% |

Observed rates sit far above the predictions because the holdout subscription
rate (30.83%) is much higher than the training rate (5.65%). Brier score for this model: 0.2218.
A deployed version would need a recalibration step on recent data before its
probabilities were used to size a campaign.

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
  5.78% to 38.46%; the means carry that variance.

## Data licence

The dataset is distributed by UCI as CC BY 4.0; it is included unmodified
for reproducibility. Citation: Moro, S., Cortez, P., Rita, P. (2014), *A data-
driven approach to predict the success of bank telemarketing*, Decision
Support Systems 62, 22-31.

