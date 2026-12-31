"""Render README.md and docs/index.html from reports/results.json.

Both documents are generated from the same file, so the numbers in the README
and on the live page cannot drift apart. `pytest` re-renders them and fails if
either committed file differs from the render.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results.json"
README = ROOT / "README.md"
PAGE = ROOT / "docs" / "index.html"

REPO_URL = "https://github.com/YoussefAxiom/term-deposit-propensity"
PAGES_URL = "https://youssefaxiom.github.io/term-deposit-propensity/"


def load() -> dict:
    with open(RESULTS, encoding="utf-8") as fh:
        return json.load(fh)


def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def num(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def ci(pair) -> str:
    return f"{num(pair[0])} - {num(pair[1])}"


def esc(value) -> str:
    """Escape any JSON-derived string before it goes into the page."""
    return html.escape(str(value), quote=True)


def model_by_key(r: dict, key: str) -> dict:
    for m in r["models"]:
        if m["key"] == key:
            return m
    raise KeyError(key)


def headline_rows(r: dict) -> list[dict]:
    return [m for m in r["models"] if m["group"] != "leakage"]


def narrative(r: dict) -> str:
    """Two sentences derived from the numbers, so a retraining cannot contradict them."""
    ranked = [m for m in headline_rows(r) if m["group"] != "baseline"]
    top_roc = max(ranked, key=lambda m: m["roc_auc"])
    top_pk = max(ranked, key=lambda m: m["top_capacity"]["precision_at_k"])
    if top_roc["key"] == top_pk["key"]:
        return (
            f"One model leads on both measures here: {top_roc['name']} "
            f"(ROC-AUC {num(top_roc['roc_auc'])}, precision@top 10% "
            f"{pct(top_roc['top_capacity']['precision_at_k'])})."
        )
    return (
        f"The ranking winner and the top-of-list winner are different models: "
        f"{top_roc['name']} leads on ROC-AUC ({num(top_roc['roc_auc'])}), while "
        f"{top_pk['name']} puts the most positives in the top 10% "
        f"({pct(top_pk['top_capacity']['precision_at_k'])} against "
        f"{pct(top_roc['top_capacity']['precision_at_k'])}). Which one matters "
        f"depends on whether the campaign is scored by ranking quality or by a "
        f"fixed daily call budget."
    )


def readme(r: dict) -> str:
    d, s, wf = r["dataset"], r["split"], r["walk_forward"]
    best = model_by_key(r, r["best_model"])
    leaky = next((m for m in r["models"] if m["group"] == "leakage"), None)
    cap = int(round(r["capacity_fraction"] * 100))

    lines: list[str] = []
    a = lines.append
    a("# Term-deposit propensity: a time-aware benchmark")
    a("")
    a("Predicting whether a bank client subscribes a term deposit after a phone")
    a("campaign, on the UCI Bank Marketing data. The point of the repository is not")
    a("a high score; it is the evaluation discipline: a chronological split, a")
    a("documented leakage rule, a dummy baseline, four candidate models, an")
    a("expanding-window check along the timeline, and every number below generated")
    a(f"from [`reports/results.json`](reports/results.json). Live report: {PAGES_URL}")
    a("")
    a(f"Results generated on {r['environment']['generated_on']} with scikit-learn "
      f"{r['environment']['scikit_learn']}, numpy {r['environment']['numpy']}, "
      f"pandas {r['environment']['pandas']}, Python {r['environment']['python']}. "
      f"Full training run: {r['runtime_seconds']}s on one CPU.")
    a("")
    a("## Headline")
    a("")
    a(f"- Holdout is the **last {pct(s['test_fraction'], 0)} of contacts** ({s['test_rows']:,} rows), never used for fitting or tuning.")
    a(f"- Best model by mean ROC-AUC across the four development-window folds: **{best['name']}**.")
    a(f"- On the holdout it reaches ROC-AUC **{num(best['roc_auc'])}** "
      f"(95% CI {ci(best['roc_auc_ci'])}) and PR-AUC **{num(best['pr_auc'])}** "
      f"(95% CI {ci(best['pr_auc_ci'])}), against a dummy baseline at ROC-AUC "
      f"{num(model_by_key(r, 'dummy')['roc_auc'])}.")
    a(f"- Calling the top {cap}% of scored clients first yields precision "
      f"**{pct(best['top_capacity']['precision_at_k'])}** "
      f"({num(best['top_capacity']['lift_at_k'], 2)}x the holdout base rate of {pct(s['test_positive_rate'])}).")
    holdout_best = max(
        (m for m in headline_rows(r) if m["group"] != "baseline"), key=lambda m: m["roc_auc"]
    )
    if holdout_best["key"] != best["key"]:
        a(f"- The model with the best holdout ROC-AUC is a different one: **{holdout_best['name']}** at "
          f"{num(holdout_best['roc_auc'])}. Selection by fold mean and the holdout disagree, which is "
          f"the honest picture: on this data neither rule is reliable enough to crown a winner, so both "
          f"rows are reported.")
    a(f"- Across four expanding-window folds the same model averages ROC-AUC "
      f"{num(wf['summary'][best['key']]['roc_auc']['mean'])} "
      f"(std {num(wf['summary'][best['key']]['roc_auc']['std'])}) - see the drift note.")
    a(f"- The subscription rate is {pct(s['train_positive_rate'])} in the training block and "
      f"{pct(s['test_positive_rate'])} in the holdout; the probabilities are badly calibrated even where the ranking works (see the calibration table).")
    a("")
    a("## Dataset")
    a("")
    a(f"- **{d['name']}**, {d['rows']:,} rows x {d['columns']} columns, one row per outbound contact.")
    a(f"- Source: {d['source_url']} (file `{d['file']}`, SHA-256 `{d['sha256']}`).")
    a(f"- Target: `{d['target']}`. Positive rate over the whole file: {pct(d['positive_rate'])}.")
    a(f"- Period: {d['period']}; rows are in contact order.")
    a("- The file carries no date column. Row order is the time order per the UCI")
    a("  documentation, so the split follows row position. The check below is a")
    a(f"  consistency check, not a proof of row-level chronology: the macro series `nr.employed` has "
      f"{d['chronology_evidence']['distinct_nr_employed_values']} distinct values and exactly "
      f"{d['chronology_evidence']['contiguous_nr_employed_blocks']} contiguous runs, i.e. each")
    a("  value appears once, in one block. Shuffled rows would scatter them.")
    a(f"- Months appear in this first-seen order: {', '.join(d['chronology_evidence']['months_in_first_seen_order'])}.")
    a("")
    a("## Split design")
    a("")
    a("| Block | Rows | Subscription rate | Used for |")
    a("| --- | ---: | ---: | --- |")
    a(f"| Train | {s['train_rows']:,} | {pct(s['train_positive_rate'])} | fitting |")
    a(f"| Validation (last {pct(s['validation_fraction_of_train_block'], 0)} of the training block) | {s['validation_rows']:,} | {pct(s['validation_positive_rate'])} | decision threshold and model choice only |")
    a(f"| Holdout (last {pct(s['test_fraction'], 0)}) | {s['test_rows']:,} | {pct(s['test_positive_rate'])} | final numbers, scored once |")
    a("")
    a(f"- {s['threshold_selection']}.")
    a(f"- {s['model_selection'][0].upper() + s['model_selection'][1:]}.")
    a(f"- Four expanding-window folds ({wf['n_folds']} folds, 15% test blocks) repeat the comparison along the timeline.")
    a("")
    a("## Prediction-time contract")
    a("")
    a("The decision being modelled is *whom to call next*. Every feature is known")
    a("before the call is placed: client attributes, the previous campaign outcome,")
    a("the contact number within this campaign, the scheduled channel and slot, and")
    a("macro series published before the contact. `duration` (call length) and the")
    a("outcome are known only afterwards and are excluded.")
    a("")
    a("## Leakage rule")
    a("")
    a("`duration` (the length of the last call) is excluded from every model except")
    a("the one marked as a leaky upper bound: it is only known after the call, so a")
    a("model that uses it cannot decide who to call. The gap between the two is the")
    a("price of getting that rule wrong.")
    a("")
    a("## Results on the holdout")
    a("")
    a(f"| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Brier | Precision@top {cap}% | Lift@top {cap}% |")
    a("| --- | --- | --- | ---: | ---: | ---: |")
    for m in headline_rows(r):
        a(f"| {m['name']} | {num(m['roc_auc'])} ({ci(m['roc_auc_ci'])}) | "
          f"{num(m['pr_auc'])} ({ci(m['pr_auc_ci'])}) | {num(m['brier'])} | "
          f"{pct(m['top_capacity']['precision_at_k'])} | {num(m['top_capacity']['lift_at_k'], 2)}x |")
    if leaky:
        a(f"| *{leaky['name']}* | *{num(leaky['roc_auc'])}* | *{num(leaky['pr_auc'])}* | "
          f"*{num(leaky['brier'])}* | *{pct(leaky['top_capacity']['precision_at_k'])}* | "
          f"*{num(leaky['top_capacity']['lift_at_k'], 2)}x* |")
    a("")
    a("Intervals are 95% percentile bootstrap intervals over the holdout rows")
    a("(1,000 resamples, seed 0). The italic row is the leaky upper bound and is")
    a("not a usable model.")
    a("")
    a(f"### At the F1-optimal threshold (chosen on the validation block)")
    a("")
    a("| Model | Threshold | Precision | Recall | F1 | Share of clients flagged |")
    a("| --- | ---: | ---: | ---: | ---: | ---: |")
    for m in headline_rows(r):
        a(f"| {m['name']} | {num(m['threshold'], 3)} | {pct(m['precision'])} | {pct(m['recall'])} | "
          f"{num(m['f1'], 3)} | {pct(m['flagged_rate'])} |")
    a("")
    a(f"### Expanding-window check ({wf['n_folds']} folds)")
    a("")
    a("| Model | ROC-AUC mean ± std | PR-AUC mean ± std | Brier mean | Precision@top 10% mean ± std |")
    a("| --- | --- | --- | ---: | --- |")
    for key, v in wf["summary"].items():
        a(f"| {v['name']} | {num(v['roc_auc']['mean'])} ± {num(v['roc_auc']['std'])} | "
          f"{num(v['pr_auc']['mean'])} ± {num(v['pr_auc']['std'])} | {num(v['brier']['mean'])} | "
          f"{num(v['precision_at_k']['mean'])} ± {num(v['precision_at_k']['std'])} |")
    a("")
    a("Per-fold subscription rates: " + ", ".join(
        f"fold {f['fold']} = {pct(f['test_positive_rate'])}" for f in wf["folds"]) + ".")
    a("")
    a("Best model in each fold by ROC-AUC: " + ", ".join(
        f"fold {f['fold']} = {model_by_key(r, f['winner'])['name']}" for f in wf["folds"]) + ".")
    a("The folds compare fixed specifications; they do not re-run model selection,")
    a("so they show how stable each model is across periods, not how reliable the")
    a("selection rule is.")
    a("")
    a("### What the macro features do")
    a("")
    a("The five macro columns (`emp.var.rate`, `cons.price.idx`, `cons.conf.idx`,")
    a("`euribor3m`, `nr.employed`) move monotonically with the campaign period. They")
    a("help a model that can extrapolate a trend and hurt one that cannot:")
    a("")
    a("| Model | Macro features | ROC-AUC | PR-AUC | Precision@top 10% |")
    a("| --- | --- | ---: | ---: | ---: |")
    for key in ("logreg", "logreg_nomacro", "histgb", "histgb_nomacro"):
        m = model_by_key(r, key)
        has = "no" if key.endswith("nomacro") else "yes"
        a(f"| {m['name']} | {has} | {num(m['roc_auc'])} | {num(m['pr_auc'])} | {pct(m['top_capacity']['precision_at_k'])} |")
    a("")
    a(narrative(r))
    a("")
    a(f"## Calibration of {best['name']}")
    a("")
    a("| Predicted probability bin | Rows | Mean prediction | Observed rate |")
    a("| --- | ---: | ---: | ---: |")
    for row in r["calibration"]:
        if row["n"] == 0:
            a(f"| {row['bin']} | 0 | - | - |")
        else:
            a(f"| {row['bin']} | {row['n']:,} | {pct(row['mean_pred'])} | {pct(row['observed'])} |")
    a("")
    a(f"Mean predicted probability on the holdout: {pct(best['mean_prediction'])}; "
      f"observed subscription rate: {pct(s['test_positive_rate'])}. Brier score: {num(best['brier'])}.")
    a("The gap between those two numbers is the calibration error, reported as")
    a("observed. The table above shows it row by row; the cause is not attributed")
    a("here, and a deployed model would need a recalibration step fitted on a")
    a("separate recent period before its probabilities sized a campaign.")
    a("")
    a("## Reproduce")
    a("")
    a("```bash")
    a("python -m venv .venv && source .venv/bin/activate")
    a("pip install -r requirements.txt")
    a("python -m src.train        # writes reports/results.json (~40s)")
    a("python -m src.build_report # regenerates README.md and docs/index.html")
    a("pytest -q")
    a("```")
    a("")
    a("CI runs the test suite on every push. The suite re-renders both documents")
    a("from `reports/results.json` and fails if the committed README or page differs")
    a("by a single character, so a number cannot be edited in one place only.")
    a("")
    a("## Layout")
    a("")
    a("```")
    a("data/bank-additional-full.csv   raw UCI file (unmodified)")
    a("src/data.py                     loading, integrity, chronological splits")
    a("src/features.py                 feature groups, leakage rule, preprocessors")
    a("src/metrics.py                  ranking, capacity and calibration metrics")
    a("src/train.py                    model set, holdout + walk-forward evaluation")
    a("src/build_report.py             README and live page renderer")
    a("tests/                          data, model and report-consistency tests")
    a("docs/index.html                 live report published with GitHub Pages")
    a("```")
    a("")
    a("## Limitations")
    a("")
    a("- Single dataset from one Portuguese retail bank (2008-2010); nothing here")
    a("  transfers to another bank without refitting.")
    a("- No explicit dates: the split relies on the documented contact order, which")
    a("  is verified above but cannot be reconstructed row by row.")
    a("- Hyperparameters were set once and not tuned on the holdout; a tuning pass")
    a("  would need its own inner time split.")
    a("- The four folds are small (6,178 rows each) and their base rates swing from")
    a(f"  {pct(wf['folds'][0]['test_positive_rate'])} to {pct(wf['folds'][-1]['test_positive_rate'])}; the means carry that variance.")
    a("")
    a("## Review and security")
    a("")
    a("- [`REVIEW.md`](REVIEW.md) records an independent code review by a different")
    a("  model: 21 findings, each fixed or explicitly left open, and what changed in")
    a("  the numbers because of it.")
    a("- [`SECURITY.md`](SECURITY.md) records the pre-publish gate: dependency audit,")
    a("  static analysis, CodeQL, secret scan, and why there is no input-validation or")
    a("  authentication surface to review.")
    a("")
    a("## Data licence")
    a("")
    a("The dataset is distributed by UCI as CC BY 4.0; it is included unmodified")
    a("for reproducibility. Citation: Moro, S., Cortez, P., Rita, P. (2014), *A data-")
    a("driven approach to predict the success of bank telemarketing*, Decision")
    a("Support Systems 62, 22-31.")
    a("")
    return "\n".join(lines) + "\n"


CSS = """
:root {
  --bg: #0b0f14;
  --panel: #121821;
  --panel-2: #172030;
  --line: #22304a;
  --text: #e6edf6;
  --muted: #93a4bb;
  --accent: #5ee0c0;
  --accent-2: #7aa2ff;
  --warn: #ffb454;
  --bad: #ff7a85;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 16px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.wrap { max-width: 1080px; margin: 0 auto; padding: 56px 24px 80px; }
header { border-bottom: 1px solid var(--line); padding-bottom: 28px; margin-bottom: 36px; }
h1 { font-size: 34px; line-height: 1.2; margin: 0 0 10px; letter-spacing: -0.5px; }
h2 { font-size: 21px; margin: 44px 0 12px; letter-spacing: -0.2px; }
h3 { font-size: 16px; margin: 26px 0 8px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }
p { margin: 0 0 14px; }
.lede { color: var(--muted); max-width: 74ch; }
.badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
.badge { border: 1px solid var(--line); background: var(--panel); color: var(--muted);
  border-radius: 999px; padding: 5px 12px; font-size: 13px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin: 28px 0 8px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 18px 18px 16px; }
.card .k { color: var(--muted); font-size: 12.5px; text-transform: uppercase; letter-spacing: 0.07em; }
.card .v { font-size: 27px; font-weight: 650; margin-top: 6px; letter-spacing: -0.5px; }
.card .s { color: var(--muted); font-size: 13px; margin-top: 4px; }
.card.accent .v { color: var(--accent); }
.card.blue .v { color: var(--accent-2); }
.card.warn .v { color: var(--warn); }
table { width: 100%; border-collapse: collapse; margin: 10px 0 18px; font-size: 14.5px; }
th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--line); }
th { color: var(--muted); font-weight: 600; font-size: 12.5px; text-transform: uppercase; letter-spacing: 0.06em; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
tr.leaky td { color: var(--muted); font-style: italic; }
tr.best td { background: rgba(94, 224, 192, 0.06); }
.bar { height: 7px; border-radius: 4px; background: var(--panel-2); overflow: hidden; min-width: 90px; }
.bar > span { display: block; height: 100%; background: linear-gradient(90deg, var(--accent-2), var(--accent)); }
.callout { border-left: 3px solid var(--warn); background: var(--panel); padding: 16px 18px; border-radius: 0 12px 12px 0; margin: 18px 0; }
.callout strong { color: var(--warn); }
.note { color: var(--muted); font-size: 14px; }
code { background: var(--panel-2); padding: 1px 6px; border-radius: 6px; font-size: 13.5px; }
footer { margin-top: 56px; padding-top: 22px; border-top: 1px solid var(--line); color: var(--muted); font-size: 13.5px; }
a { color: var(--accent-2); text-decoration: none; }
a:hover { text-decoration: underline; }
"""


def _bar(value: float, ceiling: float = 1.0) -> str:
    width = max(0.0, min(100.0, value / ceiling * 100))
    return f'<div class="bar"><span style="width:{width:.1f}%"></span></div>'


def page(r: dict) -> str:
    d, s, wf = r["dataset"], r["split"], r["walk_forward"]
    best = model_by_key(r, r["best_model"])
    leaky = next((m for m in r["models"] if m["group"] == "leakage"), None)
    cap = int(round(r["capacity_fraction"] * 100))

    rows = []
    for m in headline_rows(r):
        cls = ' class="best"' if m["key"] == best["key"] else ""
        rows.append(
            f"<tr{cls}><td>{esc(m['name'])}</td>"
            f"<td class='n'>{num(m['roc_auc'])}</td>"
            f"<td class='n'>{ci(m['roc_auc_ci'])}</td>"
            f"<td class='n'>{num(m['pr_auc'])}</td>"
            f"<td class='n'>{num(m['brier'])}</td>"
            f"<td class='n'>{pct(m['top_capacity']['precision_at_k'])}</td>"
            f"<td class='n'>{num(m['top_capacity']['lift_at_k'], 2)}x</td>"
            f"<td>{_bar(m['roc_auc'])}</td></tr>"
        )
    if leaky:
        rows.append(
            f"<tr class='leaky'><td>{esc(leaky['name'])}</td>"
            f"<td class='n'>{num(leaky['roc_auc'])}</td>"
            f"<td class='n'>{ci(leaky['roc_auc_ci'])}</td>"
            f"<td class='n'>{num(leaky['pr_auc'])}</td>"
            f"<td class='n'>{num(leaky['brier'])}</td>"
            f"<td class='n'>{pct(leaky['top_capacity']['precision_at_k'])}</td>"
            f"<td class='n'>{num(leaky['top_capacity']['lift_at_k'], 2)}x</td>"
            f"<td>{_bar(leaky['roc_auc'])}</td></tr>"
        )
    rows = "".join(rows)

    thr_rows = "".join(
        f"<tr><td>{esc(m['name'])}</td><td class='n'>{num(m['threshold'], 3)}</td>"
        f"<td class='n'>{pct(m['precision'])}</td><td class='n'>{pct(m['recall'])}</td>"
        f"<td class='n'>{num(m['f1'], 3)}</td><td class='n'>{pct(m['flagged_rate'])}</td></tr>"
        for m in headline_rows(r)
    )

    wf_rows = "".join(
        f"<tr><td>{esc(v['name'])}</td>"
        f"<td class='n'>{num(v['roc_auc']['mean'])} ± {num(v['roc_auc']['std'])}</td>"
        f"<td class='n'>{num(v['pr_auc']['mean'])} ± {num(v['pr_auc']['std'])}</td>"
        f"<td class='n'>{num(v['brier']['mean'])}</td>"
        f"<td class='n'>{num(v['precision_at_k']['mean'])} ± {num(v['precision_at_k']['std'])}</td></tr>"
        for v in wf["summary"].values()
    )

    ablation_rows = "".join(
        f"<tr><td>{esc(model_by_key(r, k)['name'])}</td>"
        f"<td class='n'>{'no' if k.endswith('nomacro') else 'yes'}</td>"
        f"<td class='n'>{num(model_by_key(r, k)['roc_auc'])}</td>"
        f"<td class='n'>{num(model_by_key(r, k)['pr_auc'])}</td>"
        f"<td class='n'>{pct(model_by_key(r, k)['top_capacity']['precision_at_k'])}</td></tr>"
        for k in ("logreg", "logreg_nomacro", "histgb", "histgb_nomacro")
    )

    cal_rows = "".join(
        f"<tr><td>{c['bin']}</td><td class='n'>{c['n']:,}</td>"
        f"<td class='n'>{pct(c['mean_pred']) if c['n'] else '-'}</td>"
        f"<td class='n'>{pct(c['observed']) if c['n'] else '-'}</td></tr>"
        for c in r["calibration"]
    )

    folds_text = ", ".join(f"fold {f['fold']} = {pct(f['test_positive_rate'])}" for f in wf["folds"])
    months = ", ".join(d["chronology_evidence"]["months_in_first_seen_order"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Term-deposit propensity - time-aware ML benchmark</title>
<meta name="description" content="Chronological benchmark on the UCI Bank Marketing data: dummy baseline, logistic regression and gradient boosting, leakage rules, honest metrics.">
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>Term-deposit propensity: a time-aware benchmark</h1>
  <p class="lede">Who will subscribe a term deposit, scored on the contacts that
  actually came next. Chronological split, an explicit leakage rule, a dummy
  baseline, four candidate models and an expanding-window check. Every number on
  this page is rendered from the same <code>results.json</code> the README uses.</p>
  <div class="badges">
    <span class="badge">{d['rows']:,} contacts</span>
    <span class="badge">{s['train_rows']:,} train / {s['validation_rows']:,} validation / {s['test_rows']:,} holdout</span>
    <span class="badge">{wf['n_folds']}-fold expanding window</span>
    <span class="badge">generated {r['environment']['generated_on']}</span>
    <span class="badge">scikit-learn {r['environment']['scikit_learn']}</span>
  </div>
</header>

<div class="cards">
  <div class="card accent">
    <div class="k">Holdout ROC-AUC</div>
    <div class="v">{num(best['roc_auc'])}</div>
    <div class="s">{esc(best['name'])} · 95% CI {ci(best['roc_auc_ci'])}</div>
  </div>
  <div class="card blue">
    <div class="k">Holdout PR-AUC</div>
    <div class="v">{num(best['pr_auc'])}</div>
    <div class="s">95% CI {ci(best['pr_auc_ci'])}</div>
  </div>
  <div class="card">
    <div class="k">Precision in the top {cap}%</div>
    <div class="v">{pct(best['top_capacity']['precision_at_k'])}</div>
    <div class="s">{num(best['top_capacity']['lift_at_k'], 2)}x the {pct(s['test_positive_rate'])} base rate</div>
  </div>
  <div class="card warn">
    <div class="k">Base rate shift</div>
    <div class="v">{pct(s['train_positive_rate'])} → {pct(s['test_positive_rate'])}</div>
    <div class="s">train block → holdout</div>
  </div>
</div>

<h2>What was predicted, and from what</h2>
<p><strong>{esc(d['name'])}</strong>, {d['rows']:,} rows x {d['columns']} columns, one row per
outbound call. Target: <code>{d['target']}</code>; {pct(d['positive_rate'])} of all
contacts say yes. Source: <a href="{d['source_url']}">UCI Machine Learning Repository</a>.
The file is included unmodified, SHA-256 <code>{d['sha256'][:16]}…</code>.</p>
<p>The file has no date column; rows are in contact order ({d['period']}). The
split therefore follows row position. The check below is a consistency check, not a proof of row-level chronology:
<code>nr.employed</code> takes {d['chronology_evidence']['distinct_nr_employed_values']} distinct values in exactly
{d['chronology_evidence']['contiguous_nr_employed_blocks']} contiguous runs, so each value appears once, in one block.
Months first appear in the order {months}.</p>

<h2>Split design</h2>
<table>
<thead><tr><th>Block</th><th class="n">Rows</th><th class="n">Subscription rate</th><th>Used for</th></tr></thead>
<tbody>
<tr><td>Train</td><td class="n">{s['train_rows']:,}</td><td class="n">{pct(s['train_positive_rate'])}</td><td>fitting</td></tr>
<tr><td>Validation (last {pct(s['validation_fraction_of_train_block'], 0)} of the training block)</td><td class="n">{s['validation_rows']:,}</td><td class="n">{pct(s['validation_positive_rate'])}</td><td>decision threshold and model choice</td></tr>
<tr><td>Holdout (last {pct(s['test_fraction'], 0)})</td><td class="n">{s['test_rows']:,}</td><td class="n">{pct(s['test_positive_rate'])}</td><td>final numbers, scored once</td></tr>
</tbody>
</table>
<p class="note">{s['threshold_selection']}. {s['model_selection'].capitalize()}.</p>

<h2>Leakage rule</h2>
<p><code>duration</code> is the length of the last call: it exists only after the
call ends, so it cannot be used to decide who to call. Every model below excludes
it except the italic upper-bound row, which exists to show how much a leaky
feature would inflate the score.</p>

<h2>Holdout results</h2>
<table>
<thead><tr><th>Model</th><th class="n">ROC-AUC</th><th class="n">95% CI</th><th class="n">PR-AUC</th><th class="n">Brier</th><th class="n">P@top {cap}%</th><th class="n">Lift</th><th>ROC-AUC</th></tr></thead>
<tbody>
{rows}
</tbody>
</table>
<p class="note">95% percentile bootstrap intervals over the {s['test_rows']:,} holdout rows,
1,000 resamples, seed 0. The highlighted row is the model chosen on the validation
block; the italic row uses the leaky feature and is not usable for targeting.</p>

<h3>At the F1-optimal threshold (chosen on validation)</h3>
<table>
<thead><tr><th>Model</th><th class="n">Threshold</th><th class="n">Precision</th><th class="n">Recall</th><th class="n">F1</th><th class="n">Flagged</th></tr></thead>
<tbody>
{thr_rows}
</tbody>
</table>

<h2>Does it hold up along the timeline?</h2>
<p>A single holdout can be lucky. Four expanding-window folds train on everything
before each test block and score the block that follows it.</p>
<table>
<thead><tr><th>Model</th><th class="n">ROC-AUC mean ± std</th><th class="n">PR-AUC mean ± std</th><th class="n">Brier</th><th class="n">P@top 10% mean ± std</th></tr></thead>
<tbody>
{wf_rows}
</tbody>
</table>
<p class="note">Per-fold subscription rates: {folds_text}. The spread is the story: the
same model that reaches {num(best['roc_auc'])} on the final holdout averages
{num(wf['summary'][best['key']]['roc_auc']['mean'])} across folds.</p>

<h2>What the macro features do</h2>
<p>Five columns describe the national economy on the contact date. They move
monotonically with time, so they help a model that can extrapolate a trend and hurt
one that cannot leave the range it was trained on.</p>
<table>
<thead><tr><th>Model</th><th class="n">Macro features</th><th class="n">ROC-AUC</th><th class="n">PR-AUC</th><th class="n">P@top 10%</th></tr></thead>
<tbody>
{ablation_rows}
</tbody>
</table>
<p>{narrative(r)}</p>

<div class="callout">
  <strong>Calibration warning.</strong> Mean predicted probability on the holdout is
  {pct(best['mean_prediction'])}; the observed subscription rate is {pct(s['test_positive_rate'])}
  (training block: {pct(s['train_positive_rate'])}). The ranking still works; the
  probabilities do not, and the cause is not attributed here. Any deployment needs
  recalibration on a separate recent period before scores size a campaign.
</div>

<h2>Calibration of {esc(best['name'])}</h2>
<table>
<thead><tr><th>Predicted bin</th><th class="n">Rows</th><th class="n">Mean prediction</th><th class="n">Observed rate</th></tr></thead>
<tbody>
{cal_rows}
</tbody>
</table>

<h2>Reproduce</h2>
<p><code>python -m src.train</code> rebuilds <code>reports/results.json</code> in about
{r['runtime_seconds']}s; <code>python -m src.build_report</code> regenerates this page and the
README from it. The test suite re-renders both and fails on any character that
differs, so the two documents cannot disagree. CI runs it on every push.</p>

<footer>
  <p>Source and tests: <a href="{REPO_URL}">{REPO_URL.replace('https://', '')}</a> ·
  Live report: <a href="{PAGES_URL}">{PAGES_URL.replace('https://', '')}</a></p>
  <p>Data: UCI Bank Marketing, CC BY 4.0 · Moro, Cortez &amp; Rita (2014), Decision
  Support Systems 62, 22-31. Generated with scikit-learn
  {r['environment']['scikit_learn']} on Python {r['environment']['python']}.</p>
</footer>
</div>
</body>
</html>
"""


def main() -> None:
    r = load()
    README.write_text(readme(r), encoding="utf-8")
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(page(r), encoding="utf-8")
    print(f"wrote {README.relative_to(ROOT)} and {PAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
