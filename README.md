# Credit Risk Model Drift Monitoring

Measures how much a loan default model loses as the world changes around it, and what each retraining policy is worth in return. Built for credit risk and model governance teams.

### ▶ [Open the live dashboard](https://credit-risk-model-drift-monitoring-fmb7ghdtzj7xhhu9lx4pqm.streamlit.app/)

Runs in the browser. Nothing to install.

[![Live dashboard](https://img.shields.io/badge/Live%20dashboard-open-FF4B4B?logo=streamlit&logoColor=white)](https://credit-risk-model-drift-monitoring-fmb7ghdtzj7xhhu9lx4pqm.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-88%20passing-16a34a)
![Datasets](https://img.shields.io/badge/datasets-3-2563eb)

[![Credit Risk Drift Monitoring dashboard showing the SBA 7(a) overview with alert cards and a timeline of green, amber and red drift alerts across 23 years](docs/images/dashboard_overview.png)](https://credit-risk-model-drift-monitoring-fmb7ghdtzj7xhhu9lx4pqm.streamlit.app/)

*The Overview screen. The model held steady for eight years, then drifted red from FY2005 and never recovered, with its scoring quality falling from 0.953 to 0.763.*

## Contents

[The problem](#the-problem) · [Key results](#key-results) · [Dashboard tour](#dashboard-tour) · [Key charts](#key-charts) · [How it works](#how-it-works) · [Data](#data) · [Tech stack](#tech-stack) · [Run it locally](#run-it-locally) · [Project structure](#project-structure) · [Limitations and next steps](#limitations-and-next-steps)

## The problem

Lenders approve loans using a model trained on the past. Borrowers, the economy and even the paperwork keep changing, so the model slowly gets worse while still handing back confident looking scores. Most teams discover this when the losses show up, not when the drift starts.

This project replays that story on 1,193,031 real small business loans and 850,000 real mortgages — the loans scored across the monitoring years — measures the damage year by year, and compares three ways of responding.

## Key results

A model trained once on 1991 to 1995 loans and never updated was still scoring loans 23 years later. Here is what that cost, and what retraining recovered.

| Policy | What it does | Times retrained | Quality on new years | Quality on the final held back years |
|---|---|---|---|---|
| Never retrain | Keep the original model forever | 0 | 0.8155 | 0.7504 |
| Scheduled | Retrain every year | 13 | 0.8740 | **0.9218** |
| Triggered by drift | Retrain only when an alert turns red | 12 | 0.8723 | **0.9218** |

*Quality is AUC: the chance the model gives a loan that defaulted a higher risk score than one that did not. 0.50 is a coin toss, 1.00 is perfect.*

**What this means in plain terms**

- **Leaving the model alone cost about a fifth of its sorting power.** On three recent years the model had never seen, the stale model scored 0.7504 while the retrained one scored 0.9218.
- **It stopped being able to price risk long before it stopped being able to rank it.** By FY2014 the untouched model predicted a 26.7% default rate against an actual 3.5%, while its AUC that year was still 0.7477. It could put riskier borrowers above safer ones and was wrong about all of them by a factor of seven. A lender provisioning off those probabilities would have set aside seven times what it needed.
- **The damage was worst in the years around the crash.** Defaults peaked at 27.5% on FY2007 loans, and the original model bottomed out at 0.6296 on FY2010, much closer to guesswork than to its original 0.953.
- **Monitoring caught it and kept catching it.** Score drift crossed the 0.25 red line in FY2005 and peaked at 1.66 in FY2012, more than six times the action threshold.
- **Retraining was not free money.** Of 17 scheduled attempts only 13 produced a model good enough to promote. The other 4 were rejected for failing to beat the model already in production.
- **Waiting for an alert matched a fixed calendar, for less.** On both datasets the drift triggered policy reached exactly the same final model and the same final accuracy as retraining every year, with fewer retraining runs: 12 instead of 13 on SBA, 8 instead of 9 on Freddie Mac.

**What a risk team should do with this**

Run drift monitoring continuously and let the alerts decide when to retrain, rather than retraining on a calendar. On both books that choice landed on the same final model as a yearly schedule and the same accuracy on the held back years, with fewer retraining cycles.

Watch calibration next to accuracy, not instead of it. The sharpest failure in this project is not the model losing its ranking — it is the model keeping its ranking while its probabilities drift seven times away from reality, which AUC alone would never have shown.

## Dashboard tour

The Overview carries a dataset switch, so the headline view can be either book. Everything below is the small business side; the mortgage side has the same screens.

### Drift analysis

![Drift Analysis screen showing Population Stability Index over time with green, amber and red alert bands](docs/images/dashboard_drift_analysis.png)

*Tracks how far each year's loans have moved from the 1991 to 1995 baseline, with the action thresholds drawn as coloured bands.*

### Model performance

![Model Performance screen comparing AUC over time for all three retraining policies, with the never retrained line falling away after 2006](docs/images/dashboard_model_performance.png)

*Compares the three policies year by year. Below this chart the same screen lists every retraining attempt and the decision made on it.*

### Freddie Mac mortgages

![Freddie Mac screen showing an alert count of 5 green, 1 amber, 11 red, the alert timeline and a default rate chart peaking in 2007](docs/images/dashboard_freddie_mac.png)

*The same pipeline on a second real dataset. Mortgages stay green through 2004 to 2008, then turn red from 2009 as the crisis reshapes the book, with defaults swinging from 0.65% to 6.19%.*

## Key charts

### Retraining recovers what drift takes away

![Line chart of AUC from 1996 to 2018 for three policies. The never retrained model falls to 0.60 by 2010 and recovers only to 0.76, while the retrained models climb back above 0.94](docs/images/chart_model_auc_by_strategy.png)

The two retraining policies track each other closely and finish in the same place, but they are not the same line: the drift triggered policy stays on the original model through the calm years, then catches up once the alerts turn red. The grey line is the cost of doing nothing. After the crash it never recovers, ending 0.17 below the retrained models.

### Drift was flagged before the losses arrived

![Line chart of Population Stability Index from 1996 to 2021 against green, amber and red bands. The index stays near zero until 2003, climbs past the red threshold and peaks at 1.66 in 2012, with the held back years shown as a separate dotted series](docs/images/chart_score_psi_over_time.png)

The score distribution sat flat in the green band for eight years, tipped to amber in FY2004 and crossed the red line in FY2005, two years before the crisis peaked. It never came back. A team watching this chart had a dated, unambiguous signal while there was still time to act.

The dotted series at the right is the three years held back for final evaluation. Measuring drift on them spends nothing, because the statistic needs no labels and picks no model, and it shows drift still widening through the pandemic rather than settling.

### What actually drifted

![Heatmap of PSI for 13 loan features from FY1996 to FY2018. Interest rate fields turn deep red from FY2009 onward](docs/images/chart_feature_psi_heatmap.png)

The three largest shifts are all interest rate fields, and they appear suddenly in FY2009: whether the rate is recorded at all, whether it is fixed or variable, and the rate itself. Their PSI jumps to around 18 and then stays flat, which is the signature of a reporting change rather than a change in borrowers. Drift monitoring cannot tell those two apart on its own, which is exactly why alerts need a human to read them.

### Where retraining paid off, and where it did not

![Bar chart of the AUC difference between the scheduled and never retrained models for each year. Bars are blue where retraining helped and red where it did not, rising above 0.18 from 2013 onward](docs/images/chart_auc_lift_from_retraining.png)

Blue bars are the 12 years where the retrained model beat the original, red bars the 3 where it was worse, the largest of those 0.048 in FY2009. The first eight years are flat at zero because label delay means no retrain is possible yet. From FY2013 the gain settles around 0.18 to 0.21, once crisis era loans are inside the training window.

### The failure AUC could not show

![Line chart of predicted against actual default rate by fiscal year. The two lines track closely until 2008, then the predicted line stays above 20% while the actual falls to 3 to 5%](docs/images/chart_calibration_over_time.png)

Until FY2008 the model's predicted default rate tracks the actual one within a couple of points. After the crisis it never comes back: from FY2010 onward it predicts 20 to 27% while the book actually defaults at 3 to 5%. The widest gap is FY2014, 26.7% predicted against 3.5% actual.

Its AUC that year was 0.7477, which looks survivable. That is the point. The model could still sort borrowers by risk; it had simply lost any idea of the level of that risk, because it learned on a pre crisis book that defaulted at 8% and never saw the recovery. Accuracy and calibration fail independently, and only one of them is visible on an AUC chart.

### The business context behind the drift

![Bar chart of the share of SBA loans charged off within five years, by fiscal year, peaking at 27.5% for FY2007 loans](docs/images/chart_default_rate_by_year.png)

Default rates on SBA 7(a) loans ran near 8% through the late 1990s, peaked at 27.5% for loans approved in FY2007, then settled between 3% and 5%. A model trained before this had no way to anticipate it.

**Why the pandemic years default less.** The chart above covers the monitoring years, FY1996 to FY2018. The three held back years sit lower still: 3.9% for FY2019, then 2.58% for FY2020 and 2.61% for FY2021. Both pandemic years are complete, because the five year outcome window runs from the end of the fiscal year and FY2021 closed on 30 September 2026, the date of this data extract. The share of loans with a known outcome is normal for both, 86.2% and 86.9% against 87.3% for FY2015, so the low rate is not missing data. Under the CARES Act the SBA paid six months of principal and interest on 7(a) loans, which kept many borrowers current. The years are kept in so the results still cover the pandemic.

## How it works

```mermaid
flowchart LR
    A["Raw loan records<br/>SBA · Freddie Mac · UCI"] --> B["Labels<br/>after the outcome window"]
    B --> C["Features<br/>known at origination"]
    C --> D["Baseline model<br/>trained on the earliest years"]
    D --> E["Yearly replay<br/>score · drift tests · alerts"]
    E --> F["Champion versus challenger<br/>retrain decision"]
    F --> G["Results JSON<br/>read by the dashboard"]
```

- **Labels respect the outcome window.** An SBA loan needs five years before anyone knows whether it was charged off, so a model retrained in FY2005 may only use loans approved up to FY2000. Nothing is trained on information that did not exist yet.
- **The split is fixed before anything runs.** The first five usable years train the baseline, the last three are held back and scored exactly once, and everything in between is monitoring.
- **Drift is measured three ways.** Population Stability Index on the score and on every feature, Kolmogorov Smirnov for numeric features, and chi-square for categorical ones. Every bin is defined by the reference distribution and the current period is counted into it, so a feature cannot score highly just for having more distinct values than the reference. Missing gets a bin of its own rather than being dropped. One of them sets the period's alert: a period turns red when the score PSI passes 0.25. Feature drift and any fall in AUC are reported next to it so a reviewer can see why, but they do not change the colour.
- **A new model has to earn its place.** Each challenger is trained on a rolling three year window and only replaces the champion if it beats it by at least 0.005 AUC and the 200 round bootstrap interval for that gain stays above zero. The year they are compared on is always one the champion was never trained on, otherwise the champion is scored on data it has already seen and the challenger is rejected unfairly.
- **Ranking and calibration are tracked separately.** Each period records AUC, Gini and KS for how well the model separates good from bad, and the predicted against actual default rate plus a Brier score for whether its probabilities are still set at the right level. A model can keep its ranking while its probabilities drift, and only the second set of numbers shows it.
- **Drift is tracked on the held back years too, without spending them.** PSI needs no labels and selects nothing, so the replay covers the final evaluation years and the dashboard shows them as a separate marked series. The retraining policies never see them, so those years remain scored exactly once by an already fixed model.
- **Results are written to JSON, and the dashboard only reads them.** The app never retrains, so what you see is exactly what the pipeline produced.

<details>
<summary><b>Method details</b></summary>

| Setting | Value |
|---|---|
| Models | Logistic Regression and HistGradientBoosting, tuned with time ordered cross validation, with categorical columns declared to the model rather than encoded as numbers |
| Winning model | HistGradientBoosting on both real datasets |
| Random seed | 42, fixed everywhere |
| SBA features | 7 numeric and 8 categorical, 15 total, all known at origination. The secondary market flag is excluded because it is settled after approval |
| SBA outcome window | 5 years |
| Freddie Mac outcome window | 24 months, default is 90 or more days delinquent or a credit related zero balance |
| Reference window | First 5 usable years |
| Final evaluation | Last 3 usable years, scored once |
| Rolling retrain window | 3 years |
| Promotion threshold | 0.005 AUC **and** a 200 round bootstrap interval above zero |
| PSI bins | 10, cut on the reference quantiles for both features and scores, with missing as an extra bin |
| Alert rule | Score PSI only: green below 0.10, amber 0.10 to 0.25, red above 0.25 |
| Rare category grouping | Categories below 0.5% of the training window are folded into Other, fitted inside each cross validation fold |
| Cost assumption | A missed default is treated as 5 times more costly than a false alarm |

**Where the two retraining policies separate.** On SBA the score stays green for FY1996 to FY2003 and amber in FY2004, so the drift triggered policy leaves the baseline alone for nine years and then retrains through the red run from FY2005. It reaches the same final champion, `gbm_FY2009-2011`, and the same 0.9218 as the yearly schedule, from 12 promotions instead of 13. During monitoring it averages 0.8723 against the schedule's 0.8740, a gap of 0.0017 — the price of waiting.

**Freddie Mac behaves the same way, on a different shape of drift.** Its score stays green from 2004 to 2008, turns red from 2009 and peaks at 1.45 in 2020. The trigger makes 11 attempts against the schedule's 14, promotes 8 against 9, and finishes on the same champion `gbm_FY2014-2016` with the same 0.7777 on the untouched 2021 to 2023 years. Retraining is worth less here than on SBA, 0.0123 of AUC rather than 0.17, because mortgage drift in this window is gentler and the 24 month outcome window keeps the training data much fresher.

**Calibration drifts further than accuracy, and earlier.** On SBA the untouched model holds its AUC between 0.63 and 0.77 after the crisis while its predicted default rate runs at 20 to 27% against an actual 3 to 5%. On Freddie Mac the gap runs the other way during the crisis: it understated risk by 4.99 points on 2007 vintages. Ranking survives shocks that calibration does not.

</details>

## Data

| Dataset | Source | Period | Size | Terms |
|---|---|---|---|---|
| SBA 7(a) FOIA | [data.sba.gov](https://data.sba.gov/dataset/7a-504-foia) | FY1991 to 2021 | 1,667,271 loans in usable years, 1,461,925 with a known outcome | Public record, free to download |
| Freddie Mac Single Family Loan Level | [freddiemac.com](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) | 1999 to 2023 | 1,250,000 sample loans, 50,000 per vintage | Registration required, internal use only, no redistribution |
| UCI Default of Credit Card Clients | [UCI repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | 2005, Taiwan | 30,000 clients | Open, downloaded automatically |

No raw data and no trained model files are stored in this repository. Freddie Mac's terms do not allow redistribution, so only code and aggregated results are committed. Everything the dashboard shows comes from the JSON files in `reports/`, which are small enough to version.

The UCI dataset is used only as a controlled benchmark for the drift detectors, with drift injected deliberately so the detectors can be checked against a known answer. `SEX` and `MARRIAGE` are dropped from the model inputs, and `AGE` is monitored but never used as a feature.

## Tech stack

Python 3.14 · pandas · scikit-learn · SciPy · Plotly · Streamlit · pytest

## Run it locally

The dashboard reads the committed results, so it runs without any raw data.

```bash
git clone https://github.com/vamshidharsingh/credit-risk-model-drift-monitoring.git
cd credit-risk-model-drift-monitoring
```

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
streamlit run streamlit_app.py
```

```bash
pytest tests/ -v
```

To regenerate the results from scratch you need the raw data in `data/`, then run each pipeline. Each one writes its own JSON into `reports/`.

```bash
python -c "from drift.sba.benchmark import run_sba_benchmark; run_sba_benchmark()"
```

```bash
python -c "from drift.freddie.benchmark import run_freddie_benchmark; run_freddie_benchmark()"
```

```bash
python -c "from drift.uci.benchmark import run_uci_benchmark; run_uci_benchmark()"
```

## Project structure

```
credit-risk-model-drift-monitoring/
├── drift/
│   ├── config.py          All settings, thresholds and paths in one place
│   ├── features.py        Feature engineering, origination time fields only
│   ├── pipeline.py        Training pipelines for both model families
│   ├── drift.py           PSI, KS and chi-square detection
│   ├── replay.py          Walks the model forward through the monitoring years
│   ├── retrain.py         Champion and challenger logic for the three policies
│   ├── label_delay.py     Enforces that no future information is used
│   ├── splits.py          Fixed time ordered reference, monitoring and evaluation split
│   ├── metrics.py         AUC, calibration and cost sensitive thresholds
│   ├── charts.py          Shared Plotly styling
│   ├── sba/               SBA 7(a) loader, labels and full pipeline
│   ├── freddie/           Freddie Mac loader, labels and full pipeline
│   └── uci/               UCI loader and the synthetic drift benchmark
├── streamlit_app.py       The dashboard
├── reports/               Pipeline output as JSON, read by the dashboard
├── docs/
│   ├── decisions.md       Every design decision and the reasoning behind it
│   └── images/            Screenshots used in this README
├── tests/                 78 tests covering drift maths, labels, splits and retraining
└── WALKTHROUGH.md         The same story in plain English, for non specialists
```

## Limitations and next steps

- **The alert watches the model's output, and feature drift can run ahead of it.** The feature view is on the dashboard and reported per period, but it does not set the alert colour. A second, separately reported feature trigger would catch the cases where inputs move before scores do.
- **The model is never recalibrated, only retrained.** Retraining fixes the probability level as a side effect of refitting. A cheaper and faster response to pure calibration drift would be to rescale the existing model's probabilities and leave its ranking alone, which this project does not attempt.
- **The largest SBA drift signal is a reporting change, not borrower behaviour.** The interest rate fields shift in FY2009 and then sit flat, which is how a change in record keeping looks. The pipeline scores it the same as a real population shift, so separating the two still needs a human reading the feature level alerts.
- **Freddie Mac uses the public sample files, not the full dataset.** The sample is a 1 in 20 draw, so small year to year movements carry more noise than they would on the full book.
- **Retraining only ever uses a rolling three year window.** Longer windows, sample weighting and online updating would all be worth comparing, and the framework is set up to take them.

## Author

**Vamshidhar Singh**

[GitHub @vamshidharsingh](https://github.com/vamshidharsingh) · [LinkedIn](https://www.linkedin.com/in/vamshidhars1/) · [Live dashboard](https://credit-risk-model-drift-monitoring-fmb7ghdtzj7xhhu9lx4pqm.streamlit.app/)
