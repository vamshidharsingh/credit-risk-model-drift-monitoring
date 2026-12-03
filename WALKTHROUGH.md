# Walkthrough

Everything this project does, in order, in plain words first and then in technical detail. The last part, [Questions an interviewer will ask](#13-questions-an-interviewer-will-ask), works through the questions this project tends to attract and answers each one with the numbers from this repository.

The dashboard itself is live at **[credit-risk-model-drift-monitoring-fmb7ghdtzj7xhhu9lx4pqm.streamlit.app](https://credit-risk-model-drift-monitoring-fmb7ghdtzj7xhhu9lx4pqm.streamlit.app/)**.

If you want the short version, read the [README](README.md). If you want the reasoning behind a specific choice, read [docs/decisions.md](docs/decisions.md). This file sits in between and is meant to be read start to finish.

## Contents

[1. What this project is](#1-what-this-project-is) · [2. The problem](#2-the-problem) · [3. The three datasets](#3-the-three-datasets) · [4. From raw records to a label](#4-from-raw-records-to-a-label) · [5. Splitting time](#5-splitting-time) · [6. Features](#6-features) · [7. The baseline models](#7-the-baseline-models) · [8. Measuring drift](#8-measuring-drift) · [9. The replay](#9-the-replay) · [10. Retraining](#10-retraining) · [11. Results](#11-results) · [12. Reading the dashboard](#12-reading-the-dashboard) · [13. Questions an interviewer will ask](#13-questions-an-interviewer-will-ask) · [14. Limitations](#14-limitations-and-what-i-would-do-next) · [15. Running it](#15-running-it-yourself) · [16. Where things live](#16-where-things-live-in-the-code)

## 1. What this project is

A credit risk model is trained once and then used for years. This project asks a question that most portfolio projects skip: what actually happens to that model over time, and what is each possible response worth?

To answer it, a probability of default model is trained on the earliest years of real lending data, then replayed forward one year at a time through decades of later loans. At each step the system measures how far the new data has moved from the training data, raises an alert, and decides whether to retrain. Three policies are compared on the same timeline: never retrain, retrain every year, and retrain only when an alert turns red.

The output is a Streamlit dashboard and a set of JSON result files. Nothing is simulated except one deliberate benchmark, described in section 4.

## 2. The problem

A lender approves loans using a model trained on the past. Then the world moves. Interest rates change, a recession arrives, lending standards tighten, the paperwork itself gets redesigned. The model does not know any of this. It keeps returning scores that look just as confident as they did on day one.

The gap between the data a model was trained on and the data it now sees is called **drift**. Drift is dangerous precisely because it is quiet. The model does not crash or throw an error. It simply gets worse at the one thing it was bought to do, and the first hard evidence usually arrives as losses, long after the drift began.

Two kinds matter here:

- **Data drift**, where the inputs change. Borrowers get older, loan sizes grow, a field that was always blank starts being filled in.
- **Concept drift**, where the relationship between inputs and outcome changes. A credit score of 700 meant something different in 2006 than it did in 2010.

PSI and the other tests in this project detect data drift directly. Concept drift shows up indirectly, as the model's accuracy falling while the inputs look stable.

## 3. The three datasets

| Dataset | What it is | Period | Size | Role here |
|---|---|---|---|---|
| SBA 7(a) FOIA | US small business loans partly guaranteed by the Small Business Administration | FY1991 to FY2021 | 1,976,761 records, 1,498,288 usable | Primary. The full drift replay runs on this. |
| Freddie Mac Single Family Loan Level | US residential mortgages, the public sample files | 1999 to 2023 | 1.25M sample loans | Second real dataset. Confirms the findings are not an artefact of one book. |
| UCI Default of Credit Card Clients | 30,000 Taiwanese credit card customers, 2005 | one 6 month window | 30,000 | Controlled benchmark. Drift is injected deliberately so the detectors can be tested against a known answer. |

Using two real datasets rather than one is deliberate. The SBA result turns out to be extreme, with drift in every single period. Without a second dataset there would be no way to tell whether that says something about drift in general or something about SBA specifically. It turns out to be the latter, and that comparison is the most interesting finding in the project.

Raw data is never committed. Freddie Mac's terms allow internal use only and forbid redistribution, so the repository holds code and aggregated JSON results and nothing else.

## 4. From raw records to a label

A model needs a yes or no outcome for every loan. Getting that right is most of the work, and it is where quiet mistakes do the most damage.

### SBA

A loan counts as a **default** if it was charged off within five years of approval. It counts as a **non default** if it was paid in full, or if it is marked exempt and five or more years have passed without a charge off.

Three groups are removed rather than labelled:

- **Cancelled** loans, 245,627 of them. They were never funded, so they could not default. Leaving them in would drag the measured default rate down.
- **Committed or undisbursed** loans, 21,523. Same reasoning.
- **Censored** loans, 211,323. These are recent exempt loans where the five year window has not finished, so the outcome is genuinely unknown. Treating an unknown as a non default would be the single easiest way to make this project quietly wrong.

That leaves **1,498,288 labelled loans, of which 136,583 defaulted, a rate of 9.12%**.

A charge off that happens after the five year window is treated as a non default for that window. This is a choice, not a law: the window has to end somewhere, and moving it would change the numbers.

### Freddie Mac

A loan counts as a default if, within 24 months of the first payment date, it either reaches 90 or more days delinquent or exits with a zero balance code of 02, 03, 09 or 15. Those four codes are third party sale, short sale or charge off, REO disposition, and note sale, all credit events.

Code 01, prepaid or matured, is a voluntary exit and is not a default. Codes 06 and 96, repurchase and defect settlement, are excluded entirely: they mean the loan was bought back because of an underwriting defect, which is a problem between the seller and Freddie Mac rather than a borrower failing to pay.

Pandemic forbearance is counted and reported but does not change the definition.

### UCI

This dataset has no time dimension, so it cannot be replayed. Instead it is used as a test rig. 12,000 records form a reference set, a model is trained on them, and then 20 synthetic periods are drawn from the remaining 18,000 with drift injected at a controlled intensity, running through four phases of five periods each: mild, moderate, severe and recovery.

Because the true amount of drift in each period is known by construction, this is the only place in the project where detector behaviour can be checked against ground truth.

Two features are deliberately dropped from the model inputs, `SEX` and `MARRIAGE`, because using protected characteristics in a credit decision is not acceptable practice. `AGE` is kept but monitored only: it is watched for population shift and never fed to the model.

## 5. Splitting time

One rule, applied identically to both real datasets:

- the **first five usable years** train the baseline
- the **last three usable years** are held back and scored exactly once at the very end
- **everything in between** is the monitoring window

| | Reference | Monitoring | Final evaluation |
|---|---|---|---|
| SBA | FY1991 to FY1995 | FY1996 to FY2018 (23 years) | FY2019 to FY2021 |
| Freddie Mac | 1999 to 2003 | 2004 to 2020 (17 years) | 2021 to 2023 |

"Usable" means the outcome window has finished. For SBA that rules out FY2022 onward, because as of the data extract date of 30 September 2026 those loans have not had their full five years.

The split is fixed in code before any results exist, and the final evaluation years are never used to pick a model, tune a threshold or choose a strategy. They exist to answer one question once: given whatever model each policy ended up with, how good is it on years nobody looked at?

This matters more than it sounds. If you tune anything against your test set, even by glancing at it and trying something else, your reported number stops being an estimate of future performance and becomes a description of the past.

## 6. Features

15 features for SBA, all of them known at the moment the loan is approved. Nothing that becomes known later can be used, because in production it would not exist yet.

**7 numeric:** gross approval amount, SBA guaranteed amount, term in months, initial interest rate, jobs supported, SBA guarantee share (derived), and a missing indicator for the interest rate.

**8 categorical:** business type, project state, revolver status, business age, processing method, collateral indicator, fixed or variable rate indicator, and NAICS sector (the first two digits of the industry code, derived).

### One field deliberately left out

The dataset has a `SoldSecMrktInd` column recording whether the lender sold the guaranteed portion of the loan on the secondary market. It is tempting, and it is not a feature, because that sale happens *after* approval. A model scoring a live application cannot know it.

The numbers say the same thing. Its "N" category carries a **55.7% default rate** against a book-wide 7.8%, on only 11,046 of 1.46 million loans. A field where one rare value is seven times the base rate is behaving like an outcome, not like an application form entry.

Removing it also made the model *better*, by 0.005 to 0.019 AUC across the monitoring years. That is the useful lesson: this particular leak was not inflating the score, it was adding noise the model had to work around. Leakage is worth hunting on principle, not only when it flatters you.

### Other details worth knowing

- **Missing indicators carry real information.** `interest_rate_missing` turns out to be the single largest drift signal in the whole project. Whether a field was recorded is itself known at approval, so unlike the secondary market flag it is a fair input.
- **Rare categories are grouped.** Any category below 0.5% of the training rows becomes "Other". Critically, that grouping is fitted **inside each cross validation fold**, on that fold's training years only. Fitting it once across the whole reference window first would let the validation years shape the grouping and quietly flatter the cross validated score. A category never seen in training also becomes "Other" at scoring time, which stops the pipeline breaking when a new state or industry code appears.
- **The model is told which columns are categorical.** Ordinal encoding on its own would leave the gradient booster reading a state code as a quantity, able to split only on ranges of an arbitrary ordering. The categorical positions are passed to the model so it splits on subsets of categories instead. Unknown and missing categories become NaN, which it treats as missing rather than as another category.
- **Numeric blanks are filled with 0 after the indicator is created.** The indicator holds the information; the 0 is just a placeholder that keeps the gradient boosting binning from failing on a column that is entirely blank.

Freddie Mac uses 21 features on the same principle: 10 numeric (credit score, original and combined loan to value, debt to income, interest rate, unpaid balance, loan term, mortgage insurance percentage, number of units, number of borrowers), 5 missing indicators, and 6 categorical fields (first time homebuyer, occupancy status, origination channel, property state, property type, loan purpose).

## 7. The baseline models

Two models are trained on the reference years, with time ordered cross validation, meaning every validation fold is later in time than the data used to fit it. Shuffled cross validation would let the model learn from the future and would flatter the result.

Preprocessing is fitted inside each fold, not before them, so the validation year never influences the rare category grouping applied to it.

**SBA, scored on FY1996, the first monitoring year:**

| Model | Cross validated AUC | AUC on FY1996 | Predicted default rate | Actual | Gini | KS | Brier |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8655 | 0.8882 | 8.34% | 8.13% | 0.7763 | 0.6260 | 0.04956 |
| Gradient Boosting | 0.9472 | **0.9533** | 8.18% | 8.13% | 0.9065 | 0.7877 | 0.04028 |

**Freddie Mac, scored on 2004:**

| Model | Cross validated AUC | AUC on 2004 | Predicted default rate | Actual | Gini | KS | Brier |
|---|---|---|---|---|---|---|---|
| Logistic Regression | **0.8489** | 0.8067 | 0.75% | 1.48% | 0.6133 | 0.4899 | 0.01444 |
| Gradient Boosting | 0.8422 | 0.8054 | 0.90% | 1.48% | 0.6109 | 0.4800 | 0.01428 |

Two things worth saying plainly rather than glossing over.

**Gradient boosting wins on SBA and does not on Freddie Mac.** On SBA it is ahead by about 8 points of cross validated AUC, which is decisive. On Freddie Mac the two are within 0.007 of each other and logistic regression is marginally ahead. The gradient booster is still the model carried through the replay on both, for consistency of comparison across datasets, and because the gap is well inside the noise of a five fold estimate. If the goal were the best mortgage model rather than a comparable drift study, that choice would deserve rerunning. Logistic regression is kept and reported throughout anyway, because in regulated credit decisioning explainability is sometimes worth more than accuracy.

**Calibration at baseline is good on SBA and poor on Freddie Mac.** On SBA both models land within a quarter of a point of the true 8.13%. On Freddie Mac both understate: 0.75% and 0.90% against an actual 1.48%, so the model is predicting roughly half the defaults that occur. That is a real weakness in the Freddie Mac baseline, visible only because predicted against actual is tracked, and it is why section 8 treats calibration as a first class measure rather than a footnote.

A cost sensitive decision threshold is also computed, on the stated assumption that a missed default costs five times as much as wrongly declining a good loan: 0.15 for the SBA gradient boosting model, 0.13 for SBA logistic regression. That five to one ratio is an assumption, clearly labelled as such, not something measured from the data.

## 8. Measuring drift

Three tests run at every monitoring period.

### Population Stability Index

PSI is the standard drift measure in credit risk. The idea is simple: chop the reference distribution into 10 bins, see what share of the reference fell into each, see what share of the new data falls into each, and add up the differences.

A PSI of 0 means the two distributions are identical. The conventional reading is below 0.10 nothing is happening, 0.10 to 0.25 something is happening, above 0.25 act.

Three implementation details that matter, and the first one is the whole ballgame.

- **The bins must be cut on the reference distribution, including for the score.** An earlier version of this project split the model's scores into ten equal slices between 0 and 1. That looks reasonable and is badly wrong for a default model, because the scores are not spread over [0, 1] at all: on the Freddie Mac reference years **98.6% of them sit below 0.10**, with a median of 0.0038. Nine of the ten slices were therefore nearly empty, both the reference and the current share of the first bin sat around 0.98, and the statistic could barely move however far the scores shifted. Freddie Mac read as perfectly stable for seventeen straight years, and three separate years returned an identical value to four decimal places, which is the giveaway that a metric has stopped measuring. Cut on reference quantiles instead, every bin carries an equal share of the reference and a shift anywhere in the distribution registers. The same seventeen years then show eleven red and one amber. **If you take one thing from this project, take that: a drift metric that never fires is not reassurance, it is a thing to go and check.**
- **The bins come from the reference and nothing else.** The current period is counted into those bins; it never creates one. If it could, a feature would score a large PSI simply for containing more distinct values than the reference, which is a property of the sample rather than of the drift. This caught a second bug: the UCI benchmark adds Gaussian noise to every numeric column, so an ordinal code like education level arrives as 600 distinct floats. Taking the union of reference and current values as the bins gave each perturbed reading a bin of its own, and every feature read deep red in every period while the score PSI sat at 0.03.
- **A low cardinality reference gets one bin per value, with edges at the midpoints between them.** Matching on exact equality would put a reading of 2.37 in a bin by itself rather than in the bin for 2, which is the mistake above. Midpoints put it where it belongs.
- **A constant reference gets two bins: equal to that value, and not.** `interest_rate_missing` is 1 for every single reference loan. Quantile binning collapses on a constant column and reports no drift forever, silently missing the largest real signal in the dataset.
- **Numeric features otherwise use quantile bins,** so skewed distributions like loan amount do not end up with nine empty bins and one full one.

A fourth detail, which took two attempts to get right: **missing values get a bin of their own.**

The first version dropped blanks before binning. That sounds harmless and throws away the biggest real signal in the SBA data, because "this field was never recorded and now always is" is exactly the kind of shift PSI exists to catch, and it cannot be seen if the blanks are gone. Worse, the modelling frame fills numeric blanks with 0 so the gradient booster can bin a column that is empty in the reference years — which means a missing interest rate and a genuine 0% rate looked identical to the drift code.

Both are fixed. Missing is its own bin and contributes to the sum, and feature drift is now measured on the frame *before* that fill, so a blank is a blank. The model still sees the filled version; only the monitoring sees the raw one.

One honest limit remains, and it is a property of PSI rather than of this implementation: when a bin empties out completely the share is floored at 0.0001 to keep the logarithm finite, which caps any single bin's contribution. With ten bins that puts a ceiling near 18.4 on the statistic. A value at that ceiling means "these two distributions barely overlap", not a magnitude to read literally. Giving missing its own bin makes the number more honest; it does not and cannot remove the ceiling.

### Kolmogorov Smirnov and chi-square

PSI is a summary, and summaries hide things. KS is run on numeric features and reports the largest gap between the two cumulative distributions. Chi-square is run on categorical features and tests whether the category mix has changed more than chance would explain. Together they catch shapes of change that a binned summary can smooth over.

### Discrimination is not calibration

Everything above watches the inputs and the score distribution. None of it answers the question a lender actually needs answered: **when the model says 5%, do 5% of them default?**

Those are two different properties and they fail independently.

| | What it asks | How it is measured here |
|---|---|---|
| Discrimination | Does the model put riskier borrowers above safer ones? | AUC, Gini (2 x AUC - 1), KS |
| Calibration | Are the probabilities set at the right level? | Predicted against actual default rate, Brier score, a ten bin reliability table |

A model can hold its ranking perfectly while its probabilities drift far from reality. That is exactly what happens when the underlying default rate moves: the ordering of borrowers survives, so AUC looks respectable, but every predicted probability is now too low. A lender pricing off those numbers underprices the whole book, and AUC would never have told them.

So each period stores Gini, KS, PR-AUC, Brier and the predicted against actual default rate alongside the drift statistics, and the dashboard plots predicted against actual over time on every dataset. PR-AUC earns its place because defaults are rare: with an 8% base rate, AUC can look healthy while the precision of the top of the ranking is poor, and PR-AUC is the measure that notices.

### Turning the numbers into one alert

One measure sets the colour of a period: the score PSI, the distance between the model's output distribution this period and its output on the reference years.

| Alert | Score PSI | What it means |
|---|---|---|
| Green | below 0.10 | the model is scoring a population it recognises |
| Amber | 0.10 to 0.25 | a noticeable shift, worth watching |
| Red | above 0.25 | a large shift, the model is scoring a different population |

Feature level drift and any fall in AUC are still measured every period and shown on the dashboard beside the alert. They do not set it.

That is a deliberate choice and it is worth explaining, because an earlier version of this project took the worst of three triggers: score PSI, a count of how many individual features had drifted, and whether AUC had dropped by 0.02. It is a defensible design and it has one serious practical flaw. A red badge could mean three different things, and the person reading it could not tell which. A model whose scores have shifted badly needs a retrain. Three unrelated columns changing shape might need nothing at all. Collapsing those into one colour makes the colour useless for deciding anything.

One measure means one meaning. The others are still on the page for the person who wants to know why.

The cost of that choice is real and is recorded in `docs/decisions.md`: Freddie Mac's score PSI never exceeds 0.058, so under this rule it never leaves green. Section 9 covers what that does to the Freddie results.

## 9. The replay

Starting at the first monitoring year, the baseline model scores that year's loans, the three drift tests run against the reference distribution, an alert is raised, and the process moves to the next year. The model is never updated during the replay itself; updating is the job of the retraining policies in section 10.

On SBA the 23 monitoring years come back **8 green, 1 amber, 14 red**, and the shape of that sequence is the point:

| Years | Score PSI | Alert |
|---|---|---|
| FY1996 to FY2003 | 0.004 rising to 0.092 | green |
| FY2004 | 0.140 | amber |
| FY2005 onward | 0.258 rising to a peak of 1.657 in FY2012 | red |

The model's output holds steady for eight years, tips in FY2004 as the housing boom changes who is borrowing, and goes red in FY2005 without ever recovering.

Underneath that calm start, the inputs had already moved a long way. In FY1996 the score PSI is 0.0033, about as settled as a number can be, yet four features are already past the red threshold and `sba_guaranteed_pct` has a PSI of 4.84. The guarantee share of SBA loans had changed almost immediately; the model's output barely noticed, because the feature carries little weight in its decisions.

**That gap between a moving input and a steady output is the single most useful lesson in this project.** It is also the reason the feature level view is still on the dashboard even though it no longer sets the alert. Score drift tells you the model's behaviour has changed. Feature drift tells you the world has changed. They are different questions and the second one is often early.

Freddie Mac shows the same shape on a different timetable: **5 green, 1 amber, 11 red**. It stays green from 2004 to 2008, turns red in 2009 as the crisis reshapes the book, and peaks at 1.4482 on 2020 vintages. Its AUC slides from 0.8054 in 2004 to 0.6819 by 2019, and default rates swing from 0.65% to 6.19% on 2007 vintages.

There is some history here worth keeping. An earlier version of this project reported Freddie Mac as green in all seventeen years, and that was written up as a genuine finding: proof that score based monitoring can be blind to drift that lives in the inputs. It was not a finding, it was the binning bug in section 8. The lesson survives in a more useful form — a drift detector that never fires is a thing to go and check, not a thing to write up.

## 10. Retraining

### The label delay problem

You cannot retrain on loans whose outcome you do not know yet, and with a five year outcome window you do not know an SBA loan's outcome for five years.

Concretely: to retrain at year Y you need four years of known labels, three to train on and one held out to compare against. With the five year window, at year Y the most recent known year is Y minus 6. So the earliest possible retrain is **FY2000**, and even then it trains on FY1991 to FY1994 data, which is six years stale before it is deployed.

This is not a limitation of the project, it is the actual constraint every credit risk team lives with, and ignoring it is the most common way these analyses end up over optimistic. The practical consequence is that the model has to survive FY1996 to FY1999 on its own, with no possibility of help.

Freddie Mac's 24 month window makes this much less painful, which is part of why its results are less dramatic.

### Champion and challenger

Retraining does not mean replacing. At each opportunity:

1. Train a **challenger** on a rolling 3 year window of the most recent data with known labels.
2. Score both the current **champion** and the challenger on a held out year neither was trained on.
3. Bootstrap the AUC difference 200 times to get a confidence interval.
4. Promote the challenger only if it clears **both** bars: it beats the champion by at least **0.005 AUC**, and the bootstrap interval for that gain stays above zero.

Step 4 is the point. Without it you swap models on noise, and every swap in a real organisation costs validation, documentation and sign off. On SBA this rule rejected the challenger 4 times out of 17.

Step 2 matters as much and is easier to get wrong. The held out year has to be one the **champion** has never trained on, not merely one the challenger has not. Score a model on a year inside its own training window and it will look stronger than it is, and the challenger gets rejected for no good reason. Early in the SBA replay every year with settled labels is still part of the baseline's FY1991 to 1995 training data, so no fair comparison exists at all and the attempt is skipped rather than faked.

The retrained models reuse the baseline's hyperparameters rather than re-tuning. With only three years in the window there are just two cross validation folds available, which is far too thin for a meaningful search, and tuning on it would mostly fit noise.

### The three policies

- **Never retrain.** Keep the original model forever. The control group.
- **Scheduled.** Attempt a retrain every year, regardless of what the monitoring says.
- **Triggered by drift.** Attempt a retrain only when the alert is red.

## 11. Results

### SBA 7(a)

| Policy | Attempts | Promotions | Mean AUC, monitoring | AUC on the held back years |
|---|---|---|---|---|
| Never retrain | 0 | 0 | 0.8155 | 0.7504 |
| Scheduled | 17 | 13 | 0.8740 | **0.9218** |
| Triggered by drift | 14 | 12 | 0.8723 | **0.9218** |

The untouched model falls from 0.9533 on FY1996 to a low of 0.6296 on FY2010 and limps back to 0.7635 by FY2018. On the three held back years the gap is **0.1714 AUC**, about a fifth of the retrained model's sorting power.

The comparison between the two retraining policies is the useful result: **triggering on alerts reached exactly the same final accuracy as retraining every year, using 12 promotions instead of 13.** Both finish on the same model, `gbm_FY2009-2011`, and both score 0.9218 on the held back years. The trigger pays a tiny price while monitoring, 0.8723 against 0.8740, because it leaves the baseline alone through the green years while the schedule has already started retraining.

Three honest wrinkles:

- **Even retraining does not save you during the crisis.** Through FY2006 to FY2010 the retrained models still sit in the 0.63 to 0.80 range, because the rolling window is training on pre crisis data while the crisis is happening. No retraining policy can learn a regime that has not yet produced labels. Recovery arrives from FY2011, when crisis era loans finally enter the training window.
- **Retraining is actively worse in three years**, FY2007 to FY2009, the worst being 0.048 down in FY2009. A model refreshed on 2003 to 2005 data is worse on crisis loans than the older one, because it has learned a boom that has just ended.
- **The rejections** fall at FY2002, FY2004, FY2007 and FY2008 for the schedule; the trigger is not running in 2002 or 2004, so it only rejects at FY2007 and FY2008.

### Freddie Mac

| Policy | Attempts | Promotions | Mean AUC, monitoring | AUC on the held back years |
|---|---|---|---|---|
| Never retrain | 0 | 0 | 0.7927 | 0.7654 |
| Scheduled | 14 | 9 | 0.7915 | **0.7777** |
| Triggered by drift | 11 | 8 | 0.7919 | **0.7777** |

The same result, on a second real dataset with a different shape of drift. The trigger makes 11 attempts against the schedule's 14, promotes 8 against 9, finishes on the same champion `gbm_FY2014-2016`, and scores the same 0.7777 on the untouched 2021 to 2023 years.

Two datasets reaching the same conclusion independently is what makes the recommendation worth stating: **retrain when the monitoring tells you to, not on the calendar.** You land in the same place and do it less often.

The effect of retraining is much smaller here than on SBA, 0.0123 of AUC rather than 0.17. Two reasons, both worth understanding. The 24 month outcome window means a Freddie Mac model is only two years stale when it retrains, against six years for SBA. And the mortgage book did not undergo a structural reporting change the way SBA did in FY2009. The worst year is 2019 at 0.6819.

### UCI benchmark

Baseline AUC **0.755, five fold cross validated**. The in-sample figure on the reference rows is 0.819, and it is reported but not used for anything: a model graded on the rows it was fitted on is not a baseline. Every AUC drop here is measured from 0.755.

Across 20 synthetic periods of injected drift the alerts come back **1 green, 2 amber, 17 red**, and the order is what matters:

| Period | Injected intensity | Score PSI | Alert |
|---|---|---|---|
| P1 | 0.1 | 0.0286 | green |
| P2 | 0.2 | 0.1249 | amber |
| P3 | 0.3 | 0.3515 | red |
| P11 to P15 | 1.8 to 3.0, the severe phase | up to 3.3754 | red |
| P19 | 1.0, winding back down | 0.2582 | red |
| P20 | 0.5, lowest of the recovery phase | 0.1664 | amber |

Drift is injected deliberately and at known strength, so a working detector should stay quiet at the mildest level, escalate as the injection grows, and come back down as it is wound off. It does exactly that: green at 0.1, amber at 0.2, red from 0.3 through the severe phase, and back to amber by the final recovery period. That round trip is the sanity check the benchmark exists for.

One honest wrinkle about the feature heatmap on this dataset. The injection adds `intensity × standard deviation` to every row of every numeric column, and the monetary columns are heavily zero inflated: 13.5% of BILL_AMT6 values are exactly zero and its standard deviation is 60,231. So even the mildest setting shifts that entire spike by about 6,000 and across several bin boundaries, which is genuine drift by construction and reads as a large feature PSI. The ordinal columns, where a 0.1 shift is a tenth of a category, behave as you would expect: education level reads 0.011 in period 1. A more realistic synthetic drift for money would be multiplicative rather than additive, so the zero spike survives the shift. That is a change to the benchmark's design rather than a defect, and it is left alone and written down instead.

### Monitoring the years you held back

The final evaluation years are scored exactly once by a model that was already fixed, which is what makes them a fair test. That rule is about *model selection*: nothing about those years may influence which model you end up with.

Measuring drift on them breaks none of it. PSI needs no labels and chooses nothing, so the drift replay runs across the held-back years as well and the dashboard plots them on the Score PSI charts as a separate, marked series. The retraining policies still iterate only the monitoring window, so no challenger is ever trained or promoted because of a held-back year.

The practical gain is that the most recent vintages, the ones carrying COVID and the 2022 rate rises, appear on the chart a reader looks at first, instead of being invisible until the final evaluation table.

It was worth doing. On SBA the held-back years are red at 1.31, 1.58 and 1.79, so drift keeps widening through the pandemic and the untouched model ends further from the book than at any monitored point. Freddie Mac shows the more interesting shape: 2021 red at 1.33, then 2022 and 2023 back to amber at 0.23 and 0.16. The mortgage book lurches on the COVID vintages and then settles towards the reference as rates normalise. A monitoring window that stopped at 2020 would have caught the lurch and missed the recovery, which is the half that tells you whether to act.

## 12. Reading the dashboard

Seven tabs.

| Tab | What to look at |
|---|---|
| **Overview** | Headline cards and the alert timeline: eight green years, one amber, then red from FY2005 on. The default rate chart shows the crisis spike to 27.5% on FY2007 loans. |
| **Drift Analysis** | Score PSI against the alert bands, the feature PSI heatmap, baseline AUC decay, and the calibration chart. The heatmap is where you see interest rate fields turn deep red from FY2009. The calibration chart is where you see the model keep its ranking while its probabilities go badly wrong. |
| **Model Performance** | The key chart. Grey never recovers; the two retrained lines climb back above 0.94 and finish together. The thick grey underlay and the dashed trigger line are drawn so overlapping policies stay visible. Below it, every retrain attempt with its bootstrap interval and the promote or reject decision. |
| **Strategy Comparison** | The summary table, the held back year results, and the AUC lift bars. |
| **Freddie Mac** | The whole pipeline again on mortgages: green through 2004 to 2008, red from 2009, and the same conclusion about retraining policy reached independently. |
| **UCI Benchmark** | The synthetic drift test, with the injected intensity shown against what the detector reported. |
| **About** | Method, thresholds and dataset summary. |

## 13. Questions an interviewer will ask

### On the modelling

**Why AUC rather than accuracy?**
The default rate is about 9%, so a model that predicts "no default" for everyone scores 91% accuracy and is worthless. AUC asks a question that survives class imbalance: given one loan that defaulted and one that did not, how often does the model rank the defaulter as riskier? 0.50 is a coin toss, 1.00 is perfect.

**Why gradient boosting over logistic regression?**
On SBA it is worth about 8 points of cross validated AUC, 0.9472 against 0.8655. On Freddie Mac it is worth nothing: the two are within 0.007 and logistic regression is marginally ahead, which the walkthrough says rather than hides. The booster is carried through both replays for a like for like comparison. Logistic regression is still trained and reported, because in regulated credit decisioning explainability is sometimes worth more than accuracy, and a reviewer will want to know you understand that rather than reaching for the strongest model by reflex.

**Is the model calibrated, or just good at ranking?**
Both are tracked separately, every period, because they fail independently. Ranking is AUC, Gini and KS; calibration is the predicted against the actual default rate, plus a Brier score and a ten bin reliability table. The dashboard plots predicted against actual over time for all three datasets. A model can hold its ranking while its probabilities drift far below reality, which is what happens when the base rate moves, and a lender pricing off those probabilities would underprice the whole book without AUC ever flinching.

**Why treat the categorical fields as categorical rather than just encoding them?**
Because an ordinal code is a lie about the data. Encode fifty states as 0 to 49 and leave the model to read that as a number, and it can only split on ranges of an ordering that means nothing. The categorical positions are passed to the gradient booster so it splits on subsets of categories instead, which is what the field actually is. Unknown and missing values become NaN, which it treats as missing rather than as a fifty first state.

**Where exactly is your preprocessing fitted?**
Inside each fold, not before them. Rare category grouping is fitted on that fold's training years and applied to its validation year, and then once more on the whole reference window for the final model. Fitting it once up front is the common shortcut, and it lets the validation years influence the grouping and nudges the cross validated score upward. It is unsupervised so the effect is small, but small and invisible is the worst kind.

**How did you choose the decision threshold?**
From an explicit cost assumption, that a missed default costs five times a wrongly declined good loan, which gives 0.15. Sensitivities at three to one and ten to one are also computed. The ratio is an assumption and is labelled as one, because in a real engagement that number comes from the business, not from the data.

### On preventing leakage

**How do you know there is no look ahead?**
Four separate guards. Features are restricted to fields known at origination. Cross validation is time ordered, so every validation fold is later than its training data. Retraining can only use years whose outcome window has closed, which is enforced in `drift/label_delay.py` and covered by 12 tests. And the final evaluation years are scored exactly once, at the end, by a model that was already fixed.

**What is label delay and why does it matter so much here?**
An SBA loan's outcome is not known for five years. So at year Y the freshest usable labels are from year Y minus 6. The first retrain is therefore impossible before FY2000, and every retrained model is six years stale on the day it goes live. Most write ups of this kind quietly retrain on data they could not have had, which makes retraining look better than it is.

**Did you actually find any leakage?**
Yes, one. `SoldSecMrktInd` records whether the lender sold the guaranteed portion on the secondary market, which is settled after approval, so a model scoring an application cannot know it. Its "N" value carries a 55.7% default rate against a 7.8% base on 11,046 of 1.46 million loans, which is an outcome wearing the costume of an application field. It was removed. The interesting part is that removing it *raised* out of sample AUC by 0.005 to 0.019, so it was never propping the model up. Leakage is worth hunting because it is wrong, not only when it flatters you.

**Why is the test set scored only once?**
Because a test set you look at twice is a validation set. If you check the held back years, see a disappointing number and change anything, that number stops estimating future performance.

### On the drift work

**What is PSI and where does 0.25 come from?**
PSI compares the share of data falling into each of 10 bins, reference against current, and sums the divergence. The 0.10 and 0.25 cut points are the long standing convention in credit risk rather than anything derived from this data. They are configurable in one place, `drift/config.py`.

**How do you choose the bins? This is the question I would ask.**
From the reference distribution, as quantiles, so each bin holds an equal share of the reference. This is not a detail. An earlier version of this project binned the model's scores into ten equal slices of [0, 1], which is the obvious thing to do and is wrong for a default model: 98.6% of its scores sit below 0.10, so nine slices were empty and the statistic could not move. Freddie Mac read as stable for seventeen straight years, and three different years returned the same value to four decimal places. Re-cut on reference quantiles, eleven of those years are red. A drift detector that never fires deserves suspicion before it deserves trust.

**Why run KS and chi-square as well, if only PSI sets the alert?**
Because PSI is a binned summary and summaries hide shape changes. Two distributions can put the same mass in every bin and still differ inside them; KS catches that on numeric features by looking at the largest gap between the cumulative distributions, and chi-square tests whether a categorical mix has moved more than chance explains. They are reported next to the alert rather than driving it, so a red badge means one specific thing and the other two tell you why.

**Why does only the score set the alert, when feature drift is often earlier?**
That was a deliberate trade, and it has a cost worth naming. One measure means one meaning: a red badge always says the model's own output distribution has moved, which is the thing a credit team acts on. Taking the worst of three signals made red ambiguous, because it could equally mean three unrelated columns had changed shape. The cost is that feature drift can run ahead of score drift, so the feature level view stays on the dashboard and this project's own history shows why you need it.

**You said every SBA period is red. Isn't that a broken detector?**
It is a real property of the data, and the project says so rather than tuning until the chart looks nicer. Two structural things happen: the 2007 to 2009 crisis reshapes default behaviour, and SBA begins recording interest rates in FY2009 after leaving the field blank for every loan before then, which alone produces a PSI around 18. There is no quiet stretch for a trigger to skip. The Freddie Mac dataset exists in this project precisely because this result on its own would not be informative.

**How do you tell real drift from a data quality problem?**
You often cannot, automatically, and this project has a clean example. The largest SBA signal is three interest rate fields jumping in FY2009 and then sitting perfectly flat. Genuine population change drifts; a reporting change steps once and stops. The shape is the clue, but confirming it means going to the source, which is what the raw file check in this repository did. This is the main argument against fully automated retraining triggers.

### On the retraining design

**Why champion and challenger rather than just deploying the new model?**
Because most retrains are not improvements. Here 4 of 17 scheduled challengers failed to clear the bar and were rejected, and on Freddie Mac 5 of 14. In a real organisation every model swap costs validation, documentation and sign off, so swapping on noise is expensive as well as pointless.

**Scheduled and Triggered by Drift show the same final AUC. Is that a bug?**
No, and the dashboard now says so rather than leaving you to wonder. Both policies finish on the same champion model, so the final evaluation scores one model twice and gets one number. The reason they converge is that once drift turns red it mostly stays red, so the trigger fires in nearly every year the schedule does and promotes the same challengers. The difference between the two is cost, not accuracy: the same destination with fewer retraining runs. The Strategy Comparison table carries a Final Model column so this is visible rather than needing to be explained.

**Why bootstrap the comparison?**
A single AUC difference on one year of data is a point estimate with real uncertainty. Resampling 200 times gives an interval, so a 0.004 difference can be recognised as noise rather than treated as a win.

**Why 0.005 as the promotion threshold?**
It is deliberately conservative and is a judgement call, not an optimum. Set it too low and you churn models; too high and you sit on a stale one. It is a single constant in config, which is where a business owner would want it.

**Why reuse hyperparameters instead of re-tuning each time?**
A 3 year rolling window gives only two time ordered cross validation folds. Searching a grid on that would mostly fit noise, and it would multiply runtime for a result you could not trust.

**Scheduled and drift triggered tie on SBA. Doesn't that make the whole exercise pointless?**
They separate, and the trigger wins on cost on both datasets. SBA: identical final accuracy, 12 promotions instead of 13. Freddie Mac: identical final accuracy and the same final champion, 8 promotions instead of 9 from 11 attempts instead of 14. Two datasets with very different drift reaching the same answer is what makes it worth saying: **retrain when the monitoring tells you to, not on the calendar.** The caveat is that this is a score based trigger, so it fires on drift that reaches the model's output; feature drift can run ahead of that, which is why the feature view stays on the dashboard.

**Why does AUC stay poor through the crisis even with retraining?**
Because of label delay. During 2007 the only labelled data available is pre crisis, so the retrained model is learning the old regime while the new one is happening. No policy can fix this; it is a hard limit of supervised learning under delayed outcomes. Performance recovers from FY2011, once crisis era loans have outcomes.

### On engineering and production

**How would you run this in production?**
Drift metrics need no labels, so PSI, KS and chi-square run on every new batch in real time and feed the alert. AUC cannot be computed until the outcome window closes, so it arrives years later and acts as confirmation rather than as a trigger. The retraining decision stays behind a human review gate, for the data quality reason above.

**What would you monitor beyond what is here?**
Prediction volume and input null rates, which catch pipeline breakage faster than any statistical test. Score distribution by segment rather than only in aggregate, since a large shift in a small segment averages away. And approval and decline rates, because the business feels those before any metric moves.

**Why are results stored as JSON and read by the dashboard?**
So the dashboard never trains anything. It renders exactly what the pipeline produced, it starts instantly, and anyone can clone the repository and see the real results without the raw data, which cannot be redistributed anyway.

**What is tested?**
78 tests. 33 on the drift mathematics, including the binary indicator case that naive quantile binning gets wrong, empty inputs, unseen categories and the alert rule. 16 on retraining: the comparison window, including the real replay years where no fair comparison exists, and the promotion rule, including the real case that the margin alone would have let through. 12 on label delay, which is the no look ahead guarantee. 10 on label derivation, including boundary cases exactly at the five year mark. 7 on the split rule.

### On judgement

**What was the hardest decision?**
Treating 211,323 recent exempt loans as censored and dropping them, rather than labelling them non defaults. Keeping them would have added 14% more training data and improved every headline number, and it would have been wrong, because their outcome is genuinely unknown.

**What would you do differently?**
Re-tune hyperparameters on a longer rolling window, test window lengths other than three years, and add a drift signal that distinguishes a one time step change from gradual movement, which would have flagged the FY2009 interest rate shift as a data issue rather than a population shift.

## 14. Limitations and what I would do next

1. **This is a retrospective study.** AUC during the monitoring window is computed using outcomes that are known today but would not have been known at the time. The drift metrics are honest in real time; the AUC curve is a hindsight view used to check whether drift actually corresponded to damage.
2. **SBA drift is constant, which weakens the comparison.** Every period being red means the two retraining policies collapse into one. Freddie Mac rescues the comparison, but a dataset with long quiet stretches would test the trigger harder.
3. **The largest SBA signal is a reporting change, not borrower behaviour.** The pipeline scores it the same as a genuine population shift. Separating the two still needs a person reading the feature level alerts.
4. **Freddie Mac uses the public sample files**, roughly a 1 in 20 draw, so year to year movements carry more noise than they would on the full book.
5. **One model family and one window length.** Only gradient boosting is carried through the replay, always on a 3 year rolling window. Longer windows, sample weighting and online updating are all worth comparing, and the framework is built to take them.

## 15. Running it yourself

The dashboard reads the committed JSON results, so it runs with no raw data at all.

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

Regenerating the results needs the raw data in `data/`:

```bash
python -c "from drift.freddie.benchmark import run_freddie_benchmark; run_freddie_benchmark()"
```

```bash
python -c "from drift.uci.benchmark import run_uci_benchmark; run_uci_benchmark()"
```

## 16. Where things live in the code

| File | What it holds |
|---|---|
| `drift/config.py` | Every threshold, path, seed and tuning grid. Change behaviour here, not in the pipeline. |
| `drift/features.py` | Feature engineering per dataset, plus rare category grouping. |
| `drift/pipeline.py` | Model pipelines and time ordered cross validation. |
| `drift/drift.py` | PSI, KS, chi-square and the alert classification. |
| `drift/label_delay.py` | The no look ahead guarantee. Small file, load bearing. |
| `drift/splits.py` | The fixed reference, monitoring and evaluation split. |
| `drift/replay.py` | Walks the model forward through the monitoring years. |
| `drift/retrain.py` | Champion and challenger logic and the three policies. |
| `drift/metrics.py` | AUC, calibration and cost sensitive thresholds. |
| `drift/charts.py` | Shared Plotly styling and the event annotations. |
| `drift/sba/`, `drift/freddie/`, `drift/uci/` | Per dataset loaders and label derivation. |
| `streamlit_app.py` | The dashboard. Reads JSON, trains nothing. |
| `reports/*.json` | Pipeline output. The dashboard's only data source. |
| `docs/decisions.md` | Every design decision with its reasoning. |

---

**Vamshidhar Singh**

[GitHub @vamshidharsingh](https://github.com/vamshidharsingh) · [LinkedIn](https://www.linkedin.com/in/vamshidhars1/) · [Live dashboard](https://credit-risk-model-drift-monitoring-fmb7ghdtzj7xhhu9lx4pqm.streamlit.app/)
