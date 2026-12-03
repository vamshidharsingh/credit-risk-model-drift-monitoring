# Modelling Decisions

Every design choice and the reason behind it.

## Stage 0: Setup and Data

### Colour palette
**Decision:** Reuse the colour palette from the sibling `machine-failure-prediction` project (slate-900 primary `#1e293b`, soft white background `#ffffff`, slate-50 card background `#f8fafc`, slate-900 text `#0f172a`).
**Reason:** The spec asks for portfolio consistency. The sibling project is present at `../machine-failure-prediction`.

### Freddie Mac missing-value codes
**Decision:** Credit score 9999 → missing; DTI 999 → missing; Number of borrowers 99 → missing. All blanks in pipe-delimited files → NaN. MI percentage 0 means no mortgage insurance (kept as 0, not missing).
**Reason:** These are the documented sentinel values in the Freddie Mac file layout. Confirmed from the official file layout XLSX (July 2026 release).

### Freddie Mac zero balance codes for default
**Decision:** Codes 02 (Third Party Sale), 03 (Short Sale / Charge-Off), 09 (REO Disposition), 15 (Note Sale) are credit events (defaults). Code 01 (Prepaid or Matured) is voluntary. Code 06/96 (Repurchase / Defect Settlement) is excluded from default — it reflects a buyback for underwriting defects, not a borrower credit event.
**Reason:** Freddie Mac user guide and release notes. Code 06 was renamed to 96 in later releases; both are excluded from the default definition as they are seller/servicer events.

### SBA status normalisation
**Decision:** Normalise all status spellings to: PIF, CHGOFF, CANCLD, COMMIT, EXEMPT. Map "PAID IN FULL" → PIF, "CHARGED OFF"/"CHARGE OFF" → CHGOFF, "CANCELLED"/"CANCELED" → CANCLD, "COMMITTED"/"UNDISBURSED"/"NOT FUNDED" → COMMIT.
**Reason:** The SBA data dictionary shows these canonical codes but historical files have inconsistent spellings.

### SBA exclusions
**Decision:** Exclude CANCLD (cancelled) and COMMIT (undisbursed/committed) loans from modelling.
**Reason:** Cancelled loans were never funded. Committed/undisbursed loans have no disbursement and cannot default. Including them would bias the default rate downward.

### UCI fair-lending practice
**Decision:** Exclude SEX and MARRIAGE from model inputs. Keep AGE as a monitored feature only (tracked for drift but not used as a model input).
**Reason:** Fair-lending practice: protected characteristics should not be used for credit decisions. Age is monitored to detect population shifts but excluded from the model to avoid age discrimination.

### Line length
**Decision:** 99 characters, applied project-wide via ruff.
**Reason:** Fits comfortably on a 13-inch screen with a sidebar and line numbers visible.

### Chunk size for performance files
**Decision:** 500,000 rows per chunk when reading Freddie Mac performance files.
**Reason:** Performance files can be hundreds of MB. 500K rows per chunk keeps memory under ~200 MB per chunk while minimising I/O overhead.

## Stage 1: Labels, Periods and Splits

### SBA default definition
**Decision:** Default = charged off (CHGOFF) within 5 years of approval date. Non-default = paid in full (PIF), or EXEMPT with 5+ years elapsed since approval. Charged off after 5 years = non-default for the window period.
**Reason:** The 5-year outcome window is standard for SBA portfolio analysis. Late charge-offs beyond the window are treated as non-defaults to maintain a clean time-ordered evaluation.

### SBA EXEMPT handling
**Decision:** EXEMPT loans where 5+ years have passed since approval are treated as non-defaults ("survived"). EXEMPT loans with less than 5 years are censored (excluded from modelling for that window).
**Reason:** EXEMPT status means active or undisclosed. If enough time has passed without a charge-off, the loan has effectively survived. Recent EXEMPT loans are censored because their outcome is unknown.

### SBA as-of date
**Decision:** 2026-09-30, derived from the FOIA data filenames (asof_260930).
**Reason:** This is the data extract date per the SBA FOIA file naming convention.

### Freddie Mac default definition
**Decision:** Default = within 24 months of first payment date, reaches 90+ days delinquent OR exits with zero balance code 02/03/09/15. Prepaid or left before 24 months without default = non-default.
**Reason:** Industry standard for mortgage default studies. The 24-month window captures the peak default-hazard period.

### Freddie Mac pandemic forbearance
**Decision:** Count but do not alter the default definition. Report the count of loans with disaster-related delinquency or borrower assistance flags.
**Reason:** Per spec: "Keep the main definition unchanged, but report these counts."

### SBA split (fixed)
**Decision:**
- **Reference (5 years):** FY1991–FY1995
- **Monitoring (23 years):** FY1996–FY2018
- **Final evaluation (3 years):** FY2019–FY2021

31 usable years total (FY1991–FY2021). FY2022–FY2026 are not usable because their 5-year outcome window has not elapsed by 2026-09-30.

**Reason:** Follows the spec rule: first 5 usable years for reference, last 3 for final evaluation, middle for monitoring. This gives a long monitoring window that spans the 2007-2009 financial crisis and 2020 pandemic — ideal for drift detection.

### Freddie Mac split (fixed)
**Decision:**
- **Reference (5 years):** 1999–2003
- **Monitoring (17 years):** 2004–2020
- **Final evaluation (3 years):** 2021–2023

25 usable vintage years total (1999–2023), from the public sample files. Computed by the same `compute_split` rule used for SBA: first 5 usable years for reference, last 3 for final evaluation, middle for monitoring.

**Reason:** One split rule applied to both real datasets, so the two results are directly comparable. The 24-month outcome window makes 2023 vintages usable against the performance cutoff, where SBA's 5-year window stops at FY2021.

### UCI split
**Decision:** 40% reference set + 20 simulated periods for synthetic drift benchmark. No time-ordered split (all data is from one 6-month window).
**Reason:** Per spec: UCI is used only for the detector benchmark, not the main replay.

### SBA label counts
- Total: 1,976,761
- Excluded: 267,150 (CANCLD: 245,627 + COMMIT: 21,523)
- Resolved (labelled): 1,498,288
- Defaults: 136,583 (9.12% of resolved)
- Non-defaults: 1,361,705
- Censored: 211,323 (recent EXEMPT loans)

## Stage 2: Features and Baseline Models

### SBA feature set
**Decision:** 7 numeric features (GrossApproval, SBAGuaranteedApproval, TermInMonths, InitialInterestRate, JobsSupported, sba_guaranteed_pct, interest_rate_missing) + 8 categorical features (BusinessType, ProjectState, RevolverStatus, BusinessAge, ProcessingMethod, CollateralInd, FixedorVariableInterestInd, naics_sector). 15 total.
**Reason:** All known at approval time. Derived features add information: SBA guarantee share and 2-digit NAICS sector. A missing indicator for InitialInterestRate, which is 100% missing in the early years, because whether the rate was recorded is itself known at approval.
**Revised 2026-12-02:** `SoldSecMrktInd` and its missing indicator were removed. The secondary market sale is settled after approval, so it is not knowable at scoring time. See Stage 5.

### NaN handling
**Decision:** Fill NaN in numeric features with 0 after creating missing indicators. LR pipeline uses median imputation + StandardScaler; GBM handles NaN natively via HistGradientBoosting but all-NaN columns (like InitialInterestRate in FY1991-1999) need the 0 fill to prevent binning failure.
**Reason:** InitialInterestRate is 100% missing in SBA files before FY2009. The missing indicator (interest_rate_missing) carries all the information; the 0 fill is a no-information default.

### Rare category grouping
**Decision:** Categories below 0.5% of training rows grouped to "Other". Fitted on training window only. Unseen categories at scoring time → "Other".
**Reason:** Per spec. Prevents one-hot explosion and handles population shift in rare categories.

### Tuning grids (fast)
**Decision:** Used fast tuning grids for initial baseline (LR: C in {0.01, 1.0}; GBM: 4 combos). Full grids available for final models.
**Reason:** 16GB RAM constraint. Fast grids keep the initial training under 30s while still exploring the key hyperparameter dimensions.

### SBA baseline results
**Decision:** GBM selected as the main model on both datasets. LR retained as the transparent baseline.

| Dataset | Model | CV AUC | AUC on first monitoring year | Predicted | Actual |
|---|---|---|---|---|---|
| SBA | LR | 0.8655 | 0.8882 (FY1996) | 8.34% | 8.13% |
| SBA | GBM | **0.9472** | **0.9533** (FY1996) | 8.18% | 8.13% |
| Freddie | LR | **0.8489** | 0.8067 (2004) | 0.75% | 1.48% |
| Freddie | GBM | 0.8422 | 0.8054 (2004) | 0.90% | 1.48% |

**Reason:** On SBA the GBM is ahead by about 8pp of CV AUC, which is decisive, and both models are calibrated within a quarter of a point on FY1996.

Two caveats recorded honestly. On **Freddie Mac the GBM does not win**: the two are within 0.007 and LR is marginally ahead on both CV and the first monitoring year. The GBM is still carried through the replay on both datasets so the drift comparison is like for like, and the gap is well inside the noise of a five-fold estimate. And **both Freddie Mac models are poorly calibrated at baseline**, predicting 0.75% and 0.90% against an actual 1.48%, roughly half the defaults that occur. That is visible only because predicted against actual is tracked per period.

### Cost-sensitive thresholds (SBA, FY1996, 5:1 cost ratio)
**Decision:** LR threshold 0.13, GBM threshold 0.15 on SBA FY1996. The 3:1 and 10:1 sensitivities are computed alongside and reported with the metrics.
**Reason:** Assumes a missed default costs 5x as much as wrongly declining a good loan. These are clearly labelled as assumptions per spec.

## Stage 3: Drift Detection

### Drift metrics
**Decision:** Three drift metrics per feature: PSI (Population Stability Index), KS statistic (numeric only), and chi-square test (categorical only). Score drift measured with equal-width PSI on [0,1].
**Reason:** PSI is the standard drift metric in credit risk. KS and chi-square provide complementary statistical tests. PSI uses quantile-based bins for numerics (adapts to skewed distributions) and value-based bins for discrete features (detects binary indicator shifts).

### PSI for discrete features
**Decision:** When a numeric feature has ≤10 unique values in the reference (binary indicators, small integers), use value-based binning instead of quantile-based binning.
**Reason:** Quantile bins collapse on constant features (e.g. `interest_rate_missing` = 1 for all reference loans). Value-based binning correctly detects the shift when the feature later takes new values.

### Alert classification
**Decision:** Three-level alerts (green/amber/red) driven by Score PSI alone:
green < 0.10, amber 0.10–0.25, red > 0.25.

Feature-level drift (`feature_alert`) and the drop in AUC (`auc_alert`) are still
computed and written to the reports, and both appear on the dashboard, but they do
not set the period's alert.

**Reason:** Revised 2026-12-01 at the client's instruction. The original rule took
the worst of three checks — Score PSI, a count of red features, and an AUC drop —
which made a colour hard to read: the same red could mean the model's scores had
moved, or that three unrelated columns had shifted, or that accuracy had slipped.
One measure makes the colour mean one thing, and it is the measure a credit team
acts on: how far the model's own output distribution has moved from the reference.

**Known cost of this choice, stated before it was made:** Freddie Mac's Score PSI
never exceeds 0.058, so every one of its 17 monitoring periods is now green, the
drift-triggered strategy never fires there, and it becomes identical to never
retraining. The contrast case between the two retraining policies therefore moves
from Freddie Mac to SBA, where 13 of 23 periods are red. See "Scheduled vs
drift-triggered on SBA" below.

### Index reset in train_baseline
**Decision:** Reset DataFrame indices after filtering to reference years, so that time-ordered CV fold indices (which use `.iloc`) work correctly on non-contiguous indices.
**Reason:** When the full labelled DataFrame is filtered to reference years only, the original index is non-contiguous. The CV fold function returns positional indices via `.index.to_numpy()` that must match `.iloc` semantics.

### SBA drift replay results
**Decision:** 23 monitoring years (FY1996–FY2018) replayed against the FY1991–1995
reference. Alert mix: **8 green (FY1996–FY2003), 1 amber (FY2004), 14 red
(FY2005–FY2018)**. Peak score PSI 1.6570 at FY2012.

The score distribution holds for the first eight years, tips into amber as the
housing boom changes the loan book, and goes red from FY2005 without returning.

*Superseded twice.* The original worst-of-three rule made every period red, which
hid the point at which the model's own output moved. The score-only rule that
replaced it reported 9 green / 1 amber / 13 red, but on equal-width score bins
that could barely measure anything. These are the figures on quantile bins — see
Stage 5.
**Key findings:**
- **Dominant drift driver:** `interest_rate_missing`. Interest rate was 100% missing for every loan through FY2008, 11% missing in FY2009, and fully populated from FY2010 onward. `FixedorVariableInterestInd` (18.0) and `InitialInterestRate` (9.2) show the same step. The first two sit at the PSI floor's ceiling near 18.4, which means "these distributions barely overlap", not a magnitude to read literally. `InitialInterestRate` was 15.1 before missing values were given their own bin; with the blanks counted properly rather than collapsed onto a fake 0, the figure halves and reflects a real distribution shift instead of a binning artefact.
- **Score PSI timeline:** 0.0152 at FY1996 (green), 0.1397 at FY2004 (amber), 0.2582 at FY2005 (red), peaking at 1.6570 at FY2012.
- **Crisis spike:** Default rates jump from 6–8% (FY1996–2004) to 21–28% (FY2006–2008), then drop to 3–5% (FY2010–2018).
- **Model degradation:** GBM AUC falls from 0.9533 (FY1996) to a low of 0.6296 (FY2010), recovering to 0.7635 by FY2018.
- **Calibration fails far harder than discrimination, and this is the most useful
  finding in the project.** Mean predicted-minus-actual gap across the window is
  **+7.60 points**, worst **+23.14 at FY2014** where the model predicted 26.65%
  against an actual 3.51%. Its AUC that year was still 0.7477. The FY2014
  reliability table makes the point: loans it scored at 0.55 defaulted 2.6% of
  the time, loans it scored at 0.92 defaulted 28% of the time. The ordering was
  still broadly right and every level was wrong by roughly a factor of seven.
  A lender provisioning off those probabilities would have reserved seven times
  what it needed, and an AUC chart would never have shown it.
- **The direction of the calibration error tells the story.** Near zero through
  FY1996–2002, negative through the crisis (−7.68 at FY2007, the model did not
  see it coming), then strongly positive from FY2009 as the book recovers and
  the model stays stuck in crisis mode.

**Reason:** This is the motivation for drift-triggered retraining, and the
calibration series is the reason the project stores more than AUC. A model
trained on FY1991–1995 cannot serve a population that changed structurally, and
the first thing it loses is not its ranking but its sense of scale.

### Retrospective labels in replay
**Decision:** Computed AUC for all monitoring years using retrospective labels (all outcomes known by 2026-09-30). In a production system, AUC would only be computable after the 5-year outcome window for each year.
**Reason:** This is a retrospective analysis. The drift metrics (PSI, KS, chi-square) are computable in real-time since they don't need labels. AUC is a bonus metric that validates whether drift corresponds to performance degradation.

### Freddie Mac drift replay results
**Decision:** All 17 monitoring years (2004–2020) replayed against the 1999–2003 reference. Alert mix: **5 green (2004–2008), 1 amber (2018), 11 red (2009–2020)**. Peak score PSI 1.4482 on 2020 vintages.

**Key findings:**
- **Score drift tracks the crisis.** Green through the 2004–2008 vintages, red from 2009 onward as the post-crisis book diverges from the 1999–2003 reference.
- **Default rates** swing from 0.65% to 6.19%, peaking on 2007 vintages. GBM AUC slides from 0.8054 (2004) to a low of 0.6819 (2019).
- **Calibration runs the other way from SBA.** Mean gap −1.48 points, worst −4.99 on 2007 vintages: the model *understated* risk going into the crisis, where on SBA it badly overstated risk coming out of one.

**Superseded:** this entry previously read **17 green, 0 amber, 0 red**, and that result was written up as a finding — evidence that score-based monitoring is blind to drift living in the inputs. It was not a finding. It was the equal-width score binning described in Stage 5. The corrected figures are above, and the retraining comparison that the old result destroyed is restored.

## Stage 4: Retraining Strategies

### Champion/challenger comparison
**Decision:** At each retraining opportunity, train a challenger GBM on a 3-year rolling window (ROLLING_WINDOW_YEARS=3), hold out the most recent known year for comparison, and bootstrap the AUC difference (N_BOOTSTRAP_FAST=200). Promote the challenger only if its AUC exceeds the champion's by PROMOTION_AUC_THRESHOLD (0.005) **and** the bootstrap interval for the gain stays above zero.
**Reason:** Prevents model churn from noisy AUC comparisons. Both conditions are required: the margin makes the gain big enough to be worth a model swap, and the interval excluding zero makes it unlikely to be sampling noise. Until 2026-12-01 only the margin was checked while the interval was computed and displayed but not enforced, which allowed one promotion (Freddie Mac 2017) on a gain whose interval included zero.

### Retraining uses fixed hyperparameters
**Decision:** Retrained GBMs reuse the best hyperparameters from the baseline grid search rather than re-tuning. Only the data changes.
**Reason:** With a 3-year rolling window (often 100K–200K rows), there are only 2 expanding-window CV folds — too few for meaningful hyperparameter search. Reusing baseline params avoids overfitting on a thin CV and keeps runtime manageable (7 minutes total vs estimated 30+ with per-retrain tuning).

### Label delay and a fair comparison year constrain the first retrain
**Decision:** First retrain attempt is at FY2002, not FY2000.

With SBA's 5-year outcome window, at replay year Y the most recent known labels are
from FY ≤ Y−6, and a retrain needs ROLLING_WINDOW_YEARS + 1 = 4 known years (3 to
train on, 1 to compare on). That is satisfied from FY2000. But the comparison year
must also be one the champion has never trained on. At FY2000 the only known years
are FY1991–1994 and at FY2001 they are FY1991–1995, all inside the baseline's own
FY1991–1995 training window. Both attempts are therefore skipped.

**Reason:** Revised 2026-12-01 after the client spotted it. Scoring the champion on
a year it was trained on flatters it, and the challenger is rejected unfairly. The
original run shows exactly that: at FY2000 the champion scored 0.9794 on FY1994 and
at FY2001 it scored 0.9715 on FY1995, against challenger AUCs of 0.9600 and 0.9603,
so both challengers were rejected. Neither rejection was informative. The selection
now lives in `select_comparison_window` in `drift/retrain.py` and is covered by
`tests/test_retrain.py`.

Freddie Mac has the same problem at 2005 and 2006, for the same reason, and those
two attempts are skipped too.

### Retraining strategies on both datasets
**Decision:** The drift trigger reaches the same destination as a yearly
schedule, on both datasets, with fewer retrains.

**SBA 7(a)**

| Strategy | Attempts | Promotions | Mean monitoring AUC | Final eval AUC |
|---|---|---|---|---|
| Never retrain | 0 | 0 | 0.8155 | 0.7504 |
| Scheduled | 17 | 13 | 0.8740 | **0.9218** |
| Triggered by drift | 14 | 12 | 0.8723 | **0.9218** |

**Freddie Mac**

| Strategy | Attempts | Promotions | Mean monitoring AUC | Final eval AUC |
|---|---|---|---|---|
| Never retrain | 0 | 0 | 0.7927 | 0.7654 |
| Scheduled | 14 | 9 | 0.7915 | **0.7777** |
| Triggered by drift | 11 | 8 | 0.7919 | **0.7777** |

**Key findings:**
- **Same destination, fewer retrains, on both books.** Each pair of retraining
  policies finishes on an identical champion — `gbm_FY2009-2011` for SBA,
  `gbm_FY2014-2016` for Freddie Mac — and scores identically on the untouched
  evaluation years. The trigger gets there with 12 promotions instead of 13 on
  SBA and 8 instead of 9 on Freddie Mac. Two datasets with very different drift
  agreeing independently is what makes the recommendation defensible.
- **Never retraining costs about a fifth of the model's sorting power on SBA**
  (0.9218 against 0.7504) and 0.0123 on Freddie Mac. The gap is smaller on
  mortgages because the 24-month outcome window keeps retrained models two years
  stale rather than six, and because the mortgage book had no structural
  reporting change equivalent to SBA's FY2009.
- **Retraining is worse than doing nothing in three SBA years**, FY2007 to
  FY2009, the worst 0.048 down at FY2009. A model refreshed on 2003–2005 data is
  worse on crisis loans than an older one, because it has learned a boom that has
  just ended. No retraining policy can learn a regime that has not yet produced
  labels.
- **Rejections.** SBA scheduled rejects at FY2002, FY2004, FY2007, FY2008; the
  trigger is not running in 2002 or 2004 so it rejects only at FY2007 and FY2008.
  Freddie Mac scheduled rejects at 2007, 2013, 2015, 2017, 2018; the trigger at
  2013, 2015, 2017.

**Reason:** This is the project's main practical result. Earlier versions could
not support it: under the worst-of-three alert rule every SBA period was red so
the two policies were indistinguishable, and under the equal-width score binning
Freddie Mac never fired at all so the trigger collapsed onto never retraining.
With both defects fixed, the two datasets agree.

### Final evaluation scored once
**Decision:** FY2019–2021 (SBA) and 2021–2023 (Freddie Mac) scored exactly once with each strategy's final champion — `gbm_FY2009-2011` for both retrained SBA strategies, `gbm_FY2014-2016` for both retrained Freddie Mac strategies, and the original baseline for "never" on both. Results never used to choose anything.
**Reason:** Per spec: "Final evaluation years scored once, never used to choose anything."

## Stage 5: Technical review, 2 December 2026

A full review of the pipeline before the project was shared with a hiring team.
Each item below is a defect found and corrected, with the evidence that found it.

### Score PSI was binned so that it could not detect drift
**Decision:** `compute_psi_scores` now cuts its bins on the quantiles of the
reference score distribution. It previously used ten equal-width bins across
[0, 1].

**Evidence:** A probability-of-default model does not spread its output over
[0, 1]. On the Freddie Mac reference years 98.6% of scores fall below 0.10,
median 0.0038. Nine of the ten equal-width bins were therefore nearly empty,
the reference and current share of the first bin both sat near 0.98, and the
statistic could not move. Freddie Mac returned a maximum score PSI of 0.0575
across seventeen years, with 2018, 2019 and 2020 all returning exactly 0.0575
— three different years, identical to four decimal places, which is a metric
that has stopped measuring rather than a stable book.

Recomputed on reference quantiles, the same seventeen years give eleven red
and one amber, with 2020 at 1.4177.

**Reason:** This invalidated the previous conclusion that score-based
monitoring is blind on Freddie Mac. That was an artefact of the binning, not a
property of the data. Feature PSI already used quantile bins; the score path
was the inconsistent one. Covered by `test_detects_a_shift_in_scores_bunched_near_zero`.

### A post-origination field was being used as a feature
**Decision:** `SoldSecMrktInd` removed from the SBA feature set, along with its
missing indicator. Recorded in `SBA_EXCLUDED_POST_ORIGINATION`.

**Evidence:** The field records whether the lender sold the guaranteed portion
on the secondary market, which is settled after approval. A model scoring a
live application cannot know it. Its "N" category carries a 55.7% default rate
against a 7.8% book-wide rate, on 11,046 of 1,461,925 labelled loans.

Removing it raised out-of-sample AUC by 0.005 to 0.019 across the monitoring
years, so it was adding noise rather than inflating results.

**Reason:** It fails the known-at-origination rule the rest of the feature set
is built on, and it is the first thing a reviewer would look for.

### The model was reading categories as quantities
**Decision:** The categorical column positions are passed to
`HistGradientBoostingClassifier`, so it splits on subsets of categories.
Unknown and missing categories encode as NaN and are treated as missing.

**Reason:** Ordinal encoding alone left the model reading a state code or a
NAICS sector as a number and splitting only on ranges of an arbitrary order.

### Preprocessing was fitted before the folds were cut
**Decision:** Rare-category grouping is fitted inside each CV fold on that
fold's training years, and once more on the whole reference window for the
final model.

**Reason:** Fitting it once up front let the validation years influence the
grouping and flattered the cross-validated score. The effect is small because
the grouping is unsupervised, but a reviewer asks where preprocessing is
fitted, and "inside the fold" is the only good answer.

### The UCI baseline AUC was measured in-sample
**Decision:** The UCI drop baseline is the 5-fold cross-validated AUC. The
in-sample figure is still reported, as `baseline_auc_in_sample`, clearly
labelled and not used for anything.

**Evidence:** `ref_auc` was `roc_auc_score(y_ref, pipe.predict_proba(X_ref))`
— the model graded on the rows it was fitted on. The dashboard showed that
number as the headline "Baseline AUC" with the honest cross-validated figure
in smaller text underneath, and every UCI AUC drop was measured from it.

**Reason:** An in-sample AUC is not a baseline. The reference *score
distribution* is still taken in-sample, which is correct: PSI is meant to
compare live scores against the development sample's own distribution.

### "Reference AUC" was the AUC on a monitoring year
**Decision:** Renamed to `deployment_auc` throughout, and relabelled on the
charts as the AUC on the first year the model had never seen.

**Reason:** The value was the model's AUC on the first *monitoring* year, not
on the reference years it trained on. The name implied the opposite, and the
figure was additionally hardcoded in the dashboard where it could go stale.
The underlying choice is sound — performance at deployment on unseen data is
the right thing to measure a drop against — only the name was wrong.

### Only AUC survived the replay
**Decision:** Each period now stores Gini, KS, PR-AUC, Brier, the predicted
default rate and a ten-bin reliability table. The dashboard plots predicted
against actual default rate over time on every dataset.

**Reason:** All of this was already computed by `compute_metrics` and then
discarded. Discrimination and calibration fail independently: a model can hold
its ranking while its probabilities drift far from reality, and a lender
pricing off those probabilities would never see it in AUC.

## Stage 6: Client follow-ups, 2 December 2026

### Missing values get their own PSI bin
**Decision:** `compute_psi_numeric` counts missing as a bin of its own instead
of dropping those rows, and feature drift is computed on the feature frame
*before* numeric blanks are filled with 0. `prepare_sba_features` takes
`fill_numeric_na`, which the replay passes as False.

**Reason:** Two separate problems. Dropping blanks meant "this field was never
recorded and now always is" — the largest genuine shift in the SBA data —
contributed nothing to the numeric PSI, and the signal survived only through
the separate `interest_rate_missing` indicator. And filling blanks with 0
before measuring made a missing interest rate indistinguishable from a 0%
one, which also left the reference column constant and pushed the value-based
binning path into a degenerate state.

**Known limit, stated rather than hidden:** this does not remove the ceiling
near 18.4. Any category present in one period and absent in the next still
has its share floored at 0.0001 to keep the logarithm finite, and with ten
bins that caps the statistic. A value at the ceiling means "these two
distributions barely overlap", not a magnitude to read literally. That is a
property of PSI, not of this implementation.

### Drift is now measured on the held-back years too
**Decision:** Both pipelines replay drift across the final evaluation years as
well, stored under `held_out_periods`, separate from `periods`. The dashboard
plots them on the Score PSI charts as a marked, dotted series.

**Reason:** The client asked for monitoring to reach the most recent vintages
so COVID and the 2022 rate rises are visible. Extending the *monitoring
window* would have spent the hold-out, which is the project's strongest
integrity claim. Measuring drift on those years costs nothing, because PSI is
unsupervised: no model is selected and no retrain is triggered from them.
`run_strategy` still iterates only `split.monitoring_years`, so the retraining
comparison is untouched, and the headline alert counts still cover the
monitoring periods alone.

**What it shows.** SBA FY2019–FY2021 come back red at 1.3124, 1.5812 and
1.7854: drift keeps widening right through the pandemic, and the baseline
model is further from the book at the end than at any monitored point.
Freddie Mac is the more interesting shape — 2021 red at 1.3313, then 2022 and
2023 amber at 0.2261 and 0.1617. The mortgage book moves sharply on the COVID
vintages and then settles back towards the reference as rates normalise. That
recovery is exactly what was invisible while monitoring stopped at 2020.

### Overview takes a dataset selector
**Decision:** The Overview tab renders either dataset through one
`render_overview` function, chosen by a selector. It previously hardcoded SBA.

**Reason:** The client asked for Freddie Mac to be reachable from the headline
view. A selector is better than promoting one dataset over the other, since
the project's argument rests on two datasets agreeing.

## Stage 7: Review round two, 3 December 2026

### The reference defines the bins, and only the reference
**Decision:** `_reference_bin_edges` builds the bin edges from the reference
distribution alone. The current period is counted into those bins and never
creates new ones. Three cases: a constant reference gets "equal to it" and
"not"; a low-cardinality reference gets one bin per value with edges at the
midpoints between them; anything else gets quantile edges. Outer edges are
open.

**Evidence:** The UCI heatmap read red for every feature in all 20 periods.
Period 1 showed EDUCATION at 10.75 and PAY_5 at 10.65 while that period's
score PSI was 0.0286.

The cause was not drift. `_apply_drift` adds Gaussian noise to every numeric
column, so an ordinal code such as EDUCATION (0–6) arrives as 600 distinct
floats. The old value-based path took the union of reference and current
values as its bins, so each perturbed reading became a bin of its own with a
reference share of zero, floored, contributing a small positive term — a few
hundred times over. The statistic was measuring how many distinct values the
sample happened to contain.

With edges at the midpoints between reference values, a reading of 2.37 falls
in the bin centred on 2, which is where it belongs. UCI period 1 now reads
EDUCATION 0.0113 and PAY_5 0.0089 against a score PSI of 0.0286, and the
feature PSIs rise and fall with the injected intensity instead of sitting at
the ceiling.

**Scope:** the same function serves all three datasets. The headline figures
are untouched — score PSI, every alert, every AUC and both strategy
comparisons came back byte-identical, because none of them depend on feature
PSI.

**What the fix does not explain, stated plainly.** UCI still shows large
feature PSIs on the monetary columns: BILL_AMT6 reads 2.28 in period 1 where
the score PSI is 0.0286. That one is arithmetically correct and the cause is
the benchmark's own injection rather than the statistic. `_apply_drift` adds
`intensity * std` to every row of every numeric column. BILL_AMT6 has a
standard deviation of 60,231 and 13.5% of its values sitting at exactly zero,
so even the mildest injection shifts that entire spike by 6,023 and across
three quantile boundaries. The distributions really have stopped overlapping
in those bins.

The distinction matters: the heatmap now discriminates, rising from 12 red
features at the mildest injection to 20 at the severe phase and easing back
in recovery, where before it was 20 of 20 in every period. A more realistic
synthetic drift for monetary columns would be multiplicative rather than
additive, so the zero spike survives. That is a change to the benchmark's
design rather than a defect, and it is left as it is.

### Strategy Comparison carries both datasets and explains the tie
**Decision:** The tab shows SBA and Freddie Mac tables side by side, each with
a Final Model column, above a note explaining why Scheduled and Triggered by
Drift share a final AUC.

**Reason:** Two rows showing an identical number to four decimals reads as a
bug. It is not: both policies converge on the same champion, so the final
evaluation scores one model twice. The Final Model column makes that visible
without needing the note, and the note gives the reason — once drift turns
red it mostly stays red, so the trigger fires in nearly every year the
schedule does.

### Phase colours no longer borrow the alert palette
**Decision:** The UCI drift phases use a light-to-dark blue ramp with purple
for recovery, not green / amber / red.

**Reason:** Those three colours mean alert level everywhere else in the app. A
Mild bar drawn green while its PSI sits in the red band states two
contradictory things on one chart.

### About cards are containers, not raw divs
**Decision:** The About blocks use `st.container(key=...)` styled through
`.st-key-*`, replacing a bare `<div>` written into `st.markdown`.

**Reason:** Streamlit closes an unbalanced div immediately, so the opening tag
rendered as an empty card and the content landed outside it. Three empty boxes
on the page.
