"""SBA 7(a) full pipeline — load, label, split, train, replay, retrain.

Runs the complete drift monitoring pipeline on the SBA 7(a) FOIA data:
  1. Load every FOIA CSV and cache it
  2. Derive default labels (charged off within 5 years of approval)
  3. Determine usable fiscal years (full outcome window elapsed)
  4. Compute the time-ordered split (5 reference / N monitoring / 3 final eval)
  5. Train baseline LR + GBM with time-ordered CV on the reference years
  6. Replay through the monitoring years, measuring drift at each step
  7. Run three retraining strategies (never, scheduled, drift-triggered)
  8. Save results to reports/

The split, thresholds and seed all come from drift.config, so a rerun
reproduces the committed reports.
"""

from __future__ import annotations

import json
import time

import pandas as pd

from drift.config import SEED
from drift.features import prepare_sba_features
from drift.pipeline import score_period, train_baseline
from drift.replay import replay_monitoring, save_replay_results
from drift.retrain import run_strategy, save_strategy_results
from drift.sba.labels import derive_sba_labels, sba_label_summary, sba_usable_years
from drift.sba.loader import load_sba_raw
from drift.splits import compute_split

# The FOIA extract is published as of 30 September 2026 (the asof_260930 files
# in SBA_FILE_URLS), which is what decides whether a fiscal year's five-year
# outcome window has elapsed.
SBA_AS_OF_DATE = pd.Timestamp("2026-09-30")


def run_sba_benchmark(
    seed: int = SEED,
    fast: bool = True,
    force_reload: bool = False,
) -> dict:
    """Run the full SBA 7(a) drift monitoring pipeline."""
    print("=" * 70)
    print("SBA 7(a) DRIFT MONITORING PIPELINE")
    print("=" * 70)

    # Step 1: Load and label
    print("\n[1/6] Loading and labelling SBA 7(a) loans...")
    t0 = time.time()
    raw = load_sba_raw(force=force_reload)
    print(f"  Loaded {len(raw):,} loans in {time.time() - t0:.1f}s")

    df = derive_sba_labels(raw, as_of_date=SBA_AS_OF_DATE)
    summary = sba_label_summary(df)
    print(f"  Resolved: {summary['resolved']:,} | censored: {summary['censored']:,} "
          f"| excluded: {summary['excluded']:,}")
    print(f"  Default rate on resolved loans: {summary['default_rate_resolved']}%")

    # Step 2: Usable years and split
    print("\n[2/6] Computing usable years and split...")
    usable = sba_usable_years(df, as_of_date=SBA_AS_OF_DATE)
    print(f"  As of: {SBA_AS_OF_DATE.date()}")
    print(f"  Usable fiscal years: FY{usable[0]}-FY{usable[-1]} ({len(usable)} years)")

    split = compute_split("sba", usable)
    print(f"  {split.describe()}")

    df = df[df["ApprovalFY"].isin(usable)].reset_index(drop=True)
    print(f"  Usable loans: {len(df):,}")

    # Step 3: Features
    print("\n[3/6] Preparing features...")
    X, y, feature_names, categorical_cols, numeric_cols = prepare_sba_features(df)
    print(f"  Features: {len(numeric_cols)} numeric + {len(categorical_cols)} "
          f"categorical = {len(feature_names)}")
    print(f"  Labelled loans: {int(y.notna().sum()):,} "
          f"| default rate: {y.dropna().mean() * 100:.2f}%")

    # Step 4: Baseline
    print("\n[4/6] Training baseline models on reference years...")
    t0 = time.time()
    lr_model, gbm_model = train_baseline(
        df, X, y,
        year_col="ApprovalFY",
        reference_years=list(split.reference_years),
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
        fast=fast,
    )
    print(f"  LR best params: {lr_model.best_params}")
    print(f"  GBM best params: {gbm_model.best_params}")
    if gbm_model.cv_results:
        print(f"  GBM best CV AUC: {max(r['mean_auc'] for r in gbm_model.cv_results):.4f}")
    print(f"  Training took {time.time() - t0:.1f}s")

    first_mon = split.monitoring_years[0]
    first_mask = (df["ApprovalFY"] == first_mon) & y.notna()
    _, first_metrics = score_period(gbm_model, X.loc[first_mask], y.loc[first_mask])
    deployment_auc = first_metrics.auc
    print(f"  GBM AUC on first monitoring year (FY{first_mon}): {deployment_auc:.4f}")

    # Step 5: Drift replay
    print(f"\n[5/6] Running drift replay through {len(split.monitoring_years)} "
          f"monitoring years...")
    t0 = time.time()
    drift_results = replay_monitoring(
        df=df,
        model=gbm_model,
        year_col="ApprovalFY",
        reference_years=list(split.reference_years),
        monitoring_years=list(split.monitoring_years),
        deployment_auc=deployment_auc,
        prepare_fn=prepare_sba_features,
    )
    print(f"  Replay took {time.time() - t0:.1f}s")

    for r in drift_results:
        auc_str = f"{r.auc:.4f}" if r.auc is not None else "N/A"
        print(f"  FY{r.period} | PSI={r.score_psi:.4f} | AUC={auc_str} "
              f"| Alert={r.overall_alert}")

    # The held-back years are replayed for drift only. PSI needs no labels and
    # no model choice, so this costs nothing in terms of the hold-out, and it
    # puts the most recent years on the drift charts where a reviewer looks.
    held_out_results = replay_monitoring(
        df=df,
        model=gbm_model,
        year_col="ApprovalFY",
        reference_years=list(split.reference_years),
        monitoring_years=list(split.final_eval_years),
        deployment_auc=deployment_auc,
        prepare_fn=prepare_sba_features,
    )
    for r in held_out_results:
        print(f"  [held out] {r.period} | PSI={r.score_psi:.4f} | Alert={r.overall_alert}")

    replay_path = save_replay_results(
        drift_results, filename="sba_drift_replay.json", held_out=held_out_results,
    )
    print(f"  Saved to {replay_path}")

    # Step 6: Retraining strategies
    print("\n[6/6] Running retraining strategies...")
    t0 = time.time()
    strategies = []
    for strat_name in ["never", "scheduled", "drift_triggered"]:
        print(f"  Running '{strat_name}'...")
        result = run_strategy(
            name=strat_name,
            df=df,
            baseline_model=gbm_model,
            X=X,
            y=y,
            year_col="ApprovalFY",
            all_usable_years=list(split.usable_years),
            monitoring_years=list(split.monitoring_years),
            final_eval_years=list(split.final_eval_years),
            categorical_cols=categorical_cols,
            numeric_cols=numeric_cols,
            best_params=gbm_model.best_params,
            drift_results=drift_results,
            dataset="sba",
        )
        strategies.append(result)
        print(f"    {strat_name}: {result.n_retrains} retrains of "
              f"{result.n_attempts} attempts, "
              f"monitoring AUC={result.mean_monitoring_auc:.4f}, "
              f"final AUC={result.final_mean_auc:.4f}")
    print(f"  Strategies took {time.time() - t0:.1f}s")

    strat_path = save_strategy_results(
        strategies, filename="sba_strategy_comparison.json"
    )
    print(f"  Saved to {strat_path}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Dataset: SBA 7(a) FOIA ({len(df):,} loans)")
    print(f"Split: ref=FY{split.reference_years[0]}-FY{split.reference_years[-1]}, "
          f"mon=FY{split.monitoring_years[0]}-FY{split.monitoring_years[-1]}, "
          f"eval=FY{split.final_eval_years[0]}-FY{split.final_eval_years[-1]}")

    alert_counts = {"green": 0, "amber": 0, "red": 0}
    for r in drift_results:
        alert_counts[r.overall_alert] += 1
    print(f"Alerts: {alert_counts}")

    print("\nStrategy comparison:")
    print(f"  {'Strategy':<18} {'Retrains':>8} {'Mon AUC':>10} {'Final AUC':>10}")
    print(f"  {'-' * 48}")
    for s in strategies:
        print(f"  {s.name:<18} {s.n_retrains:>8} "
              f"{s.mean_monitoring_auc:>10.4f} {s.final_mean_auc:>10.4f}")

    with open(strat_path) as f:
        json.load(f)  # fail loudly if the saved report is not valid JSON

    return {
        "split": {
            "reference": list(split.reference_years),
            "monitoring": list(split.monitoring_years),
            "final_eval": list(split.final_eval_years),
        },
        "deployment_auc": deployment_auc,
        "drift_results": [r.summary_dict() for r in drift_results],
        "strategies": {s.name: s.to_dict() for s in strategies},
    }
