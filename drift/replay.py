"""Replay — score each monitoring period and measure drift against reference."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable

import numpy as np
import pandas as pd

from drift.config import REPORTS_DIR
from drift.drift import PeriodDriftResult, compute_feature_drift, compute_psi_scores
from drift.metrics import compute_metrics
from drift.pipeline import TrainedModel


def replay_monitoring(
    df: pd.DataFrame,
    model: TrainedModel,
    year_col: str,
    reference_years: list[int],
    monitoring_years: list[int],
    deployment_auc: float,
    prepare_fn: Callable,
) -> list[PeriodDriftResult]:
    """Score each monitoring year, measure drift against reference.

    Parameters
    ----------
    df : DataFrame
        Full labelled dataset with a year column and ``default`` column.
    model : TrainedModel
        Baseline model (from Stage 2).
    year_col : str
        Column that holds the period (e.g. ``ApprovalFY``).
    reference_years : list[int]
        Years the model was trained on.
    monitoring_years : list[int]
        Years to replay through.
    deployment_auc : float
        The model's AUC on the first period it had not seen. Drops are
        measured against this, so it is the performance at deployment, not
        performance on the training years.
    prepare_fn : callable
        Feature preparation function (e.g. ``prepare_sba_features``).

    Returns
    -------
    list[PeriodDriftResult]
        One result per monitoring year, in chronological order.
    """
    # Prepare reference features (once). Two versions: the modelling frame,
    # where numeric blanks are filled, and a drift frame where they are left
    # as missing so PSI can count them as their own bin.
    ref_mask = df[year_col].isin(reference_years) & df["default"].notna()
    ref_df = df.loc[ref_mask]
    ref_X, ref_y, _, cat_cols, num_cols = prepare_fn(ref_df)
    ref_X_drift = _unfilled(prepare_fn, ref_df, ref_X)

    # Score reference data to get reference score distribution
    ref_probs = _score_raw(model, ref_X)

    results: list[PeriodDriftResult] = []

    for year in sorted(monitoring_years):
        yr_mask = (df[year_col] == year) & df["default"].notna()
        yr_df = df.loc[yr_mask]

        if len(yr_df) == 0:
            continue

        yr_X, yr_y, _, _, _ = prepare_fn(yr_df)

        # Score with baseline model
        yr_probs = _score_raw(model, yr_X)

        # Model performance (retrospective — labels available in our data)
        yr_metrics = None
        if len(np.unique(yr_y.dropna().values)) >= 2:
            yr_metrics = compute_metrics(yr_y.values, yr_probs)

        # Feature drift vs reference, on the unfilled frames
        yr_X_drift = _unfilled(prepare_fn, yr_df, yr_X)
        feature_drifts = compute_feature_drift(
            ref_X_drift, yr_X_drift, num_cols, cat_cols,
        )

        # Score drift vs reference
        score_psi = compute_psi_scores(ref_probs, yr_probs)

        # AUC drop from reference baseline
        auc = yr_metrics.auc if yr_metrics else None
        auc_drop = (deployment_auc - auc) if auc is not None else None

        n_defaults = int(yr_y.sum())

        results.append(PeriodDriftResult(
            period=year,
            n_samples=len(yr_y),
            n_defaults=n_defaults,
            default_rate=n_defaults / max(len(yr_y), 1),
            score_psi=score_psi,
            feature_drifts=feature_drifts,
            auc=auc,
            auc_drop=auc_drop,
            deployment_auc=deployment_auc,
            gini=yr_metrics.gini if yr_metrics else None,
            ks=yr_metrics.ks if yr_metrics else None,
            pr_auc=yr_metrics.pr_auc if yr_metrics else None,
            brier=yr_metrics.brier if yr_metrics else None,
            predicted_default_rate=yr_metrics.overall_predicted if yr_metrics else None,
            calibration_bins=yr_metrics.calibration_bins if yr_metrics else [],
        ))

    return results


def _unfilled(prepare_fn: Callable, df: pd.DataFrame, fallback: pd.DataFrame):
    """The feature frame with numeric blanks left as missing, where supported.

    Only the SBA preparation fills numeric blanks, so only it takes the flag.
    Everything else already leaves them in place and is returned unchanged.
    """
    # Check the signature rather than catching TypeError, which would also
    # swallow a genuine type error raised inside the preparation itself.
    if "fill_numeric_na" in inspect.signature(prepare_fn).parameters:
        return prepare_fn(df, fill_numeric_na=False)[0]
    return fallback


def _score_raw(model: TrainedModel, X: pd.DataFrame) -> np.ndarray:
    """Score a DataFrame with the model, applying rare-category grouping."""
    X_scored = X.copy()
    for col in model.categorical_cols:
        if col in X_scored.columns:
            keep = model.rare_map.get(col, set())
            if keep:
                X_scored[col] = X_scored[col].where(X_scored[col].isin(keep), "Other")
    return model.pipeline.predict_proba(X_scored)[:, 1]


def save_replay_results(
    results: list[PeriodDriftResult],
    filename: str = "sba_drift_replay.json",
    held_out: list[PeriodDriftResult] | None = None,
) -> str:
    """Save replay results to reports/ as JSON.

    `held_out` carries the final evaluation periods, replayed for drift only.
    They are stored separately from `periods` on purpose: measuring drift on
    them is unsupervised and costs nothing, but they must not reach any
    retraining decision or any headline count, or they stop being held out.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / filename

    data = {
        "dataset": "sba",
        "n_periods": len(results),
        "periods": [r.summary_dict() for r in results],
        "held_out_periods": [r.summary_dict() for r in (held_out or [])],
        "alert_summary": {
            "green": sum(1 for r in results if r.overall_alert == "green"),
            "amber": sum(1 for r in results if r.overall_alert == "amber"),
            "red": sum(1 for r in results if r.overall_alert == "red"),
        },
    }

    with open(path, "w") as f:
        json.dump(data, f, indent=2)

    return str(path)
