"""Drift detection — PSI, KS, chi-square, and alert classification."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from drift.config import (
    ALERT_AMBER_FEATURE_PSI,
    ALERT_AMBER_SCORE_PSI,
    ALERT_GREEN_FEATURE_PSI,
    ALERT_GREEN_SCORE_PSI,
    ALERT_RED_FEATURE_COUNT,
    AUC_DROP_THRESHOLD,
    PSI_BINS,
    PSI_FLOOR,
)

# ── PSI ─────────────────────────────────────────────────────────────────────


def _reference_bin_edges(ref: np.ndarray, n_bins: int) -> np.ndarray | None:
    """Bin edges taken from the reference distribution alone.

    The current period never defines a bin. If it did, a feature could score a
    large PSI purely for having more distinct values than the reference, which
    is a property of the sample rather than of the drift.

    Three cases, by how the reference is shaped:

    * **Constant.** One value and nothing else. Two bins: equal to it, and not.
      Enough to catch a field that was fixed and no longer is.
    * **Few distinct values** (an ordinal code, a small integer, an indicator).
      One bin per reference value, with edges at the midpoints between them, so
      a current value that has been nudged off the exact integer still lands in
      the bin it belongs to. Matching on exact equality instead would put every
      perturbed value in its own bin and the statistic would measure noise.
    * **Continuous.** Quantile edges, so each bin holds an equal share of the
      reference.

    The outer edges are open, so current values beyond the reference range are
    counted in the end bins rather than dropped.
    """
    uniq = np.unique(ref)

    if len(uniq) == 1:
        v = uniq[0]
        step = max(abs(v), 1.0) * 1e-6
        return np.array([-np.inf, v - step, v + step, np.inf])

    if len(uniq) <= n_bins:
        midpoints = (uniq[:-1] + uniq[1:]) / 2.0
        return np.concatenate([[-np.inf], midpoints, [np.inf]])

    edges = np.unique(np.percentile(ref, np.linspace(0, 100, n_bins + 1)))
    if len(edges) < 2:
        return None
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def compute_psi_numeric(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = PSI_BINS,
    floor: float = PSI_FLOOR,
) -> float:
    """PSI for a numeric feature, with missing values as their own bin.

    Quantile bins are cut on the reference distribution. Features with few
    unique values (binary indicators, small integers) fall back to value-based
    binning, so a shift from all-1 to mixed 0/1 is detected rather than lost
    to a collapsed quantile grid.

    Missing is a bin, not a row to discard. "This field was never recorded and
    now always is" is one of the largest real shifts a feature can undergo,
    and it is invisible if the blanks are dropped before binning.
    """
    ref_all = np.asarray(reference, dtype=float)
    cur_all = np.asarray(current, dtype=float)

    n_ref, n_cur = len(ref_all), len(cur_all)
    if n_ref == 0 or n_cur == 0:
        return 0.0

    # Missing gets a bin of its own rather than being dropped. A field that was
    # blank for every loan and is now always recorded has moved as far as a
    # field can, and dropping the blanks hides exactly that. It also keeps a
    # blank distinct from a real zero, which matters for a rate or an amount.
    ref_missing = float(np.isnan(ref_all).mean())
    cur_missing = float(np.isnan(cur_all).mean())

    ref = ref_all[~np.isnan(ref_all)]
    cur = cur_all[~np.isnan(cur_all)]

    psi = 0.0
    if ref_missing > 0 or cur_missing > 0:
        r = max(ref_missing, floor)
        c = max(cur_missing, floor)
        psi += (c - r) * np.log(c / r)

    # Everything below is the observed part of each distribution, weighted by
    # how much of that distribution is actually observed, so the missing bin
    # and the value bins together sum to one.
    if len(ref) == 0 or len(cur) == 0:
        return float(psi)

    ref_weight = len(ref) / n_ref
    cur_weight = len(cur) / n_cur

    bin_edges = _reference_bin_edges(ref, n_bins)
    if bin_edges is None:
        return float(psi)

    ref_counts = np.histogram(ref, bins=bin_edges)[0]
    cur_counts = np.histogram(cur, bins=bin_edges)[0]
    ref_pcts = ref_counts / max(ref_counts.sum(), 1) * ref_weight
    cur_pcts = cur_counts / max(cur_counts.sum(), 1) * cur_weight

    ref_pcts = np.maximum(ref_pcts, floor)
    cur_pcts = np.maximum(cur_pcts, floor)
    psi += float(np.sum((cur_pcts - ref_pcts) * np.log(cur_pcts / ref_pcts)))
    return float(psi)


def compute_psi_categorical(
    reference: pd.Series,
    current: pd.Series,
    floor: float = PSI_FLOOR,
) -> float:
    """PSI for a categorical feature using frequency proportions."""
    all_cats = sorted(set(reference.unique()) | set(current.unique()))
    if len(all_cats) < 2:
        return 0.0

    ref_counts = reference.value_counts()
    cur_counts = current.value_counts()
    ref_total = max(len(reference), 1)
    cur_total = max(len(current), 1)

    psi = 0.0
    for cat in all_cats:
        ref_pct = max(ref_counts.get(cat, 0) / ref_total, floor)
        cur_pct = max(cur_counts.get(cat, 0) / cur_total, floor)
        psi += (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)

    return float(psi)


def compute_psi_scores(
    reference_scores: np.ndarray,
    current_scores: np.ndarray,
    n_bins: int = PSI_BINS,
    floor: float = PSI_FLOOR,
) -> float:
    """PSI for model scores, using quantile bins cut on the reference scores.

    The bins have to come from the reference distribution, not from an even
    split of [0, 1]. A default model puts almost all of its probability mass
    near zero: on the Freddie Mac reference years 98.6% of scores fall below
    0.10, with a median of 0.0038. Ten equal-width bins therefore leave nine
    of them nearly empty, both proportions in the first bin sit near 0.98,
    and the statistic can barely move however far the scores shift. Measured
    that way Freddie Mac looked stable for seventeen straight years and three
    separate years returned an identical value.

    Quantile bins put an equal share of the reference scores in each bin, so
    every bin carries real mass and a shift anywhere in the distribution
    registers. This is the standard construction and the one
    ``compute_psi_numeric`` already uses for features.
    """
    ref = np.asarray(reference_scores, dtype=float)
    cur = np.asarray(current_scores, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    bin_edges = np.unique(np.percentile(ref, np.linspace(0, 100, n_bins + 1)))
    if len(bin_edges) < 2:
        return 0.0

    # Open the outer edges so current scores outside the reference range are
    # counted in the end bins rather than dropped by np.histogram.
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts = np.histogram(ref, bins=bin_edges)[0]
    cur_counts = np.histogram(cur, bins=bin_edges)[0]

    ref_pct = np.maximum(ref_counts / max(ref_counts.sum(), 1), floor)
    cur_pct = np.maximum(cur_counts / max(cur_counts.sum(), 1), floor)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


# ── KS ──────────────────────────────────────────────────────────────────────


def compute_ks_numeric(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample KS statistic for a numeric feature."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    return float(sp_stats.ks_2samp(ref, cur).statistic)


# ── Chi-square ──────────────────────────────────────────────────────────────


def compute_chi2_categorical(
    reference: pd.Series,
    current: pd.Series,
) -> tuple[float, float]:
    """Chi-square test of independence between reference and current periods."""
    all_cats = sorted(set(reference.unique()) | set(current.unique()))

    ref_counts = reference.value_counts()
    cur_counts = current.value_counts()

    ref_obs = np.array([ref_counts.get(c, 0) for c in all_cats])
    cur_obs = np.array([cur_counts.get(c, 0) for c in all_cats])

    contingency = np.array([ref_obs, cur_obs])
    nonzero = contingency.sum(axis=0) > 0
    contingency = contingency[:, nonzero]

    if contingency.shape[1] < 2:
        return 0.0, 1.0

    stat, p_val, _, _ = sp_stats.chi2_contingency(contingency)
    return float(stat), float(p_val)


# ── Feature drift ───────────────────────────────────────────────────────────


@dataclass
class FeatureDrift:
    """Drift result for one feature."""

    name: str
    psi: float
    ks: float | None
    chi2_stat: float | None
    chi2_pval: float | None
    is_categorical: bool

    @property
    def alert(self) -> str:
        if self.psi >= ALERT_AMBER_FEATURE_PSI:
            return "red"
        if self.psi >= ALERT_GREEN_FEATURE_PSI:
            return "amber"
        return "green"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "psi": round(self.psi, 4),
            "ks": round(self.ks, 4) if self.ks is not None else None,
            "chi2_stat": round(self.chi2_stat, 2) if self.chi2_stat is not None else None,
            "chi2_pval": round(self.chi2_pval, 4) if self.chi2_pval is not None else None,
            "alert": self.alert,
            "is_categorical": self.is_categorical,
        }


def compute_feature_drift(
    ref_X: pd.DataFrame,
    cur_X: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[FeatureDrift]:
    """Compute drift for all features, returned sorted by PSI descending."""
    results: list[FeatureDrift] = []

    for col in numeric_cols:
        if col not in ref_X.columns or col not in cur_X.columns:
            continue
        ref_vals = ref_X[col].to_numpy(dtype=float)
        cur_vals = cur_X[col].to_numpy(dtype=float)
        psi = compute_psi_numeric(ref_vals, cur_vals)
        ks = compute_ks_numeric(ref_vals, cur_vals)
        results.append(FeatureDrift(
            name=col, psi=psi, ks=ks,
            chi2_stat=None, chi2_pval=None, is_categorical=False,
        ))

    for col in categorical_cols:
        if col not in ref_X.columns or col not in cur_X.columns:
            continue
        psi = compute_psi_categorical(ref_X[col], cur_X[col])
        chi2_stat, chi2_pval = compute_chi2_categorical(ref_X[col], cur_X[col])
        results.append(FeatureDrift(
            name=col, psi=psi, ks=None,
            chi2_stat=chi2_stat, chi2_pval=chi2_pval, is_categorical=True,
        ))

    return sorted(results, key=lambda d: d.psi, reverse=True)


# ── Period result and alert classification ──────────────────────────────────


@dataclass
class PeriodDriftResult:
    """Full drift result for one monitoring period.

    Beyond AUC, the period carries the metrics a credit risk reviewer asks
    for: Gini and KS for how well the model separates, PR-AUC for how it does
    on a rare outcome, and Brier plus the predicted-against-actual default
    rate for whether its probabilities still mean what they say. A model can
    keep ranking borrowers correctly while its probabilities drift away from
    reality, and only the calibration figures show that.
    """

    period: int
    n_samples: int
    n_defaults: int
    default_rate: float
    score_psi: float
    feature_drifts: list[FeatureDrift]
    auc: float | None
    auc_drop: float | None
    deployment_auc: float  # AUC on the first unseen period, the drop baseline
    gini: float | None = None
    ks: float | None = None
    pr_auc: float | None = None
    brier: float | None = None
    predicted_default_rate: float | None = None
    calibration_bins: list[dict] = field(default_factory=list)

    @property
    def score_alert(self) -> str:
        if self.score_psi >= ALERT_AMBER_SCORE_PSI:
            return "red"
        if self.score_psi >= ALERT_GREEN_SCORE_PSI:
            return "amber"
        return "green"

    @property
    def n_features_amber(self) -> int:
        return sum(1 for d in self.feature_drifts if d.alert in ("amber", "red"))

    @property
    def n_features_red(self) -> int:
        return sum(1 for d in self.feature_drifts if d.alert == "red")

    @property
    def feature_alert(self) -> str:
        if self.n_features_red >= ALERT_RED_FEATURE_COUNT:
            return "red"
        if self.n_features_amber >= ALERT_RED_FEATURE_COUNT:
            return "amber"
        return "green"

    @property
    def auc_alert(self) -> str:
        if self.auc_drop is not None and self.auc_drop >= AUC_DROP_THRESHOLD:
            return "amber"
        return "green"

    @property
    def overall_alert(self) -> str:
        """The headline alert for the period, taken from the score PSI alone.

        Feature drift and the drop in AUC are still computed and reported
        alongside it, but they no longer set this colour. A period is judged
        on how far the model's own score distribution has moved, which is the
        signal a credit team acts on.
        """
        return self.score_alert

    def summary_dict(self) -> dict:
        return {
            "period": self.period,
            "n_samples": self.n_samples,
            "default_rate_pct": round(self.default_rate * 100, 2),
            "score_psi": round(self.score_psi, 4),
            "score_alert": self.score_alert,
            "n_features_amber": self.n_features_amber,
            "n_features_red": self.n_features_red,
            "feature_alert": self.feature_alert,
            "auc_alert": self.auc_alert,
            "overall_alert": self.overall_alert,
            "auc": round(self.auc, 4) if self.auc is not None else None,
            "auc_drop": round(self.auc_drop, 4) if self.auc_drop is not None else None,
            "gini": round(self.gini, 4) if self.gini is not None else None,
            "ks": round(self.ks, 4) if self.ks is not None else None,
            "pr_auc": round(self.pr_auc, 4) if self.pr_auc is not None else None,
            "brier": round(self.brier, 5) if self.brier is not None else None,
            "predicted_default_rate_pct": (
                round(self.predicted_default_rate * 100, 2)
                if self.predicted_default_rate is not None else None
            ),
            "calibration_gap_pct": (
                round((self.predicted_default_rate - self.default_rate) * 100, 2)
                if self.predicted_default_rate is not None else None
            ),
            "calibration_bins": self.calibration_bins,
            "top_drifting": [d.to_dict() for d in self.feature_drifts[:5]],
        }
