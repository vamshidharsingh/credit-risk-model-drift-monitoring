"""Tests for drift detection — PSI, KS, chi-square, alerts."""

import numpy as np
import pandas as pd
import pytest

from drift.drift import (
    FeatureDrift,
    PeriodDriftResult,
    compute_chi2_categorical,
    compute_feature_drift,
    compute_ks_numeric,
    compute_psi_categorical,
    compute_psi_numeric,
    compute_psi_scores,
)


class TestPSINumeric:
    def test_identical_distribution_is_zero(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 10_000)
        assert compute_psi_numeric(x, x) == pytest.approx(0, abs=0.01)

    def test_shifted_distribution_is_positive(self):
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 10_000)
        cur = rng.normal(1, 1, 10_000)
        assert compute_psi_numeric(ref, cur) > 0.1

    def test_binary_feature_shift_detected(self):
        ref = np.array([1.0] * 1000)
        cur = np.array([1.0] * 700 + [0.0] * 300)
        assert compute_psi_numeric(ref, cur) > 0.1

    def test_empty_reference_returns_zero(self):
        assert compute_psi_numeric(np.array([]), np.array([1, 2, 3])) == 0.0

    def test_empty_current_returns_zero(self):
        assert compute_psi_numeric(np.array([1, 2, 3]), np.array([])) == 0.0

    def test_nan_values_excluded(self):
        ref = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
        psi = compute_psi_numeric(ref, ref)
        assert psi == pytest.approx(0, abs=0.01)

    def test_all_same_value_returns_zero(self):
        ref = np.array([5.0] * 100)
        cur = np.array([5.0] * 100)
        assert compute_psi_numeric(ref, cur) == 0.0


class TestPSIBinsComeFromTheReference:
    """The current period must never define a bin."""

    def test_noise_on_a_discrete_feature_does_not_explode_the_psi(self):
        """The bug this guards against.

        An ordinal code with a little noise added is still the same
        distribution. Matching on exact values would give every perturbed
        reading a bin of its own, and the statistic would measure how many
        distinct values the sample happens to contain.
        """
        rng = np.random.default_rng(42)
        ref = rng.integers(0, 7, 12_000).astype(float)
        cur = rng.integers(0, 7, 600).astype(float) + rng.normal(0, 0.05, 600)
        assert compute_psi_numeric(ref, cur) < 0.10

    def test_a_real_shift_in_a_discrete_feature_is_still_caught(self):
        rng = np.random.default_rng(42)
        ref = rng.integers(0, 7, 12_000).astype(float)
        cur = rng.integers(4, 7, 600).astype(float)
        assert compute_psi_numeric(ref, cur) > 0.25

    def test_psi_does_not_grow_with_the_number_of_distinct_values(self):
        """Same underlying distribution, more distinct values in one sample."""
        rng = np.random.default_rng(7)
        ref = rng.integers(0, 5, 10_000).astype(float)
        coarse = rng.integers(0, 5, 2_000).astype(float)
        fine = coarse + rng.normal(0, 0.02, 2_000)
        assert compute_psi_numeric(ref, fine) < compute_psi_numeric(ref, coarse) + 0.05

    def test_a_constant_reference_detects_new_values(self):
        """interest_rate_missing: 1 for every reference loan, then mixed."""
        ref = np.ones(10_000)
        cur = np.concatenate([np.ones(5_000), np.zeros(5_000)])
        assert compute_psi_numeric(ref, cur) > 1.0

    def test_a_constant_reference_that_stays_constant_is_zero(self):
        ref = np.ones(10_000)
        assert compute_psi_numeric(ref, np.ones(2_000)) == pytest.approx(0, abs=0.01)


class TestPSIMissingValues:
    """Missing is a bin, not rows to throw away."""

    def test_a_field_that_stops_being_blank_registers_as_drift(self):
        rng = np.random.default_rng(1)
        ref = np.full(5_000, np.nan)              # never recorded
        cur = rng.normal(7.5, 1.5, 5_000)         # always recorded
        assert compute_psi_numeric(ref, cur) > 1.0

    def test_a_field_that_starts_being_blank_registers_too(self):
        rng = np.random.default_rng(1)
        ref = rng.normal(7.5, 1.5, 5_000)
        cur = np.full(5_000, np.nan)
        assert compute_psi_numeric(ref, cur) > 1.0

    def test_a_partial_change_in_missingness_registers(self):
        rng = np.random.default_rng(2)
        vals = rng.normal(0, 1, 10_000)
        ref = vals.copy()
        ref[:5_000] = np.nan                      # 50% blank
        cur = vals.copy()
        cur[:500] = np.nan                        # 5% blank
        assert compute_psi_numeric(ref, cur) > 0.25

    def test_identical_missingness_adds_nothing(self):
        rng = np.random.default_rng(3)
        x = rng.normal(0, 1, 10_000)
        x[:2_000] = np.nan
        assert compute_psi_numeric(x, x) == pytest.approx(0, abs=0.01)

    def test_a_blank_is_not_treated_as_a_zero(self):
        """The reason the fill matters: 0 and 'not recorded' are different."""
        rng = np.random.default_rng(4)
        ref = np.full(4_000, np.nan)
        blank_vs_values = compute_psi_numeric(ref, rng.normal(7.5, 1.5, 4_000))
        zeros_vs_values = compute_psi_numeric(
            np.zeros(4_000), rng.normal(7.5, 1.5, 4_000),
        )
        assert blank_vs_values > 0 and zeros_vs_values > 0
        assert blank_vs_values != zeros_vs_values


class TestPSICategorical:
    def test_identical_is_zero(self):
        s = pd.Series(["A"] * 500 + ["B"] * 500)
        assert compute_psi_categorical(s, s) == pytest.approx(0, abs=0.01)

    def test_shifted_is_positive(self):
        ref = pd.Series(["A"] * 500 + ["B"] * 500)
        cur = pd.Series(["A"] * 800 + ["B"] * 200)
        assert compute_psi_categorical(ref, cur) > 0.05

    def test_new_category_detected(self):
        ref = pd.Series(["A"] * 500 + ["B"] * 500)
        cur = pd.Series(["A"] * 400 + ["B"] * 400 + ["C"] * 200)
        assert compute_psi_categorical(ref, cur) > 0.05

    def test_single_category_returns_zero(self):
        s = pd.Series(["A"] * 100)
        assert compute_psi_categorical(s, s) == 0.0


class TestPSIScores:
    def test_identical_is_zero(self):
        rng = np.random.default_rng(42)
        scores = rng.uniform(0, 1, 10_000)
        assert compute_psi_scores(scores, scores) == pytest.approx(0, abs=0.01)

    def test_shifted_is_positive(self):
        rng = np.random.default_rng(42)
        ref = rng.beta(2, 8, 10_000)
        cur = rng.beta(4, 6, 10_000)
        assert compute_psi_scores(ref, cur) > 0.1

    def test_detects_a_shift_in_scores_bunched_near_zero(self):
        """The real shape of a default model's output.

        Almost all scores sit below 0.10, so ten equal-width bins across
        [0, 1] leave nine of them empty and the statistic cannot move. Bins
        cut on the reference quantiles have to register a shift this large.
        """
        rng = np.random.default_rng(42)
        ref = rng.beta(1, 120, 50_000)   # ~99% below 0.05
        cur = rng.beta(1, 60, 50_000)    # same shape, mass roughly doubled

        assert (ref < 0.10).mean() > 0.95, "reference should be bunched near zero"
        assert compute_psi_scores(ref, cur) > 0.25

    def test_counts_scores_outside_the_reference_range(self):
        """Current scores beyond the reference min and max must not vanish."""
        rng = np.random.default_rng(0)
        ref = rng.uniform(0.2, 0.4, 10_000)
        cur = rng.uniform(0.6, 0.9, 10_000)
        assert compute_psi_scores(ref, cur) > 1.0


class TestKSNumeric:
    def test_identical_is_zero(self):
        x = np.arange(100, dtype=float)
        assert compute_ks_numeric(x, x) == pytest.approx(0, abs=0.001)

    def test_shifted_is_large(self):
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 1000)
        cur = rng.normal(2, 1, 1000)
        assert compute_ks_numeric(ref, cur) > 0.5

    def test_empty_returns_zero(self):
        assert compute_ks_numeric(np.array([]), np.array([1.0])) == 0.0


class TestChi2Categorical:
    def test_identical_not_significant(self):
        s = pd.Series(["A"] * 500 + ["B"] * 500)
        _, pval = compute_chi2_categorical(s, s)
        assert pval > 0.05

    def test_different_is_significant(self):
        ref = pd.Series(["A"] * 500 + ["B"] * 500)
        cur = pd.Series(["A"] * 800 + ["B"] * 200)
        _, pval = compute_chi2_categorical(ref, cur)
        assert pval < 0.05

    def test_single_category_returns_neutral(self):
        s = pd.Series(["A"] * 100)
        stat, pval = compute_chi2_categorical(s, s)
        assert stat == 0.0
        assert pval == 1.0


class TestFeatureDrift:
    def test_green_alert(self):
        d = FeatureDrift("x", psi=0.05, ks=0.03, chi2_stat=None, chi2_pval=None,
                         is_categorical=False)
        assert d.alert == "green"

    def test_amber_alert(self):
        d = FeatureDrift("x", psi=0.15, ks=0.1, chi2_stat=None, chi2_pval=None,
                         is_categorical=False)
        assert d.alert == "amber"

    def test_red_alert(self):
        d = FeatureDrift("x", psi=0.30, ks=0.2, chi2_stat=None, chi2_pval=None,
                         is_categorical=False)
        assert d.alert == "red"


class TestComputeFeatureDrift:
    def test_returns_sorted_by_psi(self):
        rng = np.random.default_rng(42)
        ref = pd.DataFrame({
            "a": rng.normal(0, 1, 1000),
            "b": rng.normal(0, 1, 1000),
        })
        cur = pd.DataFrame({
            "a": rng.normal(0, 1, 1000),
            "b": rng.normal(5, 1, 1000),  # big shift
        })
        drifts = compute_feature_drift(ref, cur, ["a", "b"], [])
        assert drifts[0].name == "b"
        assert drifts[0].psi > drifts[1].psi


class TestPeriodDriftResult:
    def _make(self, score_psi=0.05, feature_drifts=None, auc_drop=0.01):
        return PeriodDriftResult(
            period=2000, n_samples=1000, n_defaults=50, default_rate=0.05,
            score_psi=score_psi, feature_drifts=feature_drifts or [],
            auc=0.90, auc_drop=auc_drop, deployment_auc=0.91,
        )

    def test_green_overall(self):
        assert self._make().overall_alert == "green"

    def test_amber_score_drives_overall(self):
        r = self._make(score_psi=0.15)
        assert r.score_alert == "amber"
        assert r.overall_alert == "amber"

    def test_red_score_drives_overall(self):
        r = self._make(score_psi=0.30)
        assert r.score_alert == "red"
        assert r.overall_alert == "red"

    def test_feature_count_amber_does_not_drive_overall(self):
        drifts = [
            FeatureDrift(f"f{i}", 0.15, 0.1, None, None, False) for i in range(3)
        ]
        r = self._make(feature_drifts=drifts)
        assert r.feature_alert == "amber"
        assert r.overall_alert == "green"

    def test_feature_count_red_does_not_drive_overall(self):
        drifts = [
            FeatureDrift(f"f{i}", 0.30, 0.2, None, None, False) for i in range(3)
        ]
        r = self._make(feature_drifts=drifts)
        assert r.feature_alert == "red"
        assert r.overall_alert == "green"

    def test_auc_drop_does_not_drive_overall(self):
        r = self._make(auc_drop=0.05)
        assert r.auc_alert == "amber"
        assert r.overall_alert == "green"

    def test_score_psi_alone_sets_overall(self):
        drifts = [
            FeatureDrift(f"f{i}", 0.30, 0.2, None, None, False) for i in range(3)
        ]
        r = self._make(score_psi=0.30, feature_drifts=drifts, auc_drop=0.05)
        assert r.overall_alert == r.score_alert == "red"

    def test_summary_dict_keys(self):
        d = self._make().summary_dict()
        assert "period" in d
        assert "score_psi" in d
        assert "overall_alert" in d
        assert "top_drifting" in d
