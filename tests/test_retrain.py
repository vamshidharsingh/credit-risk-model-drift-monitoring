"""Tests for the champion/challenger comparison window."""

from drift.config import PROMOTION_AUC_THRESHOLD
from drift.label_delay import known_periods
from drift.retrain import select_comparison_window, should_promote

SBA_USABLE = list(range(1991, 2022))
SBA_REFERENCE = list(range(1991, 1996))

FREDDIE_USABLE = list(range(1999, 2024))
FREDDIE_REFERENCE = list(range(1999, 2004))


class TestSelectComparisonWindow:
    def test_too_few_known_years(self):
        assert select_comparison_window([1991, 1992], []) is None

    def test_picks_most_recent_unseen_year(self):
        window = select_comparison_window(
            [1991, 1992, 1993, 1994, 1995, 1996], SBA_REFERENCE,
        )
        assert window == (1996, [1993, 1994, 1995])

    def test_no_window_while_every_known_year_is_training_data(self):
        """Early in the replay the baseline has seen every settled year."""
        assert select_comparison_window(SBA_REFERENCE, SBA_REFERENCE) is None

    def test_challenger_never_sees_the_comparison_year(self):
        comparison_year, training_years = select_comparison_window(
            list(range(1991, 1998)), SBA_REFERENCE,
        )
        assert comparison_year not in training_years
        assert all(y < comparison_year for y in training_years)

    def test_skips_years_a_retrained_champion_has_seen(self):
        window = select_comparison_window(
            list(range(1991, 1998)), [1993, 1994, 1995],
        )
        assert window == (1997, [1994, 1995, 1996])


class TestRealReplayYears:
    """The years the client flagged: the champion was scored on its own data."""

    def test_sba_first_two_monitoring_years_have_no_fair_comparison(self):
        for year in (2000, 2001):
            known = known_periods(SBA_USABLE, year, "sba")
            assert select_comparison_window(known, SBA_REFERENCE) is None, year

    def test_sba_comparison_becomes_fair_from_2002(self):
        known = known_periods(SBA_USABLE, 2002, "sba")
        window = select_comparison_window(known, SBA_REFERENCE)
        assert window is not None
        comparison_year, _ = window
        assert comparison_year not in SBA_REFERENCE

    def test_freddie_first_two_monitoring_years_have_no_fair_comparison(self):
        for year in (2005, 2006):
            known = known_periods(FREDDIE_USABLE, year, "freddie")
            assert select_comparison_window(known, FREDDIE_REFERENCE) is None, year

    def test_freddie_comparison_becomes_fair_from_2007(self):
        known = known_periods(FREDDIE_USABLE, 2007, "freddie")
        window = select_comparison_window(known, FREDDIE_REFERENCE)
        assert window is not None
        comparison_year, training_years = window
        assert comparison_year not in FREDDIE_REFERENCE
        assert comparison_year not in training_years


class TestShouldPromote:
    """A challenger needs a big enough gain AND an interval that excludes zero."""

    def test_promotes_when_both_conditions_hold(self):
        assert should_promote(0.8000, 0.8100, ci_lo=0.0040) is True

    def test_rejects_when_the_gain_is_too_small(self):
        assert should_promote(0.8000, 0.8020, ci_lo=0.0010) is False

    def test_rejects_when_the_interval_includes_zero(self):
        """A gain past the margin is still refused if it could be noise."""
        assert should_promote(0.8000, 0.8100, ci_lo=-0.0026) is False

    def test_rejects_when_the_interval_touches_zero(self):
        assert should_promote(0.8000, 0.8100, ci_lo=0.0) is False

    def test_rejects_a_gain_exactly_on_the_threshold(self):
        """The margin is strict, so a tie does not justify a model swap."""
        champion = 0.8000
        assert should_promote(
            champion, champion + PROMOTION_AUC_THRESHOLD, ci_lo=0.0040,
        ) is False

    def test_rejects_when_the_challenger_is_worse(self):
        assert should_promote(0.8100, 0.8000, ci_lo=-0.0200) is False

    def test_freddie_mac_2017_is_refused(self):
        """The real case: clears the margin by 0.0056, interval still spans zero.

        Promoted under the margin-only rule, refused once the interval counts.
        """
        assert should_promote(0.8029, 0.8085, ci_lo=-0.0026) is False
