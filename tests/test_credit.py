"""Tests for bonds.credit: the default probability implied by a credit spread."""

import pytest

from bonds.credit import implied_default_probability


class TestImpliedDefaultProbability:
    def test_hundred_bp_five_years_forty_recovery(self):
        # 1 - exp(-0.01 / 0.6 * 5) = 0.07996
        assert implied_default_probability(0.01, 0.4, 5) == pytest.approx(0.0799, abs=1e-4)

    def test_defaults_are_forty_recovery_five_years(self):
        assert implied_default_probability(0.01) == implied_default_probability(0.01, 0.4, 5.0)

    def test_zero_spread_gives_zero(self):
        assert implied_default_probability(0.0) == 0.0

    def test_zero_years_gives_zero(self):
        assert implied_default_probability(0.01, years=0) == 0.0

    def test_zero_recovery_allowed(self):
        # 1 - exp(-0.01 * 1)
        assert implied_default_probability(0.01, recovery=0, years=1) == pytest.approx(0.00995, abs=1e-5)

    def test_increases_with_spread(self):
        assert implied_default_probability(0.02) > implied_default_probability(0.01)

    def test_between_zero_and_one(self):
        p = implied_default_probability(0.5, recovery=0.1, years=30)
        assert 0 < p < 1

    @pytest.mark.parametrize("recovery", [1.0, 1.5, -0.1])
    def test_recovery_outside_zero_to_one_raises(self, recovery):
        with pytest.raises(ValueError, match="recovery"):
            implied_default_probability(0.01, recovery=recovery)

    def test_negative_spread_raises(self):
        with pytest.raises(ValueError, match="spread"):
            implied_default_probability(-0.01)

    def test_negative_years_raises(self):
        with pytest.raises(ValueError, match="years"):
            implied_default_probability(0.01, years=-1)

    def test_nan_spread_raises(self):
        with pytest.raises(ValueError, match="spread"):
            implied_default_probability(float("nan"))

    def test_nan_years_raises(self):
        with pytest.raises(ValueError, match="years"):
            implied_default_probability(0.01, years=float("nan"))

    def test_nan_recovery_raises(self):
        with pytest.raises(ValueError, match="recovery"):
            implied_default_probability(0.01, recovery=float("nan"))
