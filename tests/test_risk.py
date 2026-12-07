"""Tests for bonds.risk: modified duration and DV01.

DV01 is checked against repricing at annual, semiannual and quarterly
compounding. Face comes first in the DV01 functions and the default
frequency is semiannual.
"""
import pytest

from bonds import risk, valuation

FREQS = [1, 2, 4]
COMPOUNDINGS = [1, 2, 4]
CASES = [(0.05, 10, 0.05), (0.06, 5, 0.05), (0.0375, 7, 0.0488), (0.07, 30, 0.09), (0.0, 8, 0.03)]


def reprice_dv01(cf, rate, compounding):
    """Central-difference price change for a 1bp move, from the cash flow table."""
    up = valuation.present_value(cf, rate + 1e-4, compounding)
    down = valuation.present_value(cf, rate - 1e-4, compounding)
    return (down - up) / 2


class TestModifiedDuration:
    @pytest.mark.parametrize("freq", FREQS)
    @pytest.mark.parametrize("c,n,y", CASES)
    def test_matches_finite_difference(self, c, n, y, freq):
        h = 1e-6
        p = valuation.bond_price(100, c, n, y, freq)
        fd = -(valuation.bond_price(100, c, n, y + h, freq) - valuation.bond_price(100, c, n, y - h, freq)) / (2 * h * p)
        assert risk.modified_duration(c, n, y, freq) == pytest.approx(fd, rel=1e-7)

    @pytest.mark.parametrize("years", [4.8, 0.3, 7.25])
    def test_fractional_years_match_finite_difference(self, years):
        h = 1e-6
        p = valuation.bond_price(100, 0.05, years, 0.05)
        fd = -(valuation.bond_price(100, 0.05, years, 0.05 + h) - valuation.bond_price(100, 0.05, years, 0.05 - h)) / (2 * h * p)
        assert risk.modified_duration(0.05, years, 0.05) == pytest.approx(fd, rel=1e-7)

    def test_worked_example(self):
        # 5Y 6% annual at 5%: Dmac 4.4778, Dmod 4.2645
        assert round(risk.modified_duration(0.06, 5, 0.05, freq=1), 4) == 4.2645
        assert round(risk.modified_duration(0.06, 5, 0.05, freq=1) * 1.05, 4) == 4.4778

    @pytest.mark.parametrize("freq", FREQS)
    def test_zero_coupon_is_maturity_over_one_plus_period_yield(self, freq):
        assert risk.modified_duration(0.0, 8, 0.03, freq) == pytest.approx(8 / (1 + 0.03 / freq), rel=1e-14)

    def test_default_is_semiannual(self):
        assert risk.modified_duration(0.05, 10, 0.05) == pytest.approx(risk.modified_duration(0.05, 10, 0.05, 2))
        assert risk.modified_duration(0.05, 10, 0.05) != pytest.approx(risk.modified_duration(0.05, 10, 0.05, 1))


class TestDV01:
    def test_worked_example(self):
        # 5Y 6% annual at 5%: $0.4449 per $1,000 bond
        assert round(risk.dv01(1000, 0.06, 5, 0.05, freq=1), 4) == 0.4449

    @pytest.mark.parametrize("freq", FREQS)
    @pytest.mark.parametrize("c,n,y", CASES)
    def test_matches_price_bump(self, c, n, y, freq):
        face = 1_000_000
        up = valuation.bond_price(face, c, n, y + 1e-4, freq)
        down = valuation.bond_price(face, c, n, y - 1e-4, freq)
        assert risk.dv01(face, c, n, y, freq) == pytest.approx((down - up) / 2, rel=1e-6)

    @pytest.mark.parametrize("freq", FREQS)
    @pytest.mark.parametrize("c,n,y", CASES)
    def test_matches_analytic_duration_dv01(self, c, n, y, freq):
        assert risk.dv01(100, c, n, y, freq) == pytest.approx(risk.dv01_linear(100, c, n, y, freq), rel=1e-5)

    def test_fractional_years_match_analytic(self):
        assert risk.dv01(100, 0.05, 4.8, 0.05) == pytest.approx(risk.dv01_linear(100, 0.05, 4.8, 0.05), rel=1e-5)

    def test_face_scales(self):
        assert risk.dv01(1_000_000, 0.05, 10, 0.05) == pytest.approx(10_000 * risk.dv01(100, 0.05, 10, 0.05), rel=1e-12)

    @pytest.mark.parametrize("epsilon", [1e-3, 1e-5, 1e-6])
    def test_epsilon_barely_matters(self, epsilon):
        assert risk.dv01(100, 0.05, 10, 0.05, epsilon=epsilon) == pytest.approx(risk.dv01(100, 0.05, 10, 0.05), rel=1e-3)

    def test_up_side_smaller_than_down_side(self):
        """Convexity: the price falls less for a rate rise than it gains for a rate fall."""
        up = valuation.bond_price(100, 0.05, 10, 0.05) - valuation.bond_price(100, 0.05, 10, 0.0501)
        down = valuation.bond_price(100, 0.05, 10, 0.0499) - valuation.bond_price(100, 0.05, 10, 0.05)
        assert 0 < up < down

    def test_longer_bond_has_larger_dv01(self):
        assert risk.dv01(100, 0.05, 2, 0.05) < risk.dv01(100, 0.05, 10, 0.05) < risk.dv01(100, 0.05, 30, 0.05)

    def test_zero_face(self):
        assert risk.dv01(0, 0.05, 10, 0.05) == 0

    @pytest.mark.parametrize("epsilon", [0, -1e-4])
    def test_epsilon_must_be_positive(self, epsilon):
        with pytest.raises(ValueError, match="epsilon"):
            risk.dv01(100, 0.05, 10, 0.05, epsilon=epsilon)

    def test_annual_and_semiannual_week2_check(self):
        """10Y 5% at par, $1M: the annual DV01 is $772.17 and the semiannual (default) is $779.46."""
        assert risk.dv01(1_000_000, 0.05, 10, 0.05, freq=1) == pytest.approx(772.17, abs=0.01)
        assert risk.dv01(1_000_000, 0.05, 10, 0.05) == pytest.approx(779.46, abs=0.01)
        cf = valuation.cash_flows(0.05, 10, face=1_000_000, freq=2)
        assert reprice_dv01(cf, 0.05, 2) == pytest.approx(779.46, abs=0.01)

    @pytest.mark.parametrize("compounding", COMPOUNDINGS)
    @pytest.mark.parametrize("freq", FREQS)
    def test_repricing_matches_dollar_duration(self, freq, compounding):
        """DV01 from repricing equals the dollar duration x 1bp, for every freq and compounding."""
        y = 0.05
        cf = valuation.cash_flows(0.05, 10, freq=freq)
        t = cf["t"].to_numpy()
        flows = cf["cash_flow"].to_numpy()
        pv = flows * (1 + y / compounding) ** (-compounding * t)
        dollar_duration = (t * pv).sum() / (1 + y / compounding)
        assert reprice_dv01(cf, y, compounding) == pytest.approx(dollar_duration * 1e-4, rel=1e-5)


class TestCashFlowsBuiltOnce:
    @pytest.mark.parametrize("func,args", [
        (risk.dv01, (100, 0.05, 10, 0.05)),
        (risk.dv01_linear, (100, 0.05, 10, 0.05)),
        (risk.modified_duration, (0.05, 10, 0.05)),
    ])
    def test_one_cash_flow_table_per_call(self, func, args):
        from unittest import mock
        with mock.patch.object(risk, "cash_flows", wraps=risk.cash_flows) as cf:
            func(*args)
        assert cf.call_count == 1

    def test_dv01_linear_zero_face(self):
        assert risk.dv01_linear(0, 0.05, 10, 0.05) == 0


class TestEmptyCashFlows:
    def test_private_duration_still_raises_on_no_flows(self):
        # Bond.modified_duration returns 0.0 on the maturity day; the risk helper itself is unchanged
        import pandas as pd
        empty = pd.DataFrame({"t": [], "cash_flow": []}, dtype=float)
        with pytest.raises(ValueError, match="sum to 0"):
            risk._modified_duration(empty, 0.05, 2)
