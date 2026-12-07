"""Tests for bonds.valuation: cash flows, present value, bond value and yield to maturity.

Coupon frequencies 1, 2 and 4 and yield compounding of 1, 2 and 4
are checked against an independent reference price. Coupons are decimals and the
default frequency is semiannual.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from bonds import valuation
from bonds.tenor import years_between

FREQS = [1, 2, 4]
COMPOUNDINGS = [1, 2, 4]
CASES = [(0.05, 10, 0.05), (0.06, 5, 0.05), (0.0375, 7, 0.0488), (0.07, 30, 0.09), (0.0, 8, 0.03)]


def reference_price(coupon, years, y, freq, compounding, face=100):
    """Plain-loop price of an on-cycle bond (years * freq is a whole number)."""
    n = round(years * freq)
    total = 0.0
    for k in range(1, n + 1):
        t = k / freq
        flow = face * coupon / freq + (face if k == n else 0)
        total += flow * (1 + y / compounding) ** (-compounding * t)
    return total


def closed_form_price(c, y, n, face=100, freq=2):
    """Annuity formula for an on-cycle bond: c and y decimals, n years."""
    r = y / freq
    periods = n * freq
    cpn = face * c / freq
    return cpn * (1 - (1 + r) ** -periods) / r + face * (1 + r) ** -periods


class TestCashFlows:
    @pytest.mark.parametrize("freq", FREQS)
    def test_structure(self, freq):
        cf = valuation.cash_flows(0.06, 10, freq=freq)
        n = 10 * freq
        assert len(cf) == n
        assert np.max(np.abs(cf["t"].values - np.arange(1, n + 1) / freq)) < 1e-12
        assert cf["cash_flow"].iloc[0] == pytest.approx(6 / freq)
        assert cf["cash_flow"].iloc[-1] == pytest.approx(100 + 6 / freq)
        assert cf["cash_flow"].sum() == pytest.approx(160)

    def test_default_is_semiannual(self):
        cf = valuation.cash_flows(0.05, 10)
        assert len(cf) == 20
        assert cf["cash_flow"].iloc[0] == 2.5 and cf["cash_flow"].iloc[-1] == 102.5

    @pytest.mark.parametrize("freq,n,first", [(1, 5, 0.8), (2, 10, 0.3), (4, 20, 0.05)])
    def test_off_cycle(self, freq, n, first):
        """4.8 years left: payments are counted back from maturity."""
        cf = valuation.cash_flows(0.05, 4.8, freq=freq)
        assert len(cf) == n and cf["t"].iloc[0] == pytest.approx(first, abs=1e-9)
        assert cf["t"].iloc[-1] == pytest.approx(4.8)

    @pytest.mark.parametrize("freq,n", [(1, 5), (2, 10)])
    def test_date_maturity(self, freq, n):
        assert len(valuation.cash_flows(0.0475, "2031-10-31", today="2026-11-10", freq=freq)) == n

    @pytest.mark.parametrize("years,n", [(0.5, 1), (0.50000000001, 1), (0.4999999999999, 1),
                                         (9.999999999999, 20), (10 + 1e-12, 20), (0.01, 1)])
    def test_period_count_rounding(self, years, n):
        assert len(valuation.cash_flows(0.05, years)) == n

    def test_first_time_positive(self):
        for years in np.linspace(0.01, 10, 997):
            t0 = valuation.cash_flows(0.05, float(years))["t"].iloc[0]
            assert 0 < t0 <= 0.5 + 1e-12, years

    def test_face_and_quarterly(self):
        cf = valuation.cash_flows(0.06, 2, face=1000, freq=4)
        assert len(cf) == 8 and cf["cash_flow"].iloc[0] == 15 and cf["cash_flow"].iloc[-1] == 1015

    def test_maturity_today(self):
        # The final payment (coupon plus principal) falls on today, so it is already paid: no rows.
        # Before the final-payment rule this returned one row at t = 0 with 102.5.
        cf = valuation.cash_flows(0.05, "2026-11-10", today="2026-11-10")
        assert len(cf) == 0 and list(cf.columns) == ["t", "cash_flow"]

    def test_bool_maturity_rejected(self):
        # bool is an int subclass, so True would silently be a 1-year bond
        with pytest.raises(ValueError, match="bool"):
            valuation.cash_flows(0.05, True)

    def test_numpy_int_maturity(self):
        """np.int64 counts as years, not as an epoch date."""
        assert len(valuation.cash_flows(0.05, np.int64(10))) == 20

    def test_face_none_is_rejected(self):
        """None used to mean 0; now face must be a finite number of 0 or more."""
        with pytest.raises(ValueError, match="face"):
            valuation.cash_flows(0.05, 3, face=None)

    def test_face_zero_is_allowed(self):
        cf = valuation.cash_flows(0.05, 3, face=0)
        assert (cf["cash_flow"] == 0).all()


class TestDatedSchedule:
    """Coupon dates are the real calendar: maturity minus k * (12 / freq) months, each from maturity."""

    def test_coupon_on_the_day_before_is_kept(self):
        # 5% 2029-03-01 semiannual: coupons 2022-09-01, 2023-03-01, ..., 2029-03-01.
        # On 2022-08-31 the 2022-09-01 coupon is still ahead: 14 flows (13 coupons + principal).
        cf = valuation.cash_flows(0.05, "2029-03-01", today="2022-08-31")
        assert len(cf) == 14
        assert cf["t"].iloc[0] == pytest.approx(1 / 365, abs=1e-12)  # years_between(2022-08-31, 2022-09-01)
        assert cf["cash_flow"].iloc[0] == 2.5

    def test_coupon_drops_on_its_own_date(self):
        # On 2022-09-01 the coupon is paid: the first flow is 2023-03-01 at 181/365 years.
        cf = valuation.cash_flows(0.05, "2029-03-01", today="2022-09-01")
        assert len(cf) == 13
        assert cf["t"].iloc[0] == pytest.approx(181 / 365, abs=1e-12)

    def test_leap_year_case(self):
        # 5% 2028-03-01 on 2027-08-31: flows on 2027-09-01 and 2028-03-01 only.
        # 2027-08-31 -> 2028-03-01 is 183 days over the 366-day year to 2028-03-01: exactly 0.5 years.
        cf = valuation.cash_flows(0.05, "2028-03-01", today="2027-08-31")
        assert len(cf) == 2
        assert cf["t"].tolist() == pytest.approx([1 / 365, 0.5], abs=1e-12)
        assert cf["cash_flow"].tolist() == [2.5, 102.5]

    def test_end_of_month_maturity_does_not_drift(self):
        # 2029-08-31 minus 6 months is 2029-02-28 (month end), and 2028-08-31 is counted from maturity, not chained.
        cf = valuation.cash_flows(0.05, "2029-08-31", today="2028-08-30")
        assert len(cf) == 3  # 2028-08-31, 2029-02-28, 2029-08-31
        # 2028-08-30 -> 2028-08-31 is 1 day in the 366-day year 2027-08-31 to 2028-08-31
        assert cf["t"].iloc[0] == pytest.approx(1 / 366, abs=1e-12)

    def test_end_of_february_maturity_pays_on_month_end(self):
        # 2029-02-28 is the last day of its month, so every coupon is a month-end: 29 Feb 2028 (leap year),
        # 31 Aug 2028 and 28 Feb 2029. Counting from maturity without the rule would pay on 28 Aug 2028.
        cf = valuation.cash_flows(0.05, "2029-02-28", today="2028-01-01")
        expected = [date(2028, 2, 29), date(2028, 8, 31), date(2029, 2, 28)]
        assert valuation.coupon_date("2029-02-28", 1, 2) == date(2028, 8, 31)
        assert cf["t"].tolist() == pytest.approx([years_between("2028-01-01", d) for d in expected], abs=1e-12)
        assert cf["cash_flow"].tolist() == [2.5, 2.5, 102.5]

    def test_june_30_maturity_pays_on_december_31(self):
        # 2029-06-30 is a month-end: the coupon six months before maturity is 31 Dec 2028, not 30 Dec.
        cf = valuation.cash_flows(0.05, "2029-06-30", today="2028-06-01")
        assert valuation.coupon_date("2029-06-30", 1, 2) == date(2028, 12, 31)
        assert cf["t"].iloc[1] == pytest.approx(years_between("2028-06-01", "2028-12-31"), abs=1e-12)

    def test_non_month_end_maturity_keeps_the_day(self):
        # 2029-03-01 is not a month-end, so coupons keep day 1 (no month-end rule)
        assert valuation.coupon_date("2029-03-01", 1, 2) == date(2028, 9, 1)

    def test_ytm_of_a_matured_bond_raises(self):
        # no payments left once the maturity is today, so there is no yield to solve for
        with pytest.raises(ValueError, match="no payments"):
            valuation.ytm(100.0, 0.05, "2026-11-10", today="2026-11-10")

    def test_quarterly_and_monthly_dates(self):
        assert len(valuation.cash_flows(0.12, "2027-06-30", today="2026-06-30", freq=4)) == 4
        assert len(valuation.cash_flows(0.12, "2027-06-30", today="2026-06-30", freq=12)) == 12

    def test_maturity_string_and_date_give_the_same_flows(self):
        from datetime import date
        pd.testing.assert_frame_equal(
            valuation.cash_flows(0.05, "2029-03-01", today="2022-08-31"),
            valuation.cash_flows(0.05, date(2029, 3, 1), today=date(2022, 8, 31)))

    def test_today_default_is_the_current_date(self):
        from datetime import date
        far = date.today().replace(year=date.today().year + 3)
        assert valuation.cash_flows(0.05, far)["t"].iloc[0] > 0

    def test_nan_and_nat_maturity_rejected(self):
        for bad in (float("nan"), pd.NaT, np.datetime64("NaT")):
            with pytest.raises(ValueError):
                valuation.cash_flows(0.05, bad, today="2026-01-01")

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1])
    def test_bad_numeric_maturity(self, bad):
        with pytest.raises(ValueError, match="maturity"):
            valuation.cash_flows(0.05, bad)

    @pytest.mark.parametrize("coupon", [float("nan"), float("inf")])
    def test_nan_coupon_rejected(self, coupon):
        with pytest.raises(ValueError, match="decimal"):
            valuation.cash_flows(coupon, 10)

    @pytest.mark.parametrize("face", [float("nan"), float("inf"), -5, True])
    def test_bad_face_rejected(self, face):
        with pytest.raises(ValueError, match="face"):
            valuation.cash_flows(0.05, 10, face=face)

    @pytest.mark.parametrize("freq", [3, 0.5, 2.0, True])
    def test_freq_must_be_1_2_4_or_12(self, freq):
        with pytest.raises(ValueError, match="freq"):
            valuation.cash_flows(0.05, 10, freq=freq)

    def test_numpy_integer_freq_is_allowed(self):
        assert len(valuation.cash_flows(0.05, 10, freq=np.int64(2))) == 20


class TestPresentValue:
    @pytest.mark.parametrize("compounding", COMPOUNDINGS)
    @pytest.mark.parametrize("freq", FREQS)
    @pytest.mark.parametrize("c,years,y", [(0.05, 10, 0.05), (0.06, 5, 0.0488), (0.03875, 7, 0.09), (0, 8, 0.03)])
    def test_matches_reference(self, c, years, y, freq, compounding):
        cf = valuation.cash_flows(c, years, freq=freq)
        assert valuation.present_value(cf, y, compounding) == pytest.approx(
            reference_price(c, years, y, freq, compounding), abs=1e-9)

    @pytest.mark.parametrize("m", [1, 2, 4])
    @pytest.mark.parametrize("c,years", [(0.0125, 2), (0.05, 10), (0.06, 30)])
    def test_par_when_coupon_and_compounding_match(self, c, years, m):
        cf = valuation.cash_flows(c, years, freq=m)
        assert valuation.present_value(cf, c, m) == pytest.approx(100, abs=1e-9)

    def test_default_compounding_is_semiannual(self):
        cf = valuation.cash_flows(0.05, 10)
        assert valuation.present_value(cf, 0.05) == pytest.approx(100, abs=1e-9)
        assert valuation.present_value(cf, 0.05) == pytest.approx(valuation.present_value(cf, 0.05, 2))

    @pytest.mark.parametrize("compounding", COMPOUNDINGS)
    def test_zero_yield_is_sum(self, compounding):
        cf = valuation.cash_flows(0.05, 10)
        assert valuation.present_value(cf, 0.0, compounding) == 150

    @pytest.mark.parametrize("bad", [0, -2, "daily", "continuous", None])
    def test_bad_compounding(self, bad):
        with pytest.raises(ValueError):
            valuation.present_value(valuation.cash_flows(0.05, 10), 0.05, bad)


class TestBondValue:
    @pytest.mark.parametrize("freq", FREQS)
    @pytest.mark.parametrize("c,n", [(0.05, 10), (0.0425, 7), (0.07, 30)])
    def test_par(self, c, n, freq):
        assert valuation.bond_price(100, c, n, c, freq) == pytest.approx(100, abs=1e-10)

    @pytest.mark.parametrize("freq", FREQS)
    @pytest.mark.parametrize("c,n,y", CASES)
    def test_closed_form(self, c, n, y, freq):
        assert valuation.bond_price(100, c, n, y, freq) == pytest.approx(
            closed_form_price(c, y, n, freq=freq), abs=1e-10)

    @pytest.mark.parametrize("freq", FREQS)
    @pytest.mark.parametrize("c,n,y", CASES)
    def test_matches_reference(self, c, n, y, freq):
        assert valuation.bond_price(100, c, n, y, freq) == pytest.approx(
            reference_price(c, n, y, freq, freq), abs=1e-10)

    def test_default_is_semiannual(self):
        assert valuation.bond_price(100, 0.05, 5, 0.04) == pytest.approx(valuation.bond_price(100, 0.05, 5, 0.04, 2))
        assert valuation.bond_price(100, 0.05, 5, 0.04) != pytest.approx(valuation.bond_price(100, 0.05, 5, 0.04, 1))

    def test_worked_examples(self):
        # 5Y 6% annual at 5%, $1,000 face -> 1,043.29
        assert round(valuation.bond_price(1000, 0.06, 5, 0.05, 1), 2) == 1043.29
        # 5Y 5% semiannual, $1,000 face, at 4% and 6%
        assert round(valuation.bond_price(1000, 0.05, 5, 0.04), 2) == 1044.91
        assert round(valuation.bond_price(1000, 0.05, 5, 0.06), 2) == 957.35

    def test_face_scales(self):
        assert valuation.bond_price(1_000_000, 0.05, 10, 0.06) == pytest.approx(
            10_000 * valuation.bond_price(100, 0.05, 10, 0.06), rel=1e-14)

    def test_fractional_years_use_a_short_first_period(self):
        """4.8 years: first payment at 0.8 years (annual), so it differs from a 5 year bond."""
        price = valuation.bond_price(100, 0.05, 4.8, 0.06, 1)
        assert price == pytest.approx(valuation.present_value(valuation.cash_flows(0.05, 4.8, freq=1), 0.06, 1))
        assert price != pytest.approx(valuation.bond_price(100, 0.05, 5, 0.06, 1))
        # the dirty price carries a full first coupon 0.2 years early, so it sits above the 5 year price
        assert price > valuation.bond_price(100, 0.05, 5, 0.06, 1)

    def test_price_falls_as_yield_rises(self):
        prices = [valuation.bond_price(100, 0.05, 10, y) for y in (0.03, 0.05, 0.07)]
        assert prices[0] > prices[1] > prices[2]


class TestYTM:
    @pytest.mark.parametrize("freq", FREQS)
    @pytest.mark.parametrize("c,n,y", CASES)
    def test_round_trip(self, c, n, y, freq):
        p = valuation.bond_price(100, c, n, y, freq)
        assert valuation.ytm(p, c, n, freq=freq) == pytest.approx(y, abs=1e-10)

    def test_face_scales_out(self):
        p = valuation.bond_price(1_000_000, 0.05, 10, 0.06)
        assert valuation.ytm(p, 0.05, 10, face=1_000_000) == pytest.approx(0.06, abs=1e-10)

    def test_par_price_gives_coupon(self):
        assert valuation.ytm(100, 0.05, 10) == pytest.approx(0.05, abs=1e-10)

    def test_discount_and_premium(self):
        assert valuation.ytm(95, 0.05, 10) > 0.05 > valuation.ytm(105, 0.05, 10)

    def test_negative_yield(self):
        p = valuation.bond_price(100, 0.01, 5, -0.005)
        assert valuation.ytm(p, 0.01, 5) == pytest.approx(-0.005, abs=1e-10)


class TestValidation:
    @pytest.mark.parametrize("freq", [0, -1, True, "2", None])
    def test_bad_freq(self, freq):
        with pytest.raises(ValueError, match="freq"):
            valuation.cash_flows(0.05, 10, freq=freq)

    def test_negative_years(self):
        with pytest.raises(ValueError, match="maturity"):
            valuation.cash_flows(0.05, -1)

    @pytest.mark.parametrize("coupon", [-0.05, 5, 1.01])
    def test_coupon_must_be_a_decimal(self, coupon):
        with pytest.raises(ValueError, match="decimal"):
            valuation.cash_flows(coupon, 10)

    def test_percent_coupon_rejected_in_bond_price(self):
        with pytest.raises(ValueError, match="decimal"):
            valuation.bond_price(100, 5, 10, 0.05)

    def test_past_date_raises(self):
        with pytest.raises(ValueError):
            valuation.cash_flows(0.05, "2020-01-01", today="2026-01-01")

    @pytest.mark.parametrize("compounding,ytm", [(1, -1.0), (1, -1.5), (2, -2.0), (4, -4.0)])
    def test_yield_below_discount_floor(self, compounding, ytm):
        with pytest.raises(ValueError, match="yield"):
            valuation.present_value(valuation.cash_flows(0.05, 10), ytm, compounding)

    @pytest.mark.parametrize("price", [0, -5])
    def test_ytm_price_must_be_positive(self, price):
        with pytest.raises(ValueError, match="price"):
            valuation.ytm(price, 0.05, 10)

    def test_ytm_unreachable_price(self):
        # 0-coupon, 0.01 years left: the price can only be about 1.014 x face at most, so 1.5 x face is unreachable.
        with pytest.raises(ValueError, match="no yield"):
            valuation.ytm(150, 0.0, 0.01)

    @pytest.mark.parametrize("price,face", [(98.5, 100_000), (1e300, 100), (100, 0), (float("nan"), 100)])
    def test_ytm_price_must_be_per_face(self, price, face):
        with pytest.raises(ValueError, match="face"):
            valuation.ytm(price, 0.05, 10, face=face)

    def test_ytm_price_per_100_on_a_100k_face_is_rejected_with_a_hint(self):
        with pytest.raises(ValueError, match="98_500"):
            valuation.ytm(98.5, 0.05, 10, face=100_000)

    def test_ytm_accepts_a_date_with_today(self):
        cf = valuation.cash_flows(0.05, "2031-11-10", today="2026-11-10", face=100)
        price = valuation.present_value(cf, 0.06, 2)
        assert valuation.ytm(price, 0.05, "2031-11-10", today="2026-11-10") == pytest.approx(0.06, abs=1e-10)

    def test_ytm_rejects_percent_coupon(self):
        with pytest.raises(ValueError, match="decimal"):
            valuation.ytm(100, 5, 10)


class TestBondValueInputs:
    def test_bond_price_accepts_keywords(self):
        assert valuation.bond_price(
            face_value=100, coupon_rate=0.05, years=5, discount_rate=0.04
        ) == pytest.approx(valuation.bond_price(100, 0.05, 5, 0.04))

    def test_numpy_numbers_are_numbers(self):
        assert valuation.bond_price(np.float64(100), 0.05, np.int64(5), 0.04) == pytest.approx(
            valuation.bond_price(100, 0.05, 5, 0.04))

    @pytest.mark.parametrize("bad", ["100", None, True, [100]])
    def test_face_value_must_be_a_number(self, bad):
        with pytest.raises(TypeError, match="face_value"):
            valuation.bond_price(bad, 0.05, 5, 0.04)


class TestYTMBuildsFlowsOnce:
    def test_bad_coupon_reports_the_real_problem(self):
        with pytest.raises(ValueError, match="decimal"):
            valuation.ytm(95, 5, 10)

    def test_cash_flows_built_once_per_solve(self):
        from unittest import mock
        with mock.patch.object(valuation, "cash_flows", wraps=valuation.cash_flows) as cf:
            valuation.ytm(95, 0.05, 10)
        assert cf.call_count == 1


class TestSharpeRatio:
    DAYS = pd.date_range("2024-01-01", periods=6, freq="D")  # 1 calendar day apart

    def _frame(self, pnl, value=100.0, rf=0.0):
        return pd.DataFrame({"value": value, "rf": rf, "pnl": np.cumsum(pnl)}, index=self.DAYS)

    def test_matches_hand_math(self):
        out = self._frame([0.0, 1.0, 3.0, 2.0, 4.0, 1.0])
        daily = np.array([1.0, 3.0, 2.0, 4.0, 1.0]) - 0  # P&L of days 2 to 6
        returns = daily / 100.0
        expected = returns.mean() / returns.std(ddof=1) * np.sqrt(valuation.TRADING_DAYS)
        assert valuation.sharpe_ratio(out, "pnl") == pytest.approx(expected, rel=1e-12)

    def test_risk_free_rate_is_subtracted(self):
        flat = self._frame([0.0, 1.0, 3.0, 2.0, 4.0, 1.0])
        with_rf = self._frame([0.0, 1.0, 3.0, 2.0, 4.0, 1.0], rf=0.0365)  # each row is 1 day after the previous one
        assert valuation.sharpe_ratio(with_rf, "pnl") < valuation.sharpe_ratio(flat, "pnl")
        daily_rf = 0.0365 * years_between("2024-01-01", "2024-01-02")  # 1 day of the 366-day year 2024
        returns = np.array([1.0, 3.0, 2.0, 4.0, 1.0]) / 100.0 - daily_rf
        assert valuation.sharpe_ratio(with_rf, "pnl") == pytest.approx(
            returns.mean() / returns.std(ddof=1) * np.sqrt(valuation.TRADING_DAYS), rel=1e-12)

    def test_scales_with_the_square_root_of_trading_days(self):
        out = self._frame([0.0, 1.0, 3.0, 2.0, 4.0, 1.0])
        assert valuation.TRADING_DAYS == 252
        assert valuation.sharpe_ratio(out, "pnl") / np.sqrt(252) == pytest.approx(
            (np.array([1.0, 3.0, 2.0, 4.0, 1.0]) / 100).mean() / (np.array([1.0, 3.0, 2.0, 4.0, 1.0]) / 100).std(ddof=1))

    def test_zero_volatility_gives_nan_without_warning(self):
        import warnings
        out = self._frame([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # the same daily P&L every day: std of returns is 0
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no RuntimeWarning allowed
            assert np.isnan(valuation.sharpe_ratio(out, "pnl"))

    def test_one_return_gives_nan(self):
        out = self._frame([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]).iloc[:2]
        assert np.isnan(valuation.sharpe_ratio(out, "pnl"))

    def test_returns_a_python_float(self):
        assert isinstance(valuation.sharpe_ratio(self._frame([0.0, 1.0, 3.0, 2.0, 4.0, 1.0]), "pnl"), float)

    def test_more_volatile_pnl_has_a_lower_ratio(self):
        calm = self._frame([0.0, 2.0, 2.1, 1.9, 2.05, 1.95])  # same mean daily P&L as noisy, small spread
        noisy = self._frame([0.0, 6.0, -2.0, 6.0, -2.0, 2.0])
        assert valuation.sharpe_ratio(calm, "pnl") > valuation.sharpe_ratio(noisy, "pnl")


class TestSharpeUsesYearsBetween:
    def test_a_gap_over_a_leap_day_is_counted_with_years_between(self):
        """Two rows 3 days apart across 2024-02-29: the risk-free return is rf * years_between, not rf * 3 / 365."""
        index = pd.to_datetime(["2024-02-27", "2024-03-01", "2024-03-02", "2024-03-03", "2024-03-04", "2024-03-05"])
        out = pd.DataFrame({"value": 100.0, "rf": 0.05, "pnl": np.cumsum([0.0, 1.0, 2.0, 1.5, 2.5, 1.0])}, index=index)
        gaps = [years_between(a, b) for a, b in zip(index[:-1], index[1:])]
        returns = np.array([1.0, 2.0, 1.5, 2.5, 1.0]) / 100.0 - 0.05 * np.array(gaps)
        expected = returns.mean() / returns.std(ddof=1) * np.sqrt(valuation.TRADING_DAYS)
        assert valuation.sharpe_ratio(out, "pnl") == pytest.approx(expected, rel=1e-12)
