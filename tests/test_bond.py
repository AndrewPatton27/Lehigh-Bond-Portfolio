"""Tests for bonds.bond.Bond and Portfolio."""
from datetime import date

import pandas as pd
import pytest

from bonds import data, risk, valuation
from bonds.bond import Bond, bond_from_row
from bonds.portfolio import Portfolio

TODAY = "2026-11-10"
CSV = (
    "Issuer,CUSIP,Coupon (%),Maturity Date,Price,Rating\n"
    "AAPL,037833DX5,4.375,2031-11-10,99.5,AA+\n"
    "MSFT,594918BQ6,3.5,2033-11-10,96.0,AAA\n"
)


class TestBond:
    def test_defaults(self):
        bond = Bond(None, 0.05, 10)
        assert bond.face == 100.0 and bond.freq == 2
        assert bond.issuer is None and bond.cusip is None and bond.rating is None

    def test_constructor_stores_every_argument(self):
        bond = Bond("AAPL", 0.05, "2031-11-10", 1000.0, 4, "037833DX5", "AA+")
        # a date maturity is stored as datetime.date, so the string and the date give equal bonds
        assert (bond.coupon, bond.maturity, bond.face, bond.freq) == (0.05, date(2031, 11, 10), 1000.0, 4)
        assert (bond.issuer, bond.cusip, bond.rating) == ("AAPL", "037833DX5", "AA+")

    def test_keyword_arguments(self):
        bond = Bond(None, coupon=0.05, maturity=10, freq=1)
        assert bond.face == 100.0 and bond.freq == 1

    def test_years_to_maturity_number_and_date(self):
        assert Bond(None, 0.05, 4.8).years_to_maturity() == 4.8
        assert Bond(None, 0.05, "2031-11-10").years_to_maturity(TODAY) == 5.0
        assert Bond(None, 0.05, date(2031, 11, 10)).years_to_maturity(TODAY) == 5.0

    @pytest.mark.parametrize("freq", [1, 2, 4])
    def test_cash_flows_match_function(self, freq):
        bond = Bond(None, 0.05, "2031-11-10", face=1000, freq=freq)
        expected = valuation.cash_flows(0.05, "2031-11-10", face=1000, today=TODAY, freq=freq)
        pd.testing.assert_frame_equal(bond.cash_flows(TODAY), expected)

    @pytest.mark.parametrize("freq", [1, 2, 4])
    def test_value_matches_function(self, freq):
        # Bond.value uses the dated coupon calendar, so compare with the same flows discounted directly.
        # (bond_price takes years, not a date, so it is not the same schedule for freq 2 and 4.)
        bond = Bond(None, 0.05, "2031-11-10", face=1000, freq=freq)
        cf = valuation.cash_flows(0.05, "2031-11-10", face=1000, today=TODAY, freq=freq)
        assert bond.value(0.04, TODAY) == pytest.approx(valuation.present_value(cf, 0.04, freq), rel=1e-12)

    def test_value_scales_with_face(self):
        small = Bond(None, 0.05, 10).value(0.04)
        big = Bond(None, 0.05, 10, face=1_000_000).value(0.04)
        assert big == pytest.approx(10_000 * small, rel=1e-12)

    def test_par_at_coupon_yield(self):
        assert Bond(None, 0.05, 10).value(0.05) == pytest.approx(100, abs=1e-9)

    @pytest.mark.parametrize("freq", [1, 2, 4])
    def test_ytm_round_trip(self, freq):
        bond = Bond(None, 0.05, "2031-11-10", face=1_000_000, freq=freq)
        assert bond.ytm(bond.value(0.062, TODAY), TODAY) == pytest.approx(0.062, abs=1e-10)

    def test_modified_duration_matches_function(self):
        bond = Bond(None, 0.06, 4.8, freq=2)
        assert bond.modified_duration(0.05) == pytest.approx(risk.modified_duration(0.06, 4.8, 0.05, 2))

    @pytest.mark.parametrize("freq", [1, 2, 4])
    def test_dv01_matches_repricing_the_dated_flows(self, freq):
        # With a date maturity, DV01 reprices the dated flows (not the year grid of risk.dv01).
        # Recomputed from first principles: central difference of the same flows at +/-1bp, per 1bp.
        bond = Bond(None, 0.05, "2031-11-10", face=1_000_000, freq=freq)
        cf = valuation.cash_flows(0.05, "2031-11-10", face=1_000_000, today=TODAY, freq=freq)
        up = valuation.present_value(cf, 0.05 + 1e-4, freq)
        down = valuation.present_value(cf, 0.05 - 1e-4, freq)
        assert bond.dv01(0.05, TODAY) == pytest.approx((down - up) / 2, rel=1e-12)

    def test_dated_dv01_is_half_the_value_gap_at_one_bp(self):
        bond = Bond(None, 0.05, "2031-11-10", face=1_000_000)
        expected = (bond.value(0.05 - 1e-4, TODAY) - bond.value(0.05 + 1e-4, TODAY)) / 2
        assert bond.dv01(0.05, TODAY) == pytest.approx(expected, rel=1e-12)
        assert bond.dv01(0.05, TODAY) > 0

    def test_dated_dv01_matches_grid_on_an_annual_coupon_date(self):
        # Annual coupons on 2026-03-01, 2027-03-01, ... are whole years from today, so the dated flows
        # sit exactly on risk's year grid and the two DV01s agree to 1e-6 (per 100 face).
        bond = Bond(None, 0.05, "2030-03-01", face=100, freq=1)
        assert bond.dv01(0.05, "2026-03-01") == pytest.approx(risk.dv01(100, 0.05, 4, 0.05, 1), abs=1e-6)
        assert bond.modified_duration(0.05, "2026-03-01") == pytest.approx(risk.modified_duration(0.05, 4, 0.05, 1), abs=1e-6)

    def test_semiannual_dated_dv01_differs_from_grid_only_by_day_count(self):
        # Half-years are 181 or 184 days, not 0.5 years, so the dated DV01 is close to the grid but not equal:
        # 2026-09-01 to 2030-03-01 gives a first coupon at t = 0.49589, not 0.5 (about 8e-5 relative here).
        bond = Bond(None, 0.05, "2030-03-01", face=100, freq=2)
        grid = risk.dv01(100, 0.05, bond.years_to_maturity("2026-09-01"), 0.05, 2)
        assert bond.dv01(0.05, "2026-09-01") == pytest.approx(grid, rel=1e-4)
        assert bond.dv01(0.05, "2026-09-01") != pytest.approx(grid, abs=1e-9)

    def test_dated_modified_duration_is_macaulay_over_one_plus_yield(self):
        # Macaulay duration of the dated flows, divided by (1 + y / freq), worked out directly
        bond = Bond(None, 0.05, "2031-11-10", face=100, freq=2)
        cf = valuation.cash_flows(0.05, "2031-11-10", face=100, today=TODAY, freq=2)
        pv = cf["cash_flow"] * (1 + 0.04 / 2) ** (-2 * cf["t"])
        macaulay = (cf["t"] * pv).sum() / pv.sum()
        assert bond.modified_duration(0.04, TODAY) == pytest.approx(macaulay / (1 + 0.04 / 2), rel=1e-12)

    def test_numeric_maturity_still_uses_the_year_grid(self):
        bond = Bond(None, 0.05, 10, face=100)
        assert bond.dv01(0.05) == pytest.approx(risk.dv01(100, 0.05, 10, 0.05, 2), rel=1e-12)
        assert bond.modified_duration(0.05) == pytest.approx(risk.modified_duration(0.05, 10, 0.05, 2), rel=1e-12)

    def test_dated_dv01_epsilon_must_be_positive(self):
        with pytest.raises(ValueError, match="epsilon"):
            Bond(None, 0.05, "2031-11-10").dv01(0.05, TODAY, epsilon=0)

    def test_dv01_epsilon(self):
        bond = Bond(None, 0.05, 10)
        with pytest.raises(ValueError, match="epsilon"):
            bond.dv01(0.05, epsilon=0)

    def test_bond_from_row_converts_the_table(self, tmp_path):
        path = tmp_path / "b.csv"
        path.write_text(CSV)
        row = data.load_bonds(path).iloc[0]
        bond = bond_from_row(row, face=500_000, freq=1)
        assert bond.coupon == 0.04375 and bond.maturity == date(2031, 11, 10)
        assert bond.face == 500_000 and bond.freq == 1
        assert (bond.issuer, bond.cusip, bond.rating) == ("AAPL", "037833DX5", "AA+")

    def test_percent_coupon_rejected(self):
        with pytest.raises(ValueError, match="decimal"):
            Bond(None, 5, 10).value(0.05)


class TestPortfolio:
    BONDS = [Bond(None, 0.05, "2036-11-10", face=1_000_000), Bond(None, 0.04, "2031-11-10", face=500_000)]

    def test_dv01_is_sum_of_bonds(self):
        total = Portfolio(self.BONDS).get_dv01(0.05, TODAY)
        assert total == pytest.approx(sum(b.dv01(0.05, TODAY) for b in self.BONDS))

    def test_value_is_sum_of_bonds(self):
        total = Portfolio(self.BONDS).get_value(0.05, TODAY)
        assert total == pytest.approx(sum(b.value(0.05, TODAY) for b in self.BONDS))

    def test_empty_portfolio(self):
        assert Portfolio().get_dv01(0.05) == 0
        assert Portfolio().get_value(0.05) == 0

    def test_duplicate_bond_doubles(self):
        one = Portfolio(self.BONDS[:1]).get_dv01(0.05, TODAY)
        two = Portfolio([self.BONDS[0], self.BONDS[0]]).get_dv01(0.05, TODAY)
        assert two == pytest.approx(2 * one)

    def test_add_table(self, tmp_path):
        path = tmp_path / "b.csv"
        path.write_text(CSV)
        portfolio = Portfolio()
        portfolio.add_table(data.load_bonds(path), face=100, freq=2)
        assert [b.issuer for b in portfolio.bonds] == ["AAPL", "MSFT"]
        assert portfolio.bonds[1].coupon == 0.035
        assert portfolio.get_dv01(0.05, TODAY) > 0


class TestNameAndRepr:
    def test_name_from_issuer_coupon_and_maturity_year(self):
        bond = Bond("Example Corp", 0.045, "2032-06-15", face=1_000_000)
        assert bond.name == "Example Corp 4.5% 2032"

    @pytest.mark.parametrize("maturity", ["2032-06-15", date(2032, 6, 15), pd.Timestamp("2032-06-15")])
    def test_name_accepts_every_date_type(self, maturity):
        assert Bond("X", 0.05, maturity).name == "X 5% 2032"

    def test_name_without_issuer_or_date(self):
        assert Bond(None, 0.0375, 7.5).name == "Bond 3.75% 7.5y"

    @pytest.mark.parametrize("face,shown", [(1_000_000, "1,000,000"), (100.0, "100"), (250.5, "250.50")])
    def test_repr(self, face, shown):
        bond = Bond("Example Corp", 0.045, "2032-06-15", face=face, freq=4)
        assert repr(bond) == f"Bond('Example Corp 4.5% 2032', face={shown}, freq=4)"


class TestConstructorValidation:
    @pytest.mark.parametrize("coupon", [-0.01, 1.01, 5, True, "0.05", None])
    def test_coupon_must_be_a_decimal(self, coupon):
        with pytest.raises(ValueError, match="coupon"):
            Bond(None, coupon, 10)

    @pytest.mark.parametrize("freq", [0, -2, 3, 0.5, 2.0, True, "2", None])
    def test_freq_must_be_1_2_4_or_12(self, freq):
        with pytest.raises(ValueError, match="freq"):
            Bond(None, 0.05, 10, freq=freq)

    def test_bool_maturity_rejected(self):
        # True is an int subclass; it must not become a 1-year bond
        with pytest.raises(ValueError, match="bool"):
            Bond(None, 0.05, True)

    @pytest.mark.parametrize("face", [-1, True, "100", None, float("nan"), float("inf")])
    def test_face_must_be_a_number(self, face):
        with pytest.raises(ValueError, match="face"):
            Bond(None, 0.05, 10, face=face)

    def test_negative_years_rejected(self):
        with pytest.raises(ValueError, match="maturity"):
            Bond(None, 0.05, -1)

    @pytest.mark.parametrize("maturity", ["06/15/2032", "next year", float("nan"), None])
    def test_unreadable_date_rejected(self, maturity):
        with pytest.raises(ValueError):
            Bond(None, 0.05, maturity)

    def test_edge_values_are_allowed(self):
        assert Bond(None, 0, 0, face=0, freq=1).coupon == 0
        assert Bond(None, 1, "2032-06-15").coupon == 1


class TestEquality:
    def test_same_attributes_are_equal(self):
        assert Bond("X", 0.05, "2032-06-15", 1000, 2) == Bond("X", 0.05, "2032-06-15", 1000, 2)

    @pytest.mark.parametrize("other", [Bond("X", 0.06, "2032-06-15", 1000, 2), Bond("X", 0.05, "2032-06-15", 500, 2),
                                       Bond("X", 0.05, "2032-06-15", 1000, 4), Bond("Y", 0.05, "2032-06-15", 1000, 2)])
    def test_different_attributes_are_not_equal(self, other):
        assert Bond("X", 0.05, "2032-06-15", 1000, 2) != other

    def test_not_equal_to_other_types(self):
        assert Bond(None, 0.05, 10) != "Bond"

    def test_unhashable_because_it_can_change(self):
        with pytest.raises(TypeError):
            hash(Bond(None, 0.05, 10))


class TestArgumentOrder:
    def test_positional_order_is_issuer_coupon_maturity_face_freq_cusip_rating(self):
        bond = Bond("Example Corp", 0.045, "2032-06-15", 1_000_000, 4, "ABC123", "BBB")
        assert (bond.issuer, bond.coupon, bond.maturity, bond.face, bond.freq, bond.cusip, bond.rating) == (
            "Example Corp", 0.045, date(2032, 6, 15), 1_000_000, 4, "ABC123", "BBB")

    def test_issuer_is_required(self):
        with pytest.raises(TypeError):
            Bond(0.045, "2032-06-15")


class TestAccruedAndClean:
    """Accrued interest on the real coupon calendar (US 30/360), and clean price = dirty - accrued."""

    BOND = Bond("Test Corp", 0.05, "2029-03-01", face=100)  # made-up: 5% semiannual, coupons on 1 Mar and 1 Sep

    def test_zero_on_a_coupon_date(self):
        assert self.BOND.accrued_interest("2023-03-01") == pytest.approx(0.0, abs=1e-12)

    def test_day_after_coupon_is_one_day_of_the_period(self):
        # 30/360 from 2022-09-01 to 2022-09-02 is 1 day, the period 2022-09-01 to 2023-03-01 is 180 days
        assert self.BOND.accrued_interest("2022-09-02") == pytest.approx(2.5 * 1 / 180, abs=1e-12)

    def test_mid_period(self):
        # previous coupon 2023-03-01, next 2023-09-01: 90 of 180 days (30/360) have passed on 2023-06-01
        assert self.BOND.accrued_interest("2023-06-01") == pytest.approx(1.25, abs=1e-12)

    def test_end_of_february_counts_as_day_28(self):
        # previous coupon 2022-09-01, next 2023-03-01: 30/360 from 2022-09-01 to 2023-02-28 is 177 of 180 days
        # (the Feb-end rule only applies when both dates are the last day of February)
        assert self.BOND.accrued_interest("2023-02-28") == pytest.approx(2.5 * 177 / 180, abs=1e-12)

    def test_zero_on_or_after_maturity(self):
        assert self.BOND.accrued_interest("2029-03-01") == 0.0
        assert self.BOND.accrued_interest("2030-01-01") == 0.0

    def test_scales_with_face(self):
        big = Bond("Test Corp", 0.05, "2029-03-01", face=100_000)
        assert big.accrued_interest("2023-06-01") == pytest.approx(1000 * self.BOND.accrued_interest("2023-06-01"))

    def test_numeric_maturity_is_rejected(self):
        with pytest.raises(ValueError, match="maturity date"):
            Bond(None, 0.05, 5).accrued_interest("2026-11-10")

    def test_clean_is_dirty_minus_accrued(self):
        day = "2023-06-01"
        assert self.BOND.clean_price(0.06, day) == pytest.approx(
            self.BOND.value(0.06, day) - self.BOND.accrued_interest(day), abs=1e-12)

    def test_clean_equals_dirty_on_a_coupon_date(self):
        # nothing has accrued on a coupon date, so clean and dirty are the same number
        assert self.BOND.clean_price(0.05, "2023-03-01") == pytest.approx(self.BOND.value(0.05, "2023-03-01"), abs=1e-12)


class TestBondValidationExtras:
    def test_date_string_and_date_give_equal_bonds(self):
        assert Bond(None, 0.05, "2030-01-01") == Bond(None, 0.05, date(2030, 1, 1))

    def test_bond_from_row_rejects_a_blank_issuer(self):
        row = pd.Series({"Issuer": float("nan"), "Coupon": 0.05, "Maturity Date": date(2030, 1, 1)})
        with pytest.raises(ValueError, match="issuer"):
            bond_from_row(row)

    def test_ytm_wants_the_price_per_face(self):
        bond = Bond(None, 0.05, "2031-11-10", face=100_000)
        price = bond.value(0.05, TODAY)  # per 100,000 face: about 100,000
        assert bond.ytm(price, TODAY) == pytest.approx(0.05, abs=1e-9)
        with pytest.raises(ValueError, match="98_500"):
            bond.ytm(98.5, TODAY)


class TestAccrualHelpers:
    def test_days_360_us_end_of_month_rules(self):
        from bonds.accrual import days_360_us
        assert days_360_us("2022-03-01", "2022-08-31") == 180  # D2=31 stays 31 when D1 < 30, so 5 * 30 + 30
        assert days_360_us("2022-08-31", "2022-11-30") == 90  # D1=31 becomes 30, D2=30
        # NASD rule: a start on the last day of February counts as day 30, so Feb 28 to Mar 1 is 1 day
        # the end-of-February rule applies only to end-of-month bonds: plain day numbers otherwise, 28 -> 1 is 3 days
        assert days_360_us("2023-02-28", "2023-03-01") == 3
        assert days_360_us("2023-02-28", "2023-03-01", end_of_month=True) == 1
        assert days_360_us("2023-06-01", "2023-06-01") == 0

    def test_coupon_dates_bracket_the_day(self):
        from bonds.accrual import coupon_dates_around
        assert coupon_dates_around("2029-03-01", "2023-06-01", 2) == (date(2023, 3, 1), date(2023, 9, 1))
        # a coupon on the day counts as paid: the previous coupon is that day, the next one is 6 months later
        assert coupon_dates_around("2029-03-01", "2023-03-01", 2) == (date(2023, 3, 1), date(2023, 9, 1))
        assert coupon_dates_around("2029-03-01", "2028-12-01", 2) == (date(2028, 9, 1), date(2029, 3, 1))

    def test_end_of_month_bond_accrues_from_february_29(self):
        # 6% semiannual, maturity 2029-08-31 (end of month): coupons 29 Feb 2028, 31 Aug 2028, ...
        # From 29 Feb 2028 to 15 Mar 2028 the Feb rule makes Feb 29 day 30: 15 days of 30/360, so 3 * 15 / 180
        bond = Bond("X", 0.06, "2029-08-31")
        assert bond.accrued_interest("2028-03-15") == pytest.approx(3 * 15 / 180, abs=1e-12)  # 0.25
        # the same dates for a bond that is not end-of-month (maturity 2029-08-28) count 17 days: 3 * 17 / 180
        assert Bond("X", 0.06, "2029-08-28").accrued_interest("2028-03-15") == pytest.approx(3 * 17 / 180, abs=1e-12)

    def test_probe_accrual_half_a_period(self):
        # 6% semiannual bond maturing 2029-08-28, accrued on 2027-03-28. Previous coupon 2027-02-28, next 2027-08-28.
        # 30/360 count from 28 Feb to 28 Mar is 30 days; a period is 360 / 2 = 180 days. So 3 * 30 / 180 = 0.5 per 100.
        assert Bond("X", 0.06, "2029-08-28").accrued_interest("2027-03-28") == pytest.approx(0.5, abs=1e-12)

    def test_zero_accrual_and_value_on_maturity_day(self):
        # the final payment counts as paid on its own day (same as any coupon paid that day): no flows, value 0, accrued 0
        bond = Bond("X", 0.06, "2029-08-28")
        assert len(bond.cash_flows("2029-08-28")) == 0
        assert bond.value(0.05, "2029-08-28") == 0.0
        assert bond.accrued_interest("2029-08-28") == 0.0

    def test_duration_and_dv01_zero_on_maturity_day(self):
        # no payments are left, so there is no rate risk: 0.0 rather than a 0 / 0 error
        import math
        bond = Bond("X", 0.06, "2029-08-28")
        assert bond.modified_duration(0.05, "2029-08-28") == 0.0
        dv01 = bond.dv01(0.05, "2029-08-28")
        assert dv01 == 0.0
        assert math.copysign(1.0, dv01) == 1.0  # plus zero, not -0.0

    def test_duration_and_dv01_zero_on_maturity_day_for_any_rate(self):
        # the zero does not depend on the yield or the face
        bond = Bond("X", 0.06, "2029-08-28", face=1_000_000)
        for rate in (-0.01, 0.0, 0.10):
            assert bond.modified_duration(rate, "2029-08-28") == 0.0
            assert bond.dv01(rate, "2029-08-28") == 0.0

    def test_duration_and_dv01_positive_day_before_maturity(self):
        # the day before maturity one payment is left, so the duration is real and positive
        bond = Bond("X", 0.06, "2029-08-28")
        assert 0 < bond.modified_duration(0.05, "2029-08-27") < 1
        assert bond.dv01(0.05, "2029-08-27") > 0

    def test_coupon_dates_need_maturity_after_the_day(self):
        from bonds.accrual import coupon_dates_around
        with pytest.raises(ValueError, match="after"):
            coupon_dates_around("2029-03-01", "2029-03-01", 2)

    @pytest.mark.parametrize("freq", [3, 0, True, 2.0])
    def test_accrued_interest_validates_freq(self, freq):
        from bonds.accrual import accrued_interest
        with pytest.raises(ValueError, match="freq"):
            accrued_interest(0.05, "2029-03-01", 100, "2023-06-01", freq)

    def test_accrued_interest_rejects_numeric_maturity(self):
        from bonds.accrual import accrued_interest
        with pytest.raises(ValueError, match="maturity date"):
            accrued_interest(0.05, 5, 100, "2026-11-10", 2)
